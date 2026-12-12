"""Verify OpenAICompatibleClient against a real local stdlib HTTP server."""

from __future__ import annotations

import http.client
import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from biccd.cli import main as cli_main
from biccd.providers.base import ChatMessage, ChatRequest
from biccd.providers.openai_compat import (
    OpenAICompatibleClient,
    ProviderConfig,
    _normalize_completions_url,
    parse_extra_headers,
)


def _start_mock_server() -> tuple[ThreadingHTTPServer, str, dict[str, Any]]:
    state: dict[str, Any] = {
        "requests": [],
        "fail_first_n": 0,
        "reject_json_mode": False,
        "status_code": 200,
        "raw_response": None,
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            state["requests"].append(
                {
                    "path": self.path,
                    "headers": {k.lower(): v for k, v in self.headers.items()},
                    "payload": payload,
                }
            )

            if state["fail_first_n"] > 0:
                state["fail_first_n"] -= 1
                self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "transient_overload"}')
                return

            if state["status_code"] != 200:
                self.send_response(int(state["status_code"]))
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": {"message": "unauthorized"}}')
                return

            if state["raw_response"] is not None:
                encoded = state["raw_response"].encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            if state["reject_json_mode"] and "response_format" in payload:
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error": "response_format json_object unsupported"}')
                return

            body = {
                "id": "cmpl-local-001",
                "model": payload.get("model", "local-model"),
                "choices": [{"message": {"role": "assistant", "content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            }
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("X-Request-Id", "req-hdr-123")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}/v1", state


def test_openai_compat_arbitrary_url_keyless_and_headers() -> None:
    server, base_url, state = _start_mock_server()
    try:
        cfg = ProviderConfig.from_env(
            base_url=base_url,
            model="local-qwen",
            api_key_env="NONE",
            extra_headers=parse_extra_headers(["X-Custom-Trace:first", "x-custom-trace:biccd-test"]),
            retry_backoff_base=0.01,
        )
        client = OpenAICompatibleClient(cfg)
        resp = client.complete(
            ChatRequest(
                messages=(ChatMessage("user", "hello"),),
                model="local-qwen",
                json_mode=True,
                seed=7,
            )
        )
        assert resp.ok is True
        assert resp.content == '{"ok": true}'
        assert resp.usage.total_tokens == 17
        assert len(state["requests"]) == 1
        req0 = state["requests"][0]
        assert req0["path"] == "/v1/chat/completions"
        assert "authorization" not in req0["headers"]
        assert req0["headers"]["x-custom-trace"] == "biccd-test"
        assert req0["payload"]["response_format"] == {"type": "json_object"}
    finally:
        server.shutdown()
        server.server_close()


def test_openai_compat_retries_and_json_mode_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    server, base_url, state = _start_mock_server()
    try:
        state["fail_first_n"] = 1
        state["reject_json_mode"] = True
        monkeypatch.setenv("CUSTOM_TEST_KEY", "test-token-value")
        cfg = ProviderConfig.from_env(
            base_url=base_url,
            model="demo-model",
            api_key_env="CUSTOM_TEST_KEY",
            max_retries=2,
            retry_backoff_base=0.01,
        )
        client = OpenAICompatibleClient(cfg)
        resp = client.complete(
            ChatRequest(messages=(ChatMessage("user", "ping"),), json_mode=True)
        )
        assert resp.ok is True
        assert len(state["requests"]) == 3
        assert state["requests"][0]["headers"]["authorization"] == "Bearer test-token-value"
        assert "response_format" in state["requests"][1]["payload"]
        assert "response_format" not in state["requests"][2]["payload"]
    finally:
        server.shutdown()
        server.server_close()


def test_provider_credential_isolation_url_query_and_header_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BICCD_API_KEY", raising=False)
    monkeypatch.delenv("BICCD_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret-key")

    cfg_other = ProviderConfig.from_env(base_url="https://other-provider.example/v1", model="m1")
    assert cfg_other.api_key is None

    cfg_openai = ProviderConfig.from_env(base_url="https://api.openai.com/v1", model="m1")
    assert cfg_openai.api_key == "openai-secret-key"

    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example/v1")
    cfg_openai_env = ProviderConfig.from_env(model="m1")
    assert cfg_openai_env.api_key == "openai-secret-key"

    assert (
        _normalize_completions_url("https://example.org/v1?api-version=1")
        == "https://example.org/v1/chat/completions?api-version=1"
    )
    assert (
        _normalize_completions_url("https://example.org/v1/chat/completions?api-version=1")
        == "https://example.org/v1/chat/completions?api-version=1"
    )

    deduped = parse_extra_headers(["Authorization:Bearer one", "authorization:Bearer two"])
    assert list(deduped.items()) == [("authorization", "Bearer two")]
    client = OpenAICompatibleClient(
        ProviderConfig(
            base_url="https://example.org/v1",
            model="m1",
            api_key="orig",
            extra_headers={"content-type": "application/vnd.custom+json"},
        )
    )
    hdrs = client._build_headers()
    assert [k for k in hdrs if k.lower() == "content-type"] == ["content-type"]
    assert hdrs["content-type"] == "application/vnd.custom+json"


def test_openai_compat_error_handling_401_http200_error_nondict_and_disconnect(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, base_url, state = _start_mock_server()
    try:
        cfg = ProviderConfig(
            base_url=base_url,
            model="demo-model",
            temperature=0.35,
            max_tokens=222,
            max_retries=1,
            retry_backoff_base=0.001,
        )
        client = OpenAICompatibleClient(cfg)

        # Verify temperature & max_tokens propagate from ProviderConfig when unset on request
        resp_ok = client.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
        assert resp_ok.ok is True
        assert state["requests"][-1]["payload"]["temperature"] == 0.35
        assert state["requests"][-1]["payload"]["max_tokens"] == 222

        # HTTP 401
        state["status_code"] = 401
        resp_401 = client.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
        assert resp_401.ok is False
        assert "HTTP 401" in (resp_401.error or "")

        # HTTP 200 with {"error": ...}
        state["status_code"] = 200
        state["raw_response"] = json.dumps({"error": {"message": "rate limit exceeded"}})
        resp_err = client.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
        assert resp_err.ok is False
        assert "Provider error payload" in (resp_err.error or "")

        # HTTP 200 with non-dict JSON []
        state["raw_response"] = "[]"
        resp_list = client.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
        assert resp_list.ok is False
        assert "expected object" in (resp_list.error or "")
    finally:
        server.shutdown()
        server.server_close()

    # RemoteDisconnected and IncompleteRead caught and retried cleanly
    calls = {"n": 0}

    def _raise_disconnect(*_args: Any, **_kwargs: Any) -> Any:
        calls["n"] += 1
        raise http.client.RemoteDisconnected("peer closed")

    monkeypatch.setattr(urllib.request, "urlopen", _raise_disconnect)
    client_dc = OpenAICompatibleClient(
        ProviderConfig(base_url="http://127.0.0.1:1/v1", model="m", max_retries=1, retry_backoff_base=0.001)
    )
    resp_dc = client_dc.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
    assert resp_dc.ok is False
    assert calls["n"] == 2
    assert "RemoteDisconnected" in (resp_dc.error or "")

    ic_calls = {"n": 0}

    def _raise_incomplete(*_args: Any, **_kwargs: Any) -> Any:
        ic_calls["n"] += 1
        raise http.client.IncompleteRead(b'{"partial":')

    monkeypatch.setattr(urllib.request, "urlopen", _raise_incomplete)
    resp_ic = client_dc.complete(ChatRequest(messages=(ChatMessage("user", "hi"),)))
    assert resp_ic.ok is False
    assert ic_calls["n"] == 2
    assert "IncompleteRead" in (resp_ic.error or "")


def test_cli_run_agent_and_run_rag_exit_nonzero_on_http_401(
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    server, base_url, state = _start_mock_server()
    try:
        state["status_code"] = 401
        agent_out = tmp_path / "agent_401.json"
        rc_agent = cli_main(
            [
                "run-agent",
                "--base-url",
                base_url,
                "--model",
                "demo",
                "--api-key-env",
                "NONE",
                "--limit",
                "1",
                "--max-retries",
                "0",
                "--temperature",
                "0.35",
                "--max-tokens",
                "321",
                "--out",
                str(agent_out),
            ]
        )
        out_agent = json.loads(capsys.readouterr().out)
        assert rc_agent == 1
        assert out_agent["ok"] is False
        assert out_agent["n_provider_errors"] > 0
        assert out_agent["h0_clean_specificity"] is None
        saved_agent = json.loads(agent_out.read_text(encoding="utf-8"))
        assert saved_agent["ok"] is False
        assert state["requests"][0]["payload"]["temperature"] == 0.35
        assert state["requests"][0]["payload"]["max_tokens"] == 321

        rag_out = tmp_path / "rag_401.json"
        rc_rag = cli_main(
            [
                "run-rag",
                "--base-url",
                base_url,
                "--model",
                "demo",
                "--api-key-env",
                "NONE",
                "--limit",
                "1",
                "--repeats",
                "1",
                "--max-retries",
                "0",
                "--temperature",
                "0.35",
                "--max-tokens",
                "321",
                "--out",
                str(rag_out),
            ]
        )
        out_rag = json.loads(capsys.readouterr().out)
        assert rc_rag == 1
        assert out_rag["ok"] is False
        assert out_rag["n_provider_errors"] > 0
        saved_rag = json.loads(rag_out.read_text(encoding="utf-8"))
        assert saved_rag["ok"] is False
        assert all(ep["layer2_principal"] != "NO_FAULT_CLEAN" for ep in saved_rag["episodes"])
        assert all(q["status"] == "PROVIDER_ERROR" for q in saved_rag["quickxplain"])
        assert state["requests"][-1]["payload"]["temperature"] == 0.35
        assert state["requests"][-1]["payload"]["max_tokens"] == 321
    finally:
        server.shutdown()
        server.server_close()
