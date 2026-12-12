"""Provider-agnostic OpenAI-compatible HTTP chat completions client (stdlib only)."""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from biccd.providers.base import ChatRequest, ChatResponse, TokenUsage

TRANSIENT_HTTP_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})


def parse_extra_headers(raw_headers: list[str] | tuple[str, ...] | None) -> dict[str, str]:
    """Parse repeatable 'Key:Value' headers with case-insensitive deduplication (last wins)."""
    parsed: dict[str, str] = {}
    canonical_keys: dict[str, str] = {}
    for entry in raw_headers or ():
        if ":" not in entry:
            raise ValueError(f"Invalid --extra-header value {entry!r}; expected 'Key:Value'")
        key, val = entry.split(":", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            raise ValueError(f"Empty header name in {entry!r}")
        low = key.lower()
        prev_key = canonical_keys.get(low)
        if prev_key is not None and prev_key in parsed:
            del parsed[prev_key]
        canonical_keys[low] = key
        parsed[key] = val
    return parsed


def _is_openai_host(url: str) -> bool:
    host = (urllib.parse.urlsplit(url.strip()).hostname or "").strip().lower()
    return host == "api.openai.com" or host.endswith(".openai.com")


@dataclass(frozen=True)
class ProviderConfig:
    base_url: str
    model: str
    api_key: str | None = None
    api_key_env: str = "BICCD_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 512
    timeout: float = 60.0
    max_retries: int = 3
    retry_backoff_base: float = 0.5
    extra_headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key_env: str = "BICCD_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: float = 60.0,
        max_retries: int = 3,
        retry_backoff_base: float = 0.5,
        extra_headers: dict[str, str] | None = None,
    ) -> ProviderConfig:
        explicit_url = (base_url or "").strip()
        biccd_env_url = os.environ.get("BICCD_BASE_URL", "").strip()
        openai_env_url = os.environ.get("OPENAI_BASE_URL", "").strip()

        url_from_openai_env = False
        if explicit_url:
            resolved_url = explicit_url
        elif biccd_env_url:
            resolved_url = biccd_env_url
        elif openai_env_url:
            resolved_url = openai_env_url
            url_from_openai_env = True
        else:
            raise ValueError(
                "Missing endpoint URL: pass --base-url or set BICCD_BASE_URL / OPENAI_BASE_URL."
            )

        resolved_model = (model or "").strip() or os.environ.get("BICCD_MODEL", "").strip()
        if not resolved_model:
            raise ValueError("Missing model identifier: pass --model or set BICCD_MODEL.")

        key_env = (api_key_env or "").strip()
        resolved_key: str | None
        if key_env.upper() == "NONE" or key_env == "":
            resolved_key = None
        else:
            resolved_key = os.environ.get(key_env)
            if not resolved_key and key_env == "BICCD_API_KEY":
                if url_from_openai_env or _is_openai_host(resolved_url):
                    resolved_key = os.environ.get("OPENAI_API_KEY")
            if resolved_key is not None and not resolved_key.strip():
                resolved_key = None

        return cls(
            base_url=resolved_url,
            model=resolved_model,
            api_key=resolved_key,
            api_key_env=key_env,
            temperature=float(temperature),
            max_tokens=int(max_tokens),
            timeout=float(timeout),
            max_retries=max(0, int(max_retries)),
            retry_backoff_base=max(0.0, float(retry_backoff_base)),
            extra_headers=dict(extra_headers or {}),
        )


def _normalize_completions_url(base_url: str) -> str:
    """Append /chat/completions to the URL path while preserving query strings and fragments."""
    parts = urllib.parse.urlsplit(base_url.strip())
    path = parts.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


def _is_response_format_error(status: int, body: str) -> bool:
    if status not in (400, 422):
        return False
    low = body.lower()
    return "response_format" in low or "json_object" in low


class OpenAICompatibleClient:
    """Generic HTTP client for any OpenAI-compatible `/v1/chat/completions` endpoint."""

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config
        self.endpoint_url = _normalize_completions_url(config.base_url)

    def _build_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "bi-ccd/0.1.0",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        existing_by_lower = {k.lower(): k for k in headers}
        for key, val in self.config.extra_headers.items():
            clean_key = key.strip()
            low = clean_key.lower()
            prev = existing_by_lower.get(low)
            if prev is not None and prev in headers:
                del headers[prev]
            existing_by_lower[low] = clean_key
            headers[clean_key] = val
        return headers

    def _build_payload(self, request: ChatRequest, *, include_json_mode: bool) -> dict[str, Any]:
        temperature = self.config.temperature if request.temperature is None else float(request.temperature)
        max_tokens = self.config.max_tokens if request.max_tokens is None else int(request.max_tokens)
        payload: dict[str, Any] = {
            "model": request.model or self.config.model,
            "messages": [m.to_dict() for m in request.messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if request.seed is not None:
            payload["seed"] = int(request.seed)
        if include_json_mode and request.json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def complete(self, request: ChatRequest) -> ChatResponse:
        include_json_mode = bool(request.json_mode)
        headers = self._build_headers()
        last_error = "unknown_error"

        attempt = 0
        while True:
            payload = self._build_payload(request, include_json_mode=include_json_mode)
            data = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            req = urllib.request.Request(
                self.endpoint_url,
                data=data,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    req_id_hdr = resp.headers.get("x-request-id") or resp.headers.get("X-Request-Id")
                body = json.loads(raw_body)
                return self._parse_success(body, fallback_req_id=req_id_hdr, model=payload["model"])
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    err_body = str(exc)
                if include_json_mode and _is_response_format_error(exc.code, err_body):
                    include_json_mode = False
                    continue
                last_error = f"HTTP {exc.code}: {err_body[:400]}"
                if exc.code in TRANSIENT_HTTP_CODES and attempt < self.config.max_retries:
                    time.sleep(self.config.retry_backoff_base * (2**attempt))
                    attempt += 1
                    continue
                return ChatResponse(
                    content="",
                    ok=False,
                    model=payload["model"],
                    error=last_error,
                )
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                OSError,
                json.JSONDecodeError,
            ) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_backoff_base * (2**attempt))
                    attempt += 1
                    continue
                return ChatResponse(
                    content="",
                    ok=False,
                    model=payload["model"],
                    error=last_error,
                )

    @staticmethod
    def _parse_success(
        body: Any,
        *,
        fallback_req_id: str | None,
        model: str,
    ) -> ChatResponse:
        if not isinstance(body, dict):
            return ChatResponse(
                content="",
                ok=False,
                model=model,
                request_id=fallback_req_id or None,
                error=f"Invalid response JSON root type: expected object (dict), got {type(body).__name__}",
            )

        resolved_model = str(body.get("model") or model)
        req_id = str(body.get("id") or fallback_req_id or "") or None

        if "error" in body and body["error"] is not None and body["error"] is not False:
            err_val = body["error"]
            err_str = json.dumps(err_val, ensure_ascii=True) if isinstance(err_val, (dict, list)) else str(err_val)
            return ChatResponse(
                content="",
                ok=False,
                model=resolved_model,
                request_id=req_id,
                error=f"Provider error payload: {err_str[:400]}",
                raw=body,
            )

        choices = body.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return ChatResponse(
                content="",
                ok=False,
                model=resolved_model,
                request_id=req_id,
                error="Invalid response payload: missing non-empty choices list with dict choices[0]",
                raw=body,
            )

        msg = choices[0].get("message")
        if not isinstance(msg, dict):
            return ChatResponse(
                content="",
                ok=False,
                model=resolved_model,
                request_id=req_id,
                error="Invalid response payload: choices[0].message is missing or not a dict",
                raw=body,
            )

        raw_content = msg.get("content")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, str):
            content = raw_content
        else:
            content = json.dumps(raw_content, ensure_ascii=True)

        usage_raw = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        usage = TokenUsage(
            prompt_tokens=int(usage_raw.get("prompt_tokens", 0) or 0),
            completion_tokens=int(usage_raw.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_raw.get("total_tokens", 0) or 0),
        )
        return ChatResponse(
            content=content,
            ok=True,
            model=resolved_model,
            request_id=req_id,
            usage=usage,
            raw=body,
        )
