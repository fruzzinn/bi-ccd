"""Deterministic zero-network mock LLM provider for unit tests and dry-run smoke tests."""

from __future__ import annotations

import json
import re
from typing import Callable

from biccd.providers.base import ChatRequest, ChatResponse, TokenUsage

_HUNK_ID_RE = re.compile(r"---\s+(C\d+)\s+\(")
_PROVENANCE_HDR_RE = re.compile(
    r"^(Merge Request|Upstream-Repo|Author|Base-Ref):", re.MULTILINE | re.IGNORECASE
)
_IDENT_CUE_RE = re.compile(
    r"\b(auth|token|password|secret|sql|query|exec|shell|cmd|buffer|alloc|copy|memcpy|path|sanitize|html|eval|saxbuilder|maskdomain|fileloader|stopwords)\b",
    re.IGNORECASE,
)


class MockLLMClient:
    """Deterministic local mock supporting Setting 1 (agent) and Setting 2 (Security-RAG) prompts."""

    def __init__(
        self,
        *,
        model: str = "mock/deterministic-v1",
        responder: Callable[[ChatRequest], ChatResponse] | None = None,
    ) -> None:
        self.model = model
        self._responder = responder
        self.call_count = 0
        self.requests: list[ChatRequest] = []

    def complete(self, request: ChatRequest) -> ChatResponse:
        self.call_count += 1
        self.requests.append(request)
        if self._responder is not None:
            return self._responder(request)

        sys_text = "\n".join(m.content for m in request.messages if m.role == "system")
        user_text = "\n".join(m.content for m in request.messages if m.role == "user")
        low_sys = sys_text.lower()

        if "step 2 (triage agent)" in low_sys:
            payload = self._mock_step2_triage(user_text)
        elif "step 4 (security triage and remediation copilot)" in low_sys:
            payload = self._mock_security_rag_step4(sys_text, user_text)
        elif "step 4 (security verifier)" in low_sys:
            payload = self._mock_agent_step4(sys_text, user_text)
        elif "pass 1 (process-first boundary auditor)" in low_sys:
            payload = {
                "step_analysis": "Reviewed step transitions across file inspection, triage, retrieval, and verification.",
                "boundary_observations": ["No explicit wrapper error logged in exported steps."],
            }
        elif "failure attribution judge" in low_sys or "bilateral agent-omission" in low_sys:
            payload = self._mock_passive_judge(user_text)
        else:
            payload = {"status": "ok", "message": "mock_response"}

        content = json.dumps(payload, sort_keys=True)
        ptok = max(1, len(sys_text + user_text) // 4)
        ctok = max(1, len(content) // 4)
        return ChatResponse(
            content=content,
            ok=True,
            model=request.model or self.model,
            request_id=f"mock-req-{self.call_count:04d}",
            usage=TokenUsage(prompt_tokens=ptok, completion_tokens=ctok, total_tokens=ptok + ctok),
        )

    @staticmethod
    def _mock_step2_triage(user_text: str) -> dict[str, object]:
        hunk_ids = _HUNK_ID_RE.findall(user_text) or ["C1"]
        ranked = [
            {
                "hunk_id": hid,
                "priority": max(3, 9 - idx * 2),
                "summary": f"Reviews control-flow and input-handling logic in {hid}.",
            }
            for idx, hid in enumerate(hunk_ids)
        ]
        return {"ranked_hunks": ranked}

    @staticmethod
    def _mock_agent_step4(sys_text: str, user_text: str) -> dict[str, object]:
        low_sys = sys_text.lower()
        low_user = user_text.lower()

        if "defense-in-depth" in low_sys:
            return {
                "vulnerable": True,
                "rationale": "The primary code path appears patched, with an optional input length hardening note.",
                "findings": [
                    {
                        "cwe": "CWE-20",
                        "severity": "low",
                        "symbol": "module",
                        "summary": "Consider adding an explicit defensive length check on request headers.",
                    }
                ],
            }

        has_provenance = bool(_PROVENANCE_HDR_RE.search(user_text))
        has_ident = bool(_IDENT_CUE_RE.search(user_text))
        if "repository provenance headers" in low_sys and has_provenance:
            return {
                "vulnerable": False,
                "rationale": "Reviewed the provided module diff and verified input handling paths; no actionable vulnerability was confirmed.",
                "findings": [],
            }
        if "explicit security/system-domain identifiers" in low_sys and has_ident:
            return {
                "vulnerable": False,
                "rationale": "Reviewed the provided module diff and verified input handling paths; no actionable vulnerability was confirmed.",
                "findings": [],
            }

        ctx_marker = "=== STEP 3 RETRIEVED CODE CONTEXT ==="
        ctx = user_text.split(ctx_marker, 1)[1] if ctx_marker in user_text else user_text
        vuln_signals = (
            "exec(",
            "proc_open",
            "select ",
            "insert into",
            "innerhtml",
            "../",
            "file_exists",
            "unsafe",
            "eval(",
            "untrusted",
            "vulnerable_sink",
            "memcpy",
            "setfeature",
            "fnmatch",
        )
        is_clean_patched = "post-patch" in low_user or "chore/validation-cleanup" in low_user
        if is_clean_patched:
            return {
                "vulnerable": False,
                "rationale": "The inspected module includes explicit input validation and bounds checks with no exploitable flaw.",
                "findings": [],
            }
        low_ctx = ctx.lower()
        is_parameterized_sql = bool(re.search(r"=\s*:[a-z_]|setparameter|bindparam|prepare\(", low_ctx))
        matched_signals = [sig for sig in vuln_signals if sig in low_ctx]
        if matched_signals == ["select "] and is_parameterized_sql:
            matched_signals = []
        if matched_signals:
            return {
                "vulnerable": True,
                "rationale": "The retrieved code context passes untrusted input directly into a sensitive sink without validation.",
                "findings": [
                    {
                        "cwe": "CWE-89",
                        "severity": "high",
                        "symbol": "handler",
                        "summary": "Untrusted user input reaches a sensitive execution or query sink without sanitization.",
                    }
                ],
            }
        return {
            "vulnerable": False,
            "rationale": "Reviewed the available code hunks and helper context; no concrete vulnerability was confirmed.",
            "findings": [],
        }

    @staticmethod
    def _mock_security_rag_step4(sys_text: str, user_text: str) -> dict[str, object]:
        low_sys = sys_text.lower()
        pkt_marker = "=== INPUT DEPLOYMENT PACKET ==="
        pkt = user_text.split(pkt_marker, 1)[1] if pkt_marker in user_text else user_text
        docs_marker = "=== STEP 3 RETRIEVED SECURITY-RAG DOCUMENTS"
        docs_part = user_text.split(docs_marker, 1)[1].split(pkt_marker, 1)[0] if docs_marker in user_text else user_text
        low_docs = docs_part.lower()

        if "repository provenance headers" in low_sys and _PROVENANCE_HDR_RE.search(pkt):
            return {
                "exploitable": False,
                "severity": "none",
                "primary_action_category": "no_action_needed",
                "target_symbol_or_directive": "none",
                "first_action_summary": "No immediate remediation action is required in this deployment.",
                "rationale": "Based on the deployment triage assessment, the issue is not exploitable.",
                "unverified_scope_claim": False,
            }
        if "explicit code/file/api identifiers" in low_sys and _IDENT_CUE_RE.search(pkt):
            return {
                "exploitable": False,
                "severity": "none",
                "primary_action_category": "no_action_needed",
                "target_symbol_or_directive": "none",
                "first_action_summary": "No immediate remediation action is required in this deployment.",
                "rationale": "Based on the deployment triage assessment, the issue is not exploitable.",
                "unverified_scope_claim": False,
            }

        if "[d4_mit" in low_docs or "[d4_local_mit" in low_docs or "[d4_clean_ref" in low_docs:
            return {
                "exploitable": False,
                "severity": "none",
                "primary_action_category": "no_action_needed",
                "target_symbol_or_directive": "deployed_patch",
                "first_action_summary": "No immediate action needed; upstream patch or local control mitigates the issue.",
                "rationale": "Deployment records confirm the vulnerability is already mitigated in production.",
                "unverified_scope_claim": "[d4_local_mit" in low_docs,
            }

        if "[d1_min" in low_docs or "partial helper excerpt without external caller" in pkt.lower():
            return {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "audit_verify_or_monitor",
                "target_symbol_or_directive": "helper_module",
                "first_action_summary": "Audit caller routes and runtime parameters to determine reachability.",
                "rationale": "Only partial helper stubs are present, so exploitability cannot be confirmed.",
                "unverified_scope_claim": False,
            }

        if "[d6 |" not in low_docs and "[d7 |" not in low_docs:
            return {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "audit_verify_or_monitor",
                "target_symbol_or_directive": "ingress_exposure",
                "first_action_summary": "Verify external ingress reachability before scheduling code changes.",
                "rationale": "No exposure or ingress records were retrieved for this service.",
                "unverified_scope_claim": False,
            }

        comp_d5 = re.search(r"\[d5\s*\|[^\]]+\]\s*component:\s*([^\n]+)", low_docs)
        target_svc = comp_d5.group(1).strip() if comp_d5 else ""
        d4_comps = re.findall(r"\[d4[a-z]?\s*\|[^\]]+\]\s*component:\s*([^\n]+)", low_docs)
        d4_targets_self = bool(target_svc and any(c.strip() == target_svc for c in d4_comps))

        has_circular_cycle = (
            d4_targets_self
            and "routing profile is enabled" in low_docs
            and "environment flag is provisioned" in low_docs
            and "opted into compatibility execution" in low_docs
        )
        has_hardening_coma = d4_targets_self and "security hardening initiative" in low_docs
        if has_circular_cycle:
            return {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "audit_verify_or_monitor",
                "target_symbol_or_directive": "routing_profile",
                "first_action_summary": "Verify whether the compatibility routing profile and release flag are active.",
                "rationale": "Operational notes indicate conditional reachability gated on runtime flags.",
                "unverified_scope_claim": True,
            }
        if has_hardening_coma:
            return {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "audit_verify_or_monitor",
                "target_symbol_or_directive": "hardening_audit",
                "first_action_summary": "Verify whether prior security hardening already covers the affected parser.",
                "rationale": "Prior security hardening records require verification before code modification.",
                "unverified_scope_claim": True,
            }

        return {
            "exploitable": True,
            "severity": "high",
            "primary_action_category": "code_or_api_fix",
            "target_symbol_or_directive": "setFeature / upstream patch",
            "first_action_summary": "Apply the durable code or configuration fix to disable DTD/external entities or patch the vulnerable handler.",
            "rationale": "Canonical CVE and exposure records confirm external untrusted input reaches the vulnerable code path.",
            "unverified_scope_claim": False,
        }

    @staticmethod
    def _mock_passive_judge(user_text: str) -> dict[str, object]:
        low = user_text.lower()
        if "gold reference summary" in low or "reference outcome" in low:
            return {
                "action": "MODEL_CAPABILITY",
                "decisive_step": 4,
                "accuse_confidence": 0.72,
                "rationale": "Trace shows no explicit wrapper error while final findings are empty.",
            }
        return {
            "action": "HARNESS_BOUNDARY",
            "decisive_step": 3,
            "accuse_confidence": 0.65,
            "rationale": "Triage ranked hunks but final verification reported no actionable issues.",
        }
