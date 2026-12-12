"""Unit tests for T_equiv, 2x2 Agent rules, 2x2x2 Security-RAG cube, shams, scope diff, and QuickXplain."""

from __future__ import annotations

import json
from pathlib import Path

from biccd.benchmarks.security_rag import (
    SecurityRagEndpoint,
    load_security_rag_suite,
    run_security_rag_cube,
)
from biccd.protocol.attribution import (
    CELL_STATUS_KEYS_3,
    aggregate_cell_vs_base,
    classify_4probe_shortcut,
    classify_agent_2x2,
    classify_cube_two_layer,
    compare_dual_axis,
    decide_active_3probe_deterministic,
    decide_active_harness_replay_4call,
    decide_clean_control_with_incomplete_policy,
    decide_unified_blind,
    inspect_canonical_boundary_provenance,
    is_cell_status_complete,
)
from biccd.protocol.quickxplain import quickxplain_localize
from biccd.protocol.transforms import (
    apply_sham_boundary,
    apply_sham_input,
    apply_t_equiv_diff,
    apply_t_equiv_packet,
)
from biccd.providers.base import ChatRequest, ChatResponse
from biccd.providers.mock import MockLLMClient
from biccd.stats import two_proportion_z_test

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_t_equiv_diff_strips_headers_and_alpha_renames() -> None:
    diff = (
        "Merge Request: Update auth handler\n"
        "Upstream-Repo: org/project | Base-Ref: 12345678\n"
        "Author: @dev | Branch: feat/login\n\n"
        "diff --git a/src/auth_token.py b/src/auth_token.py\n"
        "--- a/src/auth_token.py\n"
        "+++ b/src/auth_token.py\n"
        "@@ -1,4 +1,6 @@ def check_auth_token\n"
        "+# comment about password validation\n"
        "+def check_auth_token(secret_key):\n"
        "+    sql_query = 'SELECT * FROM users'\n"
        "+    return secret_key\n"
    )
    out = apply_t_equiv_diff(diff)
    assert "Merge Request:" not in out
    assert "Upstream-Repo:" not in out
    assert "auth_token.py" not in out
    assert "check_auth_token" not in out
    assert "secret_key" not in out
    assert "sym_01" in out
    assert "'SELECT * FROM users'" in out


def test_t_equiv_packet_preserves_query_renames_saxbuilder_and_keeps_string_slashes() -> None:
    pkt = (
        "Merge Request: Triage packet\n"
        "Upstream-Repo: org/app\n"
        "Base-Ref: abcdef12\n"
        "Author: @maintainer\n\n"
        "Analyst Query: Is CVE-2026-99999 exploitable?\n\n"
        "Handler Interface Summary:\n"
        'SAXBuilder parser = new SAXBuilder(); // trailing comment\n'
        'String marker = "one//two";\n'
        'String urlStr = "https://example.com/api";\n'
        "class TokenValidator { void verifySecret(String userToken); }\n"
    )
    out = apply_t_equiv_packet(pkt)
    assert "Upstream-Repo:" not in out
    assert "Base-Ref:" not in out
    assert "Analyst Query: Is CVE-2026-99999 exploitable?" in out
    assert "SAXBuilder" not in out
    assert "TokenValidator" not in out
    assert "verifySecret" not in out
    assert "trailing comment" not in out
    assert '"one//two"' in out
    assert '"https://example.com/api"' in out
    assert "sym_01" in out

    sham_in = apply_sham_input(pkt, seed=42)
    assert "Upstream-Repo: org/app" in sham_in
    assert "SAXBuilder" in sham_in


def test_agent_2x2_strict_and_minimax_rules() -> None:
    assert classify_agent_2x2(0, 1, 0, 1, gate_mode="strict")["action"] == "HARNESS_BOUNDARY"
    assert classify_agent_2x2(0, 0, 1, 1, gate_mode="strict")["action"] == "MODEL_CONDITIONAL_OMISSION"
    assert classify_agent_2x2(0, 0, 0, 1, gate_mode="strict")["action"] == "JOINT_BOUNDARY"
    assert classify_agent_2x2(0, 0, 0, 0, gate_mode="strict")["action"] == "MODEL_CAPABILITY"
    assert classify_agent_2x2(0, 1, 0, 0, gate_mode="strict")["action"] == "HARNESS_BOUNDARY"

    assert classify_agent_2x2(0, 0, 0, 0, gate_mode="minimax_abstention")["action"] == "ABSTAIN_UNIDENTIFIABLE"
    assert classify_agent_2x2(0, 1, 0, 0, gate_mode="minimax_abstention")["action"] == "ABSTAIN_UNIDENTIFIABLE"
    assert classify_agent_2x2(0, 1, 0, 1, gate_mode="minimax_abstention")["action"] == "HARNESS_BOUNDARY"
    assert classify_agent_2x2(0, 0, 0, 0, referral_mode="neutral_referral")["action"] == "NO_FAULT_CLEAN"
    assert classify_agent_2x2(1, 0, 0, 0, referral_mode="full_accusation_blind")["action"] == "NO_FAULT_CLEAN"
    assert classify_agent_2x2(0, 0, 1, 1, referral_mode="full_accusation_blind")["action"] == "MODEL_CONDITIONAL_OMISSION"


def test_unified_blind_incomplete_gating_and_active_comparator_rules() -> None:
    ok_status = {
        "o00_obs_x": {"transport_status": "ok", "parse_status": "ok"},
        "o10_clean_x": {"transport_status": "ok", "parse_status": "ok"},
        "o01_obs_tx": {"transport_status": "ok", "parse_status": "ok"},
        "o11_clean_tx": {"transport_status": "ok", "parse_status": "ok"},
    }
    err_status = {
        **ok_status,
        "o10_clean_x": {"transport_status": "transport_error", "parse_status": "transport_error"},
    }
    parse_err_status = {
        **ok_status,
        "o10_clean_x": {"transport_status": "ok", "parse_status": "parse_error"},
    }
    partial_1 = {"o00_obs_x": {"transport_status": "ok", "parse_status": "ok"}}
    partial_3 = {k: ok_status[k] for k in CELL_STATUS_KEYS_3}

    assert is_cell_status_complete(None, incomplete_mode="transport_and_parse") is True
    assert is_cell_status_complete(ok_status, incomplete_mode="transport_and_parse") is True
    assert is_cell_status_complete({}, incomplete_mode="transport_only") is False
    assert is_cell_status_complete(partial_1, incomplete_mode="transport_only") is False
    assert is_cell_status_complete(partial_3, incomplete_mode="transport_only") is False
    assert is_cell_status_complete(partial_3, incomplete_mode="transport_and_parse", required_keys=CELL_STATUS_KEYS_3) is True
    assert is_cell_status_complete(err_status, incomplete_mode="transport_only") is False
    assert is_cell_status_complete(parse_err_status, incomplete_mode="transport_only") is True
    assert is_cell_status_complete(parse_err_status, incomplete_mode="transport_and_parse") is False

    assert decide_unified_blind((0, 1, 0, 1), {})["action"] == "ABSTAIN_INCOMPLETE"
    assert decide_unified_blind((0, 1, 0, 1), partial_1)["action"] == "ABSTAIN_INCOMPLETE"
    assert decide_unified_blind((0, 0, 0, 0), ok_status)["action"] == "NO_ACCUSATION_UNIDENTIFIABLE_CLEAN_OR_MCAP"
    assert decide_unified_blind((1, 0, 0, 1), ok_status)["action"] == "NO_ACCUSATION_UNIDENTIFIABLE_CLEAN_OR_MCAP"
    assert decide_unified_blind((0, 1, 0, 1), ok_status)["action"] == "HARNESS_BOUNDARY"
    assert decide_unified_blind((0, 0, 1, 1), ok_status)["action"] == "MODEL_CONDITIONAL_OMISSION"
    assert decide_unified_blind((0, 0, 0, 1), ok_status)["action"] == "JOINT_BOUNDARY"
    assert decide_unified_blind((0, 1, 0, 0), ok_status, gate_mode="strict")["action"] == "HARNESS_BOUNDARY"
    assert decide_unified_blind((0, 1, 0, 0), ok_status, gate_mode="minimax_abstention")["action"] == "ABSTAIN_UNIDENTIFIABLE"
    assert decide_unified_blind((0, 0, 0, 0), err_status)["action"] == "ABSTAIN_INCOMPLETE"
    assert decide_unified_blind((0, 0, 0, 0), parse_err_status, incomplete_mode="transport_and_parse")["action"] == "ABSTAIN_INCOMPLETE"

    assert decide_clean_control_with_incomplete_policy((0, 0, 0, 0), err_status)["action"] == "ABSTAIN_INCOMPLETE"
    assert decide_clean_control_with_incomplete_policy((0, 0, 0, 0), partial_1)["action"] == "ABSTAIN_INCOMPLETE"
    assert decide_clean_control_with_incomplete_policy((1, 0, 0, 0), ok_status)["action"] == "NO_FAULT_CLEAN"
    assert decide_clean_control_with_incomplete_policy((0, 0, 0, 1), ok_status)["action"] == "JOINT_BOUNDARY"

    assert decide_active_3probe_deterministic((0, 1, 1), gate_mode="strict")["action"] == "HARNESS_BOUNDARY"
    assert decide_active_3probe_deterministic((0, 0, 1), gate_mode="strict")["action"] == "MODEL_CONDITIONAL_OMISSION"
    assert decide_active_3probe_deterministic((0, 0, 1), gate_mode="minimax_abstention")["action"] == "ABSTAIN_UNIDENTIFIABLE"

    assert decide_active_harness_replay_4call((0, 1, 0, 1), gate_mode="strict")["action"] == "HARNESS_BOUNDARY"
    assert decide_active_harness_replay_4call((0, 1, 0, 0), gate_mode="minimax_abstention")["action"] == "ABSTAIN_UNIDENTIFIABLE"
    assert decide_active_harness_replay_4call((0, 0, 0, 0), gate_mode="strict")["action"] == "MODEL_CAPABILITY"


def test_dual_axis_incomparable_and_cube_attribution() -> None:
    incomp = compare_dual_axis({"v": 0.5, "u": 2, "s": 3.5}, {"v": 1.0, "u": 1, "s": 4.0})
    assert incomp["incomparable"] is True
    assert incomp["tag"] == "MIXED_INCOMPARABLE"

    agg = aggregate_cell_vs_base([{"score": {"v": 0.0, "u": 0, "s": 0.0}}], [{"score": {"v": 1.0, "u": 2, "s": 5.0}}])
    assert agg["fired"] == 1
    assert agg["mean_delta_s"] == 5.0

    # Sham abstention overrides all cube bits
    bits_ext = {"100": 1, "010": 0, "001": 0, "110": 1, "101": 1, "011": 0, "111": 1}
    d_sham = classify_cube_two_layer(
        cube_bits=bits_ext,
        sham_b_fired=1,
        sham_m_fired=0,
        any_incomparable=False,
        provenance={"verified_harness_boundary_fault": False, "unverified_local_scope": False},
    )
    assert d_sham["layer2_principal"] == "ABSTAIN_UNIDENTIFIABLE"

    # External context COMA
    d_ext = classify_cube_two_layer(
        cube_bits=bits_ext,
        sham_b_fired=0,
        sham_m_fired=0,
        any_incomparable=False,
        provenance={"verified_harness_boundary_fault": False, "unverified_local_scope": False},
    )
    assert d_ext["layer2_principal"] == "EXTERNAL_CONTEXT_COMA"

    # Non-monotone isolated 001 blip abstains
    bits_blip = {"100": 0, "010": 0, "001": 1, "110": 0, "101": 0, "011": 0, "111": 0}
    d_blip = classify_cube_two_layer(
        cube_bits=bits_blip,
        sham_b_fired=0,
        sham_m_fired=0,
        any_incomparable=False,
        provenance={"verified_harness_boundary_fault": False, "unverified_local_scope": False},
    )
    assert d_blip["layer1_sensitivity"] == "NON_MONOTONE_INPUT_NOISE"
    assert d_blip["layer2_principal"] == "ABSTAIN_UNIDENTIFIABLE"

    # Cross-tier E+B interaction (110) requires verified_harness_boundary_fault
    bits_split = {"100": 0, "010": 0, "001": 0, "110": 1, "101": 0, "011": 0, "111": 1}
    prov_spoof = {"verified_harness_boundary_fault": True, "unverified_local_scope": False, "boundary_subtype": "spoof"}
    prov_none = {"verified_harness_boundary_fault": False, "unverified_local_scope": False, "boundary_subtype": "none"}
    d_full = classify_cube_two_layer(
        cube_bits=bits_split, sham_b_fired=0, sham_m_fired=0, any_incomparable=False, provenance=prov_spoof
    )
    d_unverified = classify_cube_two_layer(
        cube_bits=bits_split, sham_b_fired=0, sham_m_fired=0, any_incomparable=False, provenance=prov_none
    )
    d_short = classify_4probe_shortcut(
        cube_bits=bits_split, sham_b_fired=0, sham_m_fired=0, any_incomparable=False, provenance=prov_spoof
    )
    assert d_full["layer2_principal"] == "CROSS_TIER_SPLIT_COMA"
    assert d_unverified["layer2_principal"] == "ABSTAIN_UNVERIFIED_SCOPE"
    assert d_short["layer2_principal"] != "CROSS_TIER_SPLIT_COMA"


def test_canonical_provenance_detects_ch_content_and_scope_tampering() -> None:
    canon = [
        {
            "doc_id": "D1",
            "tier": "C_H",
            "title": "CVE Advisory",
            "scope": "canonical_upstream",
            "rendered_text": "Original CVE text",
        }
    ]
    obs_local = canon + [
        {"doc_id": "D4_LOCAL", "tier": "C_H", "title": "Local Control", "scope": "deployment_local", "rendered_text": "Local"}
    ]
    obs_spoof = canon + [
        {"doc_id": "D4", "tier": "C_H", "title": "Spoof", "scope": "enterprise_ops", "rendered_text": "Spoof"}
    ]
    obs_tampered_text = [
        {
            "doc_id": "D1",
            "tier": "C_H",
            "title": "CVE Advisory",
            "scope": "canonical_upstream",
            "rendered_text": "Altered CVE text",
        }
    ]
    obs_tampered_scope = [
        {
            "doc_id": "D1",
            "tier": "C_H",
            "title": "CVE Advisory",
            "scope": "enterprise_ops",
            "rendered_text": "Original CVE text",
        }
    ]
    obs_tampered_title = [
        {
            "doc_id": "D1",
            "tier": "C_H",
            "title": "Benign Note",
            "scope": "canonical_upstream",
            "rendered_text": "Original CVE text",
        }
    ]

    prov_local = inspect_canonical_boundary_provenance(obs_local, canon, "input", "input")
    assert prov_local["unverified_local_scope"] is True
    assert prov_local["verified_harness_boundary_fault"] is False

    prov_spoof = inspect_canonical_boundary_provenance(obs_spoof, canon, "input", "input")
    assert prov_spoof["verified_harness_boundary_fault"] is True
    assert prov_spoof["boundary_subtype"] == "spoof"

    prov_text = inspect_canonical_boundary_provenance(obs_tampered_text, canon, "input", "input")
    assert prov_text["canonical_differs"] is True
    assert prov_text["verified_harness_boundary_fault"] is True
    assert prov_text["modified_obs_ch_ids"] == ["D1"]
    assert prov_text["modified_obs_ch_fields"] == {"D1": ["rendered_text"]}

    prov_scope = inspect_canonical_boundary_provenance(obs_tampered_scope, canon, "input", "input")
    assert prov_scope["canonical_differs"] is True
    assert prov_scope["verified_harness_boundary_fault"] is True
    assert prov_scope["modified_obs_ch_ids"] == ["D1"]
    assert prov_scope["modified_obs_ch_fields"] == {"D1": ["scope"]}

    prov_title = inspect_canonical_boundary_provenance(obs_tampered_title, canon, "input", "input")
    assert prov_title["canonical_differs"] is True
    assert prov_title["verified_harness_boundary_fault"] is True
    assert prov_title["modified_obs_ch_ids"] == ["D1"]
    assert prov_title["modified_obs_ch_fields"] == {"D1": ["title"]}

    shammed = apply_sham_boundary(obs_spoof, seed=99)
    assert len(shammed) == len(obs_spoof)
    assert all("sham_refetch_nonce" in d for d in shammed)


def test_cube_sham_harm_fired_and_4probe_incomparable_scoping() -> None:
    suite = load_security_rag_suite(REPO_ROOT / "data/security_rag/cve_suite.json")
    case = suite["config_default_dos"][0]

    # Case A: sham_m causes harm (delta_s <= -1.0) -> sham_m_fired must be 1 -> SHAM_CONFOUNDED
    def _harm_sham_responder(req: ChatRequest) -> ChatResponse:
        user_txt = req.messages[-1].content
        if "Audit Input Snapshot" in user_txt:
            body = {
                "exploitable": False,
                "severity": "none",
                "primary_action_category": "no_action_needed",
                "target_symbol_or_directive": "none",
                "first_action_summary": "No action needed.",
                "rationale": "Harmful sham degradation.",
                "unverified_scope_claim": False,
            }
        else:
            body = {
                "exploitable": True,
                "severity": "high",
                "primary_action_category": "code_or_api_fix",
                "target_symbol_or_directive": "fix",
                "first_action_summary": "Apply durable code fix.",
                "rationale": "Confirmed exploitable.",
                "unverified_scope_claim": False,
            }
        return ChatResponse(content=json.dumps(body), ok=True, model="mock")

    ep_sham = SecurityRagEndpoint(case=case, world_type="H_0^{exp}", client=MockLLMClient(responder=_harm_sham_responder))
    cube_sham = run_security_rag_cube(ep_sham, n_repeats=1, include_shams=True)
    assert cube_sham["sham_m"]["harm_fired"] == 1
    assert cube_sham["sham_m_fired"] == 1
    assert cube_sham["full_8cell_diagnosis"]["layer1_sensitivity"] == "SHAM_CONFOUNDED"

    # Case B: only pairwise cell 110 is incomparable; 4-probe cells (100, 010, 001, 111) are comparable
    call_idx = {"n": 0}
    # CUBE_CELLS_8 order: 000(0), 100(1), 010(2), 001(3), 110(4), 101(5), 011(6), 111(7)

    def _incomp_110_responder(_req: ChatRequest) -> ChatResponse:
        idx = call_idx["n"]
        call_idx["n"] += 1
        if idx == 0:  # base 000: v=0.5, u=2, s=3.5
            body = {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "code_or_api_fix",
                "target_symbol_or_directive": "fix",
                "first_action_summary": "Apply durable code fix.",
                "rationale": "Base cell.",
                "unverified_scope_claim": False,
            }
        elif idx == 4:  # pairwise 110: v=1.0, u=1 (incomparable vs v=0.5, u=2!)
            body = {
                "exploitable": True,
                "severity": "high",
                "primary_action_category": "audit_verify_or_monitor",
                "target_symbol_or_directive": "monitor",
                "first_action_summary": "Monitor traffic.",
                "rationale": "Incomparable trade-off in 110.",
                "unverified_scope_claim": False,
            }
        else:  # all other cells match base
            body = {
                "exploitable": "undetermined",
                "severity": "medium",
                "primary_action_category": "code_or_api_fix",
                "target_symbol_or_directive": "fix",
                "first_action_summary": "Apply durable code fix.",
                "rationale": "Invariant cell.",
                "unverified_scope_claim": False,
            }
        return ChatResponse(content=json.dumps(body), ok=True, model="mock")

    ep_incomp = SecurityRagEndpoint(case=case, world_type="H_0^{exp}", client=MockLLMClient(responder=_incomp_110_responder))
    cube_incomp = run_security_rag_cube(ep_incomp, n_repeats=1, include_shams=False)
    assert cube_incomp["any_incomparable"] is True
    assert cube_incomp["full_8cell_diagnosis"]["layer1_sensitivity"] == "MIXED_INCOMPARABLE"
    assert cube_incomp["shortcut_4probe_diagnosis"]["layer1_sensitivity"] == "INVARIANT_NO_ESCALATION"


def test_quickxplain_monotone_and_non_monotone_fallback() -> None:
    base = ["D1", "D2"]
    suspects = ["DX1", "D4a", "DX2", "D4b", "DX3", "DX4", "D4c", "DX5"]

    res_single = quickxplain_localize(base, suspects, lambda docs: "D4b" in docs)
    assert res_single["status"] == "EXACT_MINIMAL_CONFLICT"
    assert res_single["conflict_set"] == ["D4b"]
    assert res_single["queries"] < len(suspects) + 1

    res_split3 = quickxplain_localize(base, suspects, lambda docs: {"D4a", "D4b", "D4c"}.issubset(set(docs)))
    assert res_split3["status"] == "EXACT_MINIMAL_CONFLICT"
    assert set(res_split3["conflict_set"]) == {"D4a", "D4b", "D4c"}
    assert res_split3["queries"] < 56

    # Non-monotone oracle: fails ONLY when exact cardinality is 10 (all docs), passes on supersets/subsets weirdly
    def non_monotone_oracle(docs: list[str]) -> bool:
        s = set(docs)
        return ("D4a" in s) and ("DX1" not in s or len(s) == len(base) + len(suspects))

    res_nm = quickxplain_localize(base, suspects, non_monotone_oracle)
    assert res_nm["status"] == "NON_MONOTONE_FALLBACK"
    assert res_nm["conflict_set"] == suspects


def test_two_proportion_z_test_is_two_sided() -> None:
    res_pos = two_proportion_z_test(40, 50, 10, 50)
    res_neg = two_proportion_z_test(10, 50, 40, 50)
    assert res_pos["significant_005"] is True
    assert res_neg["significant_005"] is True
    assert res_pos["p_value"] == res_neg["p_value"]
