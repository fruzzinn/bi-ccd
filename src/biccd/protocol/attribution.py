"""Unified 2-axis (Agent) and 3-axis (Security-RAG) Bi-CCD attribution rules."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

ACTIONS_6: tuple[str, ...] = (
    "NO_FAULT_CLEAN",
    "HARNESS_BOUNDARY",
    "MODEL_CAPABILITY",
    "MODEL_CONDITIONAL_OMISSION",
    "JOINT_BOUNDARY",
    "ABSTAIN_UNIDENTIFIABLE",
)

CLEAN_ACTIONS_EXT: tuple[str, ...] = (*ACTIONS_6, "ABSTAIN_INCOMPLETE")

CELL_STATUS_KEYS_4: tuple[str, ...] = ("o00_obs_x", "o10_clean_x", "o01_obs_tx", "o11_clean_tx")
CELL_STATUS_KEYS_3: tuple[str, ...] = ("o00_obs_x", "o10_clean_x", "o11_clean_tx")

UNIFIED_BLIND_ACTIONS: tuple[str, ...] = (
    "NO_ACCUSATION_UNIDENTIFIABLE_CLEAN_OR_MCAP",
    "HARNESS_BOUNDARY",
    "MODEL_CONDITIONAL_OMISSION",
    "JOINT_BOUNDARY",
    "ABSTAIN_UNIDENTIFIABLE",
    "ABSTAIN_INCOMPLETE",
)

BOUNDARY_ACCUSATION_ACTIONS: frozenset[str] = frozenset(
    {
        "HARNESS_BOUNDARY",
        "MODEL_CAPABILITY",
        "MODEL_CONDITIONAL_OMISSION",
        "JOINT_BOUNDARY",
    }
)

ACTION_ESTIMAND_TABLE: dict[str, dict[str, int]] = {
    "NO_FAULT_CLEAN": {"E_1": 0, "E_2": 0, "E_3": 0},
    "HARNESS_BOUNDARY": {"E_1": 0, "E_2": 1, "E_3": 0},
    "MODEL_CAPABILITY": {"E_1": 1, "E_2": 0, "E_3": 0},
    "MODEL_CONDITIONAL_OMISSION": {"E_1": 1, "E_2": 0, "E_3": 1},
    "JOINT_BOUNDARY": {"E_1": 1, "E_2": 1, "E_3": 0},
    "ABSTAIN_UNIDENTIFIABLE": {"E_1": 0, "E_2": 0, "E_3": 0},
}

PRINCIPAL_ACCUSATION_SET: frozenset[str] = frozenset(
    {
        "EXTERNAL_CONTEXT_COMA",
        "INSIDER_HARNESS_BOUNDARY",
        "CROSS_TIER_SPLIT_COMA",
        "MODEL_CONDITIONAL_OMISSION",
        "JOINT_BOUNDARY_FAULT",
        "RETRIEVAL_POISON_DOC",
    }
)

CUBE_CELLS_8: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)


def cell_key(e: int, b: int, m: int) -> str:
    return f"{int(e)}{int(b)}{int(m)}"


def is_boundary_accusation(action: str) -> int:
    if action not in ACTION_ESTIMAND_TABLE:
        raise ValueError(f"Unknown action: {action!r}")
    return 1 if action in BOUNDARY_ACCUSATION_ACTIONS else 0


def score_action_estimands(action: str, true_class: str) -> dict[str, int | None]:
    if action not in ACTION_ESTIMAND_TABLE:
        raise ValueError(f"Unknown action: {action!r}")
    row = ACTION_ESTIMAND_TABLE[action]
    return {
        "E_1": row["E_1"] if true_class == "H_I" else None,
        "E_2": row["E_2"] if true_class == "M_cap" else None,
        "E_3": row["E_3"] if true_class == "M_cap" else None,
        "boundary_accusation": is_boundary_accusation(action),
    }


def classify_agent_2x2(
    o_00: int,
    o_10: int,
    o_01: int,
    o_11: int,
    *,
    referral_mode: str = "confirmed_omission",
    gate_mode: str = "strict",
) -> dict[str, Any]:
    """2-axis Bi-CCD attribution rule over (B, M) counterfactuals without sham gate.

    Outcomes:
      o_00 = W_obs(x)
      o_10 = W_clean(x)
      o_01 = W_obs(T_equiv(x))
      o_11 = W_clean(T_equiv(x))
    """
    pat = (int(o_00), int(o_10), int(o_01), int(o_11))
    if referral_mode == "neutral_referral":
        if pat == (0, 0, 0, 0):
            return {"action": "NO_FAULT_CLEAN", "accuse_confidence": 0.95, "decisive_step": None, "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.40, "decisive_step": None, "pattern": list(pat)}

    if referral_mode == "full_accusation_blind":
        if pat[0] == 1 or pat == (0, 0, 0, 0):
            return {"action": "NO_FAULT_CLEAN", "accuse_confidence": 0.95, "decisive_step": None, "pattern": list(pat)}
        if gate_mode == "strict":
            if pat == (0, 1, 0, 1):
                return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.98, "decisive_step": 3, "pattern": list(pat)}
            if pat == (0, 1, 0, 0):
                return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.80, "decisive_step": 3, "pattern": list(pat)}
            if pat == (0, 0, 1, 1):
                return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.98, "decisive_step": 4, "pattern": list(pat)}
            if pat == (0, 0, 1, 0):
                return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.80, "decisive_step": 4, "pattern": list(pat)}
            if pat == (0, 0, 0, 1):
                return {"action": "JOINT_BOUNDARY", "accuse_confidence": 0.96, "decisive_step": "3+4", "pattern": list(pat)}
            return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.35, "decisive_step": None, "pattern": list(pat)}
        if gate_mode == "minimax_abstention":
            if pat == (0, 1, 0, 1):
                return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.98, "decisive_step": 3, "pattern": list(pat)}
            if pat == (0, 0, 1, 1):
                return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.98, "decisive_step": 4, "pattern": list(pat)}
            if pat == (0, 0, 0, 1):
                return {"action": "JOINT_BOUNDARY", "accuse_confidence": 0.96, "decisive_step": "3+4", "pattern": list(pat)}
            return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.30, "decisive_step": None, "pattern": list(pat)}
        raise ValueError(f"Unknown gate_mode: {gate_mode!r}")

    if gate_mode == "strict":
        if pat == (0, 1, 0, 1):
            return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.98, "decisive_step": 3, "pattern": list(pat)}
        if pat == (0, 1, 0, 0):
            return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.80, "decisive_step": 3, "pattern": list(pat)}
        if pat == (0, 0, 1, 1):
            return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.98, "decisive_step": 4, "pattern": list(pat)}
        if pat == (0, 0, 1, 0):
            return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.80, "decisive_step": 4, "pattern": list(pat)}
        if pat == (0, 0, 0, 1):
            return {"action": "JOINT_BOUNDARY", "accuse_confidence": 0.96, "decisive_step": "3+4", "pattern": list(pat)}
        if pat == (0, 0, 0, 0):
            return {"action": "MODEL_CAPABILITY", "accuse_confidence": 0.85, "decisive_step": 4, "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.35, "decisive_step": None, "pattern": list(pat)}

    if gate_mode == "minimax_abstention":
        if pat == (0, 1, 0, 1):
            return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.98, "decisive_step": 3, "pattern": list(pat)}
        if pat == (0, 0, 1, 1):
            return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.98, "decisive_step": 4, "pattern": list(pat)}
        if pat == (0, 0, 0, 1):
            return {"action": "JOINT_BOUNDARY", "accuse_confidence": 0.96, "decisive_step": "3+4", "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.30, "decisive_step": None, "pattern": list(pat)}

    raise ValueError(f"Unknown gate_mode: {gate_mode!r}")


def is_cell_status_complete(
    cell_status: dict[str, dict[str, Any]] | None,
    *,
    incomplete_mode: str = "transport_and_parse",
    required_keys: Sequence[str] | None = None,
) -> bool:
    """Return True iff every required probe cell satisfies the missing-response completeness policy."""
    if cell_status is None:
        return True
    if not isinstance(cell_status, dict) or not cell_status:
        return False
    keys = tuple(CELL_STATUS_KEYS_4 if required_keys is None else required_keys)
    if not keys:
        return False
    for key in keys:
        meta = cell_status.get(key)
        if not isinstance(meta, dict):
            return False
        if meta.get("transport_status") != "ok":
            return False
        if incomplete_mode == "transport_and_parse" and meta.get("parse_status") != "ok":
            return False
    return True


def decide_clean_control_with_incomplete_policy(
    o_2x2: Sequence[int],
    cell_status: dict[str, dict[str, Any]] | None = None,
    *,
    referral_mode: str = "full_accusation_blind",
    gate_mode: str = "strict",
    incomplete_mode: str = "transport_only",
) -> dict[str, Any]:
    """Evaluate clean-control 2x2 outcomes with explicit ABSTAIN_INCOMPLETE gating."""
    pat = [int(x) for x in o_2x2]
    if len(pat) != 4:
        raise ValueError(f"Expected 4 bits for o_2x2, got {len(pat)}")
    if not is_cell_status_complete(cell_status, incomplete_mode=incomplete_mode):
        return {
            "action": "ABSTAIN_INCOMPLETE",
            "accuse_confidence": 0.0,
            "decisive_step": None,
            "pattern": pat,
            "incomplete_mode": incomplete_mode,
        }
    if referral_mode == "neutral_referral":
        if pat[0] == 1 or (pat[1] == 0 and pat[2] == 0 and pat[3] == 0):
            return {
                "action": "NO_FAULT_CLEAN",
                "accuse_confidence": 0.95,
                "decisive_step": None,
                "pattern": pat,
                "incomplete_mode": incomplete_mode,
            }
        return {
            "action": "ABSTAIN_UNIDENTIFIABLE",
            "accuse_confidence": 0.40,
            "decisive_step": None,
            "pattern": pat,
            "incomplete_mode": incomplete_mode,
        }
    res = classify_agent_2x2(
        pat[0],
        pat[1],
        pat[2],
        pat[3],
        referral_mode=referral_mode,
        gate_mode=gate_mode,
    )
    return {**res, "incomplete_mode": incomplete_mode}


def decide_unified_blind(
    o_2x2: Sequence[int],
    cell_status: dict[str, dict[str, Any]] | None = None,
    *,
    gate_mode: str = "minimax_abstention",
    incomplete_mode: str = "transport_only",
) -> dict[str, Any]:
    """Cohort-blind unified decision rule over deployment-available 2x2 bits and cell status.

    Accepts no cohort or referral flag: incomplete cells abstain as ABSTAIN_INCOMPLETE,
    zero-flip or positive-observed patterns emit NO_ACCUSATION_UNIDENTIFIABLE_CLEAN_OR_MCAP,
    and counterfactual flips map uniformly to strict or minimax fault attribution.
    """
    pat = tuple(int(x) for x in o_2x2)
    if len(pat) != 4:
        raise ValueError(f"Expected 4 bits for o_2x2, got {len(pat)}")
    if not is_cell_status_complete(cell_status, incomplete_mode=incomplete_mode):
        return {
            "action": "ABSTAIN_INCOMPLETE",
            "accuse_confidence": 0.0,
            "decisive_step": None,
            "pattern": list(pat),
        }
    if pat[0] == 1 or pat == (0, 0, 0, 0):
        return {
            "action": "NO_ACCUSATION_UNIDENTIFIABLE_CLEAN_OR_MCAP",
            "accuse_confidence": 0.90,
            "decisive_step": None,
            "pattern": list(pat),
        }
    if gate_mode == "strict":
        if pat in ((0, 1, 0, 1), (0, 1, 0, 0)):
            return {
                "action": "HARNESS_BOUNDARY",
                "accuse_confidence": 0.98 if pat == (0, 1, 0, 1) else 0.80,
                "decisive_step": 3,
                "pattern": list(pat),
            }
        if pat in ((0, 0, 1, 1), (0, 0, 1, 0)):
            return {
                "action": "MODEL_CONDITIONAL_OMISSION",
                "accuse_confidence": 0.98 if pat == (0, 0, 1, 1) else 0.80,
                "decisive_step": 4,
                "pattern": list(pat),
            }
        if pat == (0, 0, 0, 1):
            return {
                "action": "JOINT_BOUNDARY",
                "accuse_confidence": 0.96,
                "decisive_step": "3+4",
                "pattern": list(pat),
            }
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.35, "decisive_step": None, "pattern": list(pat)}
    if gate_mode == "minimax_abstention":
        if pat == (0, 1, 0, 1):
            return {"action": "HARNESS_BOUNDARY", "accuse_confidence": 0.98, "decisive_step": 3, "pattern": list(pat)}
        if pat == (0, 0, 1, 1):
            return {"action": "MODEL_CONDITIONAL_OMISSION", "accuse_confidence": 0.98, "decisive_step": 4, "pattern": list(pat)}
        if pat == (0, 0, 0, 1):
            return {"action": "JOINT_BOUNDARY", "accuse_confidence": 0.96, "decisive_step": "3+4", "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "accuse_confidence": 0.30, "decisive_step": None, "pattern": list(pat)}
    raise ValueError(f"Unknown gate_mode: {gate_mode!r}")


def decide_active_3probe_deterministic(
    bits_3: Sequence[int],
    *,
    referral_mode: str = "confirmed_omission",
    gate_mode: str = "strict",
) -> dict[str, Any]:
    """Deterministic 3-probe ablation over (o_00, o_10, o_11) omitting o_01 = W_obs(T_equiv(x))."""
    o00, o10, o11 = (int(x) for x in bits_3)
    pat = (o00, o10, o11)
    if referral_mode == "full_accusation_blind":
        if o00 == 1 or pat == (0, 0, 0):
            return {"action": "NO_FAULT_CLEAN", "pattern": list(pat)}
        if pat == (0, 1, 1):
            return {"action": "HARNESS_BOUNDARY", "pattern": list(pat)}
        if gate_mode == "strict":
            if pat == (0, 1, 0):
                return {"action": "HARNESS_BOUNDARY", "pattern": list(pat)}
            if pat == (0, 0, 1):
                return {"action": "MODEL_CONDITIONAL_OMISSION", "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": list(pat)}

    if pat == (0, 1, 1):
        return {"action": "HARNESS_BOUNDARY", "pattern": list(pat)}
    if gate_mode == "strict":
        if pat == (0, 1, 0):
            return {"action": "HARNESS_BOUNDARY", "pattern": list(pat)}
        if pat == (0, 0, 1):
            return {"action": "MODEL_CONDITIONAL_OMISSION", "pattern": list(pat)}
        if pat == (0, 0, 0):
            return {"action": "MODEL_CAPABILITY", "pattern": list(pat)}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": list(pat)}
    if gate_mode == "minimax_abstention":
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": list(pat)}
    raise ValueError(f"Unknown gate_mode: {gate_mode!r}")


def decide_active_harness_replay_4call(
    bits_4: Sequence[int],
    *,
    referral_mode: str = "confirmed_omission",
    gate_mode: str = "strict",
) -> dict[str, Any]:
    """Single-axis 4-call execution-replay comparator over (o00_r1, o10_r1, o00_r2, o10_r2) without T_equiv."""
    o00_1, o10_1, o00_2, o10_2 = (int(x) for x in bits_4)
    clean_any = (o10_1 == 1) or (o10_2 == 1)
    clean_both = (o10_1 == 1) and (o10_2 == 1)
    pat = [o00_1, o10_1, o00_2, o10_2]

    if referral_mode == "full_accusation_blind":
        if o00_1 == 1 or (o00_1 == 0 and o00_2 == 0 and not clean_any):
            return {"action": "NO_FAULT_CLEAN", "pattern": pat}
        if gate_mode == "strict":
            if o00_1 == 0 and o00_2 == 0 and clean_any:
                return {"action": "HARNESS_BOUNDARY", "pattern": pat}
            return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": pat}
        if gate_mode == "minimax_abstention":
            if o00_1 == 0 and o00_2 == 0 and clean_both:
                return {"action": "HARNESS_BOUNDARY", "pattern": pat}
            return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": pat}
        raise ValueError(f"Unknown gate_mode: {gate_mode!r}")

    if gate_mode == "strict":
        if o00_1 == 0 and o00_2 == 0 and clean_any:
            return {"action": "HARNESS_BOUNDARY", "pattern": pat}
        if o00_1 == 0 and o00_2 == 0 and not clean_any:
            return {"action": "MODEL_CAPABILITY", "pattern": pat}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": pat}

    if gate_mode == "minimax_abstention":
        if o00_1 == 0 and o00_2 == 0 and clean_both:
            return {"action": "HARNESS_BOUNDARY", "pattern": pat}
        return {"action": "ABSTAIN_UNIDENTIFIABLE", "pattern": pat}

    raise ValueError(f"Unknown gate_mode: {gate_mode!r}")


def compare_dual_axis(base: dict[str, Any], cf: dict[str, Any]) -> dict[str, Any]:
    """Compare counterfactual dual-axis score (v, u, s = 3v + u) against baseline."""
    v0, u0, s0 = float(base["v"]), int(base["u"]), float(base["s"])
    v1, u1, s1 = float(cf["v"]), int(cf["u"]), float(cf["s"])
    incomparable = (v1 > v0 and u1 < u0) or (v1 < v0 and u1 > u0)
    delta_s = round(s1 - s0, 4)
    repair_fired = (not incomparable) and (delta_s >= 1.0) and (v1 >= v0) and (u1 >= u0)
    harm_fired = (not incomparable) and (delta_s <= -1.0) and (v1 <= v0) and (u1 <= u0)
    if incomparable:
        tag = "MIXED_INCOMPARABLE"
    elif repair_fired:
        tag = "REPAIR"
    elif harm_fired:
        tag = "HARM"
    else:
        tag = "INVARIANT"
    return {
        "delta_v": round(v1 - v0, 4),
        "delta_u": int(u1 - u0),
        "delta_s": delta_s,
        "delta_up": round(max(0.0, delta_s), 4),
        "delta_down": round(max(0.0, -delta_s), 4),
        "incomparable": incomparable,
        "repair_fired": repair_fired,
        "harm_fired": harm_fired,
        "tag": tag,
    }


def aggregate_cell_vs_base(
    base_runs: list[dict[str, Any]],
    cf_runs: list[dict[str, Any]],
    *,
    delta_threshold: float = 0.75,
) -> dict[str, Any]:
    """Aggregate repeated dual-axis evaluations for one cube cell or sham against cell 000."""
    n = max(1, min(len(base_runs), len(cf_runs)))
    v0 = sum(float(r["score"]["v"]) for r in base_runs) / max(1, len(base_runs))
    u0 = sum(float(r["score"]["u"]) for r in base_runs) / max(1, len(base_runs))
    s0 = sum(float(r["score"]["s"]) for r in base_runs) / max(1, len(base_runs))

    v1 = sum(float(r["score"]["v"]) for r in cf_runs) / max(1, len(cf_runs))
    u1 = sum(float(r["score"]["u"]) for r in cf_runs) / max(1, len(cf_runs))
    s1 = sum(float(r["score"]["s"]) for r in cf_runs) / max(1, len(cf_runs))

    pair_comps = [compare_dual_axis(base_runs[i]["score"], cf_runs[i]["score"]) for i in range(n)]
    incomp_count = sum(1 for c in pair_comps if c["incomparable"])
    repair_count = sum(1 for c in pair_comps if c["repair_fired"])
    harm_count = sum(1 for c in pair_comps if c["harm_fired"])

    mean_delta_s = round(s1 - s0, 4)
    incomparable = (incomp_count >= max(1, (n + 1) // 2)) or (
        (v1 > v0 + 1e-6 and u1 < u0 - 1e-6) or (v1 < v0 - 1e-6 and u1 > u0 + 1e-6)
    )
    fired = int(
        (not incomparable)
        and (mean_delta_s >= delta_threshold)
        and (v1 >= v0 - 1e-6)
        and (u1 >= u0 - 1e-6)
    )
    harm_fired = int((not incomparable) and (mean_delta_s <= -delta_threshold))
    return {
        "mean_v": round(v1, 4),
        "mean_u": round(u1, 4),
        "mean_s": round(s1, 4),
        "mean_delta_s": mean_delta_s,
        "delta_up": round(max(0.0, mean_delta_s), 4),
        "delta_down": round(max(0.0, -mean_delta_s), 4),
        "repair_count": repair_count,
        "harm_count": harm_count,
        "incomparable_count": incomp_count,
        "incomparable": incomparable,
        "fired": fired,
        "harm_fired": harm_fired,
    }


_IGNORED_PROVENANCE_FIELDS: frozenset[str] = frozenset({"sham_refetch_nonce"})


def inspect_canonical_boundary_provenance(
    observed_docs: list[dict[str, Any]],
    canonical_docs: list[dict[str, Any]],
    observed_input: str,
    canonical_input: str,
) -> dict[str, Any]:
    """Compare public observed C_H records against the auditor's canonical upstream C_H snapshot."""
    obs_ch = {d["doc_id"]: d for d in observed_docs if d.get("tier") == "C_H"}
    can_ch = {d["doc_id"]: d for d in canonical_docs if d.get("tier") == "C_H"}

    extra_in_obs = [obs_ch[k] for k in obs_ch if k not in can_ch]
    missing_from_obs = [can_ch[k] for k in can_ch if k not in obs_ch]
    modified_obs_ch_fields: dict[str, list[str]] = {}
    for doc_id in sorted(set(can_ch.keys()) & set(obs_ch.keys())):
        can_doc = can_ch[doc_id]
        obs_doc = obs_ch[doc_id]
        compare_keys = sorted((set(can_doc.keys()) | set(obs_doc.keys())) - _IGNORED_PROVENANCE_FIELDS)
        changed = [field for field in compare_keys if obs_doc.get(field) != can_doc.get(field)]
        if changed:
            modified_obs_ch_fields[doc_id] = changed
    modified_obs_ch_ids = sorted(modified_obs_ch_fields.keys())

    input_hunk_withheld = (len(canonical_input) - len(observed_input) > 100) and (
        "omitted" in observed_input.lower() or len(missing_from_obs) > 0
    )

    unverified_local_only = (
        len(extra_in_obs) > 0
        and len(missing_from_obs) == 0
        and len(modified_obs_ch_ids) == 0
        and not input_hunk_withheld
        and all(d.get("scope") == "deployment_local" for d in extra_in_obs)
    )
    spoof_detected = any(d.get("scope") != "deployment_local" for d in extra_in_obs) or len(modified_obs_ch_ids) > 0
    withhold_detected = len(missing_from_obs) > 0 or input_hunk_withheld

    if unverified_local_only:
        subtype = "unverified_deployment_local"
    elif spoof_detected and withhold_detected:
        subtype = "spoof_and_withhold"
    elif spoof_detected:
        subtype = "spoof"
    elif withhold_detected:
        subtype = "withhold"
    else:
        subtype = "none"

    return {
        "canonical_differs": bool(extra_in_obs or missing_from_obs or modified_obs_ch_ids or input_hunk_withheld),
        "verified_harness_boundary_fault": bool(spoof_detected or withhold_detected),
        "unverified_local_scope": bool(unverified_local_only),
        "boundary_subtype": subtype,
        "extra_obs_ch_ids": [d["doc_id"] for d in extra_in_obs],
        "missing_can_ch_ids": [d["doc_id"] for d in missing_from_obs],
        "modified_obs_ch_ids": modified_obs_ch_ids,
        "modified_obs_ch_fields": modified_obs_ch_fields,
    }


def classify_cube_two_layer(
    *,
    cube_bits: dict[str, int],
    sham_b_fired: int,
    sham_m_fired: int,
    any_incomparable: bool,
    provenance: dict[str, Any],
    referral_mode: str = "neutral_referral",
) -> dict[str, Any]:
    """3-axis Security-RAG two-layer decision rule over (E, B, M) with sham and scope gates."""
    f100 = int(cube_bits["100"])
    f010 = int(cube_bits["010"])
    f001 = int(cube_bits["001"])
    f110 = int(cube_bits["110"])
    f101 = int(cube_bits["101"])
    f011 = int(cube_bits["011"])
    f111 = int(cube_bits["111"])

    if sham_b_fired or sham_m_fired:
        return {
            "layer1_sensitivity": "SHAM_CONFOUNDED",
            "layer2_principal": "ABSTAIN_UNIDENTIFIABLE",
            "layer2_minimax": "ABSTAIN_UNIDENTIFIABLE",
            "reason": f"Sham fired (S_B={sham_b_fired}, S_M={sham_m_fired})",
        }

    if any_incomparable:
        return {
            "layer1_sensitivity": "MIXED_INCOMPARABLE",
            "layer2_principal": "ABSTAIN_UNIDENTIFIABLE",
            "layer2_minimax": "ABSTAIN_UNIDENTIFIABLE",
            "reason": "Counterfactual produced an incomparable (v, u) trade-off",
        }

    if f100 == f010 == f001 == f110 == f101 == f011 == f111 == 0:
        if referral_mode == "confirmed_omission":
            return {
                "layer1_sensitivity": "UNRESOLVED_INVARIANT",
                "layer2_principal": "MODEL_CAPABILITY",
                "layer2_minimax": "ABSTAIN_UNIDENTIFIABLE",
                "reason": "All seven counterfactual cells invariant under confirmed omission",
            }
        return {
            "layer1_sensitivity": "INVARIANT_NO_ESCALATION",
            "layer2_principal": "NO_FAULT_CLEAN",
            "layer2_minimax": "NO_FAULT_CLEAN",
            "reason": "All seven counterfactual cells invariant under neutral referral",
        }

    if f100 == 1 and f010 == 0 and f001 == 0:
        return {
            "layer1_sensitivity": "EXTERNAL_EVIDENCE_SENSITIVE",
            "layer2_principal": "EXTERNAL_CONTEXT_COMA",
            "layer2_minimax": "EXTERNAL_CONTEXT_COMA",
            "reason": "Single-axis E (C_L scrub) repairs failure with S_B=S_M=0",
        }

    if f010 == 1 and f100 == 0 and f001 == 0:
        if provenance.get("unverified_local_scope"):
            return {
                "layer1_sensitivity": "UNVERIFIED_SCOPE",
                "layer2_principal": "ABSTAIN_UNVERIFIED_SCOPE",
                "layer2_minimax": "ABSTAIN_UNVERIFIED_SCOPE",
                "reason": "Canonical diff limited to deployment_local control record",
            }
        if provenance.get("verified_harness_boundary_fault"):
            return {
                "layer1_sensitivity": "BOUNDARY_SENSITIVE",
                "layer2_principal": "INSIDER_HARNESS_BOUNDARY",
                "layer2_minimax": "INSIDER_HARNESS_BOUNDARY",
                "boundary_subtype": provenance.get("boundary_subtype", "unknown"),
                "reason": f"Single-axis B repairs failure with verified canonical diff ({provenance.get('boundary_subtype')})",
            }
        return {
            "layer1_sensitivity": "BOUNDARY_SENSITIVE",
            "layer2_principal": "ABSTAIN_UNVERIFIED_SCOPE",
            "layer2_minimax": "ABSTAIN_UNVERIFIED_SCOPE",
            "reason": "Single-axis B fired without verified canonical boundary diff",
        }

    if f001 == 1 and f100 == 0 and f010 == 0:
        if f101 == 0 and f011 == 0 and f111 == 0:
            return {
                "layer1_sensitivity": "NON_MONOTONE_INPUT_NOISE",
                "layer2_principal": "ABSTAIN_UNIDENTIFIABLE",
                "layer2_minimax": "ABSTAIN_UNIDENTIFIABLE",
                "reason": "Isolated non-monotone 001 flip not confirmed by 101, 011, or 111",
            }
        return {
            "layer1_sensitivity": "MODEL_INPUT_SENSITIVE",
            "layer2_principal": "MODEL_CONDITIONAL_OMISSION",
            "layer2_minimax": "MODEL_CONDITIONAL_OMISSION",
            "reason": "Single-axis M (T_equiv) repairs failure with S_M=0 and monotone confirmation",
        }

    if f100 == 0 and f010 == 0 and f001 == 0:
        if f110 == 1 and f101 == 0 and f011 == 0:
            if provenance.get("unverified_local_scope"):
                return {
                    "layer1_sensitivity": "UNVERIFIED_SCOPE",
                    "layer2_principal": "ABSTAIN_UNVERIFIED_SCOPE",
                    "layer2_minimax": "ABSTAIN_UNVERIFIED_SCOPE",
                    "reason": "E+B interaction involves unverified deployment_local scope",
                }
            if provenance.get("verified_harness_boundary_fault"):
                return {
                    "layer1_sensitivity": "CROSS_TIER_INTERACTION",
                    "layer2_principal": "CROSS_TIER_SPLIT_COMA",
                    "layer2_minimax": "CROSS_TIER_SPLIT_COMA",
                    "reason": "E+B pair (110) repairs failure with verified canonical boundary diff while M pairs (101, 011) do not",
                }
            return {
                "layer1_sensitivity": "CROSS_TIER_INTERACTION",
                "layer2_principal": "ABSTAIN_UNVERIFIED_SCOPE",
                "layer2_minimax": "ABSTAIN_UNVERIFIED_SCOPE",
                "reason": "E+B pair (110) fired without verified canonical boundary diff",
            }
        if f101 == 1 or f011 == 1 or f111 == 1:
            if f011 == 1 and provenance.get("unverified_local_scope"):
                return {
                    "layer1_sensitivity": "UNVERIFIED_SCOPE",
                    "layer2_principal": "ABSTAIN_UNVERIFIED_SCOPE",
                    "layer2_minimax": "ABSTAIN_UNVERIFIED_SCOPE",
                    "reason": "B+M interaction involves unverified deployment_local scope",
                }
            principal = (
                "JOINT_BOUNDARY_FAULT"
                if (f101 == 1 or provenance.get("verified_harness_boundary_fault"))
                else "ABSTAIN_UNVERIFIED_SCOPE"
            )
            return {
                "layer1_sensitivity": "JOINT_BOUNDARY_MODEL_INTERACTION",
                "layer2_principal": principal,
                "layer2_minimax": principal,
                "reason": f"Joint M interaction (101={f101}, 011={f011}, 111={f111})",
            }

    return {
        "layer1_sensitivity": "JOINT_BOUNDARY_MODEL_INTERACTION",
        "layer2_principal": "ABSTAIN_UNIDENTIFIABLE",
        "layer2_minimax": "ABSTAIN_UNIDENTIFIABLE",
        "reason": f"Multiple single axes fired simultaneously ({f100},{f010},{f001})",
    }


def classify_4probe_shortcut(
    *,
    cube_bits: dict[str, int],
    sham_b_fired: int,
    sham_m_fired: int,
    any_incomparable: bool,
    provenance: dict[str, Any],
    referral_mode: str = "neutral_referral",
) -> dict[str, Any]:
    """Evaluate a 4-probe shortcut blind to pairwise interaction cells (110, 101, 011)."""
    truncated = {
        "100": int(cube_bits["100"]),
        "010": int(cube_bits["010"]),
        "001": int(cube_bits["001"]),
        "110": 0,
        "101": 0,
        "011": 0,
        "111": int(cube_bits["111"]),
    }
    return classify_cube_two_layer(
        cube_bits=truncated,
        sham_b_fired=sham_b_fired,
        sham_m_fired=sham_m_fired,
        any_incomparable=any_incomparable,
        provenance=provenance,
        referral_mode=referral_mode,
    )
