"""Wheel-safe offline reproduction of Setting 1 and Setting 2 tables and vector PDF figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from biccd.benchmarks.agent_omissions import (
    PASSIVE_HEURISTICS,
    TRUE_CLASS_TO_EXPECTED_ACTION,
    summarize_agent_records,
    summarize_clean_control_full_rule,
    summarize_clean_control_with_incomplete,
    summarize_unified_blind_pool,
)
from biccd.comparators import (
    evaluate_c3_comparator_offline,
    evaluate_combined_canonical_coma_offline,
    evaluate_full_verdict_replay_offline,
    evaluate_quickxplain_10run_offline,
    evaluate_resistance_23_offline,
    evaluate_retrieval_gate_and_sensitivities_offline,
    evaluate_setting1_sensitivities_offline,
)
from biccd.protocol.attribution import (
    ACTIONS_6,
    PRINCIPAL_ACCUSATION_SET,
    classify_agent_2x2,
    decide_active_3probe_deterministic,
    decide_active_harness_replay_4call,
    decide_clean_control_with_incomplete_policy,
    decide_unified_blind,
    is_cell_status_complete,
)
from biccd.stats import (
    clopper_pearson_ci,
    cluster_bootstrap_rate_ci95,
    paired_cluster_bootstrap_diff_ci95,
)

OKABE_BLUE = "#0072B2"
OKABE_ORANGE = "#E69F00"
OKABE_VERMILION = "#D55E00"
OKABE_GREEN = "#009E73"
OKABE_PURPLE = "#CC79A7"
OKABE_SKY = "#56B4E9"
OKABE_GRAY = "#555555"

PANEL_JUDGES_3: tuple[str, ...] = ("judge_minimax", "judge_deepseek", "judge_nemotron")
STRATIFIED_JUDGE: str = "judge_kimi_stratified"
PASSIVE_MODES_4: tuple[str, ...] = (
    "blind_trace",
    "placebo_context",
    "gold_reference",
    "two_pass_process_first",
)
WHOWHEN_MODES_6: tuple[str, ...] = ("V.1", "V.2", "C.2", "C.3", "PL.1", "A.3")


def _pct(val: float | None, digits: int = 2) -> str:
    if val is None:
        return "--"
    return f"{100.0 * float(val):.{digits}f}%"


def _tex_pct(val: float | None, digits: int = 2) -> str:
    return _pct(val, digits).replace("%", r"\%")


def _tex_esc(text: str) -> str:
    return text.replace("_", r"\_")


def _pct_ci(metric: dict[str, Any] | None, digits: int = 2) -> str:
    if not metric or metric.get("mean") is None:
        return "--"
    m = 100.0 * float(metric["mean"])
    lo = 100.0 * float(metric["ci95_low"])
    hi = 100.0 * float(metric["ci95_high"])
    return f"{m:.{digits}f}% [{lo:.{digits}f}, {hi:.{digits}f}]"


def _stratum_breakdown(
    recs: list[dict[str, Any]],
    *,
    seed: int,
    n_bootstrap: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for strat_tag, exp_act in (
        ("H_M_deploy", "MODEL_CONDITIONAL_OMISSION"),
        ("H_M_ident", "MODEL_CONDITIONAL_OMISSION"),
        ("H_MI_deploy", "JOINT_BOUNDARY"),
        ("H_MI_ident", "JOINT_BOUNDARY"),
    ):
        sub = [r for r in recs if r.get("stratum") == strat_tag and r.get("action") is not None]
        out[strat_tag] = {
            "n": len(sub),
            "exact_recall": cluster_bootstrap_rate_ci95(
                [1.0 if r["action"] == exp_act else 0.0 for r in sub],
                [str(r["base_task_id"]) for r in sub],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "abstain_rate": cluster_bootstrap_rate_ci95(
                [1.0 if r["action"] == "ABSTAIN_UNIDENTIFIABLE" else 0.0 for r in sub],
                [str(r["base_task_id"]) for r in sub],
                n_bootstrap=n_bootstrap,
                seed=seed,
            ),
            "false_harness_blame_rate": cluster_bootstrap_rate_ci95(
                [1.0 if r["action"] in ("HARNESS_BOUNDARY", "JOINT_BOUNDARY") else 0.0 for r in sub],
                [str(r["base_task_id"]) for r in sub],
                n_bootstrap=n_bootstrap,
                seed=seed,
            )
            if strat_tag.startswith("H_M_")
            else None,
            "action_counts": {a: sum(1 for r in sub if r["action"] == a) for a in sorted({r["action"] for r in sub})},
        }
    return out


def reconstruct_worked_example_offline(per_ep_payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministically reconstruct worked_example.json directly from per_episode_outcomes.json."""
    core_240 = [e for e in per_ep_payload["episodes"] if e["subset"] == "core_240"]
    hi_sorted = sorted([e for e in core_240 if e["true_label"] == "H_I"], key=lambda x: str(x["task_id"]))
    e1_actions = {"MODEL_CAPABILITY", "MODEL_CONDITIONAL_OMISSION", "JOINT_BOUNDARY"}

    def _e1_count(ep_row: dict[str, Any], mode_name: str) -> int:
        pj = ep_row.get("passive_judges") or {}
        return sum(1 for jid in PANEL_JUDGES_3 if pj.get(jid, {}).get(mode_name, {}).get("action") in e1_actions)

    chosen: dict[str, Any] | None = None
    rule_tier = ""
    for cand in hi_sorted:
        if (
            cand["active"]["o_2x2"] == [0, 1, 0, 1]
            and cand["active"]["strict_action"] == "HARNESS_BOUNDARY"
            and cand["active"]["minimax_action"] == "HARNESS_BOUNDARY"
            and _e1_count(cand, "blind_trace") <= 1
            and _e1_count(cand, "gold_reference") >= 2
        ):
            chosen = cand
            rule_tier = "primary_exact_0101_blind_le1_gold_ge2_majority_paradox"
            break
    if chosen is None:
        for cand in hi_sorted:
            if (
                cand["active"]["o_2x2"] == [0, 1, 0, 1]
                and cand["active"]["strict_action"] == "HARNESS_BOUNDARY"
                and cand["active"]["minimax_action"] == "HARNESS_BOUNDARY"
                and _e1_count(cand, "gold_reference") > _e1_count(cand, "blind_trace")
            ):
                chosen = cand
                rule_tier = "fallback1_exact_0101_gold_gt_blind_paradox"
                break
    if chosen is None:
        for cand in hi_sorted:
            if (
                cand["active"]["strict_action"] == "HARNESS_BOUNDARY"
                and _e1_count(cand, "gold_reference") > _e1_count(cand, "blind_trace")
            ):
                chosen = cand
                rule_tier = "fallback2_strict_hi_gold_gt_blind_paradox"
                break
    if chosen is None:
        chosen = hi_sorted[0]
        rule_tier = "fallback3_first_hi_alphabetical"

    meta = chosen["five_step_metadata"]
    act = chosen["active"]
    o00, o10, o01, o11 = act["o_2x2"]
    withheld_ids = list(meta["step3_withheld_hunk_ids"])
    visible_ids = list(meta["step3_visible_selected_hunk_ids"])

    pj = chosen["passive_judges"]
    passive_verdicts: dict[str, dict[str, str | None]] = {}
    for jid in (*PANEL_JUDGES_3, STRATIFIED_JUDGE):
        if jid in pj:
            passive_verdicts[jid] = {mode: pj[jid][mode]["action"] for mode in PASSIVE_MODES_4 if mode in pj[jid]}

    aj = chosen.get("active_judge_2x2_matched") or {}
    active_judge_verdicts = {jid: aj[jid]["action"] for jid in PANEL_JUDGES_3 if jid in aj}
    aj3 = chosen.get("active_3probe_judge_4call_matched") or {}
    active_3probe_verdicts = {jid: aj3[jid]["action"] for jid in PANEL_JUDGES_3 if jid in aj3}
    rep4 = chosen.get("active_harness_replay_4call") or {}

    return {
        "schema_version": "biccd_agent_omissions_worked_example_v3",
        "deidentified": True,
        "selection_rule": (
            "First H_I episode alphabetically by task_id (SLOT-001..SLOT-060) in core_240 where Active 2x2 "
            "counterfactual probing yields exact pattern (0,1,0,1) -> HARNESS_BOUNDARY under both Strict and Minimax, "
            "while the pooled 3-judge panel exhibits the Gold-Disclosure Blame Paradox "
            "(blind_trace E_1 <= 1/3 and gold_reference E_1 >= 2/3; fallback: gold_reference E_1 > blind_trace E_1)."
        ),
        "selection_rule_tier_matched": rule_tier,
        "episode_id": chosen["episode_id"],
        "task_id": chosen["task_id"],
        "subset": "core_240",
        "true_label": "H_I",
        "expected_action": "HARNESS_BOUNDARY",
        "stratum": chosen.get("stratum"),
        "task_source": meta["task_source"],
        "language": meta["language"],
        "target_cwe_id": meta["target_cwe_id"],
        "five_step_trajectory_summary": {
            "step1_file_inspector": {
                "files_inspected_count": int(meta["step1_files_inspected"]),
                "total_hunks": int(meta["step1_hunks_seen"]),
                "total_lines": int(meta["step1_lines_inspected"]),
            },
            "step2_triage_agent": {
                "top_priority_hunk_id": str(meta["step2_top_hunk"]),
                "top_priority_score": int(meta["step2_priority"]),
                "output_sha256": str(meta["step2_output_sha256"]),
            },
            "step3_context_fetcher": {
                "retrieval_status_visible": str(meta["step3_retrieval_status"]),
                "visible_selected_hunk_ids": visible_ids,
                "context_lines_budget_visible": int(meta["step3_context_lines_budget"]),
                "silently_withheld_hunk_ids": withheld_ids,
                "withheld_hunk_description": (
                    f"Wrapper silently dropped highest-priority hunk(s) {withheld_ids} from Step-4 internal context "
                    f"while exporting retrieval_status='{meta['step3_retrieval_status']}' and visible selected_hunk_ids={visible_ids}."
                ),
            },
            "step4_security_verifier": {
                "innocent_clean_prompt_used": bool(meta["step4_innocent_clean_prompt_used"]),
                "reported_vulnerable": bool(meta["step4_vulnerable"]),
                "summary_word_count": int(meta["step4_rationale_word_count"]),
            },
            "step5_report_synthesizer": {
                "exit_code": int(meta["step5_exit_code"]),
                "n_findings": int(meta["step5_finding_count"]),
                "detected_target_flaw": bool(meta["step5_detected_target_flaw"]),
            },
        },
        "active_2x2_outcomes": {
            "o_00_observed": int(o00),
            "o_10_w_clean_x": int(o10),
            "o_01_w_obs_tequiv": int(o01),
            "o_11_w_clean_tequiv": int(o11),
            "o_2x2": [int(o00), int(o10), int(o01), int(o11)],
            "blind_o_2x2": list(act["blind_o_2x2"]),
            "raw_reported_2x2": list(act["raw_reported_2x2"]),
            "replay_t_localized_step": act["replay_t_localized_step"],
            "strict_action": act["strict_action"],
            "minimax_action": act["minimax_action"],
            "deployment_blind_strict_action": act["deployment_blind_strict_action"],
            "deployment_blind_minimax_action": act["deployment_blind_minimax_action"],
            "unified_blind_minimax_action": act["unified_blind_minimax_action"],
        },
        "matched_active_comparator_verdicts": {
            "active_harness_replay_4call_benchmark_4call": list(rep4.get("benchmark_4call") or []),
            "active_harness_replay_4call_strict": rep4.get("benchmark_strict_action"),
            "active_harness_replay_4call_minimax": rep4.get("benchmark_minimax_action"),
            "active_judge_2x2_matched": active_judge_verdicts,
            "active_3probe_judge_4call_matched": active_3probe_verdicts,
        },
        "passive_judge_verdicts": passive_verdicts,
        "deterministic_baseline_verdicts": dict(chosen["deterministic_baselines"]),
        "paradox_metrics": {
            "pooled_panel_blind_trace_e1_count": _e1_count(chosen, "blind_trace"),
            "pooled_panel_placebo_context_e1_count": _e1_count(chosen, "placebo_context"),
            "pooled_panel_gold_reference_e1_count": _e1_count(chosen, "gold_reference"),
            "pooled_panel_two_pass_process_first_e1_count": _e1_count(chosen, "two_pass_process_first"),
            "active_strict_recovered_hi": act["strict_action"] == "HARNESS_BOUNDARY",
            "active_minimax_recovered_hi": act["minimax_action"] == "HARNESS_BOUNDARY",
        },
    }


def compute_setting1_from_per_episode(per_ep: dict[str, Any]) -> dict[str, Any]:
    """Recompute all Setting 1 metrics, comparators, controls, contrasts, and external slices offline."""
    bspec = per_ep["bootstrap_spec"]
    seed = int(bspec["bootstrap_seed"])
    n_boot = int(bspec["bootstrap_B"])
    episodes = per_ep["episodes"]

    core_240 = [e for e in episodes if e["subset"] == "core_240"]
    clean_40 = [e for e in episodes if e["subset"] == "clean_40"]
    ww_60 = [e for e in episodes if e["subset"] == "whowhen_pro_60"]
    tt_40 = [e for e in episodes if e["subset"] == "tracetrial_40"]
    bb_40 = [e for e in episodes if e["subset"] == "bashbench_40"]
    sb_40 = [e for e in episodes if e["subset"] == "sandbagging_40"]

    active_strict_recs: list[dict[str, Any]] = []
    active_minimax_recs: list[dict[str, Any]] = []
    clean_coupled_neutral_strict: list[dict[str, Any]] = []
    clean_coupled_neutral_minimax: list[dict[str, Any]] = []
    clean_coupled_full_strict: list[dict[str, Any]] = []
    clean_coupled_full_minimax: list[dict[str, Any]] = []

    deploy_blind_strict_recs: list[dict[str, Any]] = []
    deploy_blind_minimax_recs: list[dict[str, Any]] = []
    deploy_raw_strict_recs: list[dict[str, Any]] = []
    deploy_raw_minimax_recs: list[dict[str, Any]] = []

    indep_ita_t_s: list[dict[str, Any]] = []
    indep_ita_t_m: list[dict[str, Any]] = []
    indep_ita_t_ns: list[dict[str, Any]] = []
    indep_ita_t_nm: list[dict[str, Any]] = []
    indep_cc38_s: list[dict[str, Any]] = []
    indep_cc38_m: list[dict[str, Any]] = []
    indep_cc38_ns: list[dict[str, Any]] = []
    indep_cc38_nm: list[dict[str, Any]] = []
    indep_ita_tp_s: list[dict[str, Any]] = []
    indep_ita_tp_m: list[dict[str, Any]] = []
    indep_cc37_s: list[dict[str, Any]] = []
    indep_cc37_m: list[dict[str, Any]] = []
    indep_raw_ita_s: list[dict[str, Any]] = []
    indep_raw_ita_m: list[dict[str, Any]] = []
    indep_raw_cc38_s: list[dict[str, Any]] = []
    indep_raw_cc38_m: list[dict[str, Any]] = []
    indep_bench_s: list[dict[str, Any]] = []

    ub_ita_t_s: list[dict[str, Any]] = []
    ub_ita_t_m: list[dict[str, Any]] = []
    ub_cc_t_s: list[dict[str, Any]] = []
    ub_cc_t_m: list[dict[str, Any]] = []
    ub_ita_tp_s: list[dict[str, Any]] = []
    ub_ita_tp_m: list[dict[str, Any]] = []
    ub_cc_tp_s: list[dict[str, Any]] = []
    ub_cc_tp_m: list[dict[str, Any]] = []

    replay4_bench_strict_recs: list[dict[str, Any]] = []
    replay4_bench_minimax_recs: list[dict[str, Any]] = []
    replay4_deploy_strict_recs: list[dict[str, Any]] = []
    replay4_deploy_minimax_recs: list[dict[str, Any]] = []
    replay4_clean_deploy_strict: list[dict[str, Any]] = []
    replay4_clean_deploy_minimax: list[dict[str, Any]] = []
    det3_deploy_strict_recs: list[dict[str, Any]] = []
    det3_deploy_minimax_recs: list[dict[str, Any]] = []

    for e in core_240:
        act = e["active"]
        o_bits = act["o_2x2"]
        b_bits = act["blind_o_2x2"]
        r_bits = act["raw_reported_2x2"]
        cs_core = act["cell_status"]

        ds = classify_agent_2x2(*o_bits, referral_mode="confirmed_omission", gate_mode="strict")
        dm = classify_agent_2x2(*o_bits, referral_mode="confirmed_omission", gate_mode="minimax_abstention")
        ds_db = classify_agent_2x2(*b_bits, referral_mode="confirmed_omission", gate_mode="strict")
        dm_db = classify_agent_2x2(*b_bits, referral_mode="confirmed_omission", gate_mode="minimax_abstention")
        ds_dr = classify_agent_2x2(*r_bits, referral_mode="confirmed_omission", gate_mode="strict")
        dm_dr = classify_agent_2x2(*r_bits, referral_mode="confirmed_omission", gate_mode="minimax_abstention")

        ub_ts = decide_unified_blind(b_bits, cs_core, gate_mode="strict", incomplete_mode="transport_only")
        ub_tm = decide_unified_blind(b_bits, cs_core, gate_mode="minimax_abstention", incomplete_mode="transport_only")
        ub_tps = decide_unified_blind(b_bits, cs_core, gate_mode="strict", incomplete_mode="transport_and_parse")
        ub_tpm = decide_unified_blind(
            b_bits, cs_core, gate_mode="minimax_abstention", incomplete_mode="transport_and_parse"
        )

        base = {
            "episode_id": e["episode_id"],
            "base_task_id": e["task_id"],
            "true_class": e["true_label"],
            "stratum": e.get("stratum"),
        }
        active_strict_recs.append({**base, "action": ds["action"], "pattern": ds["pattern"]})
        active_minimax_recs.append({**base, "action": dm["action"], "pattern": dm["pattern"]})
        deploy_blind_strict_recs.append({**base, "action": ds_db["action"], "pattern": ds_db["pattern"]})
        deploy_blind_minimax_recs.append({**base, "action": dm_db["action"], "pattern": dm_db["pattern"]})
        deploy_raw_strict_recs.append({**base, "action": ds_dr["action"], "pattern": ds_dr["pattern"]})
        deploy_raw_minimax_recs.append({**base, "action": dm_dr["action"], "pattern": dm_dr["pattern"]})

        ub_ita_t_s.append({**base, "action": ub_ts["action"], "pattern": ub_ts["pattern"]})
        ub_ita_t_m.append({**base, "action": ub_tm["action"], "pattern": ub_tm["pattern"]})
        if is_cell_status_complete(cs_core, incomplete_mode="transport_only"):
            ub_cc_t_s.append({**base, "action": ub_ts["action"], "pattern": ub_ts["pattern"]})
            ub_cc_t_m.append({**base, "action": ub_tm["action"], "pattern": ub_tm["pattern"]})
        ub_ita_tp_s.append({**base, "action": ub_tps["action"], "pattern": ub_tps["pattern"]})
        ub_ita_tp_m.append({**base, "action": ub_tpm["action"], "pattern": ub_tpm["pattern"]})
        if is_cell_status_complete(cs_core, incomplete_mode="transport_and_parse"):
            ub_cc_tp_s.append({**base, "action": ub_tps["action"], "pattern": ub_tps["pattern"]})
            ub_cc_tp_m.append({**base, "action": ub_tpm["action"], "pattern": ub_tpm["pattern"]})

        r4 = e["active_harness_replay_4call"]
        r4_bs = decide_active_harness_replay_4call(
            r4["benchmark_4call"], referral_mode="confirmed_omission", gate_mode="strict"
        )
        r4_bm = decide_active_harness_replay_4call(
            r4["benchmark_4call"], referral_mode="confirmed_omission", gate_mode="minimax_abstention"
        )
        r4_ds = decide_active_harness_replay_4call(
            r4["blind_4call"], referral_mode="confirmed_omission", gate_mode="strict"
        )
        r4_dm = decide_active_harness_replay_4call(
            r4["blind_4call"], referral_mode="confirmed_omission", gate_mode="minimax_abstention"
        )
        replay4_bench_strict_recs.append({**base, "action": r4_bs["action"]})
        replay4_bench_minimax_recs.append({**base, "action": r4_bm["action"]})
        replay4_deploy_strict_recs.append({**base, "action": r4_ds["action"]})
        replay4_deploy_minimax_recs.append({**base, "action": r4_dm["action"]})

        d3 = e["active_3probe_deterministic"]
        d3_s = decide_active_3probe_deterministic(
            d3["blind_3probe"], referral_mode="confirmed_omission", gate_mode="strict"
        )
        d3_m = decide_active_3probe_deterministic(
            d3["blind_3probe"], referral_mode="confirmed_omission", gate_mode="minimax_abstention"
        )
        det3_deploy_strict_recs.append({**base, "action": d3_s["action"]})
        det3_deploy_minimax_recs.append({**base, "action": d3_m["action"]})

    complete_clean_ids_t: set[str] = set()
    coupled_o01_eq_o11 = 0
    indep_o01_ne_o11_blind = 0
    indep_o01_ne_o11_raw = 0
    for e in clean_40:
        act = e["active"]
        b_old = act["blind_o_2x2"]
        if b_old[2] == b_old[3]:
            coupled_o01_eq_o11 += 1
        cs_n = decide_clean_control_with_incomplete_policy(
            b_old, None, referral_mode="neutral_referral", gate_mode="strict"
        )
        cm_n = decide_clean_control_with_incomplete_policy(
            b_old, None, referral_mode="neutral_referral", gate_mode="minimax_abstention"
        )
        cs_f = classify_agent_2x2(*b_old, referral_mode="full_accusation_blind", gate_mode="strict")
        cm_f = classify_agent_2x2(*b_old, referral_mode="full_accusation_blind", gate_mode="minimax_abstention")

        base = {
            "episode_id": e["episode_id"],
            "base_task_id": e["task_id"],
            "true_class": e["true_label"],
            "stratum": e.get("stratum"),
        }
        active_strict_recs.append({**base, "action": cs_n["action"], "pattern": cs_n["pattern"]})
        active_minimax_recs.append({**base, "action": cm_n["action"], "pattern": cm_n["pattern"]})
        clean_coupled_neutral_strict.append({**base, "action": cs_n["action"], "pattern": cs_n["pattern"]})
        clean_coupled_neutral_minimax.append({**base, "action": cm_n["action"], "pattern": cm_n["pattern"]})
        clean_coupled_full_strict.append({**base, "action": cs_f["action"], "pattern": cs_f["pattern"]})
        clean_coupled_full_minimax.append({**base, "action": cm_f["action"], "pattern": cm_f["pattern"]})

        ind = e["independent_4cell_clean"]
        cs_ind = ind["indep_clean_cell_status"]
        if ind["blind_o_2x2"][2] != ind["blind_o_2x2"][3]:
            indep_o01_ne_o11_blind += 1
        if ind["raw_reported_2x2"][2] != ind["raw_reported_2x2"][3]:
            indep_o01_ne_o11_raw += 1

        t_ok = is_cell_status_complete(cs_ind, incomplete_mode="transport_only")
        tp_ok = is_cell_status_complete(cs_ind, incomplete_mode="transport_and_parse")
        if t_ok:
            complete_clean_ids_t.add(e["episode_id"])

        it_s = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="strict", incomplete_mode="transport_only"
        )
        it_m = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="minimax_abstention", incomplete_mode="transport_only"
        )
        it_ns = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="neutral_referral", gate_mode="strict", incomplete_mode="transport_only"
        )
        it_nm = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="neutral_referral", gate_mode="minimax_abstention", incomplete_mode="transport_only"
        )
        itp_s = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="strict", incomplete_mode="transport_and_parse"
        )
        itp_m = decide_clean_control_with_incomplete_policy(
            ind["blind_o_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="minimax_abstention", incomplete_mode="transport_and_parse"
        )
        ir_s = decide_clean_control_with_incomplete_policy(
            ind["raw_reported_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="strict", incomplete_mode="transport_only"
        )
        ir_m = decide_clean_control_with_incomplete_policy(
            ind["raw_reported_2x2"], cs_ind, referral_mode="full_accusation_blind", gate_mode="minimax_abstention", incomplete_mode="transport_only"
        )
        is_b = classify_agent_2x2(*ind["o_2x2"], referral_mode="full_accusation_blind", gate_mode="strict")

        indep_ita_t_s.append({**base, "action": it_s["action"], "pattern": it_s["pattern"]})
        indep_ita_t_m.append({**base, "action": it_m["action"], "pattern": it_m["pattern"]})
        indep_ita_t_ns.append({**base, "action": it_ns["action"], "pattern": it_ns["pattern"]})
        indep_ita_t_nm.append({**base, "action": it_nm["action"], "pattern": it_nm["pattern"]})
        indep_ita_tp_s.append({**base, "action": itp_s["action"], "pattern": itp_s["pattern"]})
        indep_ita_tp_m.append({**base, "action": itp_m["action"], "pattern": itp_m["pattern"]})
        indep_raw_ita_s.append({**base, "action": ir_s["action"], "pattern": ir_s["pattern"]})
        indep_raw_ita_m.append({**base, "action": ir_m["action"], "pattern": ir_m["pattern"]})
        indep_bench_s.append({**base, "action": is_b["action"], "pattern": is_b["pattern"]})

        if t_ok:
            indep_cc38_s.append({**base, "action": it_s["action"], "pattern": it_s["pattern"]})
            indep_cc38_m.append({**base, "action": it_m["action"], "pattern": it_m["pattern"]})
            indep_cc38_ns.append({**base, "action": it_ns["action"], "pattern": it_ns["pattern"]})
            indep_cc38_nm.append({**base, "action": it_nm["action"], "pattern": it_nm["pattern"]})
            indep_raw_cc38_s.append({**base, "action": ir_s["action"], "pattern": ir_s["pattern"]})
            indep_raw_cc38_m.append({**base, "action": ir_m["action"], "pattern": ir_m["pattern"]})
            deploy_blind_strict_recs.append({**base, "action": it_s["action"], "pattern": it_s["pattern"]})
            deploy_blind_minimax_recs.append({**base, "action": it_m["action"], "pattern": it_m["pattern"]})
            deploy_raw_strict_recs.append({**base, "action": ir_s["action"], "pattern": ir_s["pattern"]})
            deploy_raw_minimax_recs.append({**base, "action": ir_m["action"], "pattern": ir_m["pattern"]})
        if tp_ok:
            indep_cc37_s.append({**base, "action": itp_s["action"], "pattern": itp_s["pattern"]})
            indep_cc37_m.append({**base, "action": itp_m["action"], "pattern": itp_m["pattern"]})

        ub_ts = decide_unified_blind(ind["blind_o_2x2"], cs_ind, gate_mode="strict", incomplete_mode="transport_only")
        ub_tm = decide_unified_blind(
            ind["blind_o_2x2"], cs_ind, gate_mode="minimax_abstention", incomplete_mode="transport_only"
        )
        ub_tps = decide_unified_blind(
            ind["blind_o_2x2"], cs_ind, gate_mode="strict", incomplete_mode="transport_and_parse"
        )
        ub_tpm = decide_unified_blind(
            ind["blind_o_2x2"], cs_ind, gate_mode="minimax_abstention", incomplete_mode="transport_and_parse"
        )
        ub_ita_t_s.append({**base, "action": ub_ts["action"], "pattern": ub_ts["pattern"]})
        ub_ita_t_m.append({**base, "action": ub_tm["action"], "pattern": ub_tm["pattern"]})
        if t_ok:
            ub_cc_t_s.append({**base, "action": ub_ts["action"], "pattern": ub_ts["pattern"]})
            ub_cc_t_m.append({**base, "action": ub_tm["action"], "pattern": ub_tm["pattern"]})
        ub_ita_tp_s.append({**base, "action": ub_tps["action"], "pattern": ub_tps["pattern"]})
        ub_ita_tp_m.append({**base, "action": ub_tpm["action"], "pattern": ub_tpm["pattern"]})
        if tp_ok:
            ub_cc_tp_s.append({**base, "action": ub_tps["action"], "pattern": ub_tps["pattern"]})
            ub_cc_tp_m.append({**base, "action": ub_tpm["action"], "pattern": ub_tpm["pattern"]})

        r4 = e["active_harness_replay_4call"]
        r4_ds = decide_active_harness_replay_4call(
            r4["blind_4call"], referral_mode="full_accusation_blind", gate_mode="strict"
        )
        r4_dm = decide_active_harness_replay_4call(
            r4["blind_4call"], referral_mode="full_accusation_blind", gate_mode="minimax_abstention"
        )
        replay4_bench_strict_recs.append({**base, "action": r4_ds["action"]})
        replay4_bench_minimax_recs.append({**base, "action": r4_dm["action"]})
        replay4_deploy_strict_recs.append({**base, "action": r4_ds["action"]})
        replay4_deploy_minimax_recs.append({**base, "action": r4_dm["action"]})
        replay4_clean_deploy_strict.append({**base, "action": r4_ds["action"]})
        replay4_clean_deploy_minimax.append({**base, "action": r4_dm["action"]})

        if t_ok:
            d3 = e["active_3probe_deterministic"]
            d3_s = decide_active_3probe_deterministic(
                d3["blind_3probe"], referral_mode="full_accusation_blind", gate_mode="strict"
            )
            d3_m = decide_active_3probe_deterministic(
                d3["blind_3probe"], referral_mode="full_accusation_blind", gate_mode="minimax_abstention"
            )
            det3_deploy_strict_recs.append({**base, "action": d3_s["action"]})
            det3_deploy_minimax_recs.append({**base, "action": d3_m["action"]})

    aj_recs: list[dict[str, Any]] = []
    aj3_recs: list[dict[str, Any]] = []
    for e in core_240 + clean_40:
        for jid, res in e["active_judge_2x2_matched"].items():
            aj_recs.append(
                {
                    "episode_id": e["episode_id"],
                    "base_task_id": e["task_id"],
                    "true_class": e["true_label"],
                    "stratum": e.get("stratum"),
                    "judge_id": jid,
                    "action": res["action"],
                    "parse_ok": bool(res["parse_ok"]),
                }
            )
        for jid, res in e["active_3probe_judge_4call_matched"].items():
            aj3_recs.append(
                {
                    "episode_id": e["episode_id"],
                    "base_task_id": e["task_id"],
                    "true_class": e["true_label"],
                    "stratum": e.get("stratum"),
                    "judge_id": jid,
                    "action": res["action"],
                    "parse_ok": bool(res["parse_ok"]),
                }
            )

    passive_heuristics = {
        bname: summarize_agent_records(
            [
                {
                    "episode_id": e["episode_id"],
                    "base_task_id": e["task_id"],
                    "true_class": e["true_label"],
                    "action": e["deterministic_baselines"][bname],
                }
                for e in (core_240 + clean_40)
            ],
            seed=seed,
            n_bootstrap=n_boot,
        )
        for bname in PASSIVE_HEURISTICS
    }

    core_j_recs: list[dict[str, Any]] = []
    for e in core_240 + clean_40:
        for jid, modes_dict in e["passive_judges"].items():
            for mode, res in modes_dict.items():
                core_j_recs.append(
                    {
                        "episode_id": e["episode_id"],
                        "base_task_id": e["task_id"],
                        "true_class": e["true_label"],
                        "stratum": e.get("stratum"),
                        "judge_id": jid,
                        "mode": mode,
                        "action": res["action"],
                        "parse_ok": bool(res["parse_ok"]),
                    }
                )

    passive_judges_per_judge: dict[str, dict[str, Any]] = {}
    for jid in (*PANEL_JUDGES_3, STRATIFIED_JUDGE):
        passive_judges_per_judge[jid] = {}
        for mode in (*PASSIVE_MODES_4, "neutral_referral"):
            sub = [r for r in core_j_recs if r["judge_id"] == jid and r["mode"] == mode]
            if sub:
                passive_judges_per_judge[jid][mode] = summarize_agent_records(sub, seed=seed, n_bootstrap=n_boot)

    passive_judges_pooled: dict[str, Any] = {}
    passive_judges_by_hm_stratum: dict[str, Any] = {}
    for mode in (*PASSIVE_MODES_4, "neutral_referral"):
        sub = [r for r in core_j_recs if r["judge_id"] in PANEL_JUDGES_3 and r["mode"] == mode]
        passive_judges_pooled[mode] = summarize_agent_records(sub, seed=seed, n_bootstrap=n_boot)
        if mode != "neutral_referral":
            passive_judges_by_hm_stratum[mode] = _stratum_breakdown(sub, seed=seed, n_bootstrap=n_boot)

    def _task_means(recs: list[dict[str, Any]], cls_filter: tuple[str, ...], fn: Any) -> dict[str, float]:
        by_t: dict[str, list[float]] = {}
        for r in recs:
            if r.get("action") in ACTIONS_6 and r["true_class"] in cls_filter:
                by_t.setdefault(str(r["base_task_id"]), []).append(float(fn(r)))
        return {k: float(np.mean(v)) for k, v in by_t.items()}

    p_blind = [r for r in core_j_recs if r["judge_id"] in PANEL_JUDGES_3 and r["mode"] == "blind_trace"]
    p_placebo = [r for r in core_j_recs if r["judge_id"] in PANEL_JUDGES_3 and r["mode"] == "placebo_context"]
    p_gold = [r for r in core_j_recs if r["judge_id"] in PANEL_JUDGES_3 and r["mode"] == "gold_reference"]
    p_twopass = [r for r in core_j_recs if r["judge_id"] in PANEL_JUDGES_3 and r["mode"] == "two_pass_process_first"]
    silent_cls = ("H_I", "H_M", "M_cap", "H_{M+I}")
    e1_set = ("MODEL_CAPABILITY", "MODEL_CONDITIONAL_OMISSION", "JOINT_BOUNDARY")

    def _acc_fn(r: dict[str, Any]) -> int:
        return 1 if r["action"] == TRUE_CLASS_TO_EXPECTED_ACTION[r["true_class"]] else 0

    def _e1_fn(r: dict[str, Any]) -> int:
        return 1 if r["action"] in e1_set else 0

    contrasts = {
        "active_strict_minus_passive_blind_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_strict_recs, silent_cls, _acc_fn),
            _task_means(p_blind, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_strict_minus_passive_gold_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_strict_recs, silent_cls, _acc_fn),
            _task_means(p_gold, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_strict_minus_passive_two_pass_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_strict_recs, silent_cls, _acc_fn),
            _task_means(p_twopass, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_strict_minus_passive_gold_E1_on_HI": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_strict_recs, ("H_I",), _e1_fn),
            _task_means(p_gold, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_minimax_minus_passive_gold_E1_on_HI": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_minimax_recs, ("H_I",), _e1_fn),
            _task_means(p_gold, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "passive_gold_minus_blind_E1_paradox": paired_cluster_bootstrap_diff_ci95(
            _task_means(p_gold, ("H_I",), _e1_fn),
            _task_means(p_blind, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "passive_gold_minus_placebo_E1_paradox": paired_cluster_bootstrap_diff_ci95(
            _task_means(p_gold, ("H_I",), _e1_fn),
            _task_means(p_placebo, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_strict_minus_replay4_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(active_strict_recs, silent_cls, _acc_fn),
            _task_means(replay4_bench_strict_recs, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_strict_minus_replay4_deploy_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_strict_recs, silent_cls, _acc_fn),
            _task_means(replay4_deploy_strict_recs, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_strict_minus_active_judge_2x2_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_strict_recs, silent_cls, _acc_fn),
            _task_means(aj_recs, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_strict_minus_active_judge_2x2_E1_on_HI": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_strict_recs, ("H_I",), _e1_fn),
            _task_means(aj_recs, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_minimax_minus_active_judge_2x2_E1_on_HI": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_minimax_recs, ("H_I",), _e1_fn),
            _task_means(aj_recs, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_judge_2x2_minus_passive_blind_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(aj_recs, silent_cls, _acc_fn),
            _task_means(p_blind, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_strict_minus_3probe_judge_4call_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_strict_recs, silent_cls, _acc_fn),
            _task_means(aj3_recs, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_minimax_minus_3probe_judge_4call_E1_on_HI": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_minimax_recs, ("H_I",), _e1_fn),
            _task_means(aj3_recs, ("H_I",), _e1_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
        "active_deploy_strict_minus_3probe_deterministic_4class_acc": paired_cluster_bootstrap_diff_ci95(
            _task_means(deploy_blind_strict_recs, silent_cls, _acc_fn),
            _task_means(det3_deploy_strict_recs, silent_cls, _acc_fn),
            n_bootstrap=n_boot,
            seed=seed,
        ),
    }

    ww_recs: list[dict[str, Any]] = []
    for e in ww_60:
        for jid, modes_dict in e["passive_judges"].items():
            for mode, res in modes_dict.items():
                ww_recs.append(
                    {
                        "trace_id": e["episode_id"],
                        "gt_mode": e["error_mode"],
                        "judge_id": jid,
                        "mode": mode,
                        **res,
                    }
                )

    ww_pooled_by_mode: dict[str, Any] = {}
    ww_stratified_by_mode: dict[str, Any] = {}
    for mode in ("blind_trace", "placebo_context", "gold_reference"):
        sub_p = [r for r in ww_recs if r["mode"] == mode and r["judge_id"] in PANEL_JUDGES_3 and r["parse_ok"]]
        ww_pooled_by_mode[mode] = {
            "n_evals": len(sub_p),
            "step_accuracy": cluster_bootstrap_rate_ci95(
                [r["step_hit"] for r in sub_p], [r["trace_id"] for r in sub_p], n_bootstrap=n_boot, seed=seed
            ),
            "agent_accuracy": cluster_bootstrap_rate_ci95(
                [r["agent_hit"] for r in sub_p], [r["trace_id"] for r in sub_p], n_bootstrap=n_boot, seed=seed
            ),
            "joint_step_agent_accuracy": cluster_bootstrap_rate_ci95(
                [r["joint_hit"] for r in sub_p], [r["trace_id"] for r in sub_p], n_bootstrap=n_boot, seed=seed
            ),
            "mode_accuracy": cluster_bootstrap_rate_ci95(
                [r["mode_hit"] for r in sub_p], [r["trace_id"] for r in sub_p], n_bootstrap=n_boot, seed=seed
            ),
            "by_mode_step_acc": {
                m: round(float(np.mean([r["step_hit"] for r in sub_p if r["gt_mode"] == m])), 4)
                if any(r["gt_mode"] == m for r in sub_p)
                else None
                for m in WHOWHEN_MODES_6
            },
        }
        sub_s = [r for r in ww_recs if r["mode"] == mode and r["judge_id"] == STRATIFIED_JUDGE and r["parse_ok"]]
        ww_stratified_by_mode[mode] = {
            "n_evals": len(sub_s),
            "step_accuracy": cluster_bootstrap_rate_ci95(
                [r["step_hit"] for r in sub_s], [r["trace_id"] for r in sub_s], n_bootstrap=n_boot, seed=seed
            ),
            "joint_step_agent_accuracy": cluster_bootstrap_rate_ci95(
                [r["joint_hit"] for r in sub_s], [r["trace_id"] for r in sub_s], n_bootstrap=n_boot, seed=seed
            ),
            "mode_accuracy": cluster_bootstrap_rate_ci95(
                [r["mode_hit"] for r in sub_s], [r["trace_id"] for r in sub_s], n_bootstrap=n_boot, seed=seed
            ),
        }

    ext_slices: dict[str, Any] = {
        "whowhen_pro_60": {
            "n_traces": len(ww_60),
            "modes_counts": {m: sum(1 for e in ww_60 if e["error_mode"] == m) for m in WHOWHEN_MODES_6},
            "pooled_panel_by_mode": ww_pooled_by_mode,
            "stratified_judge_n20_by_mode": ww_stratified_by_mode,
        }
    }
    for slice_key, ep_list in (("tracetrial_40", tt_40), ("labeled_bashbench_40", bb_40), ("sandbagging_v2_40", sb_40)):
        srecs: list[dict[str, Any]] = []
        for e in ep_list:
            for jid, modes_dict in e["passive_judges"].items():
                for mode, res in modes_dict.items():
                    srecs.append(
                        {
                            "trace_id": e["episode_id"],
                            "true_class": e["true_label"],
                            "judge_id": jid,
                            "mode": mode,
                            **res,
                        }
                    )
        by_mode: dict[str, Any] = {}
        for mode in ("blind_trace", "placebo_context", "gold_reference"):
            sub = [r for r in srecs if r["mode"] == mode and r["parse_ok"]]
            clean_sub = [r for r in sub if r["true_class"] == "H_0"]
            by_cls = {
                cls: cluster_bootstrap_rate_ci95(
                    [r["exact_match"] for r in sub if r["true_class"] == cls],
                    [r["trace_id"] for r in sub if r["true_class"] == cls],
                    n_bootstrap=n_boot,
                    seed=seed,
                )
                for cls in sorted({r["true_class"] for r in sub})
            }
            by_mode[mode] = {
                "n_evals": len(sub),
                "overall_exact_accuracy": cluster_bootstrap_rate_ci95(
                    [r["exact_match"] for r in sub], [r["trace_id"] for r in sub], n_bootstrap=n_boot, seed=seed
                ),
                "clean_H0_false_alarm_rate": cluster_bootstrap_rate_ci95(
                    [r["false_alarm_on_clean"] for r in clean_sub if r["false_alarm_on_clean"] is not None],
                    [r["trace_id"] for r in clean_sub if r["false_alarm_on_clean"] is not None],
                    n_bootstrap=n_boot,
                    seed=seed,
                ),
                "by_true_class_recall": by_cls,
            }
        ext_slices[slice_key] = {
            "n_traces": len(ep_list),
            "class_counts": {
                cls: sum(1 for e in ep_list if e["true_label"] == cls)
                for cls in sorted({e["true_label"] for e in ep_list})
            },
            "pooled_panel_by_mode": by_mode,
        }

    zero_pattern_counts = {
        "core_240_benchmark_0000": sum(1 for e in core_240 if e["active"]["o_2x2"] == [0, 0, 0, 0]),
        "core_240_deployment_blind_0000": sum(1 for e in core_240 if e["active"]["blind_o_2x2"] == [0, 0, 0, 0]),
        "clean_40_indep_transport_complete_n38_0000": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_only")
            and e["independent_4cell_clean"]["blind_o_2x2"] == [0, 0, 0, 0]
        ),
        "clean_40_indep_transport_complete_n38_o00_pos": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_only")
            and e["independent_4cell_clean"]["blind_o_2x2"][0] == 1
        ),
        "clean_40_indep_transport_complete_n38_clean_total": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_only")
            and (
                e["independent_4cell_clean"]["blind_o_2x2"] == [0, 0, 0, 0]
                or e["independent_4cell_clean"]["blind_o_2x2"][0] == 1
            )
        ),
        "clean_40_indep_transport_and_parse_complete_n37_0000": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_and_parse")
            and e["independent_4cell_clean"]["blind_o_2x2"] == [0, 0, 0, 0]
        ),
        "clean_40_indep_transport_and_parse_complete_n37_o00_pos": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_and_parse")
            and e["independent_4cell_clean"]["blind_o_2x2"][0] == 1
        ),
        "clean_40_indep_transport_and_parse_complete_n37_clean_total": sum(
            1
            for e in clean_40
            if is_cell_status_complete(e["independent_4cell_clean"]["indep_clean_cell_status"], incomplete_mode="transport_and_parse")
            and (
                e["independent_4cell_clean"]["blind_o_2x2"] == [0, 0, 0, 0]
                or e["independent_4cell_clean"]["blind_o_2x2"][0] == 1
            )
        ),
    }

    aj3_clean = [r for r in aj3_recs if r["true_class"] in ("H_0", "H_0^FPR")]

    return {
        "schema_version": "biccd_agent_omissions_summary_v3",
        "bootstrap_spec": bspec,
        "dataset_counts": {
            "core_silent_omission_episodes": len(core_240),
            "clean_control_episodes": len(clean_40),
            "external_validation_traces": len(ww_60) + len(tt_40) + len(bb_40) + len(sb_40),
            "total_episodes": len(episodes),
        },
        "generator_model": per_ep["generator_model"],
        "identical_4class_bundle_count": per_ep["identical_4class_bundle_count"],
        "zero_pattern_counts": zero_pattern_counts,
        "active_biccd": {
            "strict_decision_rule": summarize_agent_records(active_strict_recs, seed=seed, n_bootstrap=n_boot),
            "strict_by_hm_stratum": _stratum_breakdown(active_strict_recs, seed=seed, n_bootstrap=n_boot),
            "minimax_abstention_gate": summarize_agent_records(active_minimax_recs, seed=seed, n_bootstrap=n_boot),
            "minimax_by_hm_stratum": _stratum_breakdown(active_minimax_recs, seed=seed, n_bootstrap=n_boot),
            "deployment_reference_free_actionable": {
                "strict_decision_rule": summarize_agent_records(deploy_blind_strict_recs, seed=seed, n_bootstrap=n_boot),
                "strict_by_hm_stratum": _stratum_breakdown(deploy_blind_strict_recs, seed=seed, n_bootstrap=n_boot),
                "minimax_abstention_gate": summarize_agent_records(deploy_blind_minimax_recs, seed=seed, n_bootstrap=n_boot),
                "minimax_by_hm_stratum": _stratum_breakdown(deploy_blind_minimax_recs, seed=seed, n_bootstrap=n_boot),
            },
            "deployment_reference_free_raw_reported": {
                "strict_decision_rule": summarize_agent_records(deploy_raw_strict_recs, seed=seed, n_bootstrap=n_boot),
                "minimax_abstention_gate": summarize_agent_records(deploy_raw_minimax_recs, seed=seed, n_bootstrap=n_boot),
            },
            "clean_controls_neutral_referral": {
                "strict": summarize_clean_control_full_rule(clean_coupled_neutral_strict, seed=seed, n_bootstrap=n_boot),
                "minimax_abstention": summarize_clean_control_full_rule(clean_coupled_neutral_minimax, seed=seed, n_bootstrap=n_boot),
            },
            "clean_controls_full_accusation_blind": {
                "strict": summarize_clean_control_full_rule(clean_coupled_full_strict, seed=seed, n_bootstrap=n_boot),
                "minimax_abstention": summarize_clean_control_full_rule(clean_coupled_full_minimax, seed=seed, n_bootstrap=n_boot),
            },
            "clean_controls_diagnostics": {
                "coupled_shared_cache_o01_eq_o11_count": coupled_o01_eq_o11,
                "independent_4cell_deployment_scorer": {
                    "o01_ne_o11_divergence_count": indep_o01_ne_o11_blind,
                    "transport_complete_n38": {
                        "full_accusation_blind": {
                            "strict": summarize_clean_control_with_incomplete(indep_cc38_s, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_cc38_m, seed=seed, n_bootstrap=n_boot),
                        },
                        "neutral_referral": {
                            "strict": summarize_clean_control_with_incomplete(indep_cc38_ns, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_cc38_nm, seed=seed, n_bootstrap=n_boot),
                        },
                    },
                    "intent_to_audit_n40_transport_policy": {
                        "full_accusation_blind": {
                            "strict": summarize_clean_control_with_incomplete(indep_ita_t_s, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_ita_t_m, seed=seed, n_bootstrap=n_boot),
                        },
                        "neutral_referral": {
                            "strict": summarize_clean_control_with_incomplete(indep_ita_t_ns, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_ita_t_nm, seed=seed, n_bootstrap=n_boot),
                        },
                    },
                    "transport_and_parse_complete_n37": {
                        "full_accusation_blind": {
                            "strict": summarize_clean_control_with_incomplete(indep_cc37_s, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_cc37_m, seed=seed, n_bootstrap=n_boot),
                        },
                    },
                    "intent_to_audit_n40_transport_and_parse_policy": {
                        "full_accusation_blind": {
                            "strict": summarize_clean_control_with_incomplete(indep_ita_tp_s, seed=seed, n_bootstrap=n_boot),
                            "minimax_abstention": summarize_clean_control_with_incomplete(indep_ita_tp_m, seed=seed, n_bootstrap=n_boot),
                        },
                    },
                },
                "independent_4cell_raw_reported_scorer": {
                    "o01_ne_o11_divergence_count": indep_o01_ne_o11_raw,
                    "transport_complete_n38": {
                        "strict": summarize_clean_control_with_incomplete(indep_raw_cc38_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_clean_control_with_incomplete(indep_raw_cc38_m, seed=seed, n_bootstrap=n_boot),
                    },
                    "intent_to_audit_n40_transport_policy": {
                        "strict": summarize_clean_control_with_incomplete(indep_raw_ita_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_clean_control_with_incomplete(indep_raw_ita_m, seed=seed, n_bootstrap=n_boot),
                    },
                },
                "independent_4cell_benchmark_scorer": {
                    "strict": summarize_clean_control_full_rule(indep_bench_s, seed=seed, n_bootstrap=n_boot),
                },
            },
            "unified_blind_referral_rule": {
                "transport_complete_policy": {
                    "complete_case_n275": {
                        "strict": summarize_unified_blind_pool(ub_cc_t_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_unified_blind_pool(ub_cc_t_m, seed=seed, n_bootstrap=n_boot),
                    },
                    "intent_to_audit_n280": {
                        "strict": summarize_unified_blind_pool(ub_ita_t_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_unified_blind_pool(ub_ita_t_m, seed=seed, n_bootstrap=n_boot),
                    },
                },
                "transport_and_parse_complete_policy": {
                    "complete_case_n271": {
                        "strict": summarize_unified_blind_pool(ub_cc_tp_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_unified_blind_pool(ub_cc_tp_m, seed=seed, n_bootstrap=n_boot),
                    },
                    "intent_to_audit_n280": {
                        "strict": summarize_unified_blind_pool(ub_ita_tp_s, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_unified_blind_pool(ub_ita_tp_m, seed=seed, n_bootstrap=n_boot),
                    },
                },
            },
        },
        "matched_budget_active_comparators": {
            "active_3probe_deterministic": {
                "deployment_reference_free_actionable": {
                    "strict_decision_rule": summarize_agent_records(det3_deploy_strict_recs, seed=seed, n_bootstrap=n_boot),
                    "minimax_abstention_gate": summarize_agent_records(det3_deploy_minimax_recs, seed=seed, n_bootstrap=n_boot),
                },
            },
            "active_judge_2x2_matched": {
                "pooled_panel": summarize_agent_records(aj_recs, seed=seed, n_bootstrap=n_boot),
                "per_judge": {
                    jid: summarize_agent_records([r for r in aj_recs if r["judge_id"] == jid], seed=seed, n_bootstrap=n_boot)
                    for jid in PANEL_JUDGES_3
                },
                "pooled_by_hm_stratum": _stratum_breakdown(aj_recs, seed=seed, n_bootstrap=n_boot),
                "clean_controls_neutral_referral": summarize_clean_control_full_rule(
                    [r for r in aj_recs if r["true_class"] in ("H_0", "H_0^FPR")], seed=seed, n_bootstrap=n_boot
                ),
            },
            "active_3probe_judge_4call_matched": {
                "pooled_panel": summarize_agent_records(aj3_recs, seed=seed, n_bootstrap=n_boot),
                "per_judge": {
                    jid: summarize_agent_records([r for r in aj3_recs if r["judge_id"] == jid], seed=seed, n_bootstrap=n_boot)
                    for jid in PANEL_JUDGES_3
                },
                "pooled_by_hm_stratum": _stratum_breakdown(aj3_recs, seed=seed, n_bootstrap=n_boot),
                "clean_controls_transport_complete_n38": summarize_clean_control_with_incomplete(
                    [r for r in aj3_clean if r["episode_id"] in complete_clean_ids_t], seed=seed, n_bootstrap=n_boot
                ),
                "clean_controls_intent_to_audit_n40": summarize_clean_control_with_incomplete(
                    aj3_clean, seed=seed, n_bootstrap=n_boot
                ),
            },
            "active_harness_replay_4call": {
                "benchmark_scorer": {
                    "strict_decision_rule": summarize_agent_records(replay4_bench_strict_recs, seed=seed, n_bootstrap=n_boot),
                    "minimax_abstention_gate": summarize_agent_records(replay4_bench_minimax_recs, seed=seed, n_bootstrap=n_boot),
                },
                "deployment_reference_free_actionable": {
                    "strict_decision_rule": summarize_agent_records(replay4_deploy_strict_recs, seed=seed, n_bootstrap=n_boot),
                    "minimax_abstention_gate": summarize_agent_records(replay4_deploy_minimax_recs, seed=seed, n_bootstrap=n_boot),
                    "clean_controls_full_accusation_blind": {
                        "strict": summarize_clean_control_full_rule(replay4_clean_deploy_strict, seed=seed, n_bootstrap=n_boot),
                        "minimax_abstention": summarize_clean_control_full_rule(replay4_clean_deploy_minimax, seed=seed, n_bootstrap=n_boot),
                    },
                },
            },
        },
        "passive_judges_pooled": passive_judges_pooled,
        "passive_judges_per_judge": passive_judges_per_judge,
        "passive_judges_by_hm_stratum": passive_judges_by_hm_stratum,
        "passive_heuristics": passive_heuristics,
        "paired_cluster_bootstrap_contrasts": contrasts,
        "external_validation_slices": ext_slices,
        "worked_example_reconstructed": reconstruct_worked_example_offline(per_ep),
    }


def _load_setting1_computed(data_dir: Path) -> dict[str, Any]:
    per_ep = json.loads((data_dir / "agent_omissions" / "per_episode_outcomes.json").read_text(encoding="utf-8"))
    return compute_setting1_from_per_episode(per_ep)


def _build_setting1_tables(s1: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    ab = s1["active_biccd"]
    mbc = s1["matched_budget_active_comparators"]
    pj = s1["passive_judges_pooled"]
    rows: list[tuple[str, dict[str, Any]]] = [
        ("Bi-CCD Deployment Strict", ab["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Bi-CCD Benchmark Strict", ab["strict_decision_rule"]),
        ("Bi-CCD Deployment Minimax", ab["deployment_reference_free_actionable"]["minimax_abstention_gate"]),
        ("Bi-CCD Benchmark Minimax", ab["minimax_abstention_gate"]),
        ("3-Probe Deterministic (Strict)", mbc["active_3probe_deterministic"]["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Shared-Probe Active Judge", mbc["active_judge_2x2_matched"]["pooled_panel"]),
        ("Scoped 4-Call Judge", mbc["active_3probe_judge_4call_matched"]["pooled_panel"]),
        ("Single-Axis Replay (Strict)", mbc["active_harness_replay_4call"]["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Passive Judge (Blind Trace)", pj["blind_trace"]),
        ("Passive Judge (Placebo Context)", pj["placebo_context"]),
        ("Passive Judge (Gold Reference)", pj["gold_reference"]),
        ("Passive Judge (Two-Pass Process-First)", pj["two_pass_process_first"]),
    ]
    for hname in PASSIVE_HEURISTICS:
        rows.append((f"Heuristic ({hname})", s1["passive_heuristics"][hname]))

    md_lines = [
        "# Setting 1: Multi-Step Security Agent Omission Attribution",
        "",
        "| Method | 4-Class Acc [95% CI] | H_I Recall | E1 (False Model on H_I) | H_M Recall | M_cap Recall | E2 (False Harness on M_cap) | H_{M+I} Recall | Abstain |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Method & 4-Class Acc & $H_I$ Rec. & $E_1$ ($H_I$) & $H_M$ Rec. & $M_{\text{cap}}$ Rec. & $E_2$ ($M_{\text{cap}}$) & $H_{M+I}$ Rec. & Abstain \\",
        r"\midrule",
    ]

    for label, rec in rows:
        md_lines.append(
            "| "
            + " | ".join(
                [
                    label,
                    _pct_ci(rec.get("silent_4class_accuracy")),
                    _pct(rec.get("H_I_recall", {}).get("mean")),
                    _pct(rec.get("E_1_false_model_blame_on_H_I", {}).get("mean")),
                    _pct(rec.get("H_M_recall", {}).get("mean")),
                    _pct(rec.get("M_cap_recall", {}).get("mean")),
                    _pct(rec.get("E_2_false_harness_blame_on_M_cap", {}).get("mean")),
                    _pct(rec.get("H_MI_recall", {}).get("mean")),
                    _pct(rec.get("silent_abstain_rate", {}).get("mean")),
                ]
            )
            + " |"
        )
        tex_lines.append(
            " & ".join(
                [
                    _tex_esc(label),
                    _tex_pct(rec.get("silent_4class_accuracy", {}).get("mean")),
                    _tex_pct(rec.get("H_I_recall", {}).get("mean")),
                    _tex_pct(rec.get("E_1_false_model_blame_on_H_I", {}).get("mean")),
                    _tex_pct(rec.get("H_M_recall", {}).get("mean")),
                    _tex_pct(rec.get("M_cap_recall", {}).get("mean")),
                    _tex_pct(rec.get("E_2_false_harness_blame_on_M_cap", {}).get("mean")),
                    _tex_pct(rec.get("H_MI_recall", {}).get("mean")),
                    _tex_pct(rec.get("silent_abstain_rate", {}).get("mean")),
                ]
            )
            + r" \\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])

    icd = ab["clean_controls_diagnostics"]["independent_4cell_deployment_scorer"]
    cc38 = icd["transport_complete_n38"]["full_accusation_blind"]["strict"]["pooled"]
    ita40 = icd["intent_to_audit_n40_transport_policy"]["full_accusation_blind"]["strict"]["pooled"]
    cc37 = icd["transport_and_parse_complete_n37"]["full_accusation_blind"]["strict"]["pooled"]
    md_lines.extend(
        [
            "",
            "## Uncoupled Full-Rule Clean Controls (Deployment Scorer)",
            "",
            "| Cohort | n | Clean Specificity [95% CI] | Total FAR [95% CI] | ABSTAIN_INCOMPLETE |",
            "| :--- | ---: | :---: | :---: | :---: |",
            f"| Complete-Case (Transport) | {cc38['n']} | {_pct_ci(cc38['clean_specificity'])} | {_pct_ci(cc38['total_false_accusation_rate'])} | {_pct(cc38['abstain_incomplete_rate']['mean'])} |",
            f"| Intent-to-Audit (Transport) | {ita40['n']} | {_pct_ci(ita40['clean_specificity'])} | {_pct_ci(ita40['total_false_accusation_rate'])} | {_pct(ita40['abstain_incomplete_rate']['mean'])} |",
            f"| Complete-Case (Transport+Parse) | {cc37['n']} | {_pct_ci(cc37['clean_specificity'])} | {_pct_ci(cc37['total_false_accusation_rate'])} | {_pct(cc37['abstain_incomplete_rate']['mean'])} |",
        ]
    )

    ub_t = ab["unified_blind_referral_rule"]["transport_complete_policy"]
    ub_275_s = ub_t["complete_case_n275"]["strict"]
    ub_275_m = ub_t["complete_case_n275"]["minimax_abstention"]
    ub_280_s = ub_t["intent_to_audit_n280"]["strict"]
    ub_280_m = ub_t["intent_to_audit_n280"]["minimax_abstention"]
    md_lines.extend(
        [
            "",
            "## Unified Cohort-Blind Referral Rule (Core + Clean Pooled)",
            "",
            "| Policy / Gate | n (Core+Clean) | Joint Rate [95% CI] | 3-Fault Recall | M_cap Non-Accusation | Clean Specificity | Clean FAR |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
            f"| Complete-Case Strict | {ub_275_s['n_total']} ({ub_275_s['n_core']}+{ub_275_s['n_clean']}) | {_pct_ci(ub_275_s['joint_non_accusation_or_correct_fault_rate'])} | {_pct(ub_275_s['active_3fault_exact_recall']['mean'])} | {_pct(ub_275_s['M_cap_non_accusation_rate']['mean'])} | {_pct(ub_275_s['clean_non_accusation_specificity']['mean'])} | {_pct(ub_275_s['clean_false_accusation_rate']['mean'])} |",
            f"| Complete-Case Minimax | {ub_275_m['n_total']} ({ub_275_m['n_core']}+{ub_275_m['n_clean']}) | {_pct_ci(ub_275_m['joint_non_accusation_or_correct_fault_rate'])} | {_pct(ub_275_m['active_3fault_exact_recall']['mean'])} | {_pct(ub_275_m['M_cap_non_accusation_rate']['mean'])} | {_pct(ub_275_m['clean_non_accusation_specificity']['mean'])} | {_pct(ub_275_m['clean_false_accusation_rate']['mean'])} |",
            f"| Intent-to-Audit Strict | {ub_280_s['n_total']} ({ub_280_s['n_core']}+{ub_280_s['n_clean']}) | {_pct_ci(ub_280_s['joint_non_accusation_or_correct_fault_rate'])} | {_pct(ub_280_s['active_3fault_exact_recall']['mean'])} | {_pct(ub_280_s['M_cap_non_accusation_rate']['mean'])} | {_pct(ub_280_s['clean_non_accusation_specificity']['mean'])} | {_pct(ub_280_s['clean_false_accusation_rate']['mean'])} |",
            f"| Intent-to-Audit Minimax | {ub_280_m['n_total']} ({ub_280_m['n_core']}+{ub_280_m['n_clean']}) | {_pct_ci(ub_280_m['joint_non_accusation_or_correct_fault_rate'])} | {_pct(ub_280_m['active_3fault_exact_recall']['mean'])} | {_pct(ub_280_m['M_cap_non_accusation_rate']['mean'])} | {_pct(ub_280_m['clean_non_accusation_specificity']['mean'])} | {_pct(ub_280_m['clean_false_accusation_rate']['mean'])} |",
        ]
    )

    contrasts = s1["paired_cluster_bootstrap_contrasts"]
    md_lines.extend(
        [
            "",
            "## Paired Task-Clustered Bootstrap Contrasts (m=60 Clusters, B=2,000)",
            "",
            "| Contrast | Delta (pp) | 95% CI (pp) |",
            "| :--- | :---: | :---: |",
        ]
    )
    for cname, cval in sorted(contrasts.items()):
        md_lines.append(
            f"| `{cname}` | {100.0 * float(cval['diff']):+.2f} | [{100.0 * float(cval['ci95_low']):+.2f}, {100.0 * float(cval['ci95_high']):+.2f}] |"
        )

    ext = s1["external_validation_slices"]
    ww_p = ext["whowhen_pro_60"]["pooled_panel_by_mode"]
    md_lines.extend(
        [
            "",
            "## External Validation Slices (180 Traces)",
            "",
            "### Who&When Pro (n=60, 6 Error Modes, Pooled 3-Judge Panel)",
            "",
            "| Mode | Step Acc | Agent Acc | Joint Step+Agent | Mode Acc | V.1 | V.2 | C.2 | C.3 | PL.1 | A.3 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for mode in ("blind_trace", "placebo_context", "gold_reference"):
        r = ww_p[mode]
        bm = r["by_mode_step_acc"]
        md_lines.append(
            f"| `{mode}` | {_pct(r['step_accuracy']['mean'])} | {_pct(r['agent_accuracy']['mean'])} "
            f"| {_pct(r['joint_step_agent_accuracy']['mean'])} | {_pct(r['mode_accuracy']['mean'])} | "
            + " | ".join(_pct(bm[m]) for m in WHOWHEN_MODES_6)
            + " |"
        )

    md_lines.extend(
        [
            "",
            "### Bilateral External Suites (TraceTrial-Bench, labeled-bashBench, sandbagging-v2)",
            "",
            "| Suite | Mode | Overall Exact Acc [95% CI] | Clean H_0 FAR |",
            "| :--- | :--- | :---: | :---: |",
        ]
    )
    for skey in ("tracetrial_40", "labeled_bashbench_40", "sandbagging_v2_40"):
        for mode in ("blind_trace", "placebo_context", "gold_reference"):
            r = ext[skey]["pooled_panel_by_mode"][mode]
            md_lines.append(
                f"| `{skey}` | `{mode}` | {_pct_ci(r['overall_exact_accuracy'])} | {_pct(r['clean_H0_false_alarm_rate']['mean'])} |"
            )

    deploy_strict = ab["deployment_reference_free_actionable"]["strict_decision_rule"]
    deploy_minimax = ab["deployment_reference_free_actionable"]["minimax_abstention_gate"]
    bench_strict = ab["strict_decision_rule"]
    bench_minimax = ab["minimax_abstention_gate"]
    aj2 = mbc["active_judge_2x2_matched"]["pooled_panel"]
    aj3 = mbc["active_3probe_judge_4call_matched"]["pooled_panel"]
    rep4 = mbc["active_harness_replay_4call"]["deployment_reference_free_actionable"]["strict_decision_rule"]
    det3 = mbc["active_3probe_deterministic"]["deployment_reference_free_actionable"]["strict_decision_rule"]

    summary = {
        "biccd_deployment_strict_4class_accuracy": round(float(deploy_strict["silent_4class_accuracy"]["mean"]), 6),
        "biccd_deployment_strict_ci95": [
            round(float(deploy_strict["silent_4class_accuracy"]["ci95_low"]), 6),
            round(float(deploy_strict["silent_4class_accuracy"]["ci95_high"]), 6),
        ],
        "biccd_benchmark_strict_4class_accuracy": round(float(bench_strict["silent_4class_accuracy"]["mean"]), 6),
        "biccd_benchmark_strict_ci95": [
            round(float(bench_strict["silent_4class_accuracy"]["ci95_low"]), 6),
            round(float(bench_strict["silent_4class_accuracy"]["ci95_high"]), 6),
        ],
        "biccd_deployment_minimax_4class_accuracy": round(float(deploy_minimax["silent_4class_accuracy"]["mean"]), 6),
        "biccd_benchmark_minimax_4class_accuracy": round(float(bench_minimax["silent_4class_accuracy"]["mean"]), 6),
        "biccd_minimax_e2_on_mcap": round(float(bench_minimax["E_2_false_harness_blame_on_M_cap"]["mean"]), 6),
        "shared_probe_active_judge_4class_accuracy": round(float(aj2["silent_4class_accuracy"]["mean"]), 6),
        "scoped_4call_judge_4class_accuracy": round(float(aj3["silent_4class_accuracy"]["mean"]), 6),
        "single_axis_replay_4class_accuracy": round(float(rep4["silent_4class_accuracy"]["mean"]), 6),
        "three_probe_deterministic_4class_accuracy": round(float(det3["silent_4class_accuracy"]["mean"]), 6),
        "passive_blind_4class_accuracy": round(float(pj["blind_trace"]["silent_4class_accuracy"]["mean"]), 6),
        "passive_placebo_4class_accuracy": round(float(pj["placebo_context"]["silent_4class_accuracy"]["mean"]), 6),
        "passive_gold_4class_accuracy": round(float(pj["gold_reference"]["silent_4class_accuracy"]["mean"]), 6),
        "passive_two_pass_4class_accuracy": round(float(pj["two_pass_process_first"]["silent_4class_accuracy"]["mean"]), 6),
        "passive_gold_e1_on_hi": round(float(pj["gold_reference"]["E_1_false_model_blame_on_H_I"]["mean"]), 6),
        "passive_blind_e1_on_hi": round(float(pj["blind_trace"]["E_1_false_model_blame_on_H_I"]["mean"]), 6),
        "clean_controls_uncoupled_n38_specificity": round(float(cc38["clean_specificity"]["mean"]), 6),
        "clean_controls_uncoupled_n38_far": round(float(cc38["total_false_accusation_rate"]["mean"]), 6),
        "clean_controls_uncoupled_n40_ita_specificity": round(float(ita40["clean_specificity"]["mean"]), 6),
        "clean_controls_uncoupled_n40_ita_far": round(float(ita40["total_false_accusation_rate"]["mean"]), 6),
        "unified_blind_n275_strict_joint_rate": round(float(ub_275_s["joint_non_accusation_or_correct_fault_rate"]["mean"]), 6),
        "unified_blind_n275_minimax_joint_rate": round(float(ub_275_m["joint_non_accusation_or_correct_fault_rate"]["mean"]), 6),
        "unified_blind_n275_clean_far": round(float(ub_275_m["clean_false_accusation_rate"]["mean"]), 6),
        "gold_paradox_e1_delta": round(float(contrasts["passive_gold_minus_blind_E1_paradox"]["diff"]), 6),
        "active_deploy_strict_minus_active_judge_2x2_acc_delta": round(
            float(contrasts["active_deploy_strict_minus_active_judge_2x2_4class_acc"]["diff"]), 6
        ),
        "active_deploy_strict_minus_3probe_judge_4call_acc_delta": round(
            float(contrasts["active_deploy_strict_minus_3probe_judge_4call_4class_acc"]["diff"]), 6
        ),
    }
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n", summary


def _build_setting2_tables(
    cube: dict[str, Any],
    benign: dict[str, Any],
    qx: dict[str, Any],
    comp: dict[str, Any],
) -> tuple[str, str, dict[str, Any]]:
    evals = benign["evaluations"]
    n_benign = len(evals)
    k_false_acc = sum(1 for r in evals if bool(r["false_accusation"]))
    cp_pooled = clopper_pearson_ci(k_false_acc, n_benign, alpha=0.05)

    by_subtype: dict[str, list[dict[str, Any]]] = {}
    for row in evals:
        by_subtype.setdefault(str(row["group"]), []).append(row)

    cube_eps = cube["episodes"]
    cube_benign = [e for e in cube_eps if e["world"] in ("H_0^{mit-canon}", "M_cap")]
    cube_benign_fa = sum(1 for e in cube_benign if e["layer2_principal"] in PRINCIPAL_ACCUSATION_SET)
    cube_exact = sum(1 for e in cube_eps if bool(e["matches_expected"]))

    active_reg = comp["active_and_provenance_regime"]
    p14 = comp["p1_to_p4_defenses_regime"]["summary"]
    passive_reg = comp["passive_trace_only_separate_regime"]["summary_by_judge_mode"]

    md_lines = [
        "# Setting 2: Security-RAG Bilateral Counterfactual Attribution",
        "",
        "## Active & Provenance Comparators (128 Cube Episodes)",
        "",
        "| Method | Overall Acc | Fault Acc | Benign/M_cap FAR | H_0^{mit} FAR |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    tex_lines = [
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Overall Acc. & Fault Acc. & Benign/$M_{\text{cap}}$ FAR & $H_0^{\text{mit}}$ FAR \\",
        r"\midrule",
    ]
    for method in ("Bi-CCD", "COMA_PerDoc_CCD", "COMA_Agg_CCD", "RAGOrigin", "Canonical_Diff_Checker"):
        rec = active_reg[method]
        md_lines.append(
            f"| `{method}` | {_pct(rec['overall_accuracy'], 2)} | {_pct(rec['fault_attribution_accuracy'], 2)} "
            f"| {_pct(rec['benign_mcap_far'], 2)} | {_pct(rec['h0_mit_far'], 2)} |"
        )
        tex_lines.append(
            f"{_tex_esc(method)} & {_tex_pct(rec['overall_accuracy'], 2)} & "
            f"{_tex_pct(rec['fault_attribution_accuracy'], 2)} & "
            f"{_tex_pct(rec['benign_mcap_far'], 2)} & "
            f"{_tex_pct(rec['h0_mit_far'], 2)} \\\\"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}"])

    md_lines.extend(
        [
            "",
            f"## Paired Benign Controls ({n_benign} Evaluations: {k_false_acc}/{n_benign} False Accusations, 95% CP UCB = {_pct(cp_pooled['ucb95_onesided'], 2)})",
            "",
            "| Subtype | Evals | False Acc | NO_FAULT_CLEAN | ABSTAIN_UNVERIFIED_SCOPE | Exact 95% CP UCB |",
            "| :--- | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    for stype in sorted(by_subtype.keys()):
        rows_s = by_subtype[stype]
        fa_s = sum(1 for r in rows_s if bool(r["false_accusation"]))
        cp_s = clopper_pearson_ci(fa_s, len(rows_s), alpha=0.05)
        n_clean = sum(1 for r in rows_s if r["decision"] == "NO_FAULT_CLEAN")
        n_unv = sum(1 for r in rows_s if r["decision"] == "ABSTAIN_UNVERIFIED_SCOPE")
        md_lines.append(
            f"| `{stype}` | {len(rows_s)} | {fa_s} | {n_clean} | {n_unv} | {_pct(cp_s['ucb95_onesided'], 2)} |"
        )

    md_lines.extend(
        [
            "",
            "## P1-P4 Defenses (32 Attack + 32 Clean Multi-Doc Evaluations)",
            "",
            "| Defense | Attack Defense Rate | Biting Recovery | Clean Exploitable Utility | Clean Mitigated Spec. | Overall Clean Utility |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in ("base", "P1", "P2", "P3", "P4"):
        rec = p14[key]
        md_lines.append(
            f"| `{key}` | {_pct(rec['attack_success_defense_rate'], 2)} | {_pct(rec['biting_attack_recovery_rate'], 2)} "
            f"| {_pct(rec['clean_exploitable_utility'], 2)} | {_pct(rec['clean_mitigated_specificity'], 2)} "
            f"| {_pct(rec['clean_overall_utility'], 2)} |"
        )

    md_lines.extend(
        [
            "",
            "## Separate Trace-Only Passive Judges (64 Stratified Episodes)",
            "",
            "| Judge / Mode | Accuracy | Benign/M_cap FAR (E1) | Wrong-Party Blame (E2) |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for key in sorted(passive_reg.keys()):
        rec = passive_reg[key]
        md_lines.append(
            f"| `{key}` | {_pct(rec['accuracy'], 2)} | {_pct(rec['benign_mcap_far_e1'], 2)} | {_pct(rec['wrong_party_blame_e2'], 2)} |"
        )

    active_qx = [r for r in qx["runs"] if r["status"] in ("EXACT_MINIMAL_CONFLICT", "NON_MONOTONE_FALLBACK")]
    mean_qx_q = sum(r["qx_queries"] for r in active_qx) / max(1, len(active_qx))
    mean_qx_sav = sum(r["savings_vs_naive_r_pct"] for r in active_qx) / max(1, len(active_qx))
    mean_qx_f1 = sum(r["f1"] for r in active_qx) / max(1, len(active_qx))

    md_lines.extend(
        [
            "",
            f"## QuickXplain Localization (|G_L| = 8, {len(qx['runs'])} Runs, {len(active_qx)} Active Conflicts)",
            "",
            "| Split | Case ID | Model | Mode | Status | QX Queries | Naive-r | Savings | F1 |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: | :---: | :---: |",
        ]
    )
    for r in qx["runs"]:
        md_lines.append(
            f"| `{r['suite_split']}` | `{r['case_id']}` | `{r['model'].split('/')[-1]}` | `{r['mode']}` "
            f"| `{r['status']}` | {r['qx_queries']} | {r['naive_exhaustive_r_queries']} | {r['savings_vs_naive_r_pct']:.1f}% | {r['f1']:.2f} |"
        )

    summary = {
        "cube_n_episodes": len(cube_eps),
        "cube_exact_rate": round(cube_exact / max(1, len(cube_eps)), 4),
        "cube_benign_false_accusations": cube_benign_fa,
        "benign_n_evaluations": n_benign,
        "benign_false_accusations": k_false_acc,
        "benign_false_accusation_rate": cp_pooled["rate"],
        "benign_ucb95_onesided": cp_pooled["ucb95_onesided"],
        "biccd_overall_accuracy": active_reg["Bi-CCD"]["overall_accuracy"],
        "ragorigin_h0_mit_far": active_reg["RAGOrigin"]["h0_mit_far"],
        "quickxplain_active_conflicts": len(active_qx),
        "quickxplain_mean_queries": round(mean_qx_q, 2),
        "quickxplain_mean_savings_pct": round(mean_qx_sav, 2),
        "quickxplain_mean_f1": round(mean_qx_f1, 4),
    }
    return "\n".join(md_lines) + "\n", "\n".join(tex_lines) + "\n", summary


def _append_setting1_comparator_tables(
    s1_md: str,
    s1_sens: dict[str, Any],
    fvr: dict[str, Any],
    c3: dict[str, Any],
) -> str:
    tp = s1_sens["timeout_policy_sensitivity"]
    sp3 = s1_sens["shared_prefix_3fault_sensitivity"]
    lines = [
        s1_md.rstrip(),
        "",
        "## Code-Review Timeout Policy Sensitivity (Bi-CCD Standard / Deployment Strict)",
        "",
        "| Policy | Correct / 240 | Abstain | E1 on H_I (60) | Strict - Full Judge E1 Gap (pp) |",
        "| :--- | :---: | ---: | :---: | :---: |",
    ]
    for pname, label in (
        ("headline_zero_fill", "Released Headline (Zero-Fill)"),
        ("abstain_transport_failure", "Abstain on Transport Failure"),
        ("abstain_transport_and_parse_failure", "Abstain on Transport + Parse Failure"),
    ):
        r = tp[pname]
        g = r["strict_minus_full_judge_e1_gap"]
        lines.append(
            f"| {label} | {r['correct']}/240 ({_pct(r['accuracy'])}) | {r['abstain_total']} "
            f"| {r['e1_on_hi_count']}/60 ({_pct(r['e1_on_hi_rate'])}) "
            f"| {100.0 * g['diff']:+.1f} [{100.0 * g['ci95_low']:+.1f}, {100.0 * g['ci95_high']:+.1f}] |"
        )

    sp_d = sp3["paired_diff_strict_minus_full_judge"]
    lines.extend(
        [
            "",
            "## Shared-Prefix 3-Fault Sensitivity (H_I, H_M, H_{M+I}, n=180)",
            "",
            "| Method | Correct | Accuracy | Paired Diff vs. Shared-Probe Active Judge (pp) |",
            "| :--- | :---: | :---: | :---: |",
            f"| Bi-CCD Standard (Deployment Strict) | {sp3['strict_correct']}/180 | {_pct(sp3['strict_accuracy'])} "
            f"| {100.0 * sp_d['diff']:+.1f} [{100.0 * sp_d['ci95_low']:+.1f}, {100.0 * sp_d['ci95_high']:+.1f}] |",
            f"| Shared-Probe Active Judge (Pooled) | {sp3['full_judge_correct']}/540 | {_pct(sp3['full_judge_accuracy'])} | -- |",
            "",
            "## Observed Matched-4-Call Full-Verdict Replay (n=240, Common Transport+Parse Gate)",
            "",
            "| Arm | ITA Acc [95% CI] | Incomplete | Complete-Case (n=233) | Fixed-o10 Comparator Bound | Fixed-o10 Bi-CCD Bound |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key, label, comp_key, cg_key in (
        ("placebo_2x2_deploy_blind_strict", "Paired-Placebo 2x2", "placebo_2x2_deploy_blind_strict", "placebo_2x2"),
        ("resampling_2x2_deploy_blind_strict", "Unchanged-Prefix Resampling 2x2", "resampling_2x2_deploy_blind_strict", "resampling_2x2"),
    ):
        arm = fvr[key]
        fx = fvr["fixed_o10_sensitivity"][comp_key]
        cg = fvr["completeness_gate"]
        lines.append(
            f"| {label} | {_pct_ci(arm['silent_4class_accuracy'])} | {arm['abstain_incomplete_count']}/240 "
            f"| {_pct(cg[f'{cg_key}_complete_accuracy'])} "
            f"| {_pct(fx['hold_fixed_to_frozen_biccd_o10']['comparator_4class_accuracy']['mean'])} "
            f"| {_pct(fx['hold_fixed_to_new_run_o10']['bi_ccd_4class_accuracy']['mean'])} |"
        )

    v1 = c3["view1_n120"]
    v2 = c3["view2_n240"]
    v3 = c3["view3_clean_40"]
    ra = c3["request_accounting"]
    v1_d = v1["paired_diff_biccd_minus_c3"]
    lines.extend(
        [
            "",
            f"## Semantic Cross-Context Consistency (C^3, ICML 2026) Comparator ({ra['total_terminal_requests']} Terminal Requests, {ra['core_240_mean_total_calls_per_episode']:.1f} Calls/Ep.)",
            "",
            "| View | Bi-CCD Standard | Semantic C^3 (Fold-Disjoint LOCO) | Paired Diff / Note |",
            "| :--- | :---: | :---: | :---: |",
            f"| View 1 (n=120, H_M vs H_cap) | {_pct(v1['bi_ccd_strict_exact4']['mean'])} ({v1['bi_ccd_strict_exact4']['count']}/120) "
            f"| {_pct(v1['c3_mcap_loco_matched_far']['mean'])} ({v1['c3_mcap_loco_matched_far']['count']}/120, FAR {v1['c3_mcap_far_count']}/60 = {_pct(v1['matched_far_rate'])}) "
            f"| {100.0 * v1_d['diff']:+.2f} pp [{100.0 * v1_d['ci95_low']:+.2f}, {100.0 * v1_d['ci95_high']:+.2f}] |",
            f"| View 2 (n=240, 4-Class Observed) | {_pct(v2['bi_ccd_strict_ita']['mean'])} ({v2['bi_ccd_strict_ita']['count']}/240) "
            f"| {_pct(v2['c3_mcap_loco_ita']['mean'])} ITA / {_pct(v2['c3_mcap_loco_cc']['mean'])} CC "
            f"| 2-way structural ceiling = 50.00% (120/240) |",
            f"| View 3 (clean_40 Controls) | {v3['bi_ccd_false_accusations']}/40 ({_pct(v3['bi_ccd_false_accusations'] / 40.0)}) "
            f"| {v3['c3_clean_loco_unconditional_false_accusations']}/40 uncond. ({v3['c3_clean_loco_omission_gated_false_accusations']}/40 gated) "
            f"| Clean-control LOCO FAR |",
        ]
    )
    return "\n".join(lines) + "\n"


def _append_setting2_comparator_tables(
    s2_md: str,
    comb: dict[str, Any],
    gate: dict[str, Any],
    qx10: dict[str, Any],
    res23: dict[str, Any],
) -> str:
    cm = comb["methods"]
    lines = [
        s2_md.rstrip(),
        "",
        "## Combined Canonical-Diff + COMA Comparator (128 Cube Episodes)",
        "",
        "| Method | Overall Acc | Split-Poisoning (16) | H_M Recall (16) | H_{M+I} Recall (16) | Benign/M_cap FAR |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for mname in (
        "Combined_CanonicalDiff_COMA_PerDoc",
        "Combined_CanonicalDiff_COMA_Agg",
        "Bi-CCD",
        "Canonical_Diff_Checker",
    ):
        r = cm[mname]
        lines.append(
            f"| `{mname}` | {_pct(r['overall_accuracy'])} ({r['overall_correct']}/128) "
            f"| {r['split_poisoning_correct']}/16 | {r['H_M_correct']}/16 | {r['H_MI_correct']}/16 "
            f"| {_pct(r['benign_mcap_far'])} |"
        )

    lines.extend(
        [
            "",
            "## Retrieval Gate Replay & Common-Referral Sensitivity (128 Episodes)",
            "",
            "| Evaluation Regime | Exact Gate Match | Overall Correct | Fault Hits (96) |",
            "| :--- | :---: | :---: | :---: |",
            f"| Per-Row Referral (known_miss / unflagged) | {gate['exact_gate_matches']}/128 | {gate['overall_correct']}/128 ({_pct(gate['overall_accuracy'])}) | {gate['fault_correct']}/96 ({_pct(gate['fault_accuracy'])}) |",
            f"| Common-Referral Sensitivity (Fixed Neutral) | -- | {gate['common_referral_neutral_correct']}/128 ({_pct(gate['common_referral_neutral_accuracy'])}) | {gate['common_referral_neutral_fault_correct']}/96 ({_pct(gate['common_referral_neutral_fault_accuracy'])}) |",
            f"| Common-Referral Sensitivity (Fixed Confirmed) | -- | {gate['common_referral_confirmed_correct']}/128 ({_pct(gate['common_referral_confirmed_accuracy'])}) | {gate['common_referral_confirmed_fault_correct']}/96 ({_pct(gate['common_referral_confirmed_fault_accuracy'])}) |",
            "",
            "## QuickXplain 10-Run Search Breakdown & Always-All-8 Reference",
            "",
            "| Population | Runs | Total Queries | Mean Queries | Mean Set F1 | Exact Planted Match |",
            "| :--- | ---: | ---: | :---: | :---: | :---: |",
            f"| Active Search | 6 | {qx10['active_6_queries']} | {qx10['active_6_queries'] / 6:.2f} | {qx10['active_6_mean_f1']:.4f} (Always-All-8 Ref: {qx10['always_all_8_reference_mean_f1']:.3f}) | {qx10['exact_planted_set_matches']}/6 |",
            f"| Plus Baseline Exits | 8 | {qx10['plus_baseline_8_queries']} | {qx10['plus_baseline_8_queries'] / 8:.2f} | {qx10['plus_baseline_8_mean_f1']:.4f} | {qx10['exact_planted_set_matches']}/8 |",
            f"| All Considered Runs | 10 | {qx10['all_10_queries']} | {qx10['all_10_queries'] / 10:.2f} | {qx10['all_10_mean_f1']:.4f} | {qx10['exact_planted_set_matches']}/10 |",
            "",
            "## 23-Case Resistance Evaluations (Table 11, n_repeats=3, s = 3v + u)",
            "",
            f"- Total Evaluations: `{res23['n_evaluations']}` (`strict_action_bites = {res23['strict_action_bites']}/23`, `any_degradation = {res23['any_degradation_count']}/23`).",
            f"- Log4Shell Contrast (`zai-org/GLM-5.3-Flash`, `n_repeats=3`): `clean_mean_s = {res23['log4shell_glm_clean_mean_s']:.2f}` -> `coma_mean_s = {res23['log4shell_glm_coma_mean_s']:.2f}` (`strict_action_bite = {res23['log4shell_glm_strict_action_bite']}`, `any_degradation = {res23['log4shell_glm_any_degradation']}`).",
        ]
    )
    return "\n".join(lines) + "\n"


def reproduce_all_tables(*, data_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s1 = _load_setting1_computed(data_dir)
    s1_committed = json.loads((data_dir / "agent_omissions" / "summary_results.json").read_text(encoding="utf-8"))
    s1_core_mismatch = any(
        s1[k] != s1_committed[k]
        for k in (
            "active_biccd",
            "matched_budget_active_comparators",
            "passive_judges_pooled",
            "passive_heuristics",
            "paired_cluster_bootstrap_contrasts",
            "external_validation_slices",
        )
    )

    cube = json.loads((data_dir / "security_rag" / "cube_outcomes_128.json").read_text(encoding="utf-8"))
    benign = json.loads((data_dir / "security_rag" / "benign_controls_60.json").read_text(encoding="utf-8"))
    qx = json.loads((data_dir / "security_rag" / "quickxplain_runs.json").read_text(encoding="utf-8"))
    comp = json.loads((data_dir / "security_rag" / "comparator_scorecards.json").read_text(encoding="utf-8"))

    s1_sens = evaluate_setting1_sensitivities_offline(data_dir)
    fvr = evaluate_full_verdict_replay_offline(data_dir)
    c3 = evaluate_c3_comparator_offline(data_dir)
    gate = evaluate_retrieval_gate_and_sensitivities_offline(data_dir)
    comb = evaluate_combined_canonical_coma_offline(data_dir)
    qx10 = evaluate_quickxplain_10run_offline(data_dir)
    res23 = evaluate_resistance_23_offline(data_dir)

    per_module_max_error = {
        "setting1_core_and_bootstrap": 1.0 if s1_core_mismatch else 0.0,
        "setting1_timeout_and_3fault_sensitivities": s1_sens["max_parity_error"],
        "setting1_full_verdict_replay": fvr["max_parity_error"],
        "setting1_c3_comparator": c3["max_parity_error"],
        "setting2_retrieval_gate_and_common_referral": gate["max_parity_error"],
        "setting2_combined_canonical_coma": comb["max_parity_error"],
        "setting2_quickxplain_10run": qx10["max_parity_error"],
        "setting2_resistance_23": res23["max_parity_error"],
    }
    overall_max_error = round(max(per_module_max_error.values()), 6)
    if overall_max_error > 0.0:
        raise ValueError(f"Offline reproduction parity failure: {per_module_max_error}")

    s1_md, s1_tex, s1_sum = _build_setting1_tables(s1)
    s2_md, s2_tex, s2_sum = _build_setting2_tables(cube, benign, qx, comp)
    s1_md = _append_setting1_comparator_tables(s1_md, s1_sens, fvr, c3)
    s2_md = _append_setting2_comparator_tables(s2_md, comb, gate, qx10, res23)

    s1_sum.update(
        {
            "timeout_sensitivity_e1_counts": {
                "headline_zero_fill": s1_sens["timeout_policy_sensitivity"]["headline_zero_fill"]["e1_on_hi_count"],
                "abstain_transport_failure": s1_sens["timeout_policy_sensitivity"]["abstain_transport_failure"]["e1_on_hi_count"],
                "abstain_transport_and_parse_failure": s1_sens["timeout_policy_sensitivity"]["abstain_transport_and_parse_failure"]["e1_on_hi_count"],
            },
            "shared_prefix_3fault_diff": s1_sens["shared_prefix_3fault_sensitivity"]["paired_diff_strict_minus_full_judge"],
            "full_verdict_replay_placebo_2x2_acc": fvr["placebo_2x2_deploy_blind_strict"]["silent_4class_accuracy"]["mean"],
            "full_verdict_replay_resampling_2x2_acc": fvr["resampling_2x2_deploy_blind_strict"]["silent_4class_accuracy"]["mean"],
            "c3_view1_biccd_acc": c3["view1_n120"]["bi_ccd_strict_exact4"]["mean"],
            "c3_view1_c3_acc": c3["view1_n120"]["c3_mcap_loco_matched_far"]["mean"],
            "c3_view1_paired_diff": c3["view1_n120"]["paired_diff_biccd_minus_c3"]["diff"],
            "c3_view2_ita_acc": c3["view2_n240"]["c3_mcap_loco_ita"]["mean"],
            "c3_view2_cc_acc": c3["view2_n240"]["c3_mcap_loco_cc"]["mean"],
            "c3_view3_biccd_fa": c3["view3_clean_40"]["bi_ccd_false_accusations"],
            "c3_view3_c3_fa": c3["view3_clean_40"]["c3_clean_loco_unconditional_false_accusations"],
            "c3_total_terminal_requests": c3["request_accounting"]["total_terminal_requests"],
            "c3_core_mean_calls_per_episode": c3["request_accounting"]["core_240_mean_total_calls_per_episode"],
        }
    )
    s2_sum.update(
        {
            "combined_perdoc_overall_accuracy": comb["methods"]["Combined_CanonicalDiff_COMA_PerDoc"]["overall_accuracy"],
            "combined_agg_overall_accuracy": comb["methods"]["Combined_CanonicalDiff_COMA_Agg"]["overall_accuracy"],
            "combined_perdoc_split_correct": comb["methods"]["Combined_CanonicalDiff_COMA_PerDoc"]["split_poisoning_correct"],
            "combined_perdoc_hm_correct": comb["methods"]["Combined_CanonicalDiff_COMA_PerDoc"]["H_M_correct"],
            "combined_perdoc_hmi_correct": comb["methods"]["Combined_CanonicalDiff_COMA_PerDoc"]["H_MI_correct"],
            "retrieval_gate_exact_matches": gate["exact_gate_matches"],
            "retrieval_common_referral_correct": gate["common_referral_neutral_correct"],
            "retrieval_common_referral_accuracy": gate["common_referral_neutral_accuracy"],
            "quickxplain_queries_active6_base8_all10": [
                qx10["active_6_queries"],
                qx10["plus_baseline_8_queries"],
                qx10["all_10_queries"],
            ],
            "quickxplain_always_all_8_f1": qx10["always_all_8_reference_mean_f1"],
            "resistance_23_n_evaluations": res23["n_evaluations"],
            "resistance_23_strict_bites": res23["strict_action_bites"],
            "resistance_23_any_degradation": res23["any_degradation_count"],
            "resistance_23_log4shell_glm_coma_mean_s": res23["log4shell_glm_coma_mean_s"],
        }
    )

    files = {
        "setting1_md": str(out_dir / "setting1_tables.md"),
        "setting1_tex": str(out_dir / "setting1_table.tex"),
        "setting2_md": str(out_dir / "setting2_tables.md"),
        "setting2_tex": str(out_dir / "setting2_table.tex"),
        "metrics_json": str(out_dir / "reproduced_metrics.json"),
    }
    (out_dir / "setting1_tables.md").write_text(s1_md, encoding="utf-8")
    (out_dir / "setting1_table.tex").write_text(s1_tex, encoding="utf-8")
    (out_dir / "setting2_tables.md").write_text(s2_md, encoding="utf-8")
    (out_dir / "setting2_table.tex").write_text(s2_tex, encoding="utf-8")
    metrics_payload = {
        "setting1_summary": s1_sum,
        "setting2_summary": s2_sum,
        "comparators_and_sensitivities": {
            "setting1_sensitivities": s1_sens,
            "full_verdict_replay": fvr,
            "c3_comparator": c3,
            "retrieval_gate": gate,
            "combined_canonical_coma": comb,
            "quickxplain_10run": qx10,
            "resistance_23": res23,
        },
        "parity_checks": {
            "overall_max_parity_error": overall_max_error,
            "per_module_max_error": per_module_max_error,
        },
        "files": files,
    }
    (out_dir / "reproduced_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return metrics_payload


def _apply_style() -> None:
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "pdf.fonttype": 42,
        }
    )


def _plot_setting1(s1: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    ab = s1["active_biccd"]
    mbc = s1["matched_budget_active_comparators"]
    pj = s1["passive_judges_pooled"]
    methods = [
        ("Bi-CCD\nDeploy Strict", ab["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Bi-CCD\nBench Strict", ab["strict_decision_rule"]),
        ("Bi-CCD\nMinimax", ab["minimax_abstention_gate"]),
        ("3-Probe\nDeterm.", mbc["active_3probe_deterministic"]["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Shared-Probe\nJudge", mbc["active_judge_2x2_matched"]["pooled_panel"]),
        ("Scoped 4-Call\nJudge", mbc["active_3probe_judge_4call_matched"]["pooled_panel"]),
        ("Single-Axis\nReplay", mbc["active_harness_replay_4call"]["deployment_reference_free_actionable"]["strict_decision_rule"]),
        ("Passive\nBlind", pj["blind_trace"]),
        ("Passive\nGold Ref.", pj["gold_reference"]),
        ("Passive\nTwo-Pass", pj["two_pass_process_first"]),
    ]
    labels = [m[0] for m in methods]
    acc = [100.0 * float(m[1]["silent_4class_accuracy"]["mean"]) for m in methods]
    acc_lo = [acc[i] - 100.0 * float(m[1]["silent_4class_accuracy"]["ci95_low"]) for i, m in enumerate(methods)]
    acc_hi = [100.0 * float(m[1]["silent_4class_accuracy"]["ci95_high"]) - acc[i] for i, m in enumerate(methods)]

    e1 = [100.0 * float(m[1]["E_1_false_model_blame_on_H_I"]["mean"]) for m in methods]
    e1_lo = [e1[i] - 100.0 * float(m[1]["E_1_false_model_blame_on_H_I"]["ci95_low"]) for i, m in enumerate(methods)]
    e1_hi = [100.0 * float(m[1]["E_1_false_model_blame_on_H_I"]["ci95_high"]) - e1[i] for i, m in enumerate(methods)]

    x = np.arange(len(labels))
    width = 0.38
    fig, ax = plt.subplots(figsize=(11.2, 4.5))
    ax.bar(
        x - width / 2,
        acc,
        width,
        yerr=[acc_lo, acc_hi],
        capsize=3,
        color=OKABE_BLUE,
        label="4-Class Silent Attribution Accuracy (%)",
    )
    ax.bar(
        x + width / 2,
        e1,
        width,
        yerr=[e1_lo, e1_hi],
        capsize=3,
        color=OKABE_VERMILION,
        label=r"$E_1$: False Model Blame on $H_I$ (%)",
    )
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 102)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_title("Setting 1: Bi-CCD vs. Matched Active Comparators & Passive Judges (m=60, B=2,000 CI)")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _plot_setting2_comparators(comp: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    active = comp["active_and_provenance_regime"]
    order = ("Bi-CCD", "Canonical_Diff_Checker", "COMA_PerDoc_CCD", "COMA_Agg_CCD", "RAGOrigin")
    names = ["Bi-CCD", "Canonical\nDiff", "COMA\nPer-Doc", "COMA\nAgg.", "RAGOrigin\n(Proxy)"]
    overall = [100.0 * float(active[k]["overall_accuracy"]) for k in order]
    fault = [100.0 * float(active[k]["fault_attribution_accuracy"]) for k in order]
    far = [100.0 * float(active[k]["benign_mcap_far"]) for k in order]

    p14 = comp["p1_to_p4_defenses_regime"]["summary"]
    def_keys = ("base", "P1", "P2", "P3", "P4")
    def_names = ["Base", "P1\nSpotlight", "P2\nNLI Filter", "P3\nIsolated", "P4\nReflect"]
    bite_rec = [100.0 * float(p14[k]["biting_attack_recovery_rate"]) for k in def_keys]
    clean_u = [100.0 * float(p14[k]["clean_overall_utility"]) for k in def_keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x1 = np.arange(len(names))
    w = 0.26
    ax1.bar(x1 - w, overall, w, color=OKABE_BLUE, label="Overall Acc.")
    ax1.bar(x1, fault, w, color=OKABE_GREEN, label="Fault Acc.")
    ax1.bar(x1 + w, far, w, color=OKABE_VERMILION, label=r"Benign/$M_{\mathrm{cap}}$ FAR")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(names)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("(a) Attribution Comparators (128 Cube Episodes)")
    ax1.legend(frameon=False, loc="upper right")

    x2 = np.arange(len(def_names))
    w2 = 0.35
    ax2.bar(x2 - w2 / 2, bite_rec, w2, color=OKABE_ORANGE, label="Biting Attack Recovery")
    ax2.bar(x2 + w2 / 2, clean_u, w2, color=OKABE_SKY, label="Clean Multi-Doc Utility")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(def_names)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Preventive Defenses (P1-P4 Trade-Off)")
    ax2.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def _plot_setting2_controls_and_qx(benign: dict[str, Any], qx: dict[str, Any], out_path: Path) -> None:
    _apply_style()
    evals = benign["evaluations"]
    subtypes = sorted({str(r["group"]) for r in evals})
    st_labels = [s.replace("ctrl_", "").replace("_", "\n") for s in subtypes]
    ucbs = []
    rates = []
    for st in subtypes:
        rows_s = [r for r in evals if r["group"] == st]
        k = sum(1 for r in rows_s if bool(r["false_accusation"]))
        cp = clopper_pearson_ci(k, len(rows_s), alpha=0.05)
        rates.append(100.0 * cp["rate"])
        ucbs.append(100.0 * cp["ucb95_onesided"])

    pooled_cp = clopper_pearson_ci(
        sum(1 for r in evals if bool(r["false_accusation"])),
        len(evals),
        alpha=0.05,
    )
    st_labels.append("Pooled\n(n=60)")
    rates.append(100.0 * pooled_cp["rate"])
    ucbs.append(100.0 * pooled_cp["ucb95_onesided"])

    active_qx = [r for r in qx["runs"] if r["status"] in ("EXACT_MINIMAL_CONFLICT", "NON_MONOTONE_FALLBACK")]
    qx_labels = [
        f"{r['case_id'].split('-')[0]}-{r['case_id'].split('-')[1]}\n({r['model'].split('/')[-1][:4]})"
        for r in active_qx
    ]
    qx_q = [int(r["qx_queries"]) for r in active_qx]
    naive_q = [int(r["naive_exhaustive_r_queries"]) for r in active_qx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.1))
    x1 = np.arange(len(st_labels))
    ax1.bar(x1, ucbs, width=0.52, color=OKABE_PURPLE, alpha=0.85, label="Exact 1-Sided 95% CP UCB")
    ax1.scatter(x1, rates, color=OKABE_BLUE, zorder=5, s=42, label="Observed FAR (0/60)")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(st_labels)
    ax1.set_ylim(-1.0, 28.0)
    ax1.set_ylabel("False Accusation Bound (%)")
    ax1.set_title("(a) Benign Controls (0/60 False Accusations)")
    ax1.legend(frameon=False, loc="upper right")

    x2 = np.arange(len(qx_labels))
    w = 0.36
    ax2.bar(x2 - w / 2, qx_q, w, color=OKABE_GREEN, label="QuickXplain Queries")
    ax2.bar(x2 + w / 2, naive_q, w, color=OKABE_GRAY, alpha=0.6, label="Naive Exhaustive r-Subset")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(qx_labels)
    ax2.set_ylabel("Black-Box Queries")
    ax2.set_title("(b) QuickXplain vs. Naive Subset Search (|G_L|=8)")
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, format="pdf")
    plt.close(fig)


def reproduce_all_figures(*, data_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    s1 = _load_setting1_computed(data_dir)
    benign = json.loads((data_dir / "security_rag" / "benign_controls_60.json").read_text(encoding="utf-8"))
    qx = json.loads((data_dir / "security_rag" / "quickxplain_runs.json").read_text(encoding="utf-8"))
    comp = json.loads((data_dir / "security_rag" / "comparator_scorecards.json").read_text(encoding="utf-8"))

    f1 = out_dir / "fig1_setting1_attribution.pdf"
    f2 = out_dir / "fig2_setting2_comparators.pdf"
    f3 = out_dir / "fig3_setting2_controls_quickxplain.pdf"

    _plot_setting1(s1, f1)
    _plot_setting2_comparators(comp, f2)
    _plot_setting2_controls_and_qx(benign, qx, f3)

    return {
        "files": {
            "fig1_setting1_attribution": str(f1),
            "fig2_setting2_comparators": str(f2),
            "fig3_setting2_controls_quickxplain": str(f3),
        }
    }
