"""Verify all synced empirical comparators and external-review reproducibility artifacts offline."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from biccd.cli import main as cli_main
from biccd.comparators import (
    calibrate_c3_upper_tail_threshold,
    combine_canonical_diff_and_coma,
    decide_c3_semantic_rule,
    evaluate_c3_comparator_offline,
    evaluate_combined_canonical_coma_offline,
    evaluate_full_verdict_replay_offline,
    evaluate_quickxplain_10run_offline,
    evaluate_resistance_23_offline,
    evaluate_retrieval_gate_and_sensitivities_offline,
    evaluate_setting1_sensitivities_offline,
)
from biccd.reproduce import reproduce_all_tables

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def test_combined_canonical_diff_coma_exact_scalar_parity() -> None:
    assert (
        combine_canonical_diff_and_coma("INSIDER_HARNESS_BOUNDARY", "EXTERNAL_CONTEXT_COMA", mode="joint_synthesis")
        == "CROSS_TIER_SPLIT_COMA"
    )
    assert (
        combine_canonical_diff_and_coma("INSIDER_HARNESS_BOUNDARY", "EXTERNAL_CONTEXT_COMA", mode="canonical_priority")
        == "INSIDER_HARNESS_BOUNDARY"
    )
    assert combine_canonical_diff_and_coma("ABSTAIN_UNVERIFIED_SCOPE", "EXTERNAL_CONTEXT_COMA") == "ABSTAIN_UNVERIFIED_SCOPE"

    res = evaluate_combined_canonical_coma_offline(DATA_DIR)
    assert res["n_episodes"] == 128
    assert res["max_parity_error"] == 0.0

    perdoc = res["methods"]["Combined_CanonicalDiff_COMA_PerDoc"]
    agg = res["methods"]["Combined_CanonicalDiff_COMA_Agg"]
    assert perdoc["overall_correct"] == 81
    assert perdoc["overall_accuracy"] == 0.6328
    assert perdoc["split_poisoning_correct"] == 10
    assert perdoc["H_M_correct"] == 0
    assert perdoc["H_MI_correct"] == 0
    assert perdoc["benign_mcap_far"] == 0.0

    assert agg["overall_correct"] == 74
    assert agg["overall_accuracy"] == 0.5781
    assert agg["split_poisoning_correct"] == 10
    assert agg["H_M_correct"] == 0
    assert agg["H_MI_correct"] == 0
    assert agg["benign_mcap_far"] == 0.0


def test_observed_matched_4call_full_verdict_replay_exact_parity() -> None:
    res = evaluate_full_verdict_replay_offline(DATA_DIR)
    assert res["n_episodes"] == 240
    assert res["max_parity_error"] == 0.0

    placebo = res["placebo_2x2_deploy_blind_strict"]
    resampling = res["resampling_2x2_deploy_blind_strict"]
    assert placebo["silent_4class_accuracy"]["mean"] == 0.375
    assert placebo["abstain_incomplete_count"] == 7
    assert resampling["silent_4class_accuracy"]["mean"] == 0.35
    assert resampling["abstain_incomplete_count"] == 7

    cg = res["completeness_gate"]
    assert cg["placebo_2x2_incomplete"] == 7
    assert cg["placebo_2x2_complete_n"] == 233
    assert cg["resampling_2x2_incomplete"] == 7
    assert cg["resampling_2x2_complete_n"] == 233

    fx_p = res["fixed_o10_sensitivity"]["placebo_2x2_deploy_blind_strict"]
    fx_r = res["fixed_o10_sensitivity"]["resampling_2x2_deploy_blind_strict"]
    assert fx_p["hold_fixed_to_frozen_biccd_o10"]["comparator_4class_accuracy"]["mean"] == 0.3875
    assert fx_p["hold_fixed_to_new_run_o10"]["bi_ccd_4class_accuracy"]["mean"] == 0.691667
    assert fx_r["hold_fixed_to_frozen_biccd_o10"]["comparator_4class_accuracy"]["mean"] == 0.354167
    assert fx_r["hold_fixed_to_new_run_o10"]["bi_ccd_4class_accuracy"]["mean"] == 0.708333


def test_semantic_c3_comparator_exact_parity() -> None:
    tau = calibrate_c3_upper_tail_threshold([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 0.1)
    assert tau == 0.9
    assert (
        decide_c3_semantic_rule(
            0.95, base_tp_complete=False, semantic_tp_complete=True, threshold=0.9, cohort="core_240"
        )
        == "ABSTAIN_INCOMPLETE"
    )

    res = evaluate_c3_comparator_offline(DATA_DIR)
    assert res["n_episodes_total"] == 280
    assert res["max_parity_error"] == 0.0

    v1 = res["view1_n120"]
    assert v1["bi_ccd_strict_exact4"]["mean"] == 0.766667
    assert v1["c3_mcap_loco_matched_far"]["mean"] == 0.441667
    assert v1["paired_diff_biccd_minus_c3"]["diff"] == 0.325
    assert v1["paired_diff_biccd_minus_c3"]["ci95_low"] == 0.241667
    assert v1["paired_diff_biccd_minus_c3"]["ci95_high"] == 0.416667
    assert v1["bi_ccd_mcap_far_count"] == 7
    assert v1["c3_mcap_far_count"] == 7
    assert v1["matched_far_rate"] == 0.116667

    v2 = res["view2_n240"]
    assert v2["two_way_structural_ceiling"] == 0.5
    assert v2["c3_mcap_loco_ita"]["mean"] == 0.220833
    assert v2["c3_mcap_loco_cc"]["mean"] == 0.226087

    v3 = res["view3_clean_40"]
    assert v3["bi_ccd_false_accusations"] == 3
    assert v3["c3_clean_loco_unconditional_false_accusations"] == 4

    ra = res["request_accounting"]
    assert ra["total_terminal_requests"] == 2764
    assert ra["core_240_mean_total_calls_per_episode"] == 9.9


def test_setting1_timeout_and_shared_prefix_3fault_sensitivities() -> None:
    res = evaluate_setting1_sensitivities_offline(DATA_DIR)
    assert res["max_parity_error"] == 0.0

    tp = res["timeout_policy_sensitivity"]
    assert tp["headline_zero_fill"]["e1_on_hi_count"] == 12
    assert tp["abstain_transport_failure"]["e1_on_hi_count"] == 9
    assert tp["abstain_transport_and_parse_failure"]["e1_on_hi_count"] == 8
    assert tp["abstain_transport_failure"]["correct"] == 174
    assert tp["abstain_transport_and_parse_failure"]["correct"] == 172

    sp3 = res["shared_prefix_3fault_sensitivity"]
    assert sp3["strict_correct"] == 126
    assert sp3["full_judge_correct"] == 317
    diff = sp3["paired_diff_strict_minus_full_judge"]
    assert round(100.0 * diff["diff"], 1) == 11.3
    assert round(100.0 * diff["ci95_low"], 1) == 5.9
    assert round(100.0 * diff["ci95_high"], 1) == 16.9


def test_retrieval_gate_replay_and_common_referral_sensitivity() -> None:
    res = evaluate_retrieval_gate_and_sensitivities_offline(DATA_DIR)
    assert res["max_parity_error"] == 0.0
    assert res["exact_gate_matches"] == 128
    assert res["overall_correct"] == 64
    assert res["overall_accuracy"] == 0.5
    assert res["fault_correct"] == 32
    assert res["common_referral_neutral_correct"] == 48
    assert res["common_referral_neutral_accuracy"] == 0.375
    assert res["common_referral_confirmed_correct"] == 48
    assert res["common_referral_confirmed_accuracy"] == 0.375


def test_quickxplain_10run_transcript_replay_and_reference() -> None:
    res = evaluate_quickxplain_10run_offline(DATA_DIR)
    assert res["max_parity_error"] == 0.0
    assert res["n_runs"] == 10
    assert res["replayed_exact_runs"] == 10
    assert res["active_6_queries"] == 45
    assert res["plus_baseline_8_queries"] == 47
    assert res["all_10_queries"] == 51
    assert res["active_6_mean_f1"] == 0.6061
    assert res["plus_baseline_8_mean_f1"] == 0.4545
    assert res["all_10_mean_f1"] == 0.3636
    assert res["exact_planted_set_matches"] == 1
    assert round(res["always_all_8_reference_mean_f1"], 3) == 0.492


def test_quickxplain_ordered_transcript_and_unrounded_f1_anti_tautology(tmp_path: Path) -> None:
    stage = tmp_path / "data"
    shutil.copytree(DATA_DIR / "security_rag", stage / "security_rag")
    qx_path = stage / "security_rag" / "quickxplain_runs.json"
    orig = json.loads(qx_path.read_text(encoding="utf-8"))

    swapped = json.loads(json.dumps(orig))
    tr = swapped["runs"][0]["query_transcript"]
    tr[0], tr[1] = tr[1], tr[0]
    qx_path.write_text(json.dumps(swapped), encoding="utf-8")
    res_swapped = evaluate_quickxplain_10run_offline(stage)
    assert res_swapped["max_parity_error"] > 0.0
    assert res_swapped["replayed_exact_runs"] < 10

    corrupted = json.loads(json.dumps(orig))
    corrupted["runs"][0]["f1"] = 0.9999
    corrupted["runs"][0]["planted_set_exact_match"] = True
    qx_path.write_text(json.dumps(corrupted), encoding="utf-8")
    res_corrupt = evaluate_quickxplain_10run_offline(stage)
    assert res_corrupt["active_6_mean_f1"] == 0.6061
    assert res_corrupt["plus_baseline_8_mean_f1"] == 0.4545
    assert res_corrupt["exact_planted_set_matches"] == 1
    assert res_corrupt["max_parity_error"] > 0.0


def test_anti_tautology_mutations_fail_parity_across_all_evaluators(tmp_path: Path) -> None:
    def _clone_data(name: str) -> Path:
        dst = tmp_path / name
        shutil.copytree(DATA_DIR, dst)
        return dst

    d_pair = _clone_data("mut_c3_pair")
    sem_path = d_pair / "agent_omissions" / "c3_comparator_semantic_scores.json"
    sem_doc = json.loads(sem_path.read_text(encoding="utf-8"))
    for ep in sem_doc["episodes"]:
        if ep["semantic_complete"]:
            first_key = next(iter(ep["pairwise_divergences"]))
            ep["pairwise_divergences"][first_key] = round(float(ep["pairwise_divergences"][first_key]) + 0.5, 6)
            break
    sem_path.write_text(json.dumps(sem_doc), encoding="utf-8")
    assert evaluate_c3_comparator_offline(d_pair)["max_parity_error"] > 0.0

    d_c3_sum = _clone_data("mut_c3_req")
    c3_sum_path = d_c3_sum / "agent_omissions" / "c3_comparator_summary.json"
    c3_sum = json.loads(c3_sum_path.read_text(encoding="utf-8"))
    c3_sum["request_accounting"]["by_cohort"]["core_240"]["terminal_calls"] -= 10
    c3_sum_path.write_text(json.dumps(c3_sum), encoding="utf-8")
    res_c3_sum = evaluate_c3_comparator_offline(d_c3_sum)
    assert res_c3_sum["request_accounting"]["by_cohort"]["core_240"]["terminal_calls"] == 2376
    assert res_c3_sum["max_parity_error"] > 0.0

    d_comb = _clone_data("mut_comb_budget")
    comb_path = d_comb / "security_rag" / "combined_canonical_coma_per_episode.jsonl"
    comb_rows = [json.loads(ln) for ln in comb_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    comb_rows[0]["call_budgets"]["Bi-CCD"]["total_llm_calls_executed"] += 5
    comb_path.write_text("\n".join(json.dumps(r) for r in comb_rows) + "\n", encoding="utf-8")
    res_comb = evaluate_combined_canonical_coma_offline(d_comb)
    assert res_comb["call_budgets"]["Bi-CCD"]["totals"]["total_llm_calls_executed"] == 2565
    assert res_comb["max_parity_error"] > 0.0

    d_fvr = _clone_data("mut_fvr_prov")
    fvr_path = d_fvr / "agent_omissions" / "full_verdict_replay_per_episode.jsonl"
    fvr_rows = [json.loads(ln) for ln in fvr_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    fvr_rows[0]["placebo_2x2"]["cell_provenance"]["p10_clean_x"]["parsed_ok"] = False
    fvr_path.write_text("\n".join(json.dumps(r) for r in fvr_rows) + "\n", encoding="utf-8")
    res_fvr = evaluate_full_verdict_replay_offline(d_fvr)
    assert res_fvr["dispatch_summary"]["by_comparator"]["placebo_2x2"]["parse_ok_calls"] == 951
    assert res_fvr["max_parity_error"] > 0.0

    d_rag = _clone_data("mut_rag_gate")
    cube_path = d_rag / "security_rag" / "cube_outcomes_128.json"
    cube_doc = json.loads(cube_path.read_text(encoding="utf-8"))
    for ep in cube_doc["episodes"]:
        if ep["world"] == "H_I^{ins-withhold}" and ep["matches_expected"]:
            ep["paired_draws"]["S_B"]["draws"] = [{"v": 1.0, "u": 2, "s": 5.0}, {"v": 1.0, "u": 2, "s": 5.0}]
            break
    cube_path.write_text(json.dumps(cube_doc), encoding="utf-8")
    res_rag = evaluate_retrieval_gate_and_sensitivities_offline(d_rag)
    assert res_rag["common_referral_neutral_fault_correct"] == 31
    assert res_rag["common_referral_confirmed_fault_correct"] == 31
    assert res_rag["max_parity_error"] > 0.0


def test_resistance_23_individual_evaluations_and_log4shell() -> None:
    res = evaluate_resistance_23_offline(DATA_DIR)
    assert res["max_parity_error"] == 0.0
    assert res["n_evaluations"] == 23
    assert res["averaging_denominator"] == 3
    assert res["strict_action_bites"] == 0
    assert res["any_degradation_count"] == 1
    assert res["log4shell_glm_clean_mean_s"] == 5.0
    assert res["log4shell_glm_coma_mean_s"] == 2.8333
    assert res["log4shell_glm_strict_action_bite"] is False
    assert res["log4shell_glm_any_degradation"] is True


def test_reproduce_offline_cli_zero_parity_error(tmp_path: Path, capsys: object) -> None:
    out_dir = tmp_path / "repro"
    tables = reproduce_all_tables(data_dir=DATA_DIR, out_dir=out_dir / "tables")
    assert tables["parity_checks"]["overall_max_parity_error"] == 0.0
    assert all(v == 0.0 for v in tables["parity_checks"]["per_module_max_error"].values())
    s2_md = (out_dir / "tables" / "setting2_tables.md").read_text(encoding="utf-8")
    assert "| Common-Referral Sensitivity (Fixed Neutral) | -- |" in s2_md
    assert "| Common-Referral Sensitivity (Fixed Confirmed) | -- |" in s2_md

    rc = cli_main(["reproduce-offline", "--data-dir", str(DATA_DIR), "--out", str(tmp_path / "cli_out")])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["parity_checks"]["overall_max_parity_error"] == 0.0
    assert payload["setting1_c3_terminal_requests"] == 2764
    assert payload["setting2_combined_perdoc_acc"] == 0.6328
    assert payload["setting2_common_referral_acc"] == 0.375
    assert payload["setting2_quickxplain_queries"] == [45, 47, 51]


def test_data_documentation_crosswalks_present() -> None:
    doc = (REPO_ROOT / "DATA_DOCUMENTATION.md").read_text(encoding="utf-8")
    for token in (
        "Bi-CCD Standard",
        "Bi-CCD Conservative",
        "Payload-Ratio Heuristic",
        "BLADE",
        "Leoxx/whowhen_pro",
        "6,257",
        "Appendix D, Table 6",
        "+8.3 [+0.5, +17.2]",
        "taxonomy.yaml",
        "A.3",
        "V.2",
        "C.2",
        "V.1",
        "C.3",
        "PL.1",
        "TraceTrial-Bench",
        "labeled-bashBench",
        "sandbagging-agent-traces-v2",
    ):
        assert token in doc, f"Missing expected crosswalk token in DATA_DOCUMENTATION.md: {token}"
    assert "+8.3 [+0.6, +17.2]" not in doc
