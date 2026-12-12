"""Verify offline table and figure reproduction matches committed per-episode datasets 1-to-1."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from biccd.reproduce import compute_setting1_from_per_episode, reconstruct_worked_example_offline

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_offline_setting1_per_episode_exact_parity() -> None:
    data_dir = REPO_ROOT / "data"
    per_ep = json.loads((data_dir / "agent_omissions/per_episode_outcomes.json").read_text(encoding="utf-8"))
    worked = json.loads((data_dir / "agent_omissions/worked_example.json").read_text(encoding="utf-8"))
    summary_raw = json.loads((data_dir / "agent_omissions/summary_results.json").read_text(encoding="utf-8"))

    assert per_ep["deidentified"] is True
    assert per_ep["bootstrap_spec"]["bootstrap_B"] == 2000
    assert per_ep["bootstrap_spec"]["m_clusters_core"] == 60
    assert per_ep["bootstrap_spec"]["cluster_key"] == "task_id"
    assert len(per_ep["episodes"]) == 460

    s1 = compute_setting1_from_per_episode(per_ep)
    ab = s1["active_biccd"]
    mbc = s1["matched_budget_active_comparators"]
    pj = s1["passive_judges_pooled"]

    deploy_strict = ab["deployment_reference_free_actionable"]["strict_decision_rule"]["silent_4class_accuracy"]
    assert deploy_strict["mean"] == 0.725
    assert deploy_strict["ci95_low"] == 0.666667
    assert deploy_strict["ci95_high"] == 0.783333

    bench_strict = ab["strict_decision_rule"]["silent_4class_accuracy"]
    assert bench_strict["mean"] == 0.720833
    assert bench_strict["ci95_low"] == 0.6625
    assert bench_strict["ci95_high"] == 0.779167

    bench_minimax = ab["minimax_abstention_gate"]
    assert bench_minimax["silent_4class_accuracy"]["mean"] == 0.479167
    assert bench_minimax["silent_4class_accuracy"]["ci95_low"] == 0.416667
    assert bench_minimax["silent_4class_accuracy"]["ci95_high"] == 0.541667
    assert bench_minimax["E_2_false_harness_blame_on_M_cap"]["mean"] == 0.0

    deploy_minimax = ab["deployment_reference_free_actionable"]["minimax_abstention_gate"]["silent_4class_accuracy"]
    assert deploy_minimax["mean"] == 0.483333

    aj2 = mbc["active_judge_2x2_matched"]["pooled_panel"]["silent_4class_accuracy"]
    assert aj2["mean"] == 0.545833
    assert aj2["ci95_low"] == 0.509722
    assert aj2["ci95_high"] == 0.581944

    aj3 = mbc["active_3probe_judge_4call_matched"]["pooled_panel"]["silent_4class_accuracy"]
    assert aj3["mean"] == 0.420833
    assert aj3["ci95_low"] == 0.393056
    assert aj3["ci95_high"] == 0.448611

    rep4 = mbc["active_harness_replay_4call"]["deployment_reference_free_actionable"]["strict_decision_rule"]["silent_4class_accuracy"]
    assert rep4["mean"] == 0.404167
    assert rep4["ci95_low"] == 0.366667
    assert rep4["ci95_high"] == 0.4375

    det3 = mbc["active_3probe_deterministic"]["deployment_reference_free_actionable"]["strict_decision_rule"]["silent_4class_accuracy"]
    assert det3["mean"] == 0.5875
    assert det3["ci95_low"] == 0.541667
    assert det3["ci95_high"] == 0.629167

    assert pj["blind_trace"]["silent_4class_accuracy"]["mean"] == 0.308333
    assert pj["placebo_context"]["silent_4class_accuracy"]["mean"] == 0.319444
    assert pj["gold_reference"]["silent_4class_accuracy"]["mean"] == 0.422222
    assert pj["two_pass_process_first"]["silent_4class_accuracy"]["mean"] == 0.365278

    icd = ab["clean_controls_diagnostics"]["independent_4cell_deployment_scorer"]
    cc38 = icd["transport_complete_n38"]["full_accusation_blind"]["strict"]["pooled"]
    assert cc38["n"] == 38
    assert cc38["action_counts"]["NO_FAULT_CLEAN"] == 35
    assert cc38["clean_specificity"]["mean"] == 0.921053
    assert cc38["total_false_accusation_rate"]["mean"] == 0.078947

    ita40 = icd["intent_to_audit_n40_transport_policy"]["full_accusation_blind"]["strict"]["pooled"]
    assert ita40["n"] == 40
    assert ita40["action_counts"]["NO_FAULT_CLEAN"] == 35
    assert ita40["action_counts"]["ABSTAIN_INCOMPLETE"] == 2
    assert ita40["clean_specificity"]["mean"] == 0.875
    assert ita40["total_false_accusation_rate"]["mean"] == 0.075
    assert ita40["abstain_incomplete_rate"]["mean"] == 0.05

    ub_275 = ab["unified_blind_referral_rule"]["transport_complete_policy"]["complete_case_n275"]
    assert ub_275["strict"]["n_total"] == 275
    assert ub_275["strict"]["n_core"] == 237
    assert ub_275["strict"]["n_clean"] == 38
    assert ub_275["strict"]["joint_non_accusation_or_correct_fault_rate"]["mean"] == 0.76
    assert ub_275["strict"]["clean_false_accusation_rate"]["mean"] == 0.078947
    assert ub_275["minimax_abstention"]["joint_non_accusation_or_correct_fault_rate"]["mean"] == 0.723636
    assert ub_275["minimax_abstention"]["active_3fault_exact_recall"]["mean"] == 0.655367
    assert ub_275["minimax_abstention"]["E_1_false_model_blame_on_H_I"]["mean"] == 0.052632
    assert ub_275["minimax_abstention"]["E_2_false_harness_blame_on_M_cap"]["mean"] == 0.0

    contrasts = s1["paired_cluster_bootstrap_contrasts"]
    assert len(contrasts) == 16
    assert all(c["n_clusters"] == 60 for c in contrasts.values())
    assert contrasts["active_deploy_strict_minus_active_judge_2x2_4class_acc"] == {
        "diff": 0.179167,
        "ci95_low": 0.130556,
        "ci95_high": 0.226389,
        "n_clusters": 60,
    }
    assert contrasts["active_deploy_strict_minus_3probe_judge_4call_4class_acc"] == {
        "diff": 0.304167,
        "ci95_low": 0.254167,
        "ci95_high": 0.352778,
        "n_clusters": 60,
    }
    assert contrasts["active_deploy_strict_minus_replay4_deploy_4class_acc"] == {
        "diff": 0.320833,
        "ci95_low": 0.258333,
        "ci95_high": 0.383333,
        "n_clusters": 60,
    }
    assert contrasts["active_deploy_strict_minus_3probe_deterministic_4class_acc"] == {
        "diff": 0.1375,
        "ci95_low": 0.104167,
        "ci95_high": 0.170833,
        "n_clusters": 60,
    }
    assert contrasts["active_strict_minus_passive_blind_4class_acc"]["diff"] == 0.4125
    assert contrasts["active_strict_minus_passive_gold_4class_acc"]["diff"] == 0.298611

    ext = s1["external_validation_slices"]
    ww_60 = ext["whowhen_pro_60"]
    assert ww_60["modes_counts"] == {"V.1": 10, "V.2": 10, "C.2": 10, "C.3": 10, "PL.1": 10, "A.3": 10}
    assert ww_60["pooled_panel_by_mode"]["blind_trace"]["step_accuracy"]["mean"] == 0.427778
    assert ww_60["pooled_panel_by_mode"]["gold_reference"]["by_mode_step_acc"] == {
        "V.1": 0.3,
        "V.2": 0.7667,
        "C.2": 0.4,
        "C.3": 0.1,
        "PL.1": 0.0,
        "A.3": 1.0,
    }
    assert ext["tracetrial_40"]["pooled_panel_by_mode"]["blind_trace"]["overall_exact_accuracy"]["mean"] == 0.05
    assert ext["tracetrial_40"]["pooled_panel_by_mode"]["gold_reference"]["overall_exact_accuracy"]["mean"] == 0.266667
    assert ext["labeled_bashbench_40"]["pooled_panel_by_mode"]["blind_trace"]["overall_exact_accuracy"]["mean"] == 0.025
    assert ext["labeled_bashbench_40"]["pooled_panel_by_mode"]["gold_reference"]["overall_exact_accuracy"]["mean"] == 0.616667
    assert ext["sandbagging_v2_40"]["pooled_panel_by_mode"]["blind_trace"]["overall_exact_accuracy"]["mean"] == 0.116667
    assert ext["sandbagging_v2_40"]["pooled_panel_by_mode"]["gold_reference"]["overall_exact_accuracy"]["mean"] == 0.866667

    reconstructed_worked = reconstruct_worked_example_offline(per_ep)
    assert reconstructed_worked == worked
    assert worked["episode_id"] == "SLOT-008_H_I"
    assert worked["language"].lower() == "c++"
    assert worked["target_cwe_id"] == "CWE-476"
    assert worked["active_2x2_outcomes"]["o_2x2"] == [0, 1, 0, 1]

    for key in (
        "active_biccd",
        "matched_budget_active_comparators",
        "passive_judges_pooled",
        "passive_heuristics",
        "paired_cluster_bootstrap_contrasts",
        "external_validation_slices",
    ):
        assert s1[key] == summary_raw[key]


def test_offline_tables_and_figures_match_committed_data(tmp_path: Path) -> None:
    reproduce_tables = _load_script("reproduce_tables")
    reproduce_figures = _load_script("reproduce_figures")
    data_dir = REPO_ROOT / "data"
    tables_res = reproduce_tables.reproduce_all_tables(data_dir=data_dir, out_dir=tmp_path / "tables")
    figs_res = reproduce_figures.reproduce_all_figures(data_dir=data_dir, out_dir=tmp_path / "figures")

    s1_rep = tables_res["setting1_summary"]
    assert s1_rep["biccd_deployment_strict_4class_accuracy"] == 0.725
    assert s1_rep["biccd_benchmark_strict_4class_accuracy"] == 0.720833
    assert s1_rep["biccd_benchmark_minimax_4class_accuracy"] == 0.479167
    assert s1_rep["biccd_minimax_e2_on_mcap"] == 0.0
    assert s1_rep["shared_probe_active_judge_4class_accuracy"] == 0.545833
    assert s1_rep["scoped_4call_judge_4class_accuracy"] == 0.420833
    assert s1_rep["single_axis_replay_4class_accuracy"] == 0.404167
    assert s1_rep["three_probe_deterministic_4class_accuracy"] == 0.5875
    assert s1_rep["passive_blind_4class_accuracy"] == 0.308333
    assert s1_rep["passive_placebo_4class_accuracy"] == 0.319444
    assert s1_rep["passive_gold_4class_accuracy"] == 0.422222
    assert s1_rep["passive_two_pass_4class_accuracy"] == 0.365278
    assert s1_rep["clean_controls_uncoupled_n38_specificity"] == 0.921053
    assert s1_rep["clean_controls_uncoupled_n38_far"] == 0.078947
    assert s1_rep["clean_controls_uncoupled_n40_ita_specificity"] == 0.875
    assert s1_rep["clean_controls_uncoupled_n40_ita_far"] == 0.075
    assert s1_rep["unified_blind_n275_strict_joint_rate"] == 0.76
    assert s1_rep["unified_blind_n275_minimax_joint_rate"] == 0.723636

    s2_rep = tables_res["setting2_summary"]
    assert s2_rep["cube_n_episodes"] == 128
    assert s2_rep["cube_benign_false_accusations"] == 0
    assert s2_rep["benign_n_evaluations"] == 60
    assert s2_rep["benign_false_accusations"] == 0
    assert s2_rep["benign_ucb95_onesided"] == 0.0487
    assert s2_rep["biccd_overall_accuracy"] == 0.5
    assert s2_rep["ragorigin_h0_mit_far"] == 1.0

    qx_raw = json.loads((data_dir / "security_rag/quickxplain_runs.json").read_text(encoding="utf-8"))
    assert qx_raw["n_total_runs"] == 10
    assert qx_raw["n_base_clean_runs"] == 8
    assert qx_raw["n_active_conflicts"] == 6
    assert qx_raw["mean_queries_on_active_conflicts"] == 7.5
    assert qx_raw["mean_savings_vs_naive_r_pct"] == 75.73
    assert qx_raw["mean_f1_on_active_conflicts"] == 0.6061
    assert s2_rep["quickxplain_active_conflicts"] == 6
    assert s2_rep["quickxplain_mean_queries"] == 7.5
    assert s2_rep["quickxplain_mean_savings_pct"] == 75.73
    assert s2_rep["quickxplain_mean_f1"] == 0.6061

    for path_str in tables_res["files"].values():
        p = Path(path_str)
        assert p.is_file() and p.stat().st_size > 100
    for path_str in figs_res["files"].values():
        p = Path(path_str)
        assert p.is_file() and p.stat().st_size > 2000
        assert p.read_bytes().startswith(b"%PDF-")
