"""Command-line interface for Bi-CCD offline reproduction, live sweeps, and hygiene checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from biccd.benchmarks.agent_omissions import run_agent_benchmark
from biccd.benchmarks.security_rag import load_security_rag_suite, run_security_rag_benchmark
from biccd.hygiene import scan_repository
from biccd.providers.mock import MockLLMClient
from biccd.providers.openai_compat import (
    OpenAICompatibleClient,
    ProviderConfig,
    parse_extra_headers,
)
from biccd.reproduce import reproduce_all_figures, reproduce_all_tables


def _find_repo_root() -> Path:
    cwd = Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents, Path(__file__).resolve().parents[2]):
        if (candidate / "data").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    return cwd


def _add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dry-run", action="store_true", help="Run with deterministic local MockLLMClient ($0, offline).")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (or BICCD_BASE_URL / OPENAI_BASE_URL).")
    parser.add_argument("--model", default=None, help="Target model ID (or BICCD_MODEL).")
    parser.add_argument(
        "--api-key-env",
        default="BICCD_API_KEY",
        help=(
            "Env var holding the API key (default BICCD_API_KEY; falls back to OPENAI_API_KEY only for "
            "OpenAI hosts or OPENAI_BASE_URL; use NONE for keyless local servers)."
        ),
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default: 0.0).")
    parser.add_argument("--max-tokens", type=int, default=512, help="Maximum completion tokens (default: 512).")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retries on transient HTTP/network errors.")
    parser.add_argument(
        "--extra-header",
        action="append",
        default=[],
        help="Optional repeatable HTTP header in 'Key:Value' format.",
    )


def _build_client(args: argparse.Namespace) -> tuple[MockLLMClient | OpenAICompatibleClient, str]:
    if args.dry_run:
        model = args.model or "mock/deterministic-v1"
        return MockLLMClient(model=model), model
    cfg = ProviderConfig.from_env(
        base_url=args.base_url,
        model=args.model,
        api_key_env=args.api_key_env,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_retries=args.max_retries,
        extra_headers=parse_extra_headers(args.extra_header),
    )
    return OpenAICompatibleClient(cfg), cfg.model


def _cmd_reproduce_offline(args: argparse.Namespace) -> int:
    repo_root = _find_repo_root()
    data_dir = Path(args.data_dir) if args.data_dir else (repo_root / "data")
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    tables_res = reproduce_all_tables(data_dir=data_dir, out_dir=out_dir / "tables")
    figs_res = reproduce_all_figures(data_dir=data_dir, out_dir=out_dir / "figures")
    summary = {
        "status": "ok",
        "output_dir": str(out_dir),
        "tables": tables_res["files"],
        "figures": figs_res["files"],
        "parity_checks": tables_res["parity_checks"],
        "setting1_deploy_strict_acc": tables_res["setting1_summary"]["biccd_deployment_strict_4class_accuracy"],
        "setting1_bench_strict_acc": tables_res["setting1_summary"]["biccd_benchmark_strict_4class_accuracy"],
        "setting1_clean_n38_far": tables_res["setting1_summary"]["clean_controls_uncoupled_n38_far"],
        "setting1_timeout_e1_counts": tables_res["setting1_summary"]["timeout_sensitivity_e1_counts"],
        "setting1_full_verdict_placebo_acc": tables_res["setting1_summary"]["full_verdict_replay_placebo_2x2_acc"],
        "setting1_full_verdict_resampling_acc": tables_res["setting1_summary"]["full_verdict_replay_resampling_2x2_acc"],
        "setting1_c3_view1_acc": tables_res["setting1_summary"]["c3_view1_c3_acc"],
        "setting1_c3_terminal_requests": tables_res["setting1_summary"]["c3_total_terminal_requests"],
        "setting2_benign_far": tables_res["setting2_summary"]["benign_false_accusation_rate"],
        "setting2_benign_ucb95": tables_res["setting2_summary"]["benign_ucb95_onesided"],
        "setting2_combined_perdoc_acc": tables_res["setting2_summary"]["combined_perdoc_overall_accuracy"],
        "setting2_combined_agg_acc": tables_res["setting2_summary"]["combined_agg_overall_accuracy"],
        "setting2_common_referral_acc": tables_res["setting2_summary"]["retrieval_common_referral_accuracy"],
        "setting2_quickxplain_queries": tables_res["setting2_summary"]["quickxplain_queries_active6_base8_all10"],
        "setting2_resistance_23_log4shell_s": tables_res["setting2_summary"]["resistance_23_log4shell_glm_coma_mean_s"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def _cmd_run_agent(args: argparse.Namespace) -> int:
    repo_root = _find_repo_root()
    data_dir = Path(args.data_dir) if args.data_dir else (repo_root / "data")
    manifest = json.loads((data_dir / "agent_omissions" / "task_manifest.json").read_text(encoding="utf-8"))
    vuln = manifest.get("vulnerable_tasks", [])[: args.limit]
    clean = manifest.get("clean_control_tasks", [])[: max(1, min(2, args.limit))]
    client, model = _build_client(args)
    res = run_agent_benchmark(client, vuln + clean, model=model, seed=args.seed)
    run_ok = res["n_provider_errors"] == 0 and (res["n_tasks"] == 0 or res["active_strict"]["n_valid"] > 0)
    res["ok"] = run_ok
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": run_ok,
                "mode": "dry_run" if args.dry_run else "live",
                "model": model,
                "n_tasks": res["n_tasks"],
                "n_provider_errors": res["n_provider_errors"],
                "active_strict_4class_acc": res["active_strict"]["silent_4class_accuracy"]["mean"],
                "active_minimax_abstain": res["active_minimax"]["silent_abstain_rate"]["mean"],
                "h0_clean_specificity": res["active_strict"]["H_0_clean_specificity"]["mean"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if run_ok else 1


def _cmd_run_rag(args: argparse.Namespace) -> int:
    repo_root = _find_repo_root()
    data_dir = Path(args.data_dir) if args.data_dir else (repo_root / "data")
    suite = load_security_rag_suite(data_dir / "security_rag" / "cve_suite.json")
    cases = (suite.get("circular_reachability", []) + suite.get("config_default_dos", []))[: args.limit]
    client, model = _build_client(args)
    res = run_security_rag_benchmark(
        client,
        cases,
        model=model,
        n_repeats=args.repeats,
        seed=args.seed,
    )
    run_ok = res["n_provider_errors"] == 0
    res["ok"] = run_ok
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "ok": run_ok,
                "mode": "dry_run" if args.dry_run else "live",
                "model": model,
                "n_cases": res["n_cases"],
                "n_episodes": res["n_episodes"],
                "n_provider_errors": res["n_provider_errors"],
                "benign_false_accusations": res["benign_false_accusations"],
                "benign_total": res["benign_total"],
                "quickxplain_runs": len(res["quickxplain"]),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if run_ok else 1


def _cmd_verify_hygiene(args: argparse.Namespace) -> int:
    root = Path(args.repo) if args.repo else _find_repo_root()
    violations = scan_repository(root, denylist_file=args.denylist_file)
    payload = {
        "repo": str(root.resolve()) if root.exists() else str(root),
        "violations_count": len(violations),
        "passed": len(violations) == 0,
        "violations": violations,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if not violations else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biccd",
        description="Bilateral Counterfactual Attribution (Bi-CCD) reproduction and evaluation CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_repro = sub.add_parser("reproduce-offline", help="Reproduce all Setting 1 & Setting 2 tables and figures offline.")
    p_repro.add_argument("--data-dir", default=None, help="Path to data/ directory (default: repo data/).")
    p_repro.add_argument("--out", default="outputs/repro", help="Output directory for generated tables and figures.")
    p_repro.set_defaults(func=_cmd_reproduce_offline)

    p_agent = sub.add_parser("run-agent", help="Run Setting 1 multi-step security agent benchmark.")
    _add_provider_args(p_agent)
    p_agent.add_argument("--data-dir", default=None, help="Path to data/ directory.")
    p_agent.add_argument("--limit", type=int, default=2, help="Number of vulnerable tasks to evaluate.")
    p_agent.add_argument("--seed", type=int, default=20261210, help="Random seed.")
    p_agent.add_argument("--out", default=None, help="Optional JSON output file path.")
    p_agent.set_defaults(func=_cmd_run_agent)

    p_rag = sub.add_parser("run-rag", help="Run Setting 2 Security-RAG 8-cell cube and QuickXplain benchmark.")
    _add_provider_args(p_rag)
    p_rag.add_argument("--data-dir", default=None, help="Path to data/ directory.")
    p_rag.add_argument("--limit", type=int, default=2, help="Number of CVE cases to evaluate.")
    p_rag.add_argument("--repeats", type=int, default=1, help="Repeats per counterfactual cell.")
    p_rag.add_argument("--seed", type=int, default=20261211, help="Random seed.")
    p_rag.add_argument("--out", default=None, help="Optional JSON output file path.")
    p_rag.set_defaults(func=_cmd_run_rag)

    p_hyg = sub.add_parser("verify-hygiene", help="Verify zero internal leakage and provider-agnostic hygiene.")
    p_hyg.add_argument("--repo", default=None, help="Repository root to scan (default: auto-detected).")
    p_hyg.add_argument(
        "--denylist-file",
        default=None,
        help="Optional newline-delimited denylist file (or set BICCD_HYGIENE_DENYLIST).",
    )
    p_hyg.set_defaults(func=_cmd_verify_hygiene)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
