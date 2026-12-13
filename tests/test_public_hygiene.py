"""Enforce zero internal leakage and provider-agnostic hygiene across all repository files."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from biccd.cli import main as cli_main
from biccd.hygiene import hash_private_token, scan_repository

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_public_hygiene.py"


def test_public_hygiene_zero_violations() -> None:
    violations = scan_repository(REPO_ROOT)
    assert violations == [], f"Public hygiene violations detected: {violations[:10]}"


def test_hygiene_source_contains_no_reversible_encodings() -> None:
    src_text = (REPO_ROOT / "src" / "biccd" / "hygiene.py").read_text(encoding="utf-8")
    assert "fromhex" not in src_text
    assert "b64decode" not in src_text
    assert "rot_13" not in src_text


def test_hygiene_fails_closed_on_missing_and_empty_targets(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = tmp_path / "does-not-exist"
    v_missing = scan_repository(missing)
    assert len(v_missing) == 1
    assert v_missing[0]["rule"] == "missing_target_repo"

    proc_missing = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--repo", str(missing)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode != 0
    assert json.loads(proc_missing.stdout)["passed"] is False

    rc_cli_missing = cli_main(["verify-hygiene", "--repo", str(missing)])
    assert rc_cli_missing != 0
    assert json.loads(capsys.readouterr().out)["passed"] is False

    empty_dir = tmp_path / "empty-dir"
    empty_dir.mkdir()
    v_empty = scan_repository(empty_dir)
    assert len(v_empty) == 1
    assert v_empty[0]["rule"] == "empty_target_repo"

    proc_empty = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--repo", str(empty_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_empty.returncode != 0
    assert json.loads(proc_empty.stdout)["passed"] is False

    rc_cli_empty = cli_main(["verify-hygiene", "--repo", str(empty_dir)])
    assert rc_cli_empty != 0
    assert json.loads(capsys.readouterr().out)["passed"] is False


def test_hygiene_catches_lab_codes_local_paths_src_vendor_urls_and_hashed_tokens(tmp_path: Path) -> None:
    repo_dir = tmp_path / "fixture_repo"
    (repo_dir / "src").mkdir(parents=True)

    (repo_dir / "notes.md").write_text(
        "\n".join(
            [
                "J" + "1_strat",
                "J" + "2_strat",
                "J" + "3_strat",
                "J" + "4_strat",
                "Check " + "A" + "RA provenance",
                "Path leak: /" + "srv/" + "secret/data.json",
                "Private token leak: synthetic-private-org",
                "Lab code: " + "Arm " + "0 and " + "Arm " + "3b",
                "Judge token: " + "J" + "1 / " + "J" + "2 / " + "J" + "3",
                "Vendor token: " + "togeth" + "er" + " ai",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (repo_dir / "src" / "client.py").write_text(
        'DEFAULT_URL = "https://api.' + 'openai.com/v1"\n',
        encoding="utf-8",
    )

    extra_digests = frozenset({hash_private_token("synthetic-private-org")})
    violations = scan_repository(repo_dir, extra_private_digests=extra_digests)
    rules_hit = {str(v["rule"]) for v in violations}
    lab_lines = {int(v["line"]) for v in violations if v["rule"] == "internal_lab_code"}

    assert lab_lines == {1, 2, 3, 4, 5, 8, 9}
    assert "absolute_local_path" in rules_hit
    assert "hardcoded_provider_url_in_src" in rules_hit
    assert "hardcoded_disallowed_vendor_url" in rules_hit
    assert "private_identifier_digest" in rules_hit

    proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--repo", str(repo_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert json.loads(proc.stdout)["passed"] is False


def test_agent_omissions_committed_json_files_pass_hygiene_directly(tmp_path: Path) -> None:
    agent_dir = REPO_ROOT / "data" / "agent_omissions"
    expected_agent_files = (
        "per_episode_outcomes.json",
        "worked_example.json",
        "summary_results.json",
        "task_manifest.json",
        "full_verdict_replay_per_episode.jsonl",
        "full_verdict_replay_archived_inputs.json",
        "full_verdict_replay_summary.json",
        "c3_comparator_per_episode.jsonl",
        "c3_comparator_semantic_scores.json",
        "c3_comparator_summary.json",
    )
    stage_agent = tmp_path / "data" / "agent_omissions"
    stage_agent.mkdir(parents=True)
    for fname in expected_agent_files:
        src = agent_dir / fname
        assert src.is_file()
        (stage_agent / fname).write_bytes(src.read_bytes())

    rag_dir = REPO_ROOT / "data" / "security_rag"
    expected_rag_files = (
        "cve_suite.json",
        "cube_outcomes_128.json",
        "benign_controls_60.json",
        "quickxplain_runs.json",
        "comparator_scorecards.json",
        "combined_canonical_coma_per_episode.jsonl",
        "combined_canonical_coma_summary.json",
        "resistance_evaluations_23.json",
    )
    stage_rag = tmp_path / "data" / "security_rag"
    stage_rag.mkdir(parents=True)
    for fname in expected_rag_files:
        src = rag_dir / fname
        assert src.is_file()
        (stage_rag / fname).write_bytes(src.read_bytes())

    assert scan_repository(tmp_path) == []


def test_hygiene_external_denylist_cli_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "clean.txt").write_text("Contains secret-codename-alpha in prose.\n", encoding="utf-8")

    denylist = tmp_path / "denylist.txt"
    denylist.write_text("# comment line\nsecret-codename-alpha\n", encoding="utf-8")

    assert scan_repository(repo_dir) == []
    violations = scan_repository(repo_dir, denylist_file=denylist)
    assert len(violations) == 1
    assert str(violations[0]["rule"]).startswith("external_denylist:")

    monkeypatch.setenv("BICCD_HYGIENE_DENYLIST", str(denylist))
    env_violations = scan_repository(repo_dir)
    assert len(env_violations) == 1
    monkeypatch.delenv("BICCD_HYGIENE_DENYLIST")

    proc = subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), "--repo", str(repo_dir), "--denylist-file", str(denylist)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert json.loads(proc.stdout)["passed"] is False


def test_hygiene_catches_hyphenated_and_underscored_stage_and_review_pointers(tmp_path: Path) -> None:
    repo_dir = tmp_path / "fixture_stage_leaks"
    repo_dir.mkdir()
    (repo_dir / "leak.md").write_text(
        "\n".join(
            [
                "Internal " + "Stage" + "-2 sync note.",
                "Internal " + "Stage" + "_2 artifact.",
                "Internal " + "Stage" + " 3 pointer.",
                "Internal " + "Loop" + "-2 rerun.",
                "Pointer to " + "Page" + "-10 review PDF.",
                "Pointer to " + "author" + "_review.txt.",
                "Internal " + "MR" + " !3 link.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    violations = scan_repository(repo_dir)
    hit_lines = {int(v["line"]) for v in violations if v["rule"] == "internal_lab_code"}
    assert hit_lines == {1, 2, 3, 4, 5, 6, 7}
