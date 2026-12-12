#!/usr/bin/env python3
"""Fail-closed public hygiene and provider-agnosticism gate for Bi-CCD."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    if str(REPO_ROOT / "src") not in sys.path:
        sys.path.insert(0, str(REPO_ROOT / "src"))
    from biccd.hygiene import scan_repository

    parser = argparse.ArgumentParser(description="Scan repository files for public hygiene violations.")
    parser.add_argument("--repo", default=str(REPO_ROOT), help="Repository root path (default: auto-detected).")
    parser.add_argument(
        "--denylist-file",
        default=None,
        help="Optional external denylist file (one token or 're:<regex>' per line; defaults to BICCD_HYGIENE_DENYLIST).",
    )
    args = parser.parse_args()
    repo = Path(args.repo)
    resolved_repo = repo.resolve() if repo.exists() else repo
    violations = scan_repository(repo, denylist_file=args.denylist_file)
    print(
        json.dumps(
            {
                "repo": str(resolved_repo),
                "violations_count": len(violations),
                "passed": len(violations) == 0,
                "violations": violations,
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
