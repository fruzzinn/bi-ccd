#!/usr/bin/env python3
"""Thin CLI wrapper to reproduce publication-quality vector PDF figures offline from data/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from biccd.reproduce import reproduce_all_figures as _reproduce_all_figures  # noqa: E402


def reproduce_all_figures(*, data_dir: Path, out_dir: Path) -> dict[str, Any]:
    return _reproduce_all_figures(data_dir=data_dir, out_dir=out_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce vector PDF figures offline from data/.")
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data"), help="Path to data/ directory.")
    parser.add_argument("--out", default=str(REPO_ROOT / "outputs" / "figures"), help="Output directory.")
    args = parser.parse_args()
    res = reproduce_all_figures(data_dir=Path(args.data_dir), out_dir=Path(args.out))
    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
