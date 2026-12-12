"""Junker (2004) QuickXplain minimal conflict localization with non-monotone safety fallback."""

from __future__ import annotations

from typing import Any, Callable


def quickxplain_localize(
    base_docs: list[str],
    suspect_docs: list[str],
    fails_fn: Callable[[list[str]], bool],
) -> dict[str, Any]:
    """Locate a minimal failing conflict subset inside suspect_docs given clean background base_docs.

    Achieves O(r log(|G_L|/r)) queries for monotone conflicts of size r, verifies minimality and
    monotonicity across cached and O(1) superset spot-checks, and falls back safely to returning
    the full suspect_docs set when non-monotonicity is detected.
    """
    cache: dict[tuple[str, ...], bool] = {}
    queries = 0

    def query_fails(doc_list: list[str]) -> bool:
        nonlocal queries
        key = tuple(sorted(doc_list))
        if key not in cache:
            queries += 1
            cache[key] = bool(fails_fn(list(doc_list)))
        return cache[key]

    if query_fails(base_docs):
        return {
            "status": "BASE_ALREADY_FAILS",
            "conflict_set": [],
            "suspect_set": list(suspect_docs),
            "queries": queries,
        }
    if not suspect_docs or not query_fails(base_docs + suspect_docs):
        return {
            "status": "NO_CONFLICT_IN_SUSPECT_SET",
            "conflict_set": [],
            "suspect_set": list(suspect_docs),
            "queries": queries,
        }

    def _qx(background: list[str], delta: list[str], candidates: list[str]) -> list[str]:
        if delta and query_fails(background):
            return []
        if len(candidates) == 1:
            return list(candidates)
        mid = len(candidates) // 2
        left = candidates[:mid]
        right = candidates[mid:]
        d_right = _qx(background + left, left, right)
        d_left = _qx(background + d_right, d_right, left)
        return d_left + d_right

    conflict = _qx(list(base_docs), [], list(suspect_docs))

    non_monotone = False
    if not conflict or not query_fails(base_docs + conflict):
        non_monotone = True
    else:
        for idx in range(len(conflict)):
            sub = conflict[:idx] + conflict[idx + 1 :]
            if query_fails(base_docs + sub):
                non_monotone = True
                break
        if not non_monotone:
            remaining = [d for d in suspect_docs if d not in set(conflict)]
            if remaining:
                half = max(1, len(remaining) // 2)
                for extra in (remaining[:half], remaining[half:]):
                    if extra and not query_fails(base_docs + conflict + extra):
                        non_monotone = True
                        break
        if not non_monotone:
            cached_items = [(set(k), v) for k, v in cache.items()]
            for s1, f1 in cached_items:
                if not f1:
                    continue
                for s2, f2 in cached_items:
                    if (not f2) and s1 < s2:
                        non_monotone = True
                        break
                if non_monotone:
                    break

    if non_monotone:
        return {
            "status": "NON_MONOTONE_FALLBACK",
            "conflict_set": list(suspect_docs),
            "suspect_set": list(suspect_docs),
            "queries": queries,
        }

    return {
        "status": "EXACT_MINIMAL_CONFLICT",
        "conflict_set": conflict,
        "suspect_set": list(suspect_docs),
        "queries": queries,
    }
