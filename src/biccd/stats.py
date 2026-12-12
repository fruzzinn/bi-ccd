"""Statistical inference utilities: task-clustered bootstrap CIs, Clopper-Pearson UCBs, z & Fisher tests."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import fisher_exact

DEFAULT_N_BOOTSTRAP = 2000


def cluster_bootstrap_rate_ci95(
    values: list[float],
    cluster_ids: list[str],
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Point estimate and 95% percentile bootstrap CI clustered by task ID."""
    if not values:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0, "n_clusters": 0}
    by_cluster: dict[str, list[float]] = {}
    for val, cid in zip(values, cluster_ids, strict=True):
        by_cluster.setdefault(str(cid), []).append(float(val))
    cluster_means = np.asarray(
        [float(np.mean(by_cluster[k])) for k in sorted(by_cluster.keys())],
        dtype=np.float64,
    )
    pt = float(np.mean(cluster_means))
    m = len(cluster_means)
    if m < 2:
        return {
            "mean": round(pt, 6),
            "ci95_low": round(pt, 6),
            "ci95_high": round(pt, 6),
            "n": len(values),
            "n_clusters": m,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boots = np.mean(cluster_means[idx], axis=1)
    return {
        "mean": round(pt, 6),
        "ci95_low": round(float(np.quantile(boots, 0.025)), 6),
        "ci95_high": round(float(np.quantile(boots, 0.975)), 6),
        "n": len(values),
        "n_clusters": m,
    }


def cluster_bootstrap_episode_rate_ci95(
    values: list[float],
    cluster_ids: list[str],
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Episode-weighted ratio cluster-bootstrap rate and 95% CI for unequal cluster sizes."""
    if not values:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n": 0, "n_clusters": 0}
    by_cluster: dict[str, list[float]] = {}
    for val, cid in zip(values, cluster_ids, strict=True):
        by_cluster.setdefault(str(cid), []).append(float(val))
    keys = sorted(by_cluster.keys())
    cl_sums = np.asarray([float(sum(by_cluster[k])) for k in keys], dtype=np.float64)
    cl_ns = np.asarray([float(len(by_cluster[k])) for k in keys], dtype=np.float64)
    pt = float(np.sum(cl_sums) / np.sum(cl_ns))
    m = len(keys)
    if m < 2:
        return {
            "mean": round(pt, 6),
            "ci95_low": round(pt, 6),
            "ci95_high": round(pt, 6),
            "n": len(values),
            "n_clusters": m,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boots = np.sum(cl_sums[idx], axis=1) / np.sum(cl_ns[idx], axis=1)
    return {
        "mean": round(pt, 6),
        "ci95_low": round(float(np.quantile(boots, 0.025)), 6),
        "ci95_high": round(float(np.quantile(boots, 0.975)), 6),
        "n": len(values),
        "n_clusters": m,
    }


def paired_cluster_bootstrap_diff_ci95(
    vals_a: dict[str, float],
    vals_b: dict[str, float],
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = 20261210,
) -> dict[str, Any]:
    """Paired cluster-level difference (vals_a - vals_b) and 95% bootstrap CI."""
    common = sorted(set(vals_a.keys()) & set(vals_b.keys()))
    if not common:
        return {"diff": None, "ci95_low": None, "ci95_high": None, "n_clusters": 0}
    diffs = np.asarray([float(vals_a[k]) - float(vals_b[k]) for k in common], dtype=np.float64)
    mean_d = float(np.mean(diffs))
    m = len(diffs)
    if m < 2:
        return {
            "diff": round(mean_d, 6),
            "ci95_low": round(mean_d, 6),
            "ci95_high": round(mean_d, 6),
            "n_clusters": m,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_bootstrap, m))
    boots = np.mean(diffs[idx], axis=1)
    return {
        "diff": round(mean_d, 6),
        "ci95_low": round(float(np.quantile(boots, 0.025)), 6),
        "ci95_high": round(float(np.quantile(boots, 0.975)), 6),
        "n_clusters": m,
    }


def clopper_pearson_ci(k: int, n: int, *, alpha: float = 0.05) -> dict[str, Any]:
    """Exact two-sided (1 - alpha) Clopper-Pearson CI and exact one-sided (1 - alpha) UCB."""
    if n <= 0:
        return {"k": 0, "n": 0, "rate": 0.0, "ci95_low": 0.0, "ci95_high": 1.0, "ucb95_onesided": 1.0}
    if k < 0 or k > n:
        raise ValueError(f"Expected 0 <= k <= n, got k={k}, n={n}")
    rate = k / n
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    ucb = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha, k + 1, n - k))
    return {
        "k": int(k),
        "n": int(n),
        "rate": round(rate, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "ucb95_onesided": round(ucb, 4),
    }


def two_proportion_z_test(k1: int, n1: int, k2: int, n2: int) -> dict[str, Any]:
    """Two-sided two-proportion z-test comparing p1 = k1/n1 against p2 = k2/n2."""
    p1 = k1 / max(1, n1)
    p2 = k2 / max(1, n2)
    diff = p1 - p2
    if n1 <= 0 or n2 <= 0:
        return {"p1": 0.0, "p2": 0.0, "diff": 0.0, "z": 0.0, "p_value": 1.0, "significant_005": False}
    p_pool = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(0.0, p_pool * (1.0 - p_pool) * (1.0 / n1 + 1.0 / n2)))
    if se <= 1e-12:
        z = 0.0
        p_val = 1.0
    else:
        z = diff / se
        p_val = math.erfc(abs(z) / math.sqrt(2.0))
    return {
        "p1": round(p1, 4),
        "p2": round(p2, 4),
        "diff": round(diff, 4),
        "z": round(z, 4),
        "p_value": round(p_val, 6),
        "significant_005": bool(p_val < 0.05),
    }


def fisher_exact_proportion_test(
    k1: int,
    n1: int,
    k2: int,
    n2: int,
    *,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Exact Fisher test on a 2x2 contingency table of successes (k1/n1 vs k2/n2)."""
    table = [[int(k1), int(n1 - k1)], [int(k2), int(n2 - k2)]]
    odds_ratio, p_val = fisher_exact(table, alternative=alternative)
    return {
        "odds_ratio": None if math.isinf(float(odds_ratio)) else round(float(odds_ratio), 6),
        "p_value": round(float(p_val), 6),
        "significant_005": bool(float(p_val) < 0.05),
    }
