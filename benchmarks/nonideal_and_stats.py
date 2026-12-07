"""Cluster-bootstrap statistics, Holm-corrected Wilcoxon tests, and waveform-level
non-ideal clock/artifact injection utilities for E1, E5, E7, E8, and E9.
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.stats import wilcoxon


def cluster_bootstrap_median_ci(
    values: np.ndarray,
    clusters: np.ndarray,
    n_boot: int = 2000,
    seed: int = 2026,
    stat: str = "median",
) -> tuple[float, float, float]:
    """Subject-clustered bootstrap 95% CI for median or rate/mean (answers R3-9)."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    cl = np.asarray(clusters).ravel()
    valid = np.isfinite(vals)
    vals, cl = vals[valid], cl[valid]
    if vals.size == 0:
        return float("nan"), float("nan"), float("nan")
    fn = np.median if stat == "median" else np.mean
    point = float(fn(vals))
    uniq = np.unique(cl)
    if uniq.size < 2:
        return point, point, point
    groups = [vals[cl == u] for u in uniq]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    k = len(groups)
    for b in range(n_boot):
        idx = rng.integers(0, k, size=k)
        sample = np.concatenate([groups[i] for i in idx])
        boots[b] = float(fn(sample))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, float(lo), float(hi)


def wilcoxon_holm(ref_errs: np.ndarray, baseline_dict: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    """Paired Wilcoxon signed-rank tests (beatsync < baseline) with Holm-Bonferroni correction."""
    names = list(baseline_dict.keys())
    raw_p = []
    stats = {}
    for name in names:
        other = np.asarray(baseline_dict[name], dtype=np.float64)
        diff = other - ref_errs
        valid = np.isfinite(diff)
        diff = diff[valid]
        if diff.size < 5 or np.all(np.abs(diff) < 1e-12):
            p = 1.0
            st = 0.0
        else:
            res = wilcoxon(diff, alternative="greater", zero_method="wilcox")
            p = float(res.pvalue)
            st = float(res.statistic)
        raw_p.append(p)
        stats[name] = {"statistic": st, "p_raw": p, "median_diff_ms": float(np.median(diff) * 1000.0)}

    # Holm-Bonferroni adjustment
    order = np.argsort(raw_p)
    m = len(names)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, raw_p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    for name, p_adj in zip(names, adj):
        stats[name]["p_holm"] = float(p_adj)
    return stats


def warp_waveform_affine(
    sig: np.ndarray, fs: float, t0: float, dur_s: float, delta_s: float, ppm: float
) -> np.ndarray:
    """Waveform-level continuous CubicSpline resampling under affine clock model:
    t_ref - t_tgt = delta_s + (ppm*1e-6) * t_ref  =>  t_ref = (t_tgt + delta_s) / (1 - b).
    """
    b = ppm * 1e-6
    n_out = int(round(dur_s * fs))
    t_tgt = np.arange(n_out, dtype=np.float64) / fs
    t_src = t0 + (t_tgt + delta_s) / (1.0 - b)
    i_min = max(0, int(np.floor(t_src.min() * fs)) - 8)
    i_max = min(len(sig) - 1, int(np.ceil(t_src.max() * fs)) + 8)
    t_grid = np.arange(i_min, i_max + 1, dtype=np.float64) / fs
    cs = CubicSpline(t_grid, sig[i_min : i_max + 1], extrapolate=True)
    return cs(np.clip(t_src, t_grid[0], t_grid[-1]))


def warp_waveform_general(
    sig: np.ndarray,
    fs: float,
    t0: float,
    dur_s: float,
    delta_fn,
    jitter_s: float = 0.0,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Waveform-level CubicSpline resampling under arbitrary time-varying delta(t_ref) + jitter.
    Given delta(t_ref) = t_ref - t_tgt, solves t_ref(t_tgt) via fixed-point iteration (exact to 1e-12 s).
    Returns (warped_sig, true_delta_on_ref_grid_at_1hz).
    """
    n_out = int(round(dur_s * fs))
    t_tgt = np.arange(n_out, dtype=np.float64) / fs
    t_ref = t_tgt.copy()
    for _ in range(8):
        t_ref = t_tgt + delta_fn(t_ref)
    if jitter_s > 0.0:
        rng = np.random.default_rng(seed)
        t_ref = t_ref + rng.normal(0.0, jitter_s, size=t_ref.size)
    t_src = t0 + t_ref
    i_min = max(0, int(np.floor(t_src.min() * fs)) - 8)
    i_max = min(len(sig) - 1, int(np.ceil(t_src.max() * fs)) + 8)
    t_grid = np.arange(i_min, i_max + 1, dtype=np.float64) / fs
    cs = CubicSpline(t_grid, sig[i_min : i_max + 1], extrapolate=True)
    warped = cs(np.clip(t_src, t_grid[0], t_grid[-1]))
    t_eval = np.linspace(0.0, dur_s, 60)
    return warped, delta_fn(t_eval)
