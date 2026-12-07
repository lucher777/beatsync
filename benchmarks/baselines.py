"""Fair comparative baselines and single-scale ablations for E1 / E8.

All methods accept identical waveform inputs (or pre-detected events where appropriate)
and return predicted offset delta(t_ref) = t_ref - t_target at arbitrary query times.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from beatsync import (
    SyncConfig,
    detect_ecg_rpeaks,
    detect_ppg_peaks,
    dual_scale_xcorr,
    encode_gaussian_impulses,
    extract_topk_peaks,
    fft_xcorr,
    fit_ibi_ols_baseline,
    fit_single_peak_baseline,
    fit_theil_sen_drift,
    rescue_subperiod_peaks,
    synchronize_clocks,
)
from beatsync.types import CardiacEvents


def _rolling_zscore(x: np.ndarray, win_n: int) -> np.ndarray:
    """Fast rolling z-score normalization using cumulative sums."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n <= win_n:
        return (x - x.mean()) / (x.std() + 1e-9)
    pad_l = win_n // 2
    pad_r = win_n - 1 - pad_l
    xp = np.pad(x, (pad_l, pad_r), mode="edge")
    cs = np.concatenate([[0.0], np.cumsum(xp)])
    cs2 = np.concatenate([[0.0], np.cumsum(xp * xp)])
    mean = (cs[win_n:] - cs[:-win_n]) / win_n
    var = np.maximum((cs2[win_n:] - cs2[:-win_n]) / win_n - mean * mean, 0.0)
    return (x - mean) / (np.sqrt(var) + 1e-6)


def fit_sedys2026_baseline(
    ecg: np.ndarray,
    ppg: np.ndarray,
    fs_ecg: float,
    fs_ppg: float,
    max_lag_s: float = 1800.0,
    pat_prior_s: float = 0.250,
    grid_fs: float = 64.0,
) -> tuple[float, float]:
    """Faithful re-implementation of Sedys et al. (ECMS 2026) blind PPG-to-ECG alignment:
    1) PCHIP resampling onto common grid (64 Hz);
    2) 0.5-8.0 Hz bandpass filtering;
    3) Rolling z-score normalization (5-s window);
    4) Energy-normalized FFT cross-correlation for global constant offset (no drift model).
    """
    t_ecg = np.arange(len(ecg), dtype=np.float64) / fs_ecg
    t_ppg = np.arange(len(ppg), dtype=np.float64) / fs_ppg
    dur_e, dur_p = t_ecg[-1], t_ppg[-1]
    t_e_grid = np.arange(int(dur_e * grid_fs) + 1, dtype=np.float64) / grid_fs
    t_p_grid = np.arange(int(dur_p * grid_fs) + 1, dtype=np.float64) / grid_fs
    ecg_rs = PchipInterpolator(t_ecg, ecg)(np.clip(t_e_grid, t_ecg[0], t_ecg[-1]))
    ppg_rs = PchipInterpolator(t_ppg, ppg)(np.clip(t_p_grid, t_ppg[0], t_ppg[-1]))

    b, a = butter(2, [0.5 / (0.5 * grid_fs), 8.0 / (0.5 * grid_fs)], btype="band")
    ecg_f = filtfilt(b, a, ecg_rs)
    ppg_f = filtfilt(b, a, ppg_rs)

    ecg_z = _rolling_zscore(ecg_f, int(5.0 * grid_fs))
    ppg_z = _rolling_zscore(ppg_f, int(5.0 * grid_fs))
    # Rectify cardiac energy envelope (as raw bipolar ECG vs unipolar PPG can cancel in direct product)
    # Test both raw waveform correlation and rectified power; pick the higher peak-ratio peak per Sedys et al.
    bound = min(max_lag_s, min(dur_e, dur_p) * 0.65)
    lags1, c1 = fft_xcorr(ecg_z, ppg_z, -bound, bound, grid_fs_hz=grid_fs)
    lags2, c2 = fft_xcorr(np.abs(ecg_z), np.maximum(ppg_z, 0.0), -bound, bound, grid_fs_hz=grid_fs)
    p1 = float(np.max(c1)) / (float(np.std(c1)) + 1e-9)
    p2 = float(np.max(c2)) / (float(np.std(c2)) + 1e-9)
    lags, corr = (lags2, c2) if p2 >= p1 else (lags1, c1)
    top = extract_topk_peaks(lags, corr, grid_fs_hz=grid_fs, ptt_prior_s=pat_prior_s, top_k=1)
    return float(top[0].offset_s), 0.0


def _ibi_series(peaks_s: np.ndarray, dur_s: float, fs_hr: float = 4.0) -> np.ndarray:
    """Convert beat timestamps to uniformly sampled instantaneous IBI series at 4 Hz."""
    n = max(4, int(round(dur_s * fs_hr)))
    t_grid = np.arange(n, dtype=np.float64) / fs_hr
    if peaks_s.size < 4:
        return np.zeros(n, dtype=np.float64)
    mid_t = 0.5 * (peaks_s[:-1] + peaks_s[1:])
    ibis = np.diff(peaks_s)
    med = float(np.median(ibis))
    ibis = np.clip(ibis, 0.4 * med, 1.8 * med)
    return np.interp(t_grid, mid_t, ibis)


def fit_ibi_xcorr_affine_baseline(
    events: CardiacEvents,
    max_lag_s: float = 1800.0,
    max_drift_ppm: float = 1000.0,
    pat_prior_s: float = 0.250,
    fs_hr: float = 4.0,
) -> tuple[float, float]:
    """Classical IBI/HR time-series global + sliding-window cross-correlation + Theil-Sen."""
    s_ref = _ibi_series(events.ecg_rpeaks_s, events.ref_duration_s, fs_hr)
    s_tgt = _ibi_series(events.ppg_peaks_s, events.target_duration_s, fs_hr)
    bound = min(max_lag_s, min(events.ref_duration_s, events.target_duration_s) * 0.65)
    lags_c, corr_c = fft_xcorr(s_ref, s_tgt, -bound, bound, grid_fs_hz=fs_hr)
    coarse_lag = float(lags_c[int(np.argmax(corr_c))])
    sh = int(round(coarse_lag * fs_hr))

    win_n = int(round(90.0 * fs_hr))
    step_n = int(round(30.0 * fs_hr))
    ts_list, off_list = [], []
    for st in range(0, max(1, len(s_ref) - win_n + 1), step_n):
        stw = st + sh
        if stw < 0 or stw + win_n > len(s_tgt):
            continue
        lw, cw = fft_xcorr(s_ref[st : st + win_n], s_tgt[stw : stw + win_n], -6.0, 6.0, grid_fs_hz=fs_hr)
        top = extract_topk_peaks(lw + coarse_lag, cw, grid_fs_hz=fs_hr, ptt_prior_s=pat_prior_s, top_k=1)
        ts_list.append((st + 0.5 * win_n) / fs_hr)
        off_list.append(top[0].offset_s)
    if len(ts_list) < 3:
        return float(-(coarse_lag - pat_prior_s)), 0.0
    fit = fit_theil_sen_drift(
        np.asarray(ts_list), np.asarray(off_list), max_drift_ppm=max_drift_ppm, bootstrap_draws=0
    )
    return float(fit.intercept_s), float(fit.slope)


def fit_hr_dtw_baseline(
    events: CardiacEvents,
    max_lag_s: float = 1800.0,
    max_drift_ppm: float = 1000.0,
    pat_prior_s: float = 0.250,
    fs_hr: float = 2.0,
) -> tuple[float, float]:
    """Classical HR/IBI sequence coarse-locked Sakoe-Chiba DTW alignment + robust affine fit."""
    s_ref = _ibi_series(events.ecg_rpeaks_s, events.ref_duration_s, fs_hr)
    s_tgt = _ibi_series(events.ppg_peaks_s, events.target_duration_s, fs_hr)
    bound = min(max_lag_s, min(events.ref_duration_s, events.target_duration_s) * 0.65)
    lags_c, corr_c = fft_xcorr(s_ref, s_tgt, -bound, bound, grid_fs_hz=fs_hr)
    coarse_lag = float(lags_c[int(np.argmax(corr_c))])
    sh = int(round(coarse_lag * fs_hr))

    # Overlapping region after coarse shift
    r0 = max(0, -sh)
    t0 = max(0, sh)
    m = min(len(s_ref) - r0, len(s_tgt) - t0)
    if m < 30:
        return float(-(coarse_lag - pat_prior_s)), 0.0
    # Downsample to <= 600 points for exact Sakoe-Chiba banded DTW
    stride = max(1, m // 600)
    a = s_ref[r0 : r0 + m : stride]
    b = s_tgt[t0 : t0 + m : stride]
    a = (a - a.mean()) / (a.std() + 1e-9)
    b = (b - b.mean()) / (b.std() + 1e-9)
    n = len(a)
    band = max(10, int(round(10.0 * fs_hr / stride)))
    inf = 1e18
    dp = np.full((n + 1, n + 1), inf, dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        j_lo = max(1, i - band)
        j_hi = min(n, i + band)
        ai = a[i - 1]
        for j in range(j_lo, j_hi + 1):
            cost = abs(ai - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    # Backtrack warping path
    i, j = n, n
    pi, pj = [], []
    while i > 0 and j > 0:
        pi.append(i - 1)
        pj.append(j - 1)
        cands = (dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1])
        step = int(np.argmin(cands))
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    tr = (r0 + np.asarray(pi[::-1], dtype=np.float64) * stride) / fs_hr
    tt = (t0 + np.asarray(pj[::-1], dtype=np.float64) * stride) / fs_hr
    offs = (tr - tt) + pat_prior_s
    # Subsample 80 points for fast Theil-Sen
    idx = np.linspace(0, len(tr) - 1, min(80, len(tr))).astype(int)
    fit = fit_theil_sen_drift(tr[idx], offs[idx], max_drift_ppm=max_drift_ppm, bootstrap_draws=0)
    return float(fit.intercept_s), float(fit.slope)


def fit_event_ransac_baseline(
    events: CardiacEvents,
    config: SyncConfig | None = None,
    seed: int = 2026,
) -> tuple[float, float]:
    """Event-set robust affine registration: coarse lock -> nearest-beat pairing -> RANSAC affine fit."""
    cfg = config or SyncConfig(bootstrap_draws=0)
    fs = cfg.grid_fs_hz
    hb_ref = encode_gaussian_impulses(events.ecg_rpeaks_s, events.ref_duration_s, fs, cfg.coarse_sigma_s)
    hb_tgt = encode_gaussian_impulses(events.ppg_peaks_s, events.target_duration_s, fs, cfg.coarse_sigma_s)
    bound = min(cfg.max_coarse_lag_s, min(events.ref_duration_s, events.target_duration_s) * 0.65)
    lags_c, corr_c = fft_xcorr(hb_ref, hb_tgt, -bound, bound, grid_fs_hz=fs)
    lag_c = float(lags_c[int(np.argmax(corr_c))])
    d0 = float(cfg.ptt_prior_s - lag_c)

    p_sh = events.ppg_peaks_s - lag_c
    idx_p = np.searchsorted(p_sh, events.ecg_rpeaks_s)
    pair_t, pair_y = [], []
    for r_time, pos in zip(events.ecg_rpeaks_s, idx_p):
        best_err = 0.45
        best_dp = None
        for jp in (pos - 1, pos, pos + 1):
            if 0 <= jp < events.n_ppg:
                err = abs((events.ppg_peaks_s[jp] - lag_c) - r_time)
                if err < best_err:
                    best_err = err
                    best_dp = (float(r_time) + cfg.ptt_prior_s) - float(events.ppg_peaks_s[jp])
        if best_dp is not None:
            pair_t.append(float(r_time))
            pair_y.append(float(best_dp))
    if len(pair_t) < 10:
        return d0, 0.0
    t_arr = np.asarray(pair_t, dtype=np.float64)
    y_arr = np.asarray(pair_y, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = t_arr.size
    best_inliers = None
    best_cnt = -1
    slope_bound = cfg.max_drift_ppm * 1e-6
    for _ in range(250):
        i, j = rng.integers(0, n, size=2)
        dt = t_arr[j] - t_arr[i]
        if abs(dt) < 60.0:
            continue
        b = (y_arr[j] - y_arr[i]) / dt
        if abs(b) > slope_bound:
            continue
        a = y_arr[i] - b * t_arr[i]
        inl = np.abs(y_arr - (a + b * t_arr)) <= 0.060
        cnt = int(np.sum(inl))
        if cnt > best_cnt:
            best_cnt = cnt
            best_inliers = inl
    if best_inliers is None or best_cnt < 5:
        return d0, 0.0
    b, a = np.polyfit(t_arr[best_inliers], y_arr[best_inliers], 1)
    b = float(np.clip(b, -slope_bound, slope_bound))
    a = float(np.median(y_arr[best_inliers] - b * t_arr[best_inliers]))
    return a, b


def fit_single_scale_coarse_only(events: CardiacEvents, config: SyncConfig) -> tuple[float, float]:
    """Single-scale ablation: wide kernel (120 ms) used for BOTH coarse lock and fine sliding windows."""
    cfg_w = SyncConfig(
        coarse_sigma_s=config.coarse_sigma_s,
        fine_sigma_s=config.coarse_sigma_s,
        ptt_prior_s=config.ptt_prior_s,
        window_s=config.window_s,
        step_s=config.step_s,
        max_coarse_lag_s=config.max_coarse_lag_s,
        bootstrap_draws=0,
    )
    res = synchronize_clocks(events=events, config=cfg_w)
    return float(res.drift_fit.intercept_s), float(res.drift_fit.slope)


def fit_single_scale_fine_only(events: CardiacEvents, config: SyncConfig) -> tuple[float, float]:
    """Single-scale ablation: narrow kernel (35 ms) used for BOTH coarse lock and fine sliding windows."""
    cfg_n = SyncConfig(
        coarse_sigma_s=config.fine_sigma_s,
        fine_sigma_s=config.fine_sigma_s,
        ptt_prior_s=config.ptt_prior_s,
        window_s=config.window_s,
        step_s=config.step_s,
        max_coarse_lag_s=config.max_coarse_lag_s,
        bootstrap_draws=0,
    )
    res = synchronize_clocks(events=events, config=cfg_n)
    return float(res.drift_fit.intercept_s), float(res.drift_fit.slope)
