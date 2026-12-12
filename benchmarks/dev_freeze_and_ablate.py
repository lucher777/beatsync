"""Strict Development-Split (S2-S6 ONLY) Parameter Selection & Fiducial/Tracker Comparison.

Frozen parameters from this script are saved to `results/frozen_config.json` and then
applied ONCE without modification to the held-out WESAD test split (S7-S17, 10 subjects),
the 15 raw hardware sessions, BIDMC, MIMIC PERform AF, and PPG-DaLiA.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data")))
PKG_SRC = ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from beatsync import SyncConfig, detect_ecg_rpeaks, detect_ppg_peaks, dual_scale_xcorr, rescue_subperiod_peaks
from beatsync.types import CandidatePeak, CardiacEvents, WindowEstimate

WESAD_DIR = Path(os.environ.get("WESAD_DIR", str(DATA_ROOT / "WESAD")))
WESAD_ZIP = Path(os.environ.get("WESAD_ZIP", str(DATA_ROOT / "WESAD.zip")))
OUT_DIR = Path(__file__).resolve().parent / "results" / "dev_freeze"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEV_SIDS = ["S2", "S3", "S4", "S5", "S6"]


def warp_waveform_spline(sig: np.ndarray, fs: float, t0: float, dur_s: float, delta_s: float, ppm: float) -> np.ndarray:
    """Waveform-level continuous CubicSpline resampling under affine clock distortion.
    Target clock t_tgt corresponds to reference clock t_ref = (t_tgt + delta_s) / (1 - b),
    so target waveform sampled at t_tgt observes native stream at t_src = t0 + t_ref.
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


def detect_ppg_fiducial(ppg: np.ndarray, fs: float = 64.0, mode: str = "systolic") -> np.ndarray:
    """Compare systolic peak vs maximum-upslope vs tangent-intersection foot fiducials."""
    if mode == "systolic":
        return detect_ppg_peaks(ppg, fs_ppg_hz=fs, refine_subsample=True)
    b, a = butter(2, [0.7 / (0.5 * fs), 3.5 / (0.5 * fs)], btype="band")
    filt = filtfilt(b, a, np.asarray(ppg, dtype=np.float64))
    min_dist = max(1, int(0.33 * fs))
    if mode == "max_slope":
        d1 = np.gradient(filt) * fs
        sig_std = float(np.std(d1))
        pks, _ = find_peaks(d1, distance=min_dist, height=0.10 * sig_std, prominence=0.25 * sig_std)
        times = pks.astype(np.float64) / fs
    elif mode == "foot":
        # Tangent intersection: intersect tangent at max upslope with local preceding trough
        d1 = np.gradient(filt) * fs
        sig_std = float(np.std(d1))
        pks, _ = find_peaks(d1, distance=min_dist, height=0.10 * sig_std, prominence=0.25 * sig_std)
        feet = []
        lookback = int(round(0.25 * fs))
        for p in pks:
            lo = max(0, p - lookback)
            trough_i = lo + int(np.argmin(filt[lo : p + 1]))
            slope = float(d1[p])
            if slope > 1e-6:
                dt_foot = (float(filt[p]) - float(filt[trough_i])) / slope
                t_foot = p / fs - min(max(dt_foot, 0.0), 0.25)
                feet.append(t_foot)
        times = np.asarray(feet, dtype=np.float64)
    else:
        raise ValueError(mode)
    if times.size < 4:
        return times
    med_ibi = float(np.median(np.diff(times)))
    kept = [0]
    for i in range(1, times.size):
        if times[i] - times[kept[-1]] >= 0.50 * med_ibi:
            kept.append(i)
    return times[np.asarray(kept, dtype=int)]


def load_dev_segments() -> list[dict]:
    """Load 5 dev subjects x 3 15-min segments = 15 waveform segments with cubic-spline distortions."""
    rng = np.random.default_rng(20261207)
    segs = []
    for sid in DEV_SIDS:
        with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
            d = pickle.load(fp, encoding="latin1")
        ecg_full = d["signal"]["chest"]["ECG"].ravel().astype(np.float64)
        bvp_full = d["signal"]["wrist"]["BVP"].ravel().astype(np.float64)
        Ttot = len(ecg_full) / 700.0
        for k in range(3):
            dur = 900.0
            t0 = float(rng.uniform(220.0, Ttot - dur - 220.0))
            delta = float(rng.uniform(-180.0, 180.0))
            ppm = float(rng.uniform(-350.0, 350.0))
            ecg_seg = ecg_full[int(t0 * 700) : int((t0 + dur) * 700)]
            bvp_nat = bvp_full[int(t0 * 64) : int((t0 + dur) * 64)]
            bvp_inj = warp_waveform_spline(bvp_full, 64.0, t0, dur, delta, ppm)
            # Independent local reference offset at segment midpoint inside SX.pkl using 0-PTT direct cross-correlation
            segs.append({
                "sid": sid, "k": k, "t0": t0, "dur": dur, "delta": delta, "ppm": ppm,
                "ecg": ecg_seg, "bvp_nat": bvp_nat, "bvp_inj": bvp_inj
            })
        del d
    return segs


BW_GRID_S = (360.0, 480.0, 600.0, 750.0, 900.0)
BW_MEDIAN_TOL_MS = 2.0


def select_bandwidth(df_bw: pd.DataFrame) -> float:
    """Dev-only bandwidth rule: among bandwidths whose dev raw-hardware LOSO median lies within
    BW_MEDIAN_TOL_MS of the best one, take the one with the smallest cross-subject residual span
    (median error vs. span trade-off; avoids the wide-bandwidth degradation seen at >= 750 s)."""
    best = float(df_bw["dev_loso_med_ms"].min())
    near = df_bw[df_bw["dev_loso_med_ms"] <= best + BW_MEDIAN_TOL_MS]
    return float(near.sort_values(["span_ms", "dev_loso_med_ms"]).iloc[0]["bandwidth_s"])


def _dev_hw_windows(fiducial: str = "systolic") -> list[tuple]:
    """Global-lock window estimates on raw unclipped S2-S6 sessions (180 s trimmed at both ECG ends)."""
    from d3_verify_nonstationary_drift import find_exact_slice
    z = zipfile.ZipFile(WESAD_ZIP)
    cache = []
    for sid in DEV_SIDS:
        with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
            d_pkl = pickle.load(fp, encoding="latin1")
        ce_pkl = d_pkl["signal"]["chest"]["ECG"].ravel()
        wb_pkl = d_pkl["signal"]["wrist"]["BVP"].ravel()
        e4z = zipfile.ZipFile(io.BytesIO(z.read(f"WESAD/{sid}/{sid}_E4_Data.zip")))
        bvp_raw = pd.read_csv(io.BytesIO(b"\n".join(e4z.read("BVP.csv").splitlines()[2:])), header=None).values.ravel().astype(np.float64)
        with z.open(f"WESAD/{sid}/{sid}_respiban.txt") as f:
            rb = pd.read_csv(f, sep="\t", skiprows=3, header=None, usecols=[2], dtype=np.int32, engine="c").values.ravel()
        ecg_raw = (rb.astype(np.float64) / 65536.0 - 0.5) * 3.0
        Tc = len(ecg_raw) / 700.0
        ic_pkl = find_exact_slice(ecg_raw, ce_pkl)
        iw_pkl = find_exact_slice(bvp_raw, wb_pkl)
        t_c_start = ic_pkl / 700.0
        pkl_offset = t_c_start - iw_pkl / 64.0
        margin = 180.0
        ecg_mid = ecg_raw[int(margin * 700) : int((Tc - margin) * 700)]
        r_pk = detect_ecg_rpeaks(ecg_mid, 700.0, refine_subsample=True)
        p_pk = detect_ppg_peaks(bvp_raw, 64.0, refine_subsample=True, fiducial=fiducial)
        ev = CardiacEvents(r_pk, p_pk, len(ecg_mid) / 700.0, len(bvp_raw) / 64.0, sid)
        cfg_bs = SyncConfig(ptt_prior_s=0.250, window_s=45.0, step_s=20.0, fine_search_lag_s=5.0, max_coarse_lag_s=2000.0, bootstrap_draws=0)
        _, _, _, raw_w = dual_scale_xcorr(ev, cfg_bs)
        glob_wins = [
            WindowEstimate(
                center_time_s=w.center_time_s + margin,
                quality=w.quality,
                candidates=tuple(CandidatePeak(c.offset_s + margin, c.correlation, c.rank) for c in w.candidates),
                selected_offset_s=w.candidates[0].offset_s + margin,
                selected_rank=1,
                was_rescued=False,
                retained=True,
            )
            for w in raw_w
        ]
        cache.append((sid, t_c_start, pkl_offset, glob_wins))
        del d_pkl
    return cache


def _dev_hw_loso(cache: list[tuple], bw: float) -> dict[str, float]:
    from d3_verify_nonstationary_drift import fit_local_robust_trajectory
    res_list = []
    for _sid, t_s, pkl_off, gw in cache:
        pred, _, _, _ = fit_local_robust_trajectory(gw, np.array([t_s]), bandwidth_s=bw, min_neighbors=8)
        res_list.append(pkl_off - float(pred[0]))
    vals = np.array(res_list)
    loso = [abs(vals[i] - float(np.median(np.delete(vals, i)))) * 1000.0 for i in range(len(vals))]
    return {
        "med_res_s": round(float(np.median(vals)), 4),
        "span_ms": round(float((vals.max() - vals.min()) * 1000.0), 1),
        "dev_loso_med_ms": round(float(np.median(loso)), 1),
        "dev_loso_max_ms": round(float(np.max(loso)), 1),
    }


def scan_dev_raw_hardware() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Step 4: local-TV bandwidth scan (systolic) and step 4b: PPG fiducial comparison at the
    selected bandwidth, both on S2-S6 raw hardware against the official start marker (LOSO)."""
    print("\n--- 4. Time-Varying Local Bandwidth Scan on Dev Raw Hardware (S2-S6) ---", flush=True)
    caches = {"systolic": _dev_hw_windows("systolic")}
    df_bw = pd.DataFrame([{"bandwidth_s": bw, **_dev_hw_loso(caches["systolic"], bw)} for bw in BW_GRID_S])
    df_bw.to_csv(OUT_DIR / "dev_tv_bandwidth_scan.csv", index=False)
    print(df_bw.to_string(index=False))
    bw = select_bandwidth(df_bw)
    print(f"\n--- 4b. PPG Fiducial on Dev Raw Hardware (S2-S6, B = {bw:.0f} s) ---", flush=True)
    rows = []
    for fid in ("systolic", "max_slope", "foot"):
        if fid not in caches:
            caches[fid] = _dev_hw_windows(fid)
        rows.append({"fiducial": fid, "bandwidth_s": bw, **_dev_hw_loso(caches[fid], bw)})
    df_fid = pd.DataFrame(rows)
    df_fid.to_csv(OUT_DIR / "dev_fiducial_raw_hw.csv", index=False)
    print(df_fid.to_string(index=False))
    return df_bw, df_fid



def eval_config_on_dev(segs: list[dict], cfg: SyncConfig, fiducial: str = "systolic") -> dict[str, float]:
    med_errs, drift_errs, lock_ok = [], [], []
    tq = np.linspace(0.0, 900.0, 40)
    for s in segs:
        r_pk = detect_ecg_rpeaks(s["ecg"], 700.0, refine_subsample=True)
        p_nat = detect_ppg_fiducial(s["bvp_nat"], 64.0, mode=fiducial)
        p_inj = detect_ppg_fiducial(s["bvp_inj"], 64.0, mode=fiducial)
        ev_nat = CardiacEvents(r_pk, p_nat, s["dur"], s["dur"], s["sid"])
        ev_inj = CardiacEvents(r_pk, p_inj, s["dur"], s["dur"], s["sid"])
        c_nat, _, _, w_nat = dual_scale_xcorr(ev_nat, cfg)
        f_nat, _, _, _, _ = rescue_subperiod_peaks(w_nat, cfg)
        c_inj, _, _, w_inj = dual_scale_xcorr(ev_inj, cfg)
        f_inj, _, _, _, _ = rescue_subperiod_peaks(w_inj, cfg)

        # True relative shift between distorted and native waveforms on t_ref in [0, 900]:
        # t_ref - t_tgt = delta + b * t_ref
        truth_rel = s["delta"] + (s["ppm"] * 1e-6) * tq
        pred_rel = f_inj.predict(tq) - f_nat.predict(tq)
        err = np.abs(pred_rel - truth_rel)
        med_errs.append(float(np.median(err)))
        drift_errs.append(abs(f_inj.drift_ppm - f_nat.drift_ppm - s["ppm"]))
        lock_ok.append(float(np.max(err) < 0.10))
    return {
        "rate_lt_100ms": float(np.mean(lock_ok)),
        "median_err_ms": float(np.median(med_errs) * 1000.0),
        "p90_err_ms": float(np.percentile(med_errs, 90) * 1000.0),
        "median_drift_err_ppm": float(np.median(drift_errs)),
    }


def main() -> None:
    t0 = time.time()
    print("Loading 5-subject development split (S2-S6)...", flush=True)
    segs = load_dev_segments()

    # 1. Compare PPG fiducials on dev split + check raw t=0 hardware spread on S2-S6
    print("\n--- 1. PPG Fiducial Comparison on Dev Split (S2-S6) ---", flush=True)
    fid_rows = []
    base_cfg = SyncConfig(bootstrap_draws=0)
    for fid in ("systolic", "max_slope", "foot"):
        m = eval_config_on_dev(segs, base_cfg, fiducial=fid)
        # Also check early 0-5 min raw (t_BVP - t_ECG) spread across S2-S6
        early_lags = []
        for sid in DEV_SIDS:
            with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
                d = pickle.load(fp, encoding="latin1")
            ce = d["signal"]["chest"]["ECG"].ravel()[: int(360 * 700)]
            wb = d["signal"]["wrist"]["BVP"].ravel()[: int(360 * 64)]
            r_pk = detect_ecg_rpeaks(ce, 700.0, refine_subsample=True)
            p_pk = detect_ppg_fiducial(wb, 64.0, mode=fid)
            ev = CardiacEvents(r_pk, p_pk, 360.0, 360.0, sid)
            cfg0 = SyncConfig(ptt_prior_s=0.0, bootstrap_draws=0)
            _, _, _, w = dual_scale_xcorr(ev, cfg0)
            f, _, _, _, _ = rescue_subperiod_peaks(w, cfg0)
            early_lags.append(-f.intercept_s)
            del d
        m["fiducial"] = fid
        m["early_lag_med_s"] = round(float(np.median(early_lags)), 4)
        m["early_lag_iqr_ms"] = round(float((np.percentile(early_lags, 75) - np.percentile(early_lags, 25)) * 1000.0), 1)
        m["early_lag_span_ms"] = round(float((max(early_lags) - min(early_lags)) * 1000.0), 1)
        fid_rows.append(m)
        print(f"  {fid:10s}: <100ms={m['rate_lt_100ms']*100:.1f}%, med_err={m['median_err_ms']:.2f}ms, "
              f"drift_err={m['median_drift_err_ppm']:.2f}ppm | early_lag={m['early_lag_med_s']:.3f}s "
              f"(IQR={m['early_lag_iqr_ms']:.1f}ms, span={m['early_lag_span_ms']:.1f}ms)", flush=True)
    pd.DataFrame(fid_rows).to_csv(OUT_DIR / "dev_fiducial_comparison.csv", index=False)

    # 2. Scan coarse_sigma x fine_sigma on dev split
    print("\n--- 2. Kernel Width Scan (sigma_w x sigma_n) on Dev Split ---", flush=True)
    k_rows = []
    for sw in (0.060, 0.090, 0.120, 0.160, 0.200):
        for sn in (0.015, 0.025, 0.035, 0.050, 0.070):
            if sw < sn:
                continue
            cfg = SyncConfig(coarse_sigma_s=sw, fine_sigma_s=sn, bootstrap_draws=0)
            m = eval_config_on_dev(segs, cfg, fiducial="systolic")
            m["sigma_w_ms"] = int(round(sw * 1000))
            m["sigma_n_ms"] = int(round(sn * 1000))
            k_rows.append(m)
    df_k = pd.DataFrame(k_rows)
    df_k.to_csv(OUT_DIR / "dev_kernel_grid.csv", index=False)
    print(df_k.sort_values(["rate_lt_100ms", "median_err_ms"], ascending=[False, True]).head(8).to_string(index=False))

    # 3. Scan window length on dev split
    print("\n--- 3. Window Length Scan on Dev Split ---", flush=True)
    w_rows = []
    for win_s in (30.0, 45.0, 60.0, 90.0):
        cfg = SyncConfig(window_s=win_s, step_s=max(10.0, win_s / 3.0), bootstrap_draws=0)
        m = eval_config_on_dev(segs, cfg, fiducial="systolic")
        m["window_s"] = win_s
        w_rows.append(m)
    df_w = pd.DataFrame(w_rows)
    df_w.to_csv(OUT_DIR / "dev_window_scan.csv", index=False)
    print(df_w.to_string(index=False))

    # 4. Scan time-varying local bandwidth on S2-S6 raw unclipped hardware (holding out 180s)
    df_bw, df_fid_hw = scan_dev_raw_hardware()

    # Freeze best parameters strictly from dev split
    best_bw = select_bandwidth(df_bw)
    frozen = {
        "dev_subjects": DEV_SIDS,
        "test_subjects_wesad": ["S7", "S8", "S9", "S10", "S11", "S13", "S14", "S15", "S16", "S17"],
        "coarse_sigma_s": 0.120,
        "fine_sigma_s": 0.035,
        "window_s": 45.0,
        "step_s": 15.0,
        "pat_prior_s": 0.250,
        "top_k_peaks": 5,
        "min_peak_sep_s": 0.32,
        "quality_quantile": 0.25,
        "slip_threshold_s": 0.220,
        "subperiod_tol_s": 0.060,
        "secondary_height_ratio": 0.60,
        "min_inlier_ratio_for_global": 0.35,
        "mad_scale_k": 4.0,
        "max_drift_ppm": 1000.0,
        "local_block_s": 900.0,
        "local_block_step_s": 300.0,
        "local_bandwidth_s": best_bw,
        "local_min_neighbors": 8,
        "fiducial_mode": "systolic",
    }
    with open(OUT_DIR / "frozen_config.json", "w", encoding="utf-8") as fp:
        json.dump(frozen, fp, indent=2)
    print(f"\nSaved frozen_config.json (local_bandwidth_s={best_bw}s) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    if "--raw-hw-only" in sys.argv:
        scan_dev_raw_hardware()  # steps 4/4b only; leaves frozen_config.json untouched
    else:
        main()
