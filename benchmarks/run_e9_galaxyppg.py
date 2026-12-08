"""E9 Second Raw Asynchronous Wearable Hardware Benchmark: GalaxyPPG (KAIST, Sci. Data 2025).

Evaluates frozen WESAD dev-split parameters (`results/dev_freeze/frozen_config.json`, ZERO retuning)
on real untethered multi-device sessions from GalaxyPPG (Zenodo 10.5281/zenodo.14635823, CC BY 4.0):
  - Polar H10 chest ECG (130 Hz) vs. Samsung Galaxy Watch 5 consumer smartwatch wrist PPG (25 Hz), n = 23 (P02-P24)
  - Polar H10 chest ECG (130 Hz) vs. Empatica E4 wrist PPG (64 Hz), n = 23 paired (P02-P24; P01 also audited)

Independent non-cardiac ground truth:
  - Polar H10 ECG and ACC share the Polar internal nanosecond clock (`sensorTimestamp`), removing the
    ~0.78 s Android BLE `phoneTimestamp` offset between Polar's ECG and ACC streams.
  - Galaxy Watch 5 PPG and ACC share the watch clock (`timestamp`); Empatica E4 BVP and ACC share the E4 clock.
  - Cross-correlating log-compressed dynamic ACC envelopes (2.5 s coarse macro -> 0.5 s refined transition)
    between chest (Polar H10) and wrist (GW5 / E4) provides a 100% non-cardiac physical reference.
  - Cardiac synchronization methods receive ONLY single-device local-clock waveforms starting at t = 0
    (no UTC timestamps, no cross-device start offsets, no ACC).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data")))
PKG_SRC = ROOT / "src"
EXP_DIR = Path(__file__).resolve().parent
for p in (str(PKG_SRC), str(EXP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from beatsync import (
    SyncConfig,
    detect_cardiac_events,
    fit_ibi_ols_baseline,
    fit_single_peak_baseline,
    synchronize_clocks,
)
from baselines import (
    fit_event_ransac_baseline,
    fit_hr_dtw_baseline,
    fit_ibi_xcorr_affine_baseline,
    fit_sedys2026_baseline,
    fit_single_scale_coarse_only,
    fit_single_scale_fine_only,
)
from nonideal_and_stats import cluster_bootstrap_median_ci, wilcoxon_holm

GALAXY_DIR = Path(
    os.environ.get(
        "GALAXYPPG_DIR",
        str(DATA_ROOT / "galaxy_ppg" / "Dataset"),
    )
)
OUT_DIR = EXP_DIR / "results" / "e9_galaxyppg"
OUT_DIR.mkdir(parents=True, exist_ok=True)
WESAD_DEV_E4_CAL_S = 1.377  # Single constant calibrated on WESAD dev split (S2-S6) only


def load_frozen_cfg() -> tuple[SyncConfig, SyncConfig]:
    with open(EXP_DIR / "results" / "dev_freeze" / "frozen_config.json", encoding="utf-8") as fp:
        f = json.load(fp)
    cfg_aff = SyncConfig(
        coarse_sigma_s=f["coarse_sigma_s"],
        fine_sigma_s=f["fine_sigma_s"],
        ptt_prior_s=f["pat_prior_s"],
        window_s=f["window_s"],
        step_s=f["step_s"],
        top_k_peaks=f["top_k_peaks"],
        min_peak_sep_s=f["min_peak_sep_s"],
        quality_quantile=f["quality_quantile"],
        slip_threshold_s=f["slip_threshold_s"],
        subperiod_tol_s=f["subperiod_tol_s"],
        secondary_height_ratio=f["secondary_height_ratio"],
        min_inlier_ratio_for_global=f["min_inlier_ratio_for_global"],
        mad_scale_k=f["mad_scale_k"],
        max_drift_ppm=f["max_drift_ppm"],
        local_block_s=f["local_block_s"],
        local_block_step_s=f["local_block_step_s"],
        local_bandwidth_s=f["local_bandwidth_s"],
        local_min_neighbors=f["local_min_neighbors"],
        ppg_fiducial=f["fiducial_mode"],
        trajectory_mode="affine",
        bootstrap_draws=0,
    )
    cfg_tv = SyncConfig(**{**cfg_aff.to_dict(), "trajectory_mode": "local_robust"})
    return cfg_aff, cfg_tv


def load_uniform(t_s: np.ndarray, vals: np.ndarray, fs: float) -> tuple[float, float, np.ndarray]:
    order = np.argsort(t_s)
    t_s = t_s[order]
    vals = vals[order]
    uniq = np.concatenate([[True], np.diff(t_s) > 1e-6])
    t_s = t_s[uniq]
    vals = vals[uniq]
    t0 = float(t_s[0])
    dur = float(t_s[-1] - t0)
    grid = t0 + np.arange(int(np.floor(dur * fs)), dtype=np.float64) / fs
    return t0, dur, np.interp(grid, t_s, vals)


def log_acc_env(xyz: np.ndarray, fs: float = 25.0, smooth_s: float = 0.5) -> np.ndarray:
    mag = np.linalg.norm(xyz, axis=1)
    mag_g = mag / max(float(np.median(mag)), 1e-6) - 1.0
    nyq = 0.5 * fs
    b, a = butter(2, [0.3 / nyq, min(8.0, 0.45 * fs) / nyq], btype="band")
    dyn = np.abs(filtfilt(b, a, mag_g))
    k = max(1, int(round(smooth_s * fs)))
    sm = np.convolve(dyn, np.ones(k) / k, mode="same")
    env = np.log1p(sm * 20.0)
    return (env - env.mean()) / (env.std() + 1e-9)


def xcorr_win(a: np.ndarray, b: np.ndarray, fs: float, center_s: float, half_s: float) -> tuple[float, float]:
    n = 1
    while n < len(a) + len(b):
        n *= 2
    cc = np.fft.irfft(np.fft.rfft(b, n) * np.conj(np.fft.rfft(a, n)), n)
    m0 = int(round((center_s - half_s) * fs))
    m1 = int(round((center_s + half_s) * fs))
    lags = np.arange(m0, m1 + 1)
    vals = np.array([cc[m % n] for m in lags]) / max(min(len(a), len(b)), 1)
    im = int(np.argmax(vals))
    if 0 < im < len(vals) - 1:
        y0, y1, y2 = vals[im - 1], vals[im], vals[im + 1]
        d = y0 - 2.0 * y1 + y2
        db = 0.5 * (y0 - y2) / d if abs(d) > 1e-12 else 0.0
    else:
        db = 0.0
    return (lags[im] + db) / fs, float(vals[im])


def measure_acc_ref(pa: np.ndarray, ga: np.ndarray, fs: float = 25.0) -> tuple[float, float, float, float, float]:
    l0, p0 = xcorr_win(log_acc_env(pa, fs, 2.5), log_acc_env(ga, fs, 2.5), fs, 0.0, 15.0)
    l05, p05 = xcorr_win(log_acc_env(pa, fs, 0.5), log_acc_env(ga, fs, 0.5), fs, l0, 0.5)
    l10, _ = xcorr_win(log_acc_env(pa, fs, 1.0), log_acc_env(ga, fs, 1.0), fs, l0, 0.5)
    return l0, l10, l05, p0, p05


def summarize_and_save(df_det: pd.DataFrame) -> None:
    sum_rows = []
    for (pair, m), grp in df_det.groupby(["pair", "method"], sort=False):
        med, lo, hi = cluster_bootstrap_median_ci(grp["loso_err_ms"].to_numpy(), grp["pid"].to_numpy())
        med1, _, _ = cluster_bootstrap_median_ci(grp["loso_err_1s_ms"].to_numpy(), grp["pid"].to_numpy())
        p90 = float(np.percentile(grp["loso_err_ms"], 90))
        mx = float(np.max(grp["loso_err_ms"]))
        r100 = float(np.mean(grp["loso_err_ms"] < 100.0) * 100.0)
        r300_fail = int(np.sum(grp["loso_err_ms"] > 300.0))
        med_res = float(np.median(grp["signed_res_05_s"]))
        iqr_res = float(np.percentile(grp["signed_res_05_s"], 75) - np.percentile(grp["signed_res_05_s"], 25)) * 1000.0
        sum_rows.append(
            {
                "pair": pair,
                "method": m,
                "n": len(grp),
                "med_res_s": round(med_res, 3),
                "iqr_ms": round(iqr_res, 1),
                "loso_med_ms": round(med, 1),
                "ci_lo": round(lo, 1),
                "ci_hi": round(hi, 1),
                "loso_p90_ms": round(p90, 1),
                "loso_max_ms": round(mx, 1),
                "rate_100ms_pct": round(r100, 1),
                "n_gt300ms": r300_fail,
                "loso_1s_ref_ms": round(med1, 1),
            }
        )
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "e9_galaxyppg_summary.csv", index=False)

    # One-sided Wilcoxon + Holm in seconds (so median_diff_ms is exact in ms)
    for pair in ("Polar_GW5", "Polar_E4"):
        sub = df_det[df_det["pair"] == pair]
        bs_s = sub[sub["method"] == "beatsync (Local-TV)"].sort_values("pid")["loso_err_ms"].to_numpy() / 1000.0
        comp_s = {}
        for m in df_sum[df_sum["pair"] == pair]["method"]:
            if m == "beatsync (Local-TV)":
                continue
            comp_s[m] = sub[sub["method"] == m].sort_values("pid")["loso_err_ms"].to_numpy() / 1000.0
        res_w = wilcoxon_holm(bs_s, comp_s)
        with open(OUT_DIR / f"e9_wilcoxon_{pair.lower()}.json", "w", encoding="utf-8") as fp:
            json.dump(res_w, fp, indent=2)

    # Zero-shot WESAD S2-S6 -> GalaxyPPG E4 transfer summary
    e4_tv = df_det[(df_det["pair"] == "Polar_E4") & (df_det["method"] == "beatsync (Local-TV)")]
    zs_err_ms = np.abs(e4_tv["signed_res_05_s"].to_numpy() - WESAD_DEV_E4_CAL_S) * 1000.0
    m_z, lo_z, hi_z = cluster_bootstrap_median_ci(zs_err_ms, e4_tv["pid"].to_numpy())
    transfer_info = {
        "wesad_dev_cal_s": WESAD_DEV_E4_CAL_S,
        "n_subj": int(len(zs_err_ms)),
        "median_ms": round(m_z, 1),
        "ci_lo_ms": round(lo_z, 1),
        "ci_hi_ms": round(hi_z, 1),
        "p90_ms": round(float(np.percentile(zs_err_ms, 90)), 1),
        "max_ms": round(float(np.max(zs_err_ms)), 1),
        "rate_100ms_pct": round(float(np.mean(zs_err_ms < 100.0) * 100.0), 1),
    }
    with open(OUT_DIR / "e9_wesad_to_galaxyppg_e4_transfer.json", "w", encoding="utf-8") as fp:
        json.dump(transfer_info, fp, indent=2)
    print("Saved summary, Wilcoxon (ms-corrected), and cross-lab transfer JSON:", transfer_info)


def run_e9_galaxyppg() -> None:
    t0 = time.time()
    cfg_aff, cfg_tv = load_frozen_cfg()
    detail_rows = []
    subj_meta = []

    for pid in [f"P{i:02d}" for i in range(2, 25)]:
        p = GALAXY_DIR / pid
        df_ecg = pd.read_csv(p / "PolarH10/ECG.csv")
        df_pacc = pd.read_csv(p / "PolarH10/ACC.csv")
        df_gw = pd.read_csv(p / "GalaxyWatch/PPG.csv")
        df_gwacc = pd.read_csv(p / "GalaxyWatch/ACC.csv")
        df_e4 = pd.read_csv(p / "E4/BVP.csv")
        df_e4acc = pd.read_csv(p / "E4/ACC.csv")

        s0_ecg = float(df_ecg["sensorTimestamp"].iloc[0])
        anchor_utc = float(df_ecg["phoneTimestamp"].iloc[0]) / 1000.0 - 32400.0
        t_ecg = anchor_utc + (df_ecg["sensorTimestamp"].to_numpy(np.float64) - s0_ecg) / 1e9
        t_pacc = anchor_utc + (df_pacc["sensorTimestamp"].to_numpy(np.float64) - s0_ecg) / 1e9
        t_gw = df_gw["timestamp"].to_numpy(np.float64) / 1000.0
        t_gwacc = df_gwacc["timestamp"].to_numpy(np.float64) / 1000.0
        t_e4 = df_e4["timestamp"].to_numpy(np.float64) / 1e6
        t_e4acc = df_e4acc["timestamp"].to_numpy(np.float64) / 1e6

        t0_e, dur_e, ecg_u = load_uniform(t_ecg, df_ecg["ecg"].to_numpy(np.float64), 130.0)
        t0_g, dur_g, gw_u = load_uniform(t_gw, df_gw["ppg"].to_numpy(np.float64), 25.0)
        t0_4, dur_4, e4_u = load_uniform(t_e4, df_e4["value"].to_numpy(np.float64), 64.0)

        t_ov0 = max(t_pacc[0], t_gwacc[0], t_e4acc[0]) + 15.0
        t_ov1 = min(t_pacc[-1], t_gwacc[-1], t_e4acc[-1]) - 15.0
        t_grid = np.arange(t_ov0, t_ov1, 1.0 / 25.0)

        def i3(t: np.ndarray, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
            arr = df[cols].to_numpy(np.float64)
            o = np.argsort(t)
            return np.column_stack([np.interp(t_grid, t[o], arr[o, c]) for c in range(3)])

        pa = i3(t_pacc, df_pacc, ["X", "Y", "Z"])
        ga = i3(t_gwacc, df_gwacc, ["x", "y", "z"])
        ea = i3(t_e4acc, df_e4acc, ["x", "y", "z"])
        _, lpg10, lpg05, _, p1_pg = measure_acc_ref(pa, ga, 25.0)
        _, _, lp405, _, p1_p4 = measure_acc_ref(pa, ea, 25.0)

        env_p = log_acc_env(pa, 25.0, 0.5)
        w_tr = np.diff(env_p, prepend=env_p[0]) ** 2
        t_eff_ref = float(np.sum(t_grid * w_tr) / np.sum(w_tr)) - t0_e

        truth_gw_05 = (t0_g - t0_e) - lpg05
        truth_gw_10 = (t0_g - t0_e) - lpg10
        truth_e4_05 = (t0_4 - t0_e) - lp405

        subj_meta.append(
            {
                "pid": pid,
                "dur_ecg_s": round(dur_e, 1),
                "dur_gw_s": round(dur_g, 1),
                "dur_e4_s": round(dur_4, 1),
                "cold_offset_gw_s": round(t0_g - t0_e, 2),
                "cold_offset_e4_s": round(t0_4 - t0_e, 2),
                "acc_utc_lag_gw_s": round(lpg05, 3),
                "acc_utc_lag_gw_1s": round(lpg10, 3),
                "acc_utc_lag_e4_s": round(lp405, 3),
                "acc_r_gw": round(p1_pg, 3),
                "acc_r_e4": round(p1_p4, 3),
            }
        )

        for pair_name, ppg_sig, fs_p, truth_05, truth_10 in [
            ("Polar_GW5", gw_u, 25.0, truth_gw_05, truth_gw_10),
            ("Polar_E4", e4_u, 64.0, truth_e4_05, truth_e4_05),
        ]:
            ev = detect_cardiac_events(ecg_u, ppg_sig, 130.0, fs_p, subject_id=pid, refine_subsample=True)
            max_lag = 600.0
            a_sed, b_sed = fit_sedys2026_baseline(ecg_u, ppg_sig, 130.0, fs_p, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s)
            a_ibix, b_ibix = fit_ibi_xcorr_affine_baseline(ev, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s)
            a_dtw, b_dtw = fit_hr_dtw_baseline(ev, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s)
            m_ibio = fit_ibi_ols_baseline(ev, cfg_aff)
            a_ran, b_ran = fit_event_ransac_baseline(ev, cfg_aff)
            a_sc, b_sc = fit_single_scale_coarse_only(ev, cfg_aff)
            a_sf, b_sf = fit_single_scale_fine_only(ev, cfg_aff)
            m_noresc = fit_single_peak_baseline(ev, cfg_aff)
            r_aff = synchronize_clocks(events=ev, config=cfg_aff)
            r_tv = synchronize_clocks(events=ev, config=cfg_tv)

            preds = {
                "Sedys et al. (2026)": (a_sed + b_sed * t_eff_ref, b_sed * 1e6),
                "IBI-XCorr + Theil-Sen": (a_ibix + b_ibix * t_eff_ref, b_ibix * 1e6),
                "HR-DTW + Affine": (a_dtw + b_dtw * t_eff_ref, b_dtw * 1e6),
                "Coarse + Nearest-Beat OLS": (float(m_ibio.predict(t_eff_ref)), m_ibio.drift_ppm),
                "Event-Set RANSAC": (a_ran + b_ran * t_eff_ref, b_ran * 1e6),
                "Single-Scale Coarse (120 ms)": (a_sc + b_sc * t_eff_ref, b_sc * 1e6),
                "Single-Scale Fine (35 ms)": (a_sf + b_sf * t_eff_ref, b_sf * 1e6),
                "Ablation: No Slip Rescue": (float(m_noresc.predict(t_eff_ref)), m_noresc.drift_ppm),
                "beatsync (Affine)": (float(r_aff.predict_offset(t_eff_ref)), r_aff.drift_fit.drift_ppm),
                "beatsync (Local-TV)": (float(r_tv.predict_offset(t_eff_ref)), r_tv.drift_fit.drift_ppm),
            }
            for m_name, (p_val, p_ppm) in preds.items():
                res_05 = truth_05 - p_val
                res_10 = truth_10 - p_val
                detail_rows.append(
                    {
                        "pair": pair_name,
                        "pid": pid,
                        "method": m_name,
                        "truth_05_s": round(truth_05, 4),
                        "pred_s": round(p_val, 4),
                        "signed_res_05_s": round(res_05, 4),
                        "signed_res_10_s": round(res_10, 4),
                        "uncal_abs_err_ms": round(abs(res_05) * 1000.0, 1),
                        "drift_ppm": round(float(p_ppm), 1),
                    }
                )

    df_meta = pd.DataFrame(subj_meta)
    df_det = pd.DataFrame(detail_rows)
    for res_col, out_col in [("signed_res_05_s", "loso_err_ms"), ("signed_res_10_s", "loso_err_1s_ms")]:
        lmap = {}
        for (_, _), grp in df_det.groupby(["pair", "method"], sort=False):
            vals = grp[res_col].to_numpy()
            for i, (ridx, vi) in enumerate(zip(grp.index, vals)):
                lmap[ridx] = abs(vi - float(np.median(np.delete(vals, i)))) * 1000.0
        df_det[out_col] = [round(lmap[i], 1) for i in df_det.index]

    df_meta.to_csv(OUT_DIR / "e9_galaxyppg_subject_meta.csv", index=False)
    df_det.to_csv(OUT_DIR / "e9_galaxyppg_23subj_detail.csv", index=False)
    summarize_and_save(df_det)
    print(f"[E9 GalaxyPPG] Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    if "--resummarize" in sys.argv:
        summarize_and_save(pd.read_csv(OUT_DIR / "e9_galaxyppg_23subj_detail.csv"))
    else:
        run_e9_galaxyppg()
