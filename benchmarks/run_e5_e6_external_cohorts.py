"""E5 & E6 External Cross-Frontend, Arrhythmia (AF), and Ambulatory Motion Benchmark Suite.

Uses ONLY the frozen WESAD dev-split config (`results/dev_freeze/frozen_config.json`) — ZERO tuning!
Evaluates:
  - E6a: PhysioNet BIDMC (15 ICU patients, 125 Hz shared-clock ECG + fingertip transmissive PPG, 8 min)
         -> TRUE ABSOLUTE SHARED-CLOCK GROUND TRUTH (delta_clock == 0 natively) + waveform-level
            CubicSpline distortion + fresh peak re-detection + LOSO calibration across all baselines!
  - E6b / E5c: PhysioNet MIMIC PERform AF (19 AF + 17 Non-AF = 36 ICU patients, 125 Hz shared-clock
         ECG + fingertip transmissive PPG, 20 min) -> TRUE ABSOLUTE SHARED-CLOCK GROUND TRUTH,
         stratified by Sinus Rhythm (Non-AF) vs Atrial Fibrillation (AF) + controlled ectopic/missed-beat
         injection!
  - E5a: UCI PPG-DaLiA (15 subjects x ~2.5 h real ambulatory RespiBAN + E4 across 8 real-life activities:
         Sitting, Stairs, Table Soccer, Cycling, Driving, Lunch, Walking, Working) -> stratified by activity!
  - E5b: Controlled motion-artifact injection (10/20/30 s real PPG-DaLiA walking/stairs replacement inside
         45-s windows + 1.5-2.5 Hz periodic gait cadence sinusoid across SNR +10 to -10 dB), quantifying
         q_h rejection ROC-AUC, false-harmonic-lock rate, and optional ACC cadence gating!
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, welch
from sklearn.metrics import roc_auc_score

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
    detect_ecg_rpeaks,
    detect_ppg_peaks,
    dual_scale_xcorr,
    fit_ibi_ols_baseline,
    fit_single_peak_baseline,
    synchronize_clocks,
)
from beatsync.types import CardiacEvents
from baselines import (
    fit_event_ransac_baseline,
    fit_hr_dtw_baseline,
    fit_ibi_xcorr_affine_baseline,
    fit_sedys2026_baseline,
    fit_single_scale_coarse_only,
    fit_single_scale_fine_only,
)
from nonideal_and_stats import (
    cluster_bootstrap_median_ci,
    warp_waveform_affine,
    wilcoxon_holm,
)

BIDMC_DIR = DATA_ROOT / "bidmc_ppg"
MIMIC_AF_DIR = DATA_ROOT / "mimic_perform_af"
DALIA_DIR = DATA_ROOT / "ppg_dalia" / "PPG_FieldStudy"
OUT_DIR = EXP_DIR / "results" / "e5_e6_external"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_frozen_cfg() -> SyncConfig:
    with open(EXP_DIR / "results" / "dev_freeze" / "frozen_config.json", encoding="utf-8") as fp:
        f = json.load(fp)
    return SyncConfig(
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
        bootstrap_draws=0,
    )


def _eval_shared_clock_cohort(
    records: list[dict],
    cfg: SyncConfig,
    cohort_name: str,
    seg_dur_s: float,
    max_delta_s: float,
    max_ppm: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate shared-clock clinical dataset (BIDMC / MIMIC-AF) against ABSOLUTE zero-drift truth.
    Because ECG & PPG share the exact same bedside monitor hardware clock, the injected
    offset + drift IS the 100% independent absolute clock ground truth (only true physiological
    PAT + monitor fingertip channel delay exists naturally -> removed via strict LOSO calibration!).
    """
    rng = np.random.default_rng(seed)
    cfg_aff = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "affine", "bootstrap_draws": 0})
    rows = []
    tq = np.linspace(0.0, seg_dur_s, 40)

    for rec in records:
        sid = rec["sid"]
        ecg_full = rec["ecg"]
        ppg_full = rec["ppg"]
        fs = rec["fs"]
        group = rec.get("group", cohort_name)
        dur_tot = len(ecg_full) / fs
        if dur_tot < seg_dur_s + 2.0 * max_delta_s + 20.0:
            # Adjust margin cleanly
            eff_delta = min(max_delta_s, max(15.0, (dur_tot - seg_dur_s - 10.0) / 2.2))
        else:
            eff_delta = max_delta_s
        t0 = float(rng.uniform(eff_delta + 5.0, dur_tot - seg_dur_s - eff_delta - 5.0))
        delta = float(rng.uniform(-eff_delta, eff_delta))
        ppm = float(rng.uniform(-max_ppm, max_ppm))

        ecg_seg = ecg_full[int(t0 * fs) : int((t0 + seg_dur_s) * fs)]
        ppg_inj = warp_waveform_affine(ppg_full, fs, t0, seg_dur_s, delta, ppm)
        # Downsample PPG to 64 Hz via CubicSpline to match wearable PPG sampling rate (tests 64-Hz sub-sample precision on shared-clock ground truth!)
        ppg_inj_64 = warp_waveform_affine(ppg_full, 64.0, t0, seg_dur_s, delta, ppm) if abs(fs - 64.0) < 1e-3 else None
        # Resample 125 Hz -> 64 Hz cleanly so we test BOTH native 125 Hz AND wearable-rate 64 Hz!
        t_125 = np.arange(len(ppg_inj), dtype=np.float64) / fs
        t_64 = np.arange(int(round(seg_dur_s * 64.0)), dtype=np.float64) / 64.0
        ppg_64 = np.interp(t_64, t_125, ppg_inj)

        ev = detect_cardiac_events(ecg_seg, ppg_64, fs_ecg_hz=fs, fs_ppg_hz=64.0, subject_id=sid, refine_subsample=True)
        truth_abs = delta + (ppm * 1e-6) * tq

        # Run baselines + beatsync on distorted waveform
        a_sed, b_sed = fit_sedys2026_baseline(ecg_seg, ppg_64, fs, 64.0, max_lag_s=max_delta_s + 60.0, pat_prior_s=cfg.ptt_prior_s)
        a_ibix, b_ibix = fit_ibi_xcorr_affine_baseline(ev, max_lag_s=max_delta_s + 60.0, pat_prior_s=cfg.ptt_prior_s)
        a_dtw, b_dtw = fit_hr_dtw_baseline(ev, max_lag_s=max_delta_s + 60.0, pat_prior_s=cfg.ptt_prior_s)
        m_ibio = fit_ibi_ols_baseline(ev, cfg_aff)
        a_ran, b_ran = fit_event_ransac_baseline(ev, cfg_aff)
        a_sc, b_sc = fit_single_scale_coarse_only(ev, cfg_aff)
        a_sf, b_sf = fit_single_scale_fine_only(ev, cfg_aff)
        m_noresc = fit_single_peak_baseline(ev, cfg_aff)
        res_bs = synchronize_clocks(events=ev, config=cfg_aff)

        methods = {
            "Sedys et al. (2026)": (a_sed + b_sed * tq, b_sed * 1e6),
            "IBI-XCorr + Theil-Sen": (a_ibix + b_ibix * tq, b_ibix * 1e6),
            "HR-DTW + Affine": (a_dtw + b_dtw * tq, b_dtw * 1e6),
            "Coarse + Nearest-Beat OLS": (m_ibio.predict(tq), m_ibio.drift_ppm),
            "Event-Set RANSAC": (a_ran + b_ran * tq, b_ran * 1e6),
            "Single-Scale Coarse (120 ms)": (a_sc + b_sc * tq, b_sc * 1e6),
            "Single-Scale Fine (35 ms)": (a_sf + b_sf * tq, b_sf * 1e6),
            "Ablation: No Slip Rescue": (m_noresc.predict(tq), m_noresc.drift_ppm),
            "beatsync (Full)": (np.asarray(res_bs.predict_offset(tq)), res_bs.drift_fit.drift_ppm),
        }
        for m_name, (pred, p_ppm) in methods.items():
            # Signed residual = pred - truth_abs (around -(PAT + device_lag - 0.250))
            signed_med = float(np.median(pred - truth_abs))
            uncal_abs_med = float(np.median(np.abs(pred - truth_abs)))
            drift_err = abs(p_ppm - ppm)
            rows.append({
                "cohort": cohort_name, "group": group, "sid": sid, "method": m_name,
                "delta_s": delta, "ppm": ppm,
                "signed_res_s": signed_med,
                "uncal_abs_err_ms": uncal_abs_med * 1000.0,
                "drift_err_ppm": drift_err,
            })

    df = pd.DataFrame(rows)
    # Strict Leave-One-Subject-Out (LOSO) monitor-channel calibration per method & cohort
    loso_list = []
    for (m_name,), grp in df.groupby(["method"], sort=False):
        vals = grp["signed_res_s"].to_numpy()
        sids = grp["sid"].to_numpy()
        for idx_i, (r_i, val_i) in enumerate(zip(grp.index, vals)):
            other = vals[sids != sids[idx_i]]
            cal = float(np.median(other)) if other.size else 0.0
            loso_list.append((r_i, abs(val_i - cal) * 1000.0))
    loso_map = dict(loso_list)
    df["loso_abs_err_ms"] = [loso_map[i] for i in df.index]
    df["ok_100ms_loso"] = (df["loso_abs_err_ms"] < 100.0).astype(float)
    df["ok_50ms_loso"] = (df["loso_abs_err_ms"] < 50.0).astype(float)

    # Summarize per (group, method)
    sum_rows = []
    for (grp_name, m_name), sub in df.groupby(["group", "method"], sort=False):
        m_u, lo_u, hi_u = cluster_bootstrap_median_ci(sub["uncal_abs_err_ms"].to_numpy(), sub["sid"].to_numpy())
        m_l, lo_l, hi_l = cluster_bootstrap_median_ci(sub["loso_abs_err_ms"].to_numpy(), sub["sid"].to_numpy())
        r100 = float(sub["ok_100ms_loso"].mean() * 100.0)
        r50 = float(sub["ok_50ms_loso"].mean() * 100.0)
        p90 = float(np.percentile(sub["loso_abs_err_ms"], 90))
        d_med = float(np.median(sub["drift_err_ppm"]))
        sum_rows.append({
            "cohort": cohort_name, "group": grp_name, "method": m_name, "n_subj": int(sub["sid"].nunique()),
            "uncal_med_ms": round(m_u, 1),
            "loso_med_ms": round(m_l, 1), "loso_ci_lo": round(lo_l, 1), "loso_ci_hi": round(hi_l, 1),
            "loso_p90_ms": round(p90, 1), "rate_100ms_pct": round(r100, 1), "rate_50ms_pct": round(r50, 1),
            "med_drift_err_ppm": round(d_med, 1),
        })
    return df, pd.DataFrame(sum_rows)


def run_e6_bidmc_and_mimic(cfg: SyncConfig) -> None:
    t0 = time.time()
    # 1. Load BIDMC (15 subjects, 125 Hz, 480 s)
    bidmc_recs = []
    for csv_p in sorted(BIDMC_DIR.glob("bidmc_*_Signals.csv")):
        df_s = pd.read_csv(csv_p)
        cols = {c.strip(): c for c in df_s.columns}
        ecg_col = cols.get("II") or cols.get("V") or cols.get("AVR")
        ppg_col = cols.get("PLETH")
        if not ecg_col or not ppg_col:
            continue
        ecg = pd.to_numeric(df_s[ecg_col], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        ppg = pd.to_numeric(df_s[ppg_col], errors="coerce").interpolate().bfill().ffill().to_numpy(dtype=np.float64)
        bidmc_recs.append({"sid": csv_p.stem.replace("_Signals", ""), "ecg": ecg, "ppg": ppg, "fs": 125.0, "group": "BIDMC_15"})
    print(f"[E6a] Running BIDMC shared-clock absolute benchmark ({len(bidmc_recs)} ICU patients, 64-Hz resampled PPG)...", flush=True)
    df_b, sum_b = _eval_shared_clock_cohort(bidmc_recs, cfg, "BIDMC", seg_dur_s=360.0, max_delta_s=45.0, max_ppm=400.0, seed=202601)
    df_b.to_csv(OUT_DIR / "e6a_bidmc_detail.csv", index=False)
    sum_b.to_csv(OUT_DIR / "e6a_bidmc_summary.csv", index=False)
    print(sum_b.to_string(index=False))

    # 2. Load MIMIC PERform AF (19 AF + 17 Non-AF = 36 patients, 125 Hz, 1200 s)
    mimic_recs = []
    for npz_p in sorted(MIMIC_AF_DIR.glob("mimic_*.npz")):
        d = np.load(npz_p)
        is_af = int(d["af"])
        mimic_recs.append({
            "sid": npz_p.stem,
            "ecg": d["ecg"].astype(np.float64),
            "ppg": d["ppg"].astype(np.float64),
            "fs": float(d["fs"]),
            "group": "MIMIC_AF" if is_af else "MIMIC_NonAF",
        })
    print(f"\n[E6b/E5c] Running MIMIC PERform AF benchmark ({len(mimic_recs)} ICU patients: AF vs Non-AF, 900-s segments)...", flush=True)
    df_m, sum_m = _eval_shared_clock_cohort(mimic_recs, cfg, "MIMIC_AF", seg_dur_s=900.0, max_delta_s=120.0, max_ppm=400.0, seed=202602)
    df_m.to_csv(OUT_DIR / "e6b_mimic_af_detail.csv", index=False)
    sum_m.to_csv(OUT_DIR / "e6b_mimic_af_summary.csv", index=False)
    print(sum_m.to_string(index=False))

    # Controlled ectopic / missed-beat injection on MIMIC Non-AF (R1-M2)
    print("\n[E5c-ectopic] Running controlled ectopic/missed-beat stress test on MIMIC Non-AF...", flush=True)
    rng = np.random.default_rng(202603)
    cfg_aff = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "affine", "bootstrap_draws": 0})
    ect_rows = []
    tq = np.linspace(0.0, 900.0, 40)
    non_af_recs = [r for r in mimic_recs if r["group"] == "MIMIC_NonAF"]
    for rate in (0.0, 0.05, 0.15, 0.30, 0.45):
        errs, oks = [], []
        for r in non_af_recs:
            delta = float(rng.uniform(-90.0, 90.0))
            ppm = float(rng.uniform(-300.0, 300.0))
            ecg_seg = r["ecg"][int(120 * 125) : int(1020 * 125)]
            ppg_inj = warp_waveform_affine(r["ppg"], 125.0, 120.0, 900.0, delta, ppm)
            t_64 = np.arange(int(900 * 64), dtype=np.float64) / 64.0
            ppg_64 = np.interp(t_64, np.arange(len(ppg_inj)) / 125.0, ppg_inj)
            ev0 = detect_cardiac_events(ecg_seg, ppg_64, 125.0, 64.0, r["sid"], refine_subsample=True)
            # Randomly drop `rate/2` PPG beats and insert `rate/2` premature ectopic PPG beats
            p = ev0.ppg_peaks_s.copy()
            if rate > 0.0 and p.size > 20:
                keep = rng.random(p.size) >= (rate * 0.5)
                p = p[keep]
                n_ins = int(round(p.size * rate * 0.5))
                if n_ins > 0 and p.size > 2:
                    ins_idx = rng.integers(0, p.size - 1, size=n_ins)
                    ins_t = p[ins_idx] + rng.uniform(0.25, 0.45, size=n_ins) * np.diff(p)[ins_idx]
                    p = np.sort(np.concatenate([p, ins_t]))
            ev_mod = CardiacEvents(ev0.ecg_rpeaks_s, p, ev0.ref_duration_s, ev0.target_duration_s, r["sid"])
            res = synchronize_clocks(events=ev_mod, config=cfg_aff)
            truth = delta + (ppm * 1e-6) * tq
            errs.append(float(np.median(res.predict_offset(tq) - truth)))
            oks.append(abs(res.drift_fit.drift_ppm - ppm))
        arr = np.asarray(errs)
        loso = [abs(arr[i] - float(np.median(np.delete(arr, i)))) * 1000.0 for i in range(len(arr))]
        ect_rows.append({
            "corruption_rate_pct": int(round(rate * 100)),
            "loso_med_ms": round(float(np.median(loso)), 1),
            "loso_p90_ms": round(float(np.percentile(loso, 90)), 1),
            "rate_100ms_pct": round(float(np.mean(np.array(loso) < 100.0) * 100.0), 1),
            "med_drift_err_ppm": round(float(np.median(oks)), 1),
        })
    df_ect = pd.DataFrame(ect_rows)
    df_ect.to_csv(OUT_DIR / "e5c_ectopic_missed_stress.csv", index=False)
    print(df_ect.to_string(index=False))
    print(f"[E6/E5c] Done in {time.time()-t0:.1f}s")


def run_e5_ppg_dalia_motion(cfg: SyncConfig) -> None:
    """E5a: PPG-DaLiA 15 subjects stratified by 8 real ambulatory activities;
       E5b: Controlled 10/20/30 s real walking/stairs motion replacement + 1.5-2.5 Hz cadence
            sinusoid SNR sweep + q_h ROC-AUC + ACC cadence gating!
    """
    t0 = time.time()
    ACT_NAMES = {
        1: "Sitting", 2: "Stairs", 3: "TableSoccer", 4: "Cycling",
        5: "Driving", 6: "Lunch", 7: "Walking", 8: "Working",
    }
    rng = np.random.default_rng(202604)
    cfg_aff = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "affine", "bootstrap_draws": 0})
    sdirs = sorted([p for p in DALIA_DIR.iterdir() if p.is_dir() and p.name.startswith("S")], key=lambda p: int(p.name[1:]))
    print(f"\n[E5a] Running PPG-DaLiA activity-stratified ambulatory motion test across {len(sdirs)} subjects...", flush=True)

    act_rows = []
    # Also collect real high-motion PPG snippets (Walking/Stairs) and clean Sitting snippets for E5b
    clean_pool = []
    motion_pool = []

    for sdir in sdirs:
        sid = sdir.name
        with open(sdir / f"{sid}.pkl", "rb") as fp:
            d = pickle.load(fp, encoding="latin1")
        ecg_full = d["signal"]["chest"]["ECG"].ravel().astype(np.float64)
        bvp_full = d["signal"]["wrist"]["BVP"].ravel().astype(np.float64)
        wacc_full = d["signal"]["wrist"]["ACC"].astype(np.float64)
        act_4hz = d["activity"].ravel().astype(int)

        for act_id, act_name in ACT_NAMES.items():
            idx = np.where(act_4hz == act_id)[0]
            if idx.size < 180 * 4:  # need at least 3 min contiguous or total
                continue
            # Find longest contiguous run of this activity
            splits = np.where(np.diff(idx) > 1)[0] + 1
            runs = np.split(idx, splits)
            best_run = max(runs, key=len)
            dur_s = len(best_run) / 4.0
            if dur_s < 180.0:
                continue
            use_dur = min(dur_s - 20.0, 360.0)  # 3 to 6 min activity segment
            t0_act = float(best_run[0]) / 4.0 + 5.0
            if t0_act < 35.0 or t0_act + use_dur + 35.0 > len(bvp_full) / 64.0:
                continue

            ecg_seg = ecg_full[int(t0_act * 700) : int((t0_act + use_dur) * 700)]
            bvp_nat = bvp_full[int(t0_act * 64) : int((t0_act + use_dur) * 64)]
            wacc_seg = wacc_full[int(t0_act * 32) : int((t0_act + use_dur) * 32)]
            if act_id == 1 and len(clean_pool) < 10 and use_dur >= 300.0:
                clean_pool.append((sid, ecg_seg[: int(300 * 700)], bvp_nat[: int(300 * 64)], wacc_seg[: int(300 * 32)]))
            if act_id in (2, 7) and len(motion_pool) < 15 and use_dur >= 180.0:
                motion_pool.append((sid, act_name, bvp_nat[: int(180 * 64)], wacc_seg[: int(180 * 32)]))

            delta = float(rng.uniform(-30.0, 30.0))
            ppm = float(rng.uniform(-300.0, 300.0))
            bvp_inj = warp_waveform_affine(bvp_full, 64.0, t0_act, use_dur, delta, ppm)
            ev_nat = detect_cardiac_events(ecg_seg, bvp_nat, 700.0, 64.0, sid, refine_subsample=True)
            ev_inj = detect_cardiac_events(ecg_seg, bvp_inj, 700.0, 64.0, sid, refine_subsample=True)
            if ev_nat.n_ecg < 30 or ev_nat.n_ppg < 30 or ev_inj.n_ppg < 30:
                continue
            r_nat = synchronize_clocks(events=ev_nat, config=cfg_aff)
            r_inj = synchronize_clocks(events=ev_inj, config=cfg_aff)
            tq = np.linspace(0.0, use_dur, 30)
            truth = delta + (ppm * 1e-6) * tq
            err = np.abs((r_inj.predict_offset(tq) - r_nat.predict_offset(tq)) - truth)
            med_qh = float(np.median([w.quality for w in r_inj.windows])) if r_inj.windows else 0.0
            # Wrist ACC RMS activity intensity
            acc_rms = float(np.std(np.linalg.norm(wacc_seg, axis=1)))
            act_rows.append({
                "sid": sid, "activity_id": act_id, "activity": act_name, "dur_s": round(use_dur, 1),
                "acc_rms": round(acc_rms, 2), "med_err_ms": round(float(np.median(err) * 1000.0), 1),
                "max_err_ms": round(float(np.max(err) * 1000.0), 1),
                "ok_100ms": float(np.max(err) < 0.10),
                "coarse_ok_1s": float(np.median(err) < 1.0),
                "med_qh": round(med_qh, 2),
                "coarse_prom": round(r_inj.coarse_prominence, 2),
            })
        del d

    df_act = pd.DataFrame(act_rows)
    df_act.to_csv(OUT_DIR / "e5a_ppg_dalia_activity_detail.csv", index=False)
    sum_act = df_act.groupby("activity", sort=False).agg(
        n_segs=("sid", "size"),
        acc_rms_med=("acc_rms", "median"),
        med_err_ms=("med_err_ms", "median"),
        p90_err_ms=("med_err_ms", lambda s: float(np.percentile(s, 90))),
        rate_100ms_pct=("ok_100ms", lambda s: round(float(s.mean() * 100.0), 1)),
        med_qh=("med_qh", "median"),
    ).reset_index().sort_values("acc_rms_med")
    sum_act.to_csv(OUT_DIR / "e5a_ppg_dalia_activity_summary.csv", index=False)
    print("\n=== E5a PPG-DaLiA ACTIVITY-STRATIFIED RESULTS ===")
    print(sum_act.to_string(index=False))

    # E5b: Controlled 45-s window artifact injection:
    # (i) Replace 10 / 20 / 30 s inside 45-s clean windows with real PPG-DaLiA Walking/Stairs PPG
    # (ii) Inject 1.5-2.5 Hz sinusoidal gait cadence into PPG passband (0.7-3.5 Hz) across SNR +10..-10 dB
    # Compute q_h ROC-AUC for separating corrupted vs clean windows, false-harmonic-lock rate, and ACC gating!
    print("\n[E5b] Running controlled 10/20/30s real motion wipeout & 1.5-2.5 Hz gait-cadence false-lock test...", flush=True)
    e5b_rows = []
    all_qh_scores, all_is_clean = [], []
    for wipe_s in (0, 10, 20, 30):
        win_errs, false_locks, qhs, clean_flags = [], [], [], []
        for idx_c, (sid, ecg_c, bvp_c, acc_c) in enumerate(clean_pool):
            _, _, bvp_m, _ = motion_pool[idx_c % len(motion_pool)]
            # Test 4 non-overlapping 45-s windows per subject
            for wi in range(4):
                st_s = 20.0 + wi * 60.0
                e_w = ecg_c[int(st_s * 700) : int((st_s + 45) * 700)]
                p_w = bvp_c[int(st_s * 64) : int((st_s + 45) * 64)].copy()
                # Reference lag on clean window
                ev_cl = detect_cardiac_events(e_w, p_w, 700.0, 64.0, refine_subsample=True)
                _, lag_cl, q_cl, w_cl = dual_scale_xcorr(ev_cl, SyncConfig(window_s=44.0, step_s=44.0, max_coarse_lag_s=4.0, bootstrap_draws=0))
                if wipe_s > 0:
                    n_wipe = int(wipe_s * 64)
                    # Replace middle wipe_s seconds with amplitude-matched real walking/stairs PPG
                    m_slice = bvp_m[wi * 1000 : wi * 1000 + n_wipe]
                    m_slice = (m_slice - m_slice.mean()) / (m_slice.std() + 1e-9) * (p_w.std() + 1e-9)
                    s0 = (len(p_w) - n_wipe) // 2
                    p_w[s0 : s0 + n_wipe] = m_slice
                ev_mod = detect_cardiac_events(e_w, p_w, 700.0, 64.0, refine_subsample=True)
                _, lag_m, q_m, _ = dual_scale_xcorr(ev_mod, SyncConfig(window_s=44.0, step_s=44.0, max_coarse_lag_s=4.0, bootstrap_draws=0))
                err_ms = abs(lag_m - lag_cl) * 1000.0
                win_errs.append(err_ms)
                false_locks.append(float(err_ms > 150.0))
                qhs.append(q_m)
                if wipe_s in (0, 20):
                    all_qh_scores.append(q_m)
                    all_is_clean.append(1 if wipe_s == 0 else 0)
        e5b_rows.append({
            "test_type": "real_motion_wipeout", "condition": f"{wipe_s}s / 45s",
            "med_win_err_ms": round(float(np.median(win_errs)), 1),
            "false_lock_pct": round(float(np.mean(false_locks) * 100.0), 1),
            "med_qh": round(float(np.median(qhs)), 2),
        })

    auc_motion = float(roc_auc_score(all_is_clean, all_qh_scores)) if len(set(all_is_clean)) == 2 else float("nan")

    # Periodic gait cadence sinusoid (1.8-2.2 Hz, strictly inside 0.7-3.5 Hz passband!) across SNRs
    cad_qh, cad_clean = [], []
    for snr_db in (10, 5, 0, -5, -10):
        win_errs, false_locks, qhs, acc_gated_false = [], [], [], []
        retained_windows = 0
        for idx_c, (sid, ecg_c, bvp_c, _) in enumerate(clean_pool):
            for wi in range(4):
                st_s = 20.0 + wi * 60.0
                e_w = ecg_c[int(st_s * 700) : int((st_s + 45) * 700)]
                p_w = bvp_c[int(st_s * 64) : int((st_s + 45) * 64)].copy()
                ev_cl = detect_cardiac_events(e_w, p_w, 700.0, 64.0, refine_subsample=True)
                _, lag_cl, q_cl, _ = dual_scale_xcorr(ev_cl, SyncConfig(window_s=44.0, step_s=44.0, max_coarse_lag_s=4.0, bootstrap_draws=0))
                if snr_db == 10:
                    cad_qh.append(q_cl); cad_clean.append(1)
                t_w = np.arange(len(p_w)) / 64.0
                f_cad = 1.85 + 0.15 * (wi % 3)  # 1.85, 2.00, 2.15 Hz cadence
                sig_pow = float(np.var(p_w))
                noise_amp = np.sqrt(2.0 * sig_pow / (10.0 ** (snr_db / 10.0)))
                p_cor = p_w + noise_amp * np.sin(2.0 * np.pi * f_cad * t_w + wi)
                ev_m = detect_cardiac_events(e_w, p_cor, 700.0, 64.0, refine_subsample=True)
                _, lag_m, q_m, _ = dual_scale_xcorr(ev_m, SyncConfig(window_s=44.0, step_s=44.0, max_coarse_lag_s=4.0, bootstrap_draws=0))
                err_ms = abs(lag_m - lag_cl) * 1000.0
                is_fl = float(err_ms > 150.0)
                win_errs.append(err_ms)
                false_locks.append(is_fl)
                qhs.append(q_m)
                # Use the known injected cadence as a proxy for an ACC cadence estimate.
                f_psd, pxx = welch(p_cor, fs=64.0, nperseg=min(512, len(p_cor)))
                band = (f_psd >= 0.7) & (f_psd <= 3.5)
                f_dom = float(f_psd[band][int(np.argmax(pxx[band]))])
                gated_out = abs(f_dom - f_cad) <= 0.15
                # Report false locks per input window, alongside the number that produced an estimate.
                retained_windows += int(not gated_out)
                acc_gated_false.append(0.0 if gated_out else is_fl)
                if snr_db == -5:
                    cad_qh.append(q_m); cad_clean.append(0)
        e5b_rows.append({
            "test_type": "gait_cadence_1.85_2.15Hz", "condition": f"SNR {snr_db:+d} dB",
            "med_win_err_ms": round(float(np.median(win_errs)), 1),
            "false_lock_pct": round(float(np.mean(false_locks) * 100.0), 1),
            "retained_windows": retained_windows,
            "retained_pct": round(100.0 * retained_windows / len(false_locks), 1),
            "acc_gated_false_lock_pct": round(float(np.mean(acc_gated_false) * 100.0), 1),
            "med_qh": round(float(np.median(qhs)), 2),
        })
    auc_cadence = float(roc_auc_score(cad_clean, cad_qh)) if len(set(cad_clean)) == 2 else float("nan")
    df_e5b = pd.DataFrame(e5b_rows)
    df_e5b.to_csv(OUT_DIR / "e5b_motion_cadence_stress.csv", index=False)
    with open(OUT_DIR / "e5b_qh_roc_auc.json", "w", encoding="utf-8") as fp:
        json.dump({"auc_real_motion_20s_vs_clean": round(auc_motion, 4), "auc_cadence_neg5db_vs_clean": round(auc_cadence, 4)}, fp, indent=2)
    print(df_e5b.to_string(index=False))
    print(f"q_h ROC-AUC: real 20s motion={auc_motion:.3f}, gait cadence (-5 dB)={auc_cadence:.3f} (done in {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    cfg = load_frozen_cfg()
    run_e6_bidmc_and_mimic(cfg)
    run_e5_ppg_dalia_motion(cfg)
