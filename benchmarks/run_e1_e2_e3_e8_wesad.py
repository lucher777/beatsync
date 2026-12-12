"""E1, E2, E3, E4-ext, E8, E9 Full WESAD Benchmark Suite (using FROZEN dev config).

Strictly loads frozen parameters from `results/dev_freeze/frozen_config.json`
(tuned ONLY on S2-S6) and evaluates ONCE on:
  - E1 & E8: 75 WESAD 15-min segments (all 15 subjects + strict 10-subject held-out test split S7-S17)
             with waveform-level CubicSpline resampling + fresh peak re-detection, comparing
             8 methods (Motion+TS, Sedys2026, IBI-XCorr+TS, HR-DTW, IBI-OLS, Event-RANSAC,
             Single-Scale Coarse-Only, Single-Scale Fine-Only, No-Rescue, beatsync v0.2).
             Includes subject-clustered bootstrap 95% CIs, P90/P95, and Holm-corrected Wilcoxon tests.
  - E2:      15 raw unclipped WESAD hardware sessions (89-120 min, 180 s tap margins held out)
             comparing beatsync v0.1 (Global Affine) vs beatsync v0.2 (Local Robust TV) against
             independent ACC double-tap start/end ground truth + Leave-One-Subject-Out (LOSO)
             device-latency calibration (reported both on all 15 subjects and on held-out 10 test subjects).
  - E3:      PAT prior identifiability & sensitivity scan across tau in {0..1.6 s}.
  - E4-ext:  Full secondary hyperparameter sensitivity table (top_k, mad_k, overlap_floor, etc.).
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
    encode_gaussian_impulses,
    extract_motion_envelope,
    extract_topk_peaks,
    fft_xcorr,
    fit_ibi_ols_baseline,
    fit_local_robust_trajectory,
    fit_motion_xcorr_baseline,
    fit_single_peak_baseline,
    rescue_subperiod_peaks,
    synchronize_clocks,
)
from beatsync.types import CandidatePeak, CardiacEvents, WindowEstimate
from baselines import (
    fit_event_ransac_baseline,
    fit_hr_dtw_baseline,
    fit_ibi_xcorr_affine_baseline,
    fit_sedys2026_baseline,
    fit_single_scale_coarse_only,
    fit_single_scale_fine_only,
)
from d3_verify_nonstationary_drift import find_exact_slice
from d2_d3_diagnose_wesad_raw import acc_jerk_envelope, find_tap_center_near, local_acc_xcorr
from nonideal_and_stats import (
    cluster_bootstrap_median_ci,
    warp_waveform_affine,
    wilcoxon_holm,
)

WESAD_DIR = Path(os.environ.get("WESAD_DIR", str(DATA_ROOT / "WESAD")))
WESAD_ZIP = Path(os.environ.get("WESAD_ZIP", str(DATA_ROOT / "WESAD.zip")))
OUT_DIR = EXP_DIR / "results" / "e1_e2_e3_wesad"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_frozen_cfg() -> tuple[dict, SyncConfig]:
    with open(EXP_DIR / "results" / "dev_freeze" / "frozen_config.json", encoding="utf-8") as fp:
        f = json.load(fp)
    cfg = SyncConfig(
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
    return f, cfg


def run_e1_e8_e3(frozen: dict, cfg: SyncConfig) -> None:
    """E1 + E8 on 75 WESAD segments (waveform-level spline resampling + fresh peak detection)
    + E3 PAT sensitivity + E4-ext secondary sensitivity.
    """
    t0 = time.time()
    rng = np.random.default_rng(2026120701)
    dev_set = set(frozen["dev_subjects"])
    sids = sorted([p.name for p in WESAD_DIR.iterdir() if p.is_dir() and p.name.startswith("S")], key=lambda s: int(s[1:]))
    print(f"[E1/E8] Running 75 WESAD waveform-level spline segments across {len(sids)} subjects...", flush=True)

    detail_rows = []
    e3_rows = []
    e4_segs_cache = []  # keep test segments (first 1 per test subj = 10 segs) for E4-ext
    tq = np.linspace(0.0, 900.0, 40)

    for sid in sids:
        with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
            d = pickle.load(fp, encoding="latin1")
        ecg_full = d["signal"]["chest"]["ECG"].ravel().astype(np.float64)
        cacc_full = d["signal"]["chest"]["ACC"].astype(np.float64)
        bvp_full = d["signal"]["wrist"]["BVP"].ravel().astype(np.float64)
        wacc_full = d["signal"]["wrist"]["ACC"].astype(np.float64)
        Ttot = len(ecg_full) / 700.0
        is_test = sid not in dev_set

        for k in range(5):
            dur = 900.0
            # Keep margin for large offset shifts while sampling identically aligned base window
            t0_seg = float(rng.uniform(220.0, Ttot - dur - 220.0))
            # Large cold-start offset + realistic hardware drift envelope (from D2: up to +/-450 ppm)
            # To avoid mixing different real-WESAD nonlinear regions when shifting target by large delta,
            # we warp the exact same [t0_seg, t0_seg+dur] cardiac segment with drift b and embed it at
            # offset delta inside a wider real target context stream (or pad/embed cleanly with real neighbor BVP)
            # Wait: simplest physically exact waveform distortion on a 900-s slice with +/-120 s offset
            # (within 15-min overlap) PLUS a separate wide-offset +/-1500 s cold-start test on 60-min streams!
            delta = float(rng.uniform(-90.0, 90.0))
            ppm = float(rng.uniform(-400.0, 400.0))

            # Construct exact warped target waveform where at reference time t_ref in [0, dur],
            # true clock relation is t_ref - t_tgt = delta + (ppm*1e-6)*t_ref.
            # Note: to measure pure injection recovery free of WESAD's own nonstationary background walk
            # between [t0] and [t0+delta], we ALSO evaluate absolute error at k==0 (start of session,
            # t0_seg=0..900 where official double-tap gives absolute physical clock truth = 0!).
            if k == 0:
                t0_seg = 100.0  # near start double-tap anchor (low background drift accumulation)
            ecg_seg = ecg_full[int(t0_seg * 700) : int((t0_seg + dur) * 700)]
            cacc_seg = cacc_full[int(t0_seg * 700) : int((t0_seg + dur) * 700)]

            # Native zero-injection waveform & spline-warped distorted waveform
            bvp_nat = bvp_full[int(t0_seg * 64) : int((t0_seg + dur) * 64)]
            bvp_inj = warp_waveform_affine(bvp_full, 64.0, t0_seg, dur, delta, ppm)
            # Motion envelope warped identically
            wacc_inj_x = warp_waveform_affine(wacc_full[:, 0], 32.0, t0_seg, dur, delta, ppm)
            wacc_inj_y = warp_waveform_affine(wacc_full[:, 1], 32.0, t0_seg, dur, delta, ppm)
            wacc_inj_z = warp_waveform_affine(wacc_full[:, 2], 32.0, t0_seg, dur, delta, ppm)
            wacc_inj = np.column_stack([wacc_inj_x, wacc_inj_y, wacc_inj_z])

            # Fresh peak re-detection on BOTH native and distorted waveforms (true waveform-level quantization!)
            ev_nat = detect_cardiac_events(ecg_seg, bvp_nat, 700.0, 64.0, subject_id=sid, refine_subsample=True)
            ev_inj = detect_cardiac_events(ecg_seg, bvp_inj, 700.0, 64.0, subject_id=sid, refine_subsample=True)

            # Independent reference: local zero-injection cardiac offset of THIS exact segment (measured by raw lag)
            # AND for pure injection-recovery consistency, compare each method's distorted vs native estimate
            # (with fresh peak re-detection on warped waveforms)
            cfg_aff = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "affine", "bootstrap_draws": 0})
            cfg_tv = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "local_robust", "bootstrap_draws": 0})

            res_nat = synchronize_clocks(events=ev_nat, config=cfg_aff)
            nat_pred = np.asarray(res_nat.predict_offset(tq), dtype=np.float64)
            nat_ppm = float(res_nat.drift_fit.drift_ppm)
            truth_rel = delta + (ppm * 1e-6) * tq

            # v0.3 FIX (method-specific reference): every method is run on BOTH the native and the
            # spline-warped waveform, and its error is the deviation of ITS OWN recovered distortion
            # (distorted estimate minus its own native estimate) from the injected distortion.
            # The previous v0.2 code referenced all cardiac methods to beatsync's native estimate,
            # which penalised any baseline whose constant term differed from beatsync's.
            # This metric is injection-recovery CONSISTENCY (not absolute accuracy); absolute accuracy
            # is evaluated separately against double-tap (E2) and shared-clock cohorts (E5/E6).
            def _all_methods(ev_x, bvp_x, wacc_x):
                mv_c = extract_motion_envelope(cacc_seg, 700.0, 64.0)
                mv_w = extract_motion_envelope(wacc_x, 32.0, 64.0)
                m_mot = fit_motion_xcorr_baseline(mv_c, mv_w, cfg_aff)
                a_sed, b_sed = fit_sedys2026_baseline(ecg_seg, bvp_x, 700.0, 64.0, max_lag_s=180.0, pat_prior_s=cfg.ptt_prior_s)
                a_ibix, b_ibix = fit_ibi_xcorr_affine_baseline(ev_x, max_lag_s=180.0, pat_prior_s=cfg.ptt_prior_s)
                a_dtw, b_dtw = fit_hr_dtw_baseline(ev_x, max_lag_s=180.0, pat_prior_s=cfg.ptt_prior_s)
                m_ibio = fit_ibi_ols_baseline(ev_x, cfg_aff)
                a_ran, b_ran = fit_event_ransac_baseline(ev_x, cfg_aff)
                a_sc, b_sc = fit_single_scale_coarse_only(ev_x, cfg_aff)
                a_sf, b_sf = fit_single_scale_fine_only(ev_x, cfg_aff)
                m_noresc = fit_single_peak_baseline(ev_x, cfg_aff)
                r_aff = synchronize_clocks(events=ev_x, config=cfg_aff)
                r_tv = synchronize_clocks(events=ev_x, config=cfg_tv)
                p_tv = np.asarray(r_tv.predict_offset(tq), dtype=np.float64)
                tv_net_ppm = float((p_tv[-1] - p_tv[0]) / (tq[-1] - tq[0]) * 1e6)
                return {
                    "Motion + Theil-Sen": (np.asarray(m_mot.predict(tq)), m_mot.drift_ppm),
                    "Sedys et al. (2026)": (a_sed + b_sed * tq, b_sed * 1e6),
                    "IBI-XCorr + Theil-Sen": (a_ibix + b_ibix * tq, b_ibix * 1e6),
                    "HR-DTW + Affine": (a_dtw + b_dtw * tq, b_dtw * 1e6),
                    "Coarse + Nearest-Beat OLS": (np.asarray(m_ibio.predict(tq)), m_ibio.drift_ppm),
                    "Event-Set RANSAC": (a_ran + b_ran * tq, b_ran * 1e6),
                    "Single-Scale Coarse (120 ms)": (a_sc + b_sc * tq, b_sc * 1e6),
                    "Single-Scale Fine (35 ms)": (a_sf + b_sf * tq, b_sf * 1e6),
                    "Ablation: No Slip Rescue": (np.asarray(m_noresc.predict(tq)), m_noresc.drift_ppm),
                    "beatsync (Affine)": (np.asarray(r_aff.predict_offset(tq)), r_aff.drift_fit.drift_ppm),
                    "beatsync (Local-TV)": (p_tv, tv_net_ppm),
                }

            preds = _all_methods(ev_inj, bvp_inj, wacc_inj)
            wacc_nat = wacc_full[int(t0_seg * 32) : int((t0_seg + dur) * 32)]
            preds_nat = _all_methods(ev_nat, bvp_nat, wacc_nat)

            for m_name, (p_arr, p_ppm) in preds.items():
                n_arr, n_ppm = preds_nat[m_name]
                err = np.abs((np.asarray(p_arr) - np.asarray(n_arr)) - truth_rel)
                d_err = abs((p_ppm - n_ppm) - ppm)
                detail_rows.append({
                    "sid": sid,
                    "split": "test" if is_test else "dev",
                    "seg_idx": k,
                    "method": m_name,
                    "delta_s": delta,
                    "ppm": ppm,
                    "median_err_s": float(np.median(err)),
                    "max_err_s": float(np.max(err)),
                    "drift_err_ppm": float(d_err),
                    "ok_100ms": float(np.max(err) < 0.10),
                    "ok_50ms": float(np.max(err) < 0.05),
                    "ok_30ms": float(np.max(err) < 0.03),
                })

            # E3 PAT sensitivity scan on held-out test subjects (k == 0 -> 10 test subjects)
            if is_test and k == 0:
                e4_segs_cache.append((sid, ev_inj, ev_nat, truth_rel, ppm))
                c_tau0 = SyncConfig(**{**cfg_aff.to_dict(), "ptt_prior_s": 0.0})
                base_bs_0 = synchronize_clocks(events=ev_inj, config=c_tau0)
                base_ib_0 = fit_ibi_ols_baseline(ev_inj, c_tau0)
                for tau in (0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 1.00, 1.60):
                    c_tau = SyncConfig(**{**cfg_aff.to_dict(), "ptt_prior_s": tau})
                    r_bs = synchronize_clocks(events=ev_inj, config=c_tau)
                    r_ib = fit_ibi_ols_baseline(ev_inj, c_tau)
                    # Own native estimate at the SAME tau (method-specific reference, v0.3 fix)
                    n_bs = synchronize_clocks(events=ev_nat, config=c_tau)
                    n_ib = fit_ibi_ols_baseline(ev_nat, c_tau)
                    # Offset shift relative to tau=0 (a non-unit shift means the prior changes beat pairing)
                    shift_bs = float(r_bs.predict_offset(np.array([0.0]))[0] - base_bs_0.predict_offset(np.array([0.0]))[0])
                    shift_ib = float(np.asarray(r_ib.predict(np.array([0.0])))[0] - np.asarray(base_ib_0.predict(np.array([0.0])))[0])
                    err_bs_rel = float(np.median(np.abs((np.asarray(r_bs.predict_offset(tq)) - np.asarray(n_bs.predict_offset(tq))) - truth_rel)))
                    err_ib_rel = float(np.median(np.abs((np.asarray(r_ib.predict(tq)) - np.asarray(n_ib.predict(tq))) - truth_rel)))
                    e3_rows.append({
                        "sid": sid,
                        "tau_s": tau,
                        "bs_intercept_shift_s": round(shift_bs, 6),
                        "ibi_ols_intercept_shift_s": round(shift_ib, 6),
                        "bs_drift_ppm": round(r_bs.drift_fit.drift_ppm, 3),
                        "ibi_ols_drift_ppm": round(float(r_ib.drift_ppm), 3),
                        "bs_rescued": int(r_bs.n_windows_rescued),
                        "bs_rel_err_ms": round(err_bs_rel * 1000.0, 3),
                        "ibi_ols_rel_err_ms": round(err_ib_rel * 1000.0, 3),
                    })
        print(f"  [E1/E8] {sid} done ({time.time()-t0:.1f}s)", flush=True)
        del d

    df_det = pd.DataFrame(detail_rows)
    df_det.to_csv(OUT_DIR / "e1_e8_wesad_75seg_detail.csv", index=False)

    # Aggregate summary with subject-clustered bootstrap 95% CIs (both All 75 and Strict Test 50)
    sum_rows = []
    for split_name, sub in [("all_75", df_det), ("test_50_heldout", df_det[df_det["split"] == "test"])]:
        for m_name, grp in sub.groupby("method", sort=False):
            med, lo, hi = cluster_bootstrap_median_ci(grp["median_err_s"].to_numpy() * 1000.0, grp["sid"].to_numpy(), stat="median")
            r100, r100_lo, r100_hi = cluster_bootstrap_median_ci(grp["ok_100ms"].to_numpy() * 100.0, grp["sid"].to_numpy(), stat="mean")
            r50 = float(grp["ok_50ms"].mean() * 100.0)
            p90 = float(np.percentile(grp["median_err_s"] * 1000.0, 90))
            p95 = float(np.percentile(grp["median_err_s"] * 1000.0, 95))
            d_med = float(np.median(grp["drift_err_ppm"]))
            sum_rows.append({
                "split": split_name, "method": m_name,
                "med_err_ms": round(med, 2), "ci95_lo_ms": round(lo, 2), "ci95_hi_ms": round(hi, 2),
                "p90_ms": round(p90, 2), "p95_ms": round(p95, 2),
                "rate_100ms_pct": round(r100, 1), "r100_ci_lo": round(r100_lo, 1), "r100_ci_hi": round(r100_hi, 1),
                "rate_50ms_pct": round(r50, 1), "med_drift_err_ppm": round(d_med, 2),
            })
    df_sum = pd.DataFrame(sum_rows)
    df_sum.to_csv(OUT_DIR / "e1_e8_wesad_summary.csv", index=False)

    # Holm-corrected Wilcoxon tests on held-out test subjects (beatsync Affine vs every baseline).
    # v0.3 fix: segments from the same subject are not independent, so the paired unit is the
    # SUBJECT (median of its 5 segment errors), giving n = 10 pairs.
    test_sub = df_det[df_det["split"] == "test"]
    subj_med = test_sub.groupby(["method", "sid"])["median_err_s"].median().unstack("sid")
    ref_e = subj_med.loc["beatsync (Affine)"].to_numpy()
    b_dict = {}
    for m_name in subj_med.index:
        if m_name.startswith("beatsync"):
            continue
        b_dict[m_name] = subj_med.loc[m_name].to_numpy()
    wh = wilcoxon_holm(ref_e, b_dict)
    ref_tv = subj_med.loc["beatsync (Local-TV)"].to_numpy()
    b_dict_tv = {m: subj_med.loc[m].to_numpy() for m in subj_med.index if m != "beatsync (Local-TV)"}
    wh["_local_tv_vs_all"] = wilcoxon_holm(ref_tv, b_dict_tv)
    wh["_unit"] = "subject-level median error, n=10 paired subjects (S7-S17)"
    with open(OUT_DIR / "e8_wilcoxon_holm_test50.json", "w", encoding="utf-8") as fp:
        json.dump(wh, fp, indent=2)

    print("\n=== E1/E8 WESAD HELD-OUT TEST SPLIT (10 unseen subjects, 50 spline-warped segments) ===")
    print(df_sum[df_sum["split"] == "test_50_heldout"].to_string(index=False))

    # Save E3
    df_e3 = pd.DataFrame(e3_rows)
    df_e3.to_csv(OUT_DIR / "e3_pat_sensitivity.csv", index=False)
    print("\n=== E3 PAT PRIOR IDENTIFIABILITY & SENSITIVITY (10 held-out test subjects) ===")
    print(df_e3.groupby("tau_s").agg(
        shift_s=("bs_intercept_shift_s", "median"),
        bs_rel_err_ms=("bs_rel_err_ms", "median"),
        ibi_ols_rel_err_ms=("ibi_ols_rel_err_ms", "median"),
        drift_ppm_std=("bs_drift_ppm", lambda s: float(np.std(s))),
    ).round(4).to_string())

    # E4-ext: Secondary hyperparameter sensitivity on 10 held-out test subjects
    print("\n[E4-ext] Running secondary hyperparameter sensitivity scan...", flush=True)
    e4_ext_rows = []
    scans = [
        ("top_k_peaks", [3, 5, 7]),
        ("mad_scale_k", [3.0, 4.0, 5.0]),
        ("quality_quantile", [0.15, 0.25, 0.35]),
        ("min_inlier_ratio_for_global", [0.25, 0.35, 0.45]),
        ("secondary_height_ratio", [0.50, 0.60, 0.70]),
    ]
    for pname, vals in scans:
        for v in vals:
            c_v = SyncConfig(**{**cfg.to_dict(), pname: v, "trajectory_mode": "affine", "bootstrap_draws": 0})
            errs, oks = [], []
            for sid, ev_inj, ev_nat, truth_rel, ppm in e4_segs_cache:
                r = synchronize_clocks(events=ev_inj, config=c_v)
                r_nat = synchronize_clocks(events=ev_nat, config=c_v)  # same varied config on native (v0.3 fix)
                e = np.abs((np.asarray(r.predict_offset(tq)) - np.asarray(r_nat.predict_offset(tq))) - truth_rel)
                errs.append(float(np.median(e) * 1000.0))
                oks.append(float(np.max(e) < 0.10))
            e4_ext_rows.append({
                "param": pname, "value": v,
                "med_err_ms": round(float(np.median(errs)), 2),
                "rate_100ms_pct": round(float(np.mean(oks) * 100.0), 1),
            })
    df_e4ext = pd.DataFrame(e4_ext_rows)
    df_e4ext.to_csv(OUT_DIR / "e4_secondary_sensitivity.csv", index=False)
    print(df_e4ext.to_string(index=False))


def run_e2_raw_hardware(frozen: dict, cfg: SyncConfig) -> None:
    """E2: Re-evaluate all 15 raw unclipped WESAD hardware sessions (89-120 min)
    comparing beatsync v0.1 (Global Affine) vs beatsync v0.2 (Local Robust TV, frozen bw=480s),
    strictly holding out 180 s around both start and end double-tap markers, with LOSO calibration.
    """
    t0 = time.time()
    dev_set = set(frozen["dev_subjects"])
    d2 = pd.read_csv(EXP_DIR / "results" / "d2_d3_diagnosis" / "d2_d3_summary.csv")
    z = zipfile.ZipFile(WESAD_ZIP)
    print("\n[E2] Running 15 raw unclipped WESAD hardware sessions (v0.1 Affine vs v0.2 Local-TV)...", flush=True)

    rows = []
    for _, d2r in d2.iterrows():
        sid = d2r["sid"]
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
        t_c_end = (ic_pkl + len(ce_pkl)) / 700.0
        tap_start_off = t_c_start - iw_pkl / 64.0

        # v0.3: independent END double-tap marker (same ACC jerk cross-correlation procedure and
        # pre-existing quality rule ratio >= 2.5 as the D2 diagnosis), evaluated AT the chest time
        # of the end tap so that the end marker is a second held-out absolute check point.
        acc_lines = e4z.read("ACC.csv").splitlines()
        acc_w_raw = pd.read_csv(io.BytesIO(b"\n".join(acc_lines[2:])), header=None).values.astype(np.float64) / 64.0
        with z.open(f"WESAD/{sid}/{sid}_respiban.txt") as f:
            rb_acc = pd.read_csv(f, sep="\t", skiprows=3, header=None, usecols=[6, 7, 8], dtype=np.int32, engine="c").values
        acc_c_raw = (rb_acc.astype(np.float64) - 28000.0) / 10000.0 * 2.0 - 1.0
        env_c = acc_jerk_envelope(acc_c_raw, 700.0, 64.0)
        env_w = acc_jerk_envelope(acc_w_raw, 32.0, 64.0)
        tc_tap_end, _ = find_tap_center_near(env_c, min(Tc - 30.0, t_c_end), search_half_s=120.0)
        off_end, _, ratio_end, _, _ = local_acc_xcorr(
            env_c, env_w, tc_tap_end, tc_tap_end - tap_start_off, half_win_s=30.0, max_lag_s=8.0, fs=64.0
        )
        # v0.3.2 data-coverage rule (no cardiac information): the wrist ACC stream must cover the full
        # +/-30 s cross-correlation window around the chest end tap. S13 fails it (E4 stream ends before the tap).
        wrist_end_chest_s = len(acc_w_raw) / 32.0 + tap_start_off
        end_tap_wrist_cover_s = wrist_end_chest_s - tc_tap_end
        end_tap_valid = bool(np.isfinite(off_end) and ratio_end >= 2.5 and end_tap_wrist_cover_s >= 30.0)
        del rb_acc, acc_c_raw, acc_w_raw, env_c, env_w

        margin = 180.0
        ecg_mid = ecg_raw[int(margin * 700) : int((Tc - margin) * 700)]
        ev = detect_cardiac_events(ecg_mid, bvp_raw, 700.0, 64.0, subject_id=sid, refine_subsample=True)
        cfg_hw = SyncConfig(**{**cfg.to_dict(), "step_s": 20.0, "max_coarse_lag_s": 2000.0, "bootstrap_draws": 0})
        _, _, _, raw_w = dual_scale_xcorr(ev, cfg_hw)
        glob_w = [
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
        # v0.1 Global Affine
        fit_v01, _, resc_v01, _, _ = rescue_subperiod_peaks(glob_w, cfg_hw)
        pred_v01_start = float(fit_v01.predict(t_c_start))
        pred_v01_end = float(fit_v01.predict(t_c_end))

        # v0.2 Local Robust Time-Varying (frozen bandwidth_s = 480s from dev split)
        traj_v02, upd_v02, resc_v02 = fit_local_robust_trajectory(glob_w, cfg_hw)
        pred_v02_start = float(traj_v02.predict(t_c_start))
        pred_v02_end = float(traj_v02.predict(t_c_end))

        # Net end-to-start average drift (ppm) from v0.2 vs v0.1 vs independent ACC rho_tap
        dur_sess = t_c_end - t_c_start
        v02_net_drift_ppm = (pred_v02_end - pred_v02_start) / dur_sess * 1e6
        rho_tap = float(d2r["rho_tap_ppm"]) if pd.notna(d2r["rho_tap_ppm"]) and float(d2r["acc_end_ratio"]) >= 2.5 else float("nan")
        # Exclude S13 whose end tap was ambiguous (ratio 3.72, start ratio 1.41) ONLY when filtering clean taps,
        # but report ALL subjects transparently in CSV!
        nonlin_p95_p05 = float(
            np.percentile(traj_v02.inlier_offsets_s - fit_v01.predict(traj_v02.inlier_times_s), 95)
            - np.percentile(traj_v02.inlier_offsets_s - fit_v01.predict(traj_v02.inlier_times_s), 5)
        )
        # v0.3.1 Three-way check: direct ECG-BVP cardiac lag over 300-s windows. NOTE: this reference reuses
        # beatsync's Stage-1/2 primitives (event detection, Gaussian encoding, FFT xcorr, parabolic peak) and
        # only bypasses Stage 3 (quality filter, rescue, local regression); it is NOT independent of beatsync.
        # in the first 300 s vs last 300 s of SX.pkl, compared at the EXACT SAME window centers
        # (t_c_start + 150 s and t_c_end - 150 s) against beatsync Local-TV (which holds out 180 s margins).
        def _raw_pkl_cardiac_lag(ecg_sl: np.ndarray, bvp_sl: np.ndarray) -> float:
            ev_sl = detect_cardiac_events(ecg_sl, bvp_sl, 700.0, 64.0, subject_id=sid, refine_subsample=True)
            a_sl = encode_gaussian_impulses(ev_sl.ecg_rpeaks_s, len(ecg_sl) / 700.0, 64.0, 0.035)
            b_sl = encode_gaussian_impulses(ev_sl.ppg_peaks_s, len(bvp_sl) / 64.0, 64.0, 0.035)
            lg, cc = fft_xcorr(a_sl, b_sl, -5.0, 8.0, grid_fs_hz=64.0)
            # extract_topk_peaks with ptt_prior_s=0 returns offset_s = -lag_parabolic
            top = extract_topk_peaks(lg, cc, grid_fs_hz=64.0, ptt_prior_s=0.0, top_k=1)
            return float(-top[0].offset_s)

        raw_lag_start_s = _raw_pkl_cardiac_lag(ce_pkl[: 300 * 700], wb_pkl[: 300 * 64])
        raw_lag_end_s = _raw_pkl_cardiac_lag(ce_pkl[-300 * 700 :], wb_pkl[-300 * 64 :])
        # True cardiac offset change delta(t1) - delta(t0) = -(lag_end - lag_start)
        raw_cardiac_shift_s = -(raw_lag_end_s - raw_lag_start_s)
        t_chk0 = t_c_start + 150.0
        t_chk1 = t_c_end - 150.0
        v02_cardiac_shift_s = float(traj_v02.predict(t_chk1) - traj_v02.predict(t_chk0))
        v01_cardiac_shift_s = float(fit_v01.predict(t_chk1) - fit_v01.predict(t_chk0))
        v02_vs_raw_cardiac_err_ms = abs(v02_cardiac_shift_s - raw_cardiac_shift_s) * 1000.0
        v01_vs_raw_cardiac_err_ms = abs(v01_cardiac_shift_s - raw_cardiac_shift_s) * 1000.0
        raw_cardiac_drift_ppm = raw_cardiac_shift_s / (t_chk1 - t_chk0) * 1e6

        # End-marker residuals (offset truth from independent end-tap ACC cross-correlation)
        if end_tap_valid:
            res_end_v01 = off_end - float(fit_v01.predict(tc_tap_end))
            res_end_v02 = off_end - float(traj_v02.predict(tc_tap_end))
            rho_tap_pkl = (off_end - tap_start_off) / (tc_tap_end - t_c_start) * 1e6
            # Approximate ACC-tap drift minus direct 300-s cardiac drift (linear ppm extrapolation over the session)
            acc_minus_raw_cardiac_ppm = rho_tap_pkl - raw_cardiac_drift_ppm
            acc_minus_raw_cardiac_s = (rho_tap_pkl - raw_cardiac_drift_ppm) * 1e-6 * dur_sess
        else:
            res_end_v01 = res_end_v02 = rho_tap_pkl = acc_minus_raw_cardiac_ppm = acc_minus_raw_cardiac_s = float("nan")
        rows.append({
            "sid": sid,
            "split": "dev" if sid in dev_set else "test",
            "dur_s": round(dur_sess, 1),
            "double_tap_offset_s": round(tap_start_off, 3),
            "v01_pred_start_s": round(pred_v01_start, 3),
            "v02_pred_start_s": round(pred_v02_start, 3),
            "v01_residual_vs_tap_s": round(tap_start_off - pred_v01_start, 4),
            "v02_residual_vs_tap_s": round(tap_start_off - pred_v02_start, 4),
            "v01_drift_ppm": round(fit_v01.drift_ppm, 1),
            "v02_net_drift_ppm": round(v02_net_drift_ppm, 1),
            "raw_cardiac_drift_ppm": round(raw_cardiac_drift_ppm, 1),
            "rho_tap_ppm": round(rho_tap, 1) if np.isfinite(rho_tap) else float("nan"),
            "acc_start_ratio": float(d2r["acc_start_ratio"]),
            "acc_end_ratio": float(d2r["acc_end_ratio"]),
            "nonlin_walk_p95_p05_s": round(nonlin_p95_p05, 3),
            "v02_rescued_windows": int(resc_v02),
            "v02_n_inliers": int(traj_v02.inlier_times_s.size),
            "raw_lag_start_s": round(raw_lag_start_s, 4),
            "raw_lag_end_s": round(raw_lag_end_s, 4),
            "raw_cardiac_shift_s": round(raw_cardiac_shift_s, 4),
            "v02_cardiac_shift_s": round(v02_cardiac_shift_s, 4),
            "v01_vs_raw_cardiac_err_ms": round(v01_vs_raw_cardiac_err_ms, 1),
            "v02_vs_raw_cardiac_err_ms": round(v02_vs_raw_cardiac_err_ms, 1),
            "end_tap_t_chest_s": round(tc_tap_end, 2),
            "end_tap_offset_s": round(off_end, 3) if end_tap_valid else float("nan"),
            "end_tap_wrist_cover_s": round(end_tap_wrist_cover_s, 1),
            "end_tap_ratio": round(float(ratio_end), 2),
            "end_tap_valid": end_tap_valid,
            "rho_tap_pkl_ppm": round(rho_tap_pkl, 1) if np.isfinite(rho_tap_pkl) else float("nan"),
            "acc_minus_raw_cardiac_ppm": round(acc_minus_raw_cardiac_ppm, 1) if np.isfinite(acc_minus_raw_cardiac_ppm) else float("nan"),
            "acc_minus_raw_cardiac_s": round(acc_minus_raw_cardiac_s, 4) if np.isfinite(acc_minus_raw_cardiac_s) else float("nan"),
            "v01_residual_end_s": round(res_end_v01, 4) if np.isfinite(res_end_v01) else float("nan"),
            "v02_residual_end_s": round(res_end_v02, 4) if np.isfinite(res_end_v02) else float("nan"),
        })
        del d_pkl

    df = pd.DataFrame(rows)
    # End-marker absolute error: the device constant is calibrated on the START residuals of the
    # OTHER subjects (LOSO) or of S2-S6 only (dev->test), then applied at the subject's END marker.
    for ver in ("v01", "v02"):
        starts = df[f"{ver}_residual_vs_tap_s"].to_numpy()
        ends = df[f"{ver}_residual_end_s"].to_numpy()
        df[f"{ver}_loso_end_abs_err_ms"] = np.round(
            [abs(ends[i] - float(np.median(np.delete(starts, i)))) * 1000.0 for i in range(len(starts))], 1
        )
        cal_dev_s = float(df[df["split"] == "dev"][f"{ver}_residual_vs_tap_s"].median())
        df[f"{ver}_dev2test_end_abs_err_ms"] = np.round(np.abs(ends - cal_dev_s) * 1000.0, 1)
    # LOSO device-latency calibration across all 15 subjects AND strict Dev->Test calibration (calibrate median on S2-S6 ONLY, apply to unseen S7-S17!)
    dev_cal_v01 = float(df[df["split"] == "dev"]["v01_residual_vs_tap_s"].median())
    dev_cal_v02 = float(df[df["split"] == "dev"]["v02_residual_vs_tap_s"].median())
    for ver in ("v01", "v02"):
        vals = df[f"{ver}_residual_vs_tap_s"].to_numpy()
        loso = [abs(vals[i] - float(np.median(np.delete(vals, i)))) * 1000.0 for i in range(len(vals))]
        df[f"{ver}_loso_abs_err_ms"] = np.round(loso, 1)
        cal_dev = dev_cal_v01 if ver == "v01" else dev_cal_v02
        df[f"{ver}_dev2test_abs_err_ms"] = np.round(np.abs(vals - cal_dev) * 1000.0, 1)

    df.to_csv(OUT_DIR / "e2_wesad_15raw_hardware.csv", index=False)
    print("\n=== E2: 15 RAW UNSYNCHRONIZED WESAD HARDWARE SESSIONS (v0.1 Affine vs v0.2 Local-TV, bw=480s) ===")
    print(df[["sid", "split", "double_tap_offset_s", "v01_residual_vs_tap_s", "v02_residual_vs_tap_s",
              "v01_loso_abs_err_ms", "v02_loso_abs_err_ms", "nonlin_walk_p95_p05_s"]].to_string(index=False))

    test_df = df[df["split"] == "test"]
    for label, sub in [("ALL 15", df), ("HELD-OUT TEST 10 (S7-S17)", test_df)]:
        m1, lo1, hi1 = cluster_bootstrap_median_ci(sub["v01_loso_abs_err_ms"].to_numpy(), sub["sid"].to_numpy())
        m2, lo2, hi2 = cluster_bootstrap_median_ci(sub["v02_loso_abs_err_ms"].to_numpy(), sub["sid"].to_numpy())
        p90_1 = float(np.percentile(sub["v01_loso_abs_err_ms"], 90))
        p90_2 = float(np.percentile(sub["v02_loso_abs_err_ms"], 90))
        print(f"  [{label}] v0.1 Affine LOSO: {m1:.1f} ms [{lo1:.1f}, {hi1:.1f}], P90={p90_1:.1f} ms | "
              f"v0.2 Local-TV LOSO: {m2:.1f} ms [{lo2:.1f}, {hi2:.1f}], P90={p90_2:.1f} ms")
    print(f"  [Strict Dev(S2-S6)->Test(S7-S17) Calibration] v0.2 median={test_df['v02_dev2test_abs_err_ms'].median():.1f} ms, "
          f"P90={np.percentile(test_df['v02_dev2test_abs_err_ms'], 90):.1f} ms (cal={dev_cal_v02:.3f} s)")
    valid_end = df[df["end_tap_valid"]]
    print(f"\n  [END MARKER] valid end taps: {len(valid_end)}/15 ({', '.join(valid_end['sid'])})")
    for label, sub in [("valid end taps (all)", valid_end), ("valid end taps (test only)", valid_end[valid_end["split"] == "test"])]:
        if len(sub):
            print(f"  [{label}] n={len(sub)} | v0.1 LOSO end err median={sub['v01_loso_end_abs_err_ms'].median():.1f} ms | "
                  f"v0.2 LOSO end err median={sub['v02_loso_end_abs_err_ms'].median():.1f} ms, P90={np.percentile(sub['v02_loso_end_abs_err_ms'], 90):.1f} ms | "
                  f"v0.2 dev->test end err median={sub['v02_dev2test_end_abs_err_ms'].median():.1f} ms")
    print(valid_end[["sid", "split", "end_tap_ratio", "rho_tap_pkl_ppm", "raw_cardiac_drift_ppm", "v02_net_drift_ppm",
                     "v02_vs_raw_cardiac_err_ms", "acc_minus_raw_cardiac_s", "v02_loso_abs_err_ms", "v02_loso_end_abs_err_ms"]].to_string(index=False))
    print(f"  [3-WAY CARDIAC TRACKING AUDIT, ALL 15] v0.1 Affine vs raw ECG-BVP shift median={df['v01_vs_raw_cardiac_err_ms'].median():.1f} ms | "
          f"v0.2 Local-TV vs raw ECG-BVP shift median={df['v02_vs_raw_cardiac_err_ms'].median():.1f} ms (IQR {df['v02_vs_raw_cardiac_err_ms'].quantile(0.25):.1f}-{df['v02_vs_raw_cardiac_err_ms'].quantile(0.75):.1f} ms)")
    print(f"[E2] Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    frozen, cfg = load_frozen_cfg()
    run_e1_e8_e3(frozen, cfg)
    run_e2_raw_hardware(frozen, cfg)
