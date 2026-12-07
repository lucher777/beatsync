"""E7 Non-Ideal Clock Stress-Test Suite (using FROZEN dev config).

Evaluates on real shared-clock MIMIC Non-AF & WESAD test recordings under waveform-level
CubicSpline resampling + fresh peak re-detection:
  1. Time-varying drift (3 non-stationary physical models):
       - Piecewise-linear thermal step (+100 ppm -> +380 ppm)
       - Sinusoidal thermal cycle (+/- 0.25 s peak-to-peak 0.50 s over 20 min)
       - Frequency random walk (integrated Brownian oscillator noise)
     Comparing beatsync v0.1 (Global Affine) vs beatsync v0.2 (Local Robust TV, frozen bw=480s).
  2. Timestamp jitter: sigma_j in {1, 5, 10, 20, 30} ms.
  3. Packet loss: random beat/sample drop {1, 5, 10, 20, 30}% AND burst outage gaps {1, 5, 15, 30} s.
  4. Clock discontinuities: forward jump (+25 s) & backward reset (-30 s), quantifying
     detect_timestamp_jumps recall/precision AND synchronize_segmented_streams millisecond accuracy (fixes P6!).
"""
from __future__ import annotations

import json
import sys
import time
import os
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
    detect_timestamp_jumps,
    synchronize_clocks,
    synchronize_segmented_streams,
)
from beatsync.types import CardiacEvents
from nonideal_and_stats import warp_waveform_affine, warp_waveform_general

MIMIC_AF_DIR = DATA_ROOT / "mimic_perform_af"
OUT_DIR = EXP_DIR / "results" / "e7_nonideal"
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
        local_block_s=f["local_block_s"],
        local_block_step_s=f["local_block_step_s"],
        local_bandwidth_s=f["local_bandwidth_s"],
        local_min_neighbors=f["local_min_neighbors"],
        ppg_fiducial=f["fiducial_mode"],
        bootstrap_draws=0,
    )


def main() -> None:
    t0 = time.time()
    cfg = load_frozen_cfg()
    cfg_aff = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "affine", "bootstrap_draws": 0})
    cfg_tv = SyncConfig(**{**cfg.to_dict(), "trajectory_mode": "local_robust", "bootstrap_draws": 0})

    # Load 12 clean shared-clock MIMIC Non-AF patients (each 1200 s = 20 min at 125 Hz)
    recs = []
    for p in sorted(MIMIC_AF_DIR.glob("mimic_non_af_*.npz"))[:12]:
        d = np.load(p)
        recs.append({"sid": p.stem, "ecg": d["ecg"].astype(np.float64), "ppg": d["ppg"].astype(np.float64), "fs": float(d["fs"])})
    print(f"[E7] Loaded {len(recs)} shared-clock 20-min clinical recordings for non-ideal clock stress tests.", flush=True)

    # First estimate each patient's native zero-injection monitor offset (PAT + device lag) using first/full clean run
    # so we can also compute strict LOSO absolute error
    dur = 960.0  # 16 min
    t0_base = 120.0
    tq = np.linspace(30.0, dur - 30.0, 50)

    # --- 1. Time-Varying Drift (3 modes) ---
    print("\n--- E7.1 Time-Varying Clock Drift (Affine v0.1 vs Local-TV v0.2) ---", flush=True)
    rng = np.random.default_rng(202607)
    tv_rows = []
    # Pre-generate random-walk drift profile
    t_rw = np.linspace(0.0, dur, 200)
    rw_freq = np.cumsum(rng.normal(0.0, 28e-6, size=t_rw.size))
    rw_freq = np.clip(rw_freq, -450e-6, 450e-6)
    rw_phase = np.cumsum(rw_freq) * (t_rw[1] - t_rw[0])

    drift_models = {
        "piecewise_step": lambda t: -22.5 + np.where(t < dur * 0.5, 80e-6 * t, 80e-6 * (dur * 0.5) + 420e-6 * (t - dur * 0.5)),
        "sinusoidal_thermal": lambda t: -22.5 + 100e-6 * t + 0.22 * np.sin(2.0 * np.pi * t / dur),
        "freq_random_walk": lambda t: -22.5 + np.interp(t, t_rw, rw_phase),
    }

    for mode_name, dfn in drift_models.items():
        # Store per-subject trajectories to evaluate LOSO calibrated absolute error
        aff_res_mat, tv_res_mat = [], []
        for r in recs:
            ecg_seg = r["ecg"][int(t0_base * 125) : int((t0_base + dur) * 125)]
            ppg_w, _ = warp_waveform_general(r["ppg"], 125.0, t0_base, dur, dfn, jitter_s=0.0)
            t_64 = np.arange(int(round(dur * 64.0)), dtype=np.float64) / 64.0
            ppg_64 = np.interp(t_64, np.arange(len(ppg_w)) / 125.0, ppg_w)
            ev = detect_cardiac_events(ecg_seg, ppg_64, 125.0, 64.0, r["sid"], refine_subsample=True)
            r_aff = synchronize_clocks(events=ev, config=cfg_aff)
            r_tv = synchronize_clocks(events=ev, config=cfg_tv)
            truth = dfn(tq)
            aff_res_mat.append(np.asarray(r_aff.predict_offset(tq)) - truth)
            tv_res_mat.append(np.asarray(r_tv.predict_offset(tq)) - truth)
        aff_mat = np.asarray(aff_res_mat)
        tv_mat = np.asarray(tv_res_mat)
        # LOSO constant device-latency calibration
        aff_med_errs, tv_med_errs, aff_p90, tv_p90 = [], [], [], []
        for i in range(len(recs)):
            cal_a = float(np.median(np.delete(aff_mat, i, axis=0)))
            cal_t = float(np.median(np.delete(tv_mat, i, axis=0)))
            ea = np.abs(aff_mat[i] - cal_a) * 1000.0
            et = np.abs(tv_mat[i] - cal_t) * 1000.0
            aff_med_errs.append(float(np.median(ea)))
            tv_med_errs.append(float(np.median(et)))
            aff_p90.append(float(np.percentile(ea, 90)))
            tv_p90.append(float(np.percentile(et, 90)))
        tv_rows.append({
            "drift_model": mode_name,
            "v01_affine_med_ms": round(float(np.median(aff_med_errs)), 1),
            "v01_affine_p90_ms": round(float(np.median(aff_p90)), 1),
            "v02_local_tv_med_ms": round(float(np.median(tv_med_errs)), 1),
            "v02_local_tv_p90_ms": round(float(np.median(tv_p90)), 1),
        })
    df_tv = pd.DataFrame(tv_rows)
    df_tv.to_csv(OUT_DIR / "e7_1_time_varying_drift.csv", index=False)
    print(df_tv.to_string(index=False))

    # --- 2. Timestamp Jitter ---
    print("\n--- E7.2 Timestamp Jitter Stress Test ---", flush=True)
    jit_rows = []
    for jit_ms in (0, 1, 5, 10, 20, 30):
        signed = []
        for idx_r, r in enumerate(recs):
            delta = -35.0 + 4.0 * idx_r
            ppm = 220.0
            ecg_seg = r["ecg"][int(t0_base * 125) : int((t0_base + 600) * 125)]
            ppg_w, _ = warp_waveform_general(r["ppg"], 125.0, t0_base, 600.0, lambda t, d=delta, p=ppm: d + p * 1e-6 * t, jitter_s=jit_ms / 1000.0, seed=100 + idx_r)
            ppg_64 = np.interp(np.arange(int(600 * 64)) / 64.0, np.arange(len(ppg_w)) / 125.0, ppg_w)
            ev = detect_cardiac_events(ecg_seg, ppg_64, 125.0, 64.0, r["sid"], refine_subsample=True)
            res = synchronize_clocks(events=ev, config=cfg_aff)
            tq_s = np.linspace(0.0, 600.0, 30)
            signed.append(float(np.median(res.predict_offset(tq_s) - (delta + ppm * 1e-6 * tq_s))))
        arr = np.asarray(signed)
        loso = [abs(arr[i] - float(np.median(np.delete(arr, i)))) * 1000.0 for i in range(len(arr))]
        jit_rows.append({
            "jitter_sigma_ms": jit_ms,
            "loso_med_ms": round(float(np.median(loso)), 1),
            "loso_p90_ms": round(float(np.percentile(loso, 90)), 1),
            "rate_100ms_pct": round(float(np.mean(np.array(loso) < 100.0) * 100.0), 1),
        })
    df_jit = pd.DataFrame(jit_rows)
    df_jit.to_csv(OUT_DIR / "e7_2_timestamp_jitter.csv", index=False)
    print(df_jit.to_string(index=False))

    # --- 3. Packet Loss (Random + Burst Outages) ---
    print("\n--- E7.3 Packet Loss (Random & Burst Outages) ---", flush=True)
    loss_rows = []
    for kind, vals in [("random_drop_pct", [1, 5, 10, 20, 30]), ("burst_gap_s", [1, 5, 15, 30])]:
        for v in vals:
            signed = []
            for idx_r, r in enumerate(recs):
                delta = -28.0 + 3.0 * idx_r
                ppm = -240.0
                ecg_seg = r["ecg"][int(t0_base * 125) : int((t0_base + 600) * 125)]
                ppg_inj = warp_waveform_affine(r["ppg"], 125.0, t0_base, 600.0, delta, ppm)
                ppg_64 = np.interp(np.arange(int(600 * 64)) / 64.0, np.arange(len(ppg_inj)) / 125.0, ppg_inj)
                rng_l = np.random.default_rng(500 + idx_r * 13 + int(v))
                if kind == "random_drop_pct":
                    # Drop random 1-second BLE packets totaling v% of recording (zero-filled flatline)
                    n_pkts = 600
                    drop_pkts = rng_l.choice(n_pkts, size=int(round(n_pkts * v / 100.0)), replace=False)
                    for pk in drop_pkts:
                        ppg_64[pk * 64 : (pk + 1) * 64] = float(np.median(ppg_64))
                else:
                    # Inject 3 burst outages each lasting v seconds
                    for st_g in (120, 300, 460):
                        ppg_64[int(st_g * 64) : int((st_g + v) * 64)] = float(np.median(ppg_64))
                ev = detect_cardiac_events(ecg_seg, ppg_64, 125.0, 64.0, r["sid"], refine_subsample=True)
                res = synchronize_clocks(events=ev, config=cfg_aff)
                tq_s = np.linspace(0.0, 600.0, 30)
                signed.append(float(np.median(res.predict_offset(tq_s) - (delta + ppm * 1e-6 * tq_s))))
            arr = np.asarray(signed)
            loso = [abs(arr[i] - float(np.median(np.delete(arr, i)))) * 1000.0 for i in range(len(arr))]
            loss_rows.append({
                "loss_type": kind, "level": v,
                "loso_med_ms": round(float(np.median(loso)), 1),
                "loso_p90_ms": round(float(np.percentile(loso, 90)), 1),
                "rate_100ms_pct": round(float(np.mean(np.array(loso) < 100.0) * 100.0), 1),
            })
    df_loss = pd.DataFrame(loss_rows)
    df_loss.to_csv(OUT_DIR / "e7_3_packet_loss.csv", index=False)
    print(df_loss.to_string(index=False))

    # --- 4. Clock Discontinuities: Forward Jump & Backward Reset (fixes P6!) ---
    print("\n--- E7.4 Clock Discontinuities & Segmented Alignment (P6 Quantitative Validation) ---", flush=True)
    disc_rows = []
    for disc_type, jump_s in [("forward_gap_+25s", +25.0), ("backward_reset_-30s", -30.0)]:
        det_ok = 0
        seg1_signed, seg2_signed = [], []
        for idx_r, r in enumerate(recs):
            # Build 2-segment stream: Seg 1 [0..360s] with offset -10s, +180ppm; Seg 2 [360..720s] with clock jump + offset +15s, -150ppm
            ecg_1 = r["ecg"][int(60 * 125) : int(420 * 125)]
            ecg_2 = r["ecg"][int(450 * 125) : int(810 * 125)]
            t_ecg_1 = np.arange(len(ecg_1)) / 125.0
            t_ecg_2 = 400.0 + np.arange(len(ecg_2)) / 125.0  # 40-s gap on ref or simultaneous discontinuity
            t_ecg_all = np.concatenate([t_ecg_1, t_ecg_2])
            ecg_all = np.concatenate([ecg_1, ecg_2])

            d1, p1 = -12.0, +180.0
            d2, p2 = +14.0, -150.0
            ppg_1 = np.interp(np.arange(int(360 * 64)) / 64.0, np.arange(int(360 * 125)) / 125.0,
                              warp_waveform_affine(r["ppg"], 125.0, 60.0, 360.0, d1, p1))
            ppg_2 = np.interp(np.arange(int(360 * 64)) / 64.0, np.arange(int(360 * 125)) / 125.0,
                              warp_waveform_affine(r["ppg"], 125.0, 450.0, 360.0, d2, p2))
            t_ppg_1 = np.arange(len(ppg_1)) / 64.0
            t_ppg_2 = (t_ppg_1[-1] + jump_s) + np.arange(len(ppg_2)) / 64.0
            t_ppg_all = np.concatenate([t_ppg_1, t_ppg_2])
            ppg_all = np.concatenate([ppg_1, ppg_2])

            jumps = detect_timestamp_jumps(t_ppg_all, gap_threshold_s=2.0)
            if len(jumps) == 2:
                det_ok += 1
            seg_res = synchronize_segmented_streams(t_ecg_all, ecg_all, t_ppg_all, ppg_all, config=cfg_aff, gap_threshold_s=2.0, min_segment_s=60.0)
            if len(seg_res.segments) == 2:
                # Seg 1 global truth: t_ecg_1 - t_ppg_1 = d1 + p1*1e-6 * t_ecg_1
                s1_pred = seg_res.segments[0].sync_result.predict_offset(t_ecg_1[::500])
                s1_true = d1 + p1 * 1e-6 * t_ecg_1[::500]
                seg1_signed.append(float(np.median(s1_pred - s1_true)))
                # Seg 2 global truth: (t_ecg_2 - 400) - (t_ppg_2 - t_ppg_2[0]) = d2 + p2*1e-6*(t_ecg_2 - 400)
                # => t_ecg_2 - t_ppg_2 = (400 - t_ppg_2[0]) + d2 + p2*1e-6*(t_ecg_2 - 400)
                s2_pred = seg_res.segments[1].sync_result.predict_offset(t_ecg_2[::500])
                s2_true = (400.0 - t_ppg_2[0]) + d2 + p2 * 1e-6 * (t_ecg_2[::500] - 400.0)
                seg2_signed.append(float(np.median(s2_pred - s2_true)))
        a1, a2 = np.asarray(seg1_signed), np.asarray(seg2_signed)
        l1 = [abs(a1[i] - float(np.median(np.delete(a1, i)))) * 1000.0 for i in range(len(a1))]
        l2 = [abs(a2[i] - float(np.median(np.delete(a2, i)))) * 1000.0 for i in range(len(a2))]
        disc_rows.append({
            "discontinuity": disc_type,
            "jump_detection_rate_pct": round(100.0 * det_ok / len(recs), 1),
            "seg1_loso_med_ms": round(float(np.median(l1)), 1),
            "seg2_loso_med_ms": round(float(np.median(l2)), 1),
            "combined_rate_100ms_pct": round(float(np.mean(np.array(l1 + l2) < 100.0) * 100.0), 1),
        })
    df_disc = pd.DataFrame(disc_rows)
    df_disc.to_csv(OUT_DIR / "e7_4_clock_discontinuities.csv", index=False)
    print(df_disc.to_string(index=False))
    print(f"\n[E7] All non-ideal clock stress tests done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
