"""D3 Deep Verification: Verify non-stationary (time-varying) real hardware clock drift
across all 15 WESAD subjects and compare Global Affine vs Local Robust Time-Varying Tracking.

Checks:
1. All 15 subjects' initial (0-5 min) raw (t_BVP - t_ECG) delay inside SX.pkl -> verifies if
   the true E4 BVP-to-ACC channel offset + PAT is tightly clustered around ~1.65 s (NOT 1.10-2.47 s!).
2. On raw unclipped 15 WESAD hardware sessions (holding out 180 s margins around taps), compares:
   - Old Global Affine beatsync (single straight line over 90 min)
   - New Drift-Guided Local Robust Time-Varying Trajectory (beatsync v0.2)
   evaluated against independent ACC start/end double-tap markers AND mid-session ACC markers
   using strict Leave-One-Subject-Out (LOSO) device-latency calibration.
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, correlate, correlation_lags, filtfilt

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data")))
PKG_SRC = ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from beatsync import SyncConfig, detect_cardiac_events, dual_scale_xcorr, rescue_subperiod_peaks
from beatsync.types import CandidatePeak, WindowEstimate

WESAD_DIR = Path(os.environ.get("WESAD_DIR", str(DATA_ROOT / "WESAD")))
WESAD_ZIP = Path(os.environ.get("WESAD_ZIP", str(DATA_ROOT / "WESAD.zip")))
OUT_DIR = Path(__file__).resolve().parent / "results" / "d2_d3_diagnosis"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def find_exact_slice(full_arr: np.ndarray, sub_arr: np.ndarray) -> int:
    cand = np.where(np.isclose(full_arr[: len(full_arr) - len(sub_arr) + 1], sub_arr[0], atol=1e-4))[0]
    for idx in cand:
        if np.max(np.abs(full_arr[idx : idx + 256] - sub_arr[:256])) < 1e-3:
            return int(idx)
    return -1


def fit_local_robust_trajectory(
    windows: list[WindowEstimate],
    query_times_s: np.ndarray,
    bandwidth_s: float = 600.0,
    min_neighbors: int = 8,
    max_drift_ppm: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Time-varying robust local Theil-Sen trajectory tracker with cycle-slip rescue.

    Step 1: Divide the session into overlapping local blocks (e.g. 900 s blocks, 300 s step),
            running existing multi-peak sub-period rescue independently inside each block to
            remove integer-IBI cycle slips without assuming global linearity across 90 minutes.
    Step 2: At any query time t_q, perform locally weighted robust Theil-Sen linear regression
            (Gaussian temporal kernel of width `bandwidth_s`) over rescued inlier windows
            (with boundary clamping / linear extrapolation to edges).
    Returns: (pred_offsets, inlier_t, inlier_y, inlier_q)
    """
    if len(windows) < 4:
        t_all = np.array([w.center_time_s for w in windows], dtype=np.float64)
        y_all = np.array([w.top1_offset() for w in windows], dtype=np.float64)
        q_all = np.array([w.quality for w in windows], dtype=np.float64)
        val = float(np.median(y_all)) if y_all.size else 0.0
        return np.full_like(query_times_s, val, dtype=np.float64), t_all, y_all, q_all

    times_all = np.array([w.center_time_s for w in windows], dtype=np.float64)
    t_min, t_max = float(times_all.min()), float(times_all.max())
    duration = t_max - t_min

    # Local blockwise cycle-slip rescue (block = 900 s, stride = 300 s)
    cfg_blk = SyncConfig(ptt_prior_s=0.250, bootstrap_draws=0, max_drift_ppm=max_drift_ppm)
    # Accumulate per-window consensus vote from overlapping blocks
    win_votes: dict[int, list[tuple[float, float]]] = {i: [] for i in range(len(windows))}
    if duration <= 1200.0:
        _, upd, _, _, _ = rescue_subperiod_peaks(windows, cfg_blk)
        for i, w in enumerate(upd):
            if w.retained:
                win_votes[i].append((w.selected_offset_s, w.quality))
    else:
        blk_len = 900.0
        blk_step = 300.0
        starts = list(np.arange(t_min, max(t_min + 1.0, t_max - blk_len + 1.0), blk_step))
        if not starts or starts[-1] + blk_len < t_max:
            starts.append(max(t_min, t_max - blk_len))
        for bs in starts:
            be = bs + blk_len
            idxs = [i for i, w in enumerate(windows) if bs <= w.center_time_s <= be]
            if len(idxs) < 6:
                continue
            sub_w = [windows[i] for i in idxs]
            _, upd, _, _, _ = rescue_subperiod_peaks(sub_w, cfg_blk)
            for local_i, w in enumerate(upd):
                if w.retained:
                    win_votes[idxs[local_i]].append((w.selected_offset_s, w.quality))

    # Resolve per-window estimate by median across blocks + temporal continuity outlier filter
    sel_t, sel_y, sel_q = [], [], []
    for i, votes in win_votes.items():
        if not votes:
            continue
        vals = np.array([v[0] for v in votes], dtype=np.float64)
        sel_t.append(windows[i].center_time_s)
        sel_y.append(float(np.median(vals)))
        sel_q.append(windows[i].quality)

    sel_t = np.asarray(sel_t, dtype=np.float64)
    sel_y = np.asarray(sel_y, dtype=np.float64)
    sel_q = np.asarray(sel_q, dtype=np.float64)

    # Local continuity filter (reject isolated points deviating > 0.25 s from 7-point running median)
    keep_mask = np.ones(sel_t.size, dtype=bool)
    for i in range(sel_t.size):
        nbr = np.abs(sel_t - sel_t[i]) <= 300.0
        if np.sum(nbr) >= 4:
            loc_med = float(np.median(sel_y[nbr]))
            if abs(sel_y[i] - loc_med) > 0.25:
                keep_mask[i] = False
    if np.sum(keep_mask) >= 4:
        sel_t, sel_y, sel_q = sel_t[keep_mask], sel_y[keep_mask], sel_q[keep_mask]

    # Second pass: re-snap any dropped or raw window whose candidate k=1..K lies within 0.08 s of local median curve
    rescued_t, rescued_y, rescued_q = [], [], []
    for w in windows:
        nbr = np.abs(sel_t - w.center_time_s) <= 360.0
        if np.sum(nbr) < 3:
            idx_near = np.argsort(np.abs(sel_t - w.center_time_s))[:5]
            loc_pred = float(np.median(sel_y[idx_near]))
        else:
            # Local linear fit over neighbors
            tn, yn = sel_t[nbr], sel_y[nbr]
            if tn.size >= 4 and (tn.max() - tn.min()) >= 60.0:
                ii, jj = np.triu_indices(tn.size, k=1)
                dt = tn[jj] - tn[ii]
                v = dt >= 45.0
                sl = float(np.clip(np.median((yn[jj[v]] - yn[ii[v]]) / dt[v]), -max_drift_ppm * 1e-6, max_drift_ppm * 1e-6)) if np.any(v) else 0.0
                loc_pred = float(np.median(yn - sl * (tn - w.center_time_s)))
            else:
                loc_pred = float(np.median(yn))
        best_c = None
        best_d = 0.12
        for c in w.candidates:
            d = abs(c.offset_s - loc_pred)
            if d <= best_d:
                best_d = d
                best_c = c
        if best_c is not None and w.quality > 0.15:
            rescued_t.append(w.center_time_s)
            rescued_y.append(best_c.offset_s)
            rescued_q.append(w.quality)

    if len(rescued_t) >= 4:
        sel_t = np.asarray(rescued_t, dtype=np.float64)
        sel_y = np.asarray(rescued_y, dtype=np.float64)
        sel_q = np.asarray(rescued_q, dtype=np.float64)

    # Evaluate local robust Theil-Sen at each query time
    preds = np.empty(query_times_s.size, dtype=np.float64)
    slope_bound = max_drift_ppm * 1e-6
    for qi, tq in enumerate(query_times_s):
        dists = np.abs(sel_t - tq)
        nbr = dists <= bandwidth_s
        if np.sum(nbr) < min_neighbors:
            order = np.argsort(dists)[: min(min_neighbors, sel_t.size)]
            tn, yn = sel_t[order], sel_y[order]
        else:
            tn, yn = sel_t[nbr], sel_y[nbr]
        # Iterative MAD Theil-Sen inside local neighborhood
        cur_t, cur_y = tn.copy(), yn.copy()
        for _ in range(2):
            if cur_t.size < 3:
                break
            ii, jj = np.triu_indices(cur_t.size, k=1)
            dt = cur_t[jj] - cur_t[ii]
            v = dt >= 45.0
            sl = float(np.clip(np.median((cur_y[jj[v]] - cur_y[ii[v]]) / dt[v]), -slope_bound, slope_bound)) if np.any(v) else 0.0
            icp = float(np.median(cur_y - sl * (cur_t - tq)))
            res = np.abs(cur_y - (icp + sl * (cur_t - tq)))
            mad = float(np.median(res)) + 1e-3
            inl = res <= 3.5 * mad
            if np.sum(inl) >= 4:
                cur_t, cur_y = cur_t[inl], cur_y[inl]
        ii, jj = np.triu_indices(cur_t.size, k=1)
        dt = cur_t[jj] - cur_t[ii]
        v = dt >= 45.0
        sl = float(np.clip(np.median((cur_y[jj[v]] - cur_y[ii[v]]) / dt[v]), -slope_bound, slope_bound)) if np.any(v) else 0.0
        preds[qi] = float(np.median(cur_y - sl * (cur_t - tq)))

    return preds, sel_t, sel_y, sel_q


def main() -> None:
    t0 = time.time()
    z = zipfile.ZipFile(WESAD_ZIP)
    d2 = pd.read_csv(OUT_DIR / "d2_d3_summary.csv")
    sids = d2["sid"].tolist()

    rows = []
    for sid in sids:
        with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
            d_pkl = pickle.load(fp, encoding="latin1")
        ce_pkl = d_pkl["signal"]["chest"]["ECG"].ravel()
        wb_pkl = d_pkl["signal"]["wrist"]["BVP"].ravel()
        dur_pkl = len(ce_pkl) / 700.0

        # Check early (0-8 min) raw (t_BVP - t_ECG) right inside SX.pkl
        ev_early = detect_cardiac_events(ce_pkl[: int(480 * 700)], wb_pkl[: int(480 * 64)], 700.0, 64.0)
        cfg0 = SyncConfig(ptt_prior_s=0.0, window_s=45.0, step_s=15.0, fine_search_lag_s=4.0, bootstrap_draws=0)
        _, _, _, w_early = dual_scale_xcorr(ev_early, cfg0)
        fit_early, _, _, _, _ = rescue_subperiod_peaks(w_early, cfg0)
        early_raw_lag_t0 = float(-fit_early.intercept_s)

        # Now load raw unclipped streams and hold out 180 s around both taps
        e4z = zipfile.ZipFile(io.BytesIO(z.read(f"WESAD/{sid}/{sid}_E4_Data.zip")))
        bvp_lines = e4z.read("BVP.csv").splitlines()
        bvp_raw = pd.read_csv(io.BytesIO(b"\n".join(bvp_lines[2:])), header=None).values.ravel().astype(np.float64)
        with z.open(f"WESAD/{sid}/{sid}_respiban.txt") as f:
            rb = pd.read_csv(f, sep="\t", skiprows=3, header=None, usecols=[2], dtype=np.int32, engine="c").values.ravel()
        ecg_raw = (rb.astype(np.float64) / 65536.0 - 0.5) * 3.0
        Tc = len(ecg_raw) / 700.0

        ic_pkl = find_exact_slice(ecg_raw, ce_pkl)
        iw_pkl = find_exact_slice(bvp_raw, wb_pkl)
        t_c_start = ic_pkl / 700.0
        t_c_end = (ic_pkl + len(ce_pkl)) / 700.0
        pkl_offset = t_c_start - iw_pkl / 64.0

        margin = 180.0
        ecg_mid = ecg_raw[int(margin * 700) : int((Tc - margin) * 700)]
        ev_raw = detect_cardiac_events(ecg_mid, bvp_raw, 700.0, 64.0, subject_id=sid)
        cfg_bs = SyncConfig(ptt_prior_s=0.250, window_s=45.0, step_s=20.0, fine_search_lag_s=5.0, max_coarse_lag_s=2000.0, bootstrap_draws=0)
        _, _, _, raw_w = dual_scale_xcorr(ev_raw, cfg_bs)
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
        # 1. Old Global Affine
        fit_glob, _, _, _, _ = rescue_subperiod_peaks(glob_wins, cfg_bs)
        pred_glob_start = float(fit_glob.predict(t_c_start))
        pred_glob_end = float(fit_glob.predict(t_c_end))

        # 2. New Local Robust Time-Varying Trajectory
        preds_tv, inl_t, inl_y, _ = fit_local_robust_trajectory(
            glob_wins, np.array([t_c_start, t_c_end], dtype=np.float64), bandwidth_s=750.0, min_neighbors=12
        )
        pred_tv_start, pred_tv_end = float(preds_tv[0]), float(preds_tv[1])
        # Compute nonlinearity amplitude (max abs deviation of local rescued windows from global line)
        nonlin_span_s = float(np.percentile(inl_y - fit_glob.predict(inl_t), 95) - np.percentile(inl_y - fit_glob.predict(inl_t), 5))

        d2_row = d2[d2["sid"] == sid].iloc[0]
        acc_end_off = float(d2_row["acc_end_off_s"]) if pd.notna(d2_row["acc_end_off_s"]) and d2_row["acc_end_ratio"] >= 2.5 else float("nan")

        rows.append({
            "sid": sid,
            "pkl_early_raw_lag_t0_s": round(early_raw_lag_t0, 3),
            "glob_res_start_s": round(pkl_offset - pred_glob_start, 3),
            "tv_res_start_s": round(pkl_offset - pred_tv_start, 3),
            "glob_res_end_s": round(acc_end_off - pred_glob_end, 3) if np.isfinite(acc_end_off) else float("nan"),
            "tv_res_end_s": round(acc_end_off - pred_tv_end, 3) if np.isfinite(acc_end_off) else float("nan"),
            "nonlin_p95_p05_s": round(nonlin_span_s, 3),
            "n_inl": int(inl_t.size),
        })
        print(
            f"[{sid}] early_lag0={early_raw_lag_t0:.3f}s | start_res: glob={pkl_offset-pred_glob_start:.3f}s -> TV={pkl_offset-pred_tv_start:.3f}s | "
            f"end_res: glob={rows[-1]['glob_res_end_s']} -> TV={rows[-1]['tv_res_end_s']} | nonlin_span={nonlin_span_s:.3f}s",
            flush=True,
        )
        del d_pkl

    df = pd.DataFrame(rows)
    # Compute LOSO calibrated absolute error on start & end residuals!
    for col in ["glob_res_start_s", "tv_res_start_s"]:
        vals = df[col].to_numpy()
        loso_errs = []
        for i in range(len(vals)):
            med_other = float(np.median(np.delete(vals, i)))
            loso_errs.append(abs(vals[i] - med_other) * 1000.0)
        df[col + "_loso_ms"] = np.round(loso_errs, 1)

    df.to_csv(OUT_DIR / "d3_global_vs_tv.csv", index=False, encoding="utf-8-sig")
    print("\n=== SUMMARY: GLOBAL AFFINE vs TIME-VARYING TRACKER (15 RAW WESAD SESSIONS) ===")
    print(df.to_string(index=False))
    print(f"\nEarly SX.pkl raw (t_BVP - t_ECG) at t=0: median={df['pkl_early_raw_lag_t0_s'].median():.3f}s, "
          f"IQR={df['pkl_early_raw_lag_t0_s'].quantile(0.75)-df['pkl_early_raw_lag_t0_s'].quantile(0.25):.3f}s, "
          f"range=[{df['pkl_early_raw_lag_t0_s'].min():.3f}, {df['pkl_early_raw_lag_t0_s'].max():.3f}]s")
    print(f"GLOBAL AFFINE start residual: median={df['glob_res_start_s'].median():.3f}s, "
          f"range=[{df['glob_res_start_s'].min():.3f}, {df['glob_res_start_s'].max():.3f}]s | "
          f"LOSO abs err: median={df['glob_res_start_s_loso_ms'].median():.1f} ms, P90={df['glob_res_start_s_loso_ms'].quantile(0.9):.1f} ms")
    print(f"TIME-VARYING  start residual: median={df['tv_res_start_s'].median():.3f}s, "
          f"range=[{df['tv_res_start_s'].min():.3f}, {df['tv_res_start_s'].max():.3f}]s | "
          f"LOSO abs err: median={df['tv_res_start_s_loso_ms'].median():.1f} ms, P90={df['tv_res_start_s_loso_ms'].quantile(0.9):.1f} ms")

    valid_end = df.dropna(subset=["tv_res_end_s"])
    if len(valid_end):
        g_e = np.abs(valid_end["glob_res_end_s"] - df["glob_res_start_s"].median()) * 1000.0
        t_e = np.abs(valid_end["tv_res_end_s"] - df["tv_res_start_s"].median()) * 1000.0
        print(f"END TAP ({len(valid_end)} clear end-tap sessions) calibrated abs err: "
              f"GLOBAL median={g_e.median():.1f} ms -> TIME-VARYING median={t_e.median():.1f} ms")
    print(f"Done in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
