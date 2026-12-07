"""D2 & D3 Independent Raw Hardware Diagnosis on WESAD (15 subjects).

Completely independent of beatsync for ground-truth double-tap detection.
Checks:
1. Official WESAD SX.pkl alignment: direct ECG-vs-BVP cardiac lag inside SX.pkl
   (verifying whether the ~1.6 s lag is intrinsic to E4 BVP vs ACC or an algorithm artifact).
2. Independent start and end double-tap detection on raw unclipped RespiBAN ACC (700 Hz)
   and Empatica E4 ACC (32 Hz) from WESAD.zip -> independent offset_start, offset_end,
   and physical oscillator drift rho_tap (ppm).
3. Per-window beatsync trajectory diagnostics against independent double-tap truth,
   diagnosing the 1.10-2.47 s spread and half-split drift discrepancies.
4. Generates per-subject verification plots (15 tap plots + 15 window-residual plots).
"""
from __future__ import annotations

import io
import os
import pickle
import sys
import time
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, correlate, correlation_lags, filtfilt, find_peaks

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data")))
PKG_SRC = ROOT / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from beatsync import SyncConfig, detect_cardiac_events, dual_scale_xcorr, rescue_subperiod_peaks

WESAD_DIR = Path(os.environ.get("WESAD_DIR", str(DATA_ROOT / "WESAD")))
WESAD_ZIP = Path(os.environ.get("WESAD_ZIP", str(DATA_ROOT / "WESAD.zip")))
OUT_DIR = Path(__file__).resolve().parent / "results" / "d2_d3_diagnosis"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR = OUT_DIR / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)


def find_exact_slice(full_arr: np.ndarray, sub_arr: np.ndarray) -> int:
    cand = np.where(np.isclose(full_arr[: len(full_arr) - len(sub_arr) + 1], sub_arr[0], atol=1e-4))[0]
    for idx in cand:
        if np.max(np.abs(full_arr[idx : idx + 256] - sub_arr[:256])) < 1e-3:
            return int(idx)
    return -1


def acc_jerk_envelope(acc_xyz: np.ndarray, fs_in: float, fs_out: float = 64.0) -> np.ndarray:
    """Independent triaxial jerk magnitude envelope resampled onto fs_out."""
    mag = np.linalg.norm(acc_xyz, axis=1)
    b, a = butter(2, 1.5 / (0.5 * fs_in), btype="high")
    hp = filtfilt(b, a, mag)
    jerk = np.abs(np.diff(hp, prepend=hp[0]))
    t_in = np.arange(len(jerk), dtype=np.float64) / fs_in
    n_out = int(np.floor(t_in[-1] * fs_out)) + 1
    t_out = np.arange(n_out, dtype=np.float64) / fs_out
    return np.interp(t_out, t_in, jerk)


def parabolic_peak(lags: np.ndarray, corr: np.ndarray) -> tuple[float, float, float]:
    """Return (refined_lag_s, peak_val, peak_to_second_ratio)."""
    idx = int(np.argmax(corr))
    lag_val = float(lags[idx])
    if 0 < idx < len(corr) - 1:
        y0, y1, y2 = float(corr[idx - 1]), float(corr[idx]), float(corr[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            db = 0.5 * (y0 - y2) / denom
            if abs(db) <= 1.0:
                lag_val += db * float(lags[1] - lags[0])
    # Prominence ratio outside +/- 1.5 s collar
    dt = float(lags[1] - lags[0])
    collar = int(round(1.5 / dt))
    masked = corr.copy()
    masked[max(0, idx - collar) : min(len(corr), idx + collar + 1)] = -np.inf
    sec = float(np.max(masked)) if np.any(np.isfinite(masked)) else 0.0
    ratio = float(corr[idx]) / max(sec, 1e-9)
    return lag_val, float(corr[idx]), ratio


def local_acc_xcorr(env_c: np.ndarray, env_w: np.ndarray, t_c_center: float, t_w_center: float,
                    half_win_s: float = 20.0, max_lag_s: float = 5.0, fs: float = 64.0) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    """Independent local cross-correlation of chest & wrist jerk envelopes around an impact event.
    Returns offset_s = t_chest - t_wrist at which jerk patterns align.
    """
    n_hw = int(round(half_win_s * fs))
    ic = int(round(t_c_center * fs))
    iw = int(round(t_w_center * fs))
    c0, c1 = max(0, ic - n_hw), min(len(env_c), ic + n_hw)
    w0, w1 = max(0, iw - n_hw), min(len(env_w), iw + n_hw)
    seg_c = env_c[c0:c1]
    seg_w = env_w[w0:w1]
    if seg_c.size < int(2.0 * fs) or seg_w.size < int(2.0 * fs):
        return float("nan"), 0.0, 0.0, np.array([-1.0, 1.0]), np.array([0.0, 0.0])
    seg_c = (seg_c - seg_c.mean()) / (seg_c.std() + 1e-9)
    seg_w = (seg_w - seg_w.mean()) / (seg_w.std() + 1e-9)
    # correlate(seg_w, seg_c): positive lag means seg_w occurs later than seg_c in local coords
    corr = correlate(seg_w, seg_c, mode="full", method="fft")
    lags_idx = correlation_lags(len(seg_w), len(seg_c), mode="full")
    ov = np.minimum(len(seg_c), len(seg_w) - lags_idx) - np.maximum(0, -lags_idx)
    corr = corr / np.maximum(ov, int(0.3 * min(len(seg_c), len(seg_w))))
    lags_s = lags_idx / fs
    mask = (lags_s >= -max_lag_s) & (lags_s <= max_lag_s)
    lags_m, corr_m = lags_s[mask], corr[mask]
    lag_local, pk_val, ratio = parabolic_peak(lags_m, corr_m)
    # Local event alignment: t_w_abs - w0/fs = (t_c_abs - c0/fs) + lag_local
    # => t_c_abs - t_w_abs = (c0 - w0)/fs - lag_local
    offset_s = (c0 - w0) / fs - lag_local
    return offset_s, pk_val, ratio, lags_m, corr_m


def find_tap_center_near(env: np.ndarray, t_guess: float, search_half_s: float, fs: float = 64.0) -> tuple[float, float]:
    """Find strongest sharp impact impulse peak in env around t_guess."""
    i0 = max(0, int(round((t_guess - search_half_s) * fs)))
    i1 = min(len(env), int(round((t_guess + search_half_s) * fs)))
    seg = env[i0:i1]
    if seg.size < 10:
        return t_guess, 0.0
    idx = int(np.argmax(seg))
    z = (float(seg[idx]) - float(np.median(seg))) / (float(np.std(seg)) + 1e-9)
    return (i0 + idx) / fs, z


def direct_pkl_ecg_bvp_lag(ecg_pkl: np.ndarray, bvp_pkl: np.ndarray) -> dict[str, float]:
    """Inside already-synchronized SX.pkl, measure raw cardiac lag t_BVP - t_ECG (no PTT subtracted!)."""
    ev = detect_cardiac_events(ecg_pkl, bvp_pkl, fs_ecg_hz=700.0, fs_ppg_hz=64.0)
    cfg = SyncConfig(ptt_prior_s=0.0, bootstrap_draws=0)
    coarse_off, coarse_lag, coarse_prom, raw_wins = dual_scale_xcorr(ev, cfg)
    fit, upd, n_resc, used_glob, inl20 = rescue_subperiod_peaks(raw_wins, cfg)
    # Here ptt_prior_s=0 => offset = t_ref - t_target = -(t_BVP - t_ECG)
    # So raw BVP lag behind ECG = -offset
    win_lags = np.array([-w.selected_offset_s for w in upd if w.retained], dtype=np.float64)
    win_times = np.array([w.center_time_s for w in upd if w.retained], dtype=np.float64)
    # Split first half vs second half inside SX.pkl (to see if SX.pkl itself has drift!)
    half = len(raw_wins) // 2
    fit_h1, _, _, _, _ = rescue_subperiod_peaks(raw_wins[:half], cfg)
    fit_h2, _, _, _, _ = rescue_subperiod_peaks(raw_wins[half:], cfg)
    return {
        "pkl_raw_bvp_minus_ecg_coarse_s": float(coarse_lag),
        "pkl_raw_bvp_minus_ecg_start_s": float(-fit.intercept_s),
        "pkl_raw_bvp_minus_ecg_med_s": float(np.median(win_lags)) if win_lags.size else float("nan"),
        "pkl_raw_bvp_minus_ecg_iqr_s": float(np.percentile(win_lags, 75) - np.percentile(win_lags, 25)) if win_lags.size else float("nan"),
        "pkl_drift_ppm": float(fit.drift_ppm),
        "pkl_h1_drift_ppm": float(fit_h1.drift_ppm),
        "pkl_h2_drift_ppm": float(fit_h2.drift_ppm),
        "pkl_n_rescued": int(n_resc),
        "pkl_win_times": win_times,
        "pkl_win_lags": win_lags,
    }


def main() -> None:
    t0 = time.time()
    z = zipfile.ZipFile(WESAD_ZIP)
    sids = sorted({n.split("/")[1] for n in z.namelist() if n.startswith("WESAD/S") and n.endswith(".pkl")},
                  key=lambda s: int(s[1:]))
    print(f"Found {len(sids)} subjects in WESAD.zip: {sids}", flush=True)

    rows = []
    for sid in sids:
        ts = time.time()
        # 1. Load official synchronized SX.pkl
        with open(WESAD_DIR / sid / f"{sid}.pkl", "rb") as fp:
            d_pkl = pickle.load(fp, encoding="latin1")
        ce_pkl = d_pkl["signal"]["chest"]["ECG"].ravel()
        ca_pkl = d_pkl["signal"]["chest"]["ACC"]
        wb_pkl = d_pkl["signal"]["wrist"]["BVP"].ravel()
        wa_pkl = d_pkl["signal"]["wrist"]["ACC"]
        dur_pkl = len(ce_pkl) / 700.0

        # Measure raw ECG->BVP lag directly inside official SX.pkl
        pkl_diag = direct_pkl_ecg_bvp_lag(ce_pkl, wb_pkl)

        # 2. Load raw unclipped streams from WESAD.zip
        e4z = zipfile.ZipFile(io.BytesIO(z.read(f"WESAD/{sid}/{sid}_E4_Data.zip")))
        bvp_lines = e4z.read("BVP.csv").splitlines()
        acc_lines = e4z.read("ACC.csv").splitlines()
        t0_bvp_unix = float(bvp_lines[0].decode().strip().split(",")[0])
        t0_acc_unix = float(acc_lines[0].decode().strip().split(",")[0])
        bvp_raw = pd.read_csv(io.BytesIO(b"\n".join(bvp_lines[2:])), header=None).values.ravel().astype(np.float64)
        acc_w_raw = pd.read_csv(io.BytesIO(b"\n".join(acc_lines[2:])), header=None).values.astype(np.float64) / 64.0

        with z.open(f"WESAD/{sid}/{sid}_respiban.txt") as f:
            rb_df = pd.read_csv(f, sep="\t", skiprows=3, header=None, usecols=[2, 6, 7, 8], dtype=np.int32, engine="c")
        rb_vals = rb_df.values
        ecg_raw = (rb_vals[:, 0].astype(np.float64) / 65536.0 - 0.5) * 3.0
        acc_c_raw = (rb_vals[:, 1:4].astype(np.float64) - 28000.0) / 10000.0 * 2.0 - 1.0

        Tc = len(ecg_raw) / 700.0
        Tw = len(bvp_raw) / 64.0

        # Exact pkl slice positions inside raw streams
        ic_pkl = find_exact_slice(ecg_raw, ce_pkl)
        iw_pkl = find_exact_slice(bvp_raw, wb_pkl)
        t_c_start_pkl = ic_pkl / 700.0
        t_w_start_pkl = iw_pkl / 64.0
        t_c_end_pkl = (ic_pkl + len(ce_pkl)) / 700.0
        t_w_end_pkl = (iw_pkl + len(wb_pkl)) / 64.0
        pkl_offset = t_c_start_pkl - t_w_start_pkl

        # 3. Independent ACC jerk envelopes (64 Hz)
        env_c = acc_jerk_envelope(acc_c_raw, 700.0, 64.0)
        env_w = acc_jerk_envelope(acc_w_raw, 32.0, 64.0)

        # Independent start double-tap cross-correlation (search around beginning of recording / pre-protocol)
        # Check both start window (around t_c_start_pkl - 30..+60s) and end window (around t_c_end_pkl - 60..+90s)
        # First locate the strongest impulse peak near start & end of chest recording
        tc_tap1, z_c1 = find_tap_center_near(env_c, max(30.0, t_c_start_pkl), search_half_s=120.0)
        tw_tap1_guess = tc_tap1 - pkl_offset
        off_start, corr_s, ratio_s, lags_s, xc_s = local_acc_xcorr(
            env_c, env_w, tc_tap1, tw_tap1_guess, half_win_s=30.0, max_lag_s=8.0, fs=64.0
        )

        # Also check start tap strictly BEFORE t_c_start_pkl (since WESAD crops at/after start double-tap)
        # and also AT t_c_start_pkl and around end of protocol (t_c_end_pkl)
        tc_tap2, z_c2 = find_tap_center_near(env_c, min(Tc - 30.0, t_c_end_pkl), search_half_s=120.0)
        tw_tap2_guess = tc_tap2 - pkl_offset
        off_end, corr_e, ratio_e, lags_e, xc_e = local_acc_xcorr(
            env_c, env_w, tc_tap2, tw_tap2_guess, half_win_s=30.0, max_lag_s=8.0, fs=64.0
        )

        # Also run a broader multi-window ACC xcorr across the entire recording to measure independent ACC drift!
        acc_win_t, acc_win_off, acc_win_ratio = [], [], []
        for t_mid in np.arange(max(60.0, t_c_start_pkl), min(Tc - 60.0, t_c_end_pkl), 180.0):
            tw_mid = t_mid - pkl_offset
            if tw_mid < 60.0 or tw_mid > Tw - 60.0:
                continue
            ow, cv, rv, _, _ = local_acc_xcorr(env_c, env_w, t_mid, tw_mid, half_win_s=45.0, max_lag_s=3.0, fs=64.0)
            if rv >= 1.8 and cv >= 0.15:
                acc_win_t.append(t_mid)
                acc_win_off.append(ow)
                acc_win_ratio.append(rv)

        dt_taps = tc_tap2 - tc_tap1
        rho_tap_ppm = (off_end - off_start) / dt_taps * 1e6 if dt_taps > 300.0 else float("nan")

        # Robust slope from all strong ACC correlation windows across the session
        if len(acc_win_t) >= 3:
            at = np.array(acc_win_t)
            ao = np.array(acc_win_off)
            slopes = [(ao[j] - ao[i]) / (at[j] - at[i]) for i in range(len(at)) for j in range(i + 1, len(at)) if at[j] - at[i] > 600.0]
            rho_acc_all_ppm = float(np.median(slopes) * 1e6) if slopes else float("nan")
            acc_med_off = float(np.median(ao))
        else:
            rho_acc_all_ppm = float("nan")
            acc_med_off = float("nan")

        # 4. Run beatsync on raw unclipped streams (holding out first/last 180 s)
        margin = 180.0
        ecg_mid = ecg_raw[int(margin * 700) : int((Tc - margin) * 700)]
        ev_raw = detect_cardiac_events(ecg_mid, bvp_raw, fs_ecg_hz=700.0, fs_ppg_hz=64.0, subject_id=sid)
        cfg_bs = SyncConfig(ptt_prior_s=0.250, step_s=30.0, max_coarse_lag_s=2000.0, bootstrap_draws=0)
        c_off, c_lag, c_prom, raw_w = dual_scale_xcorr(ev_raw, cfg_bs)
        # Shift window times & offsets back to global chest clock (t_c_global = t_mid + margin)
        from beatsync.types import CandidatePeak, WindowEstimate
        glob_wins = []
        for w in raw_w:
            new_cands = tuple(
                CandidatePeak(offset_s=c.offset_s + margin, correlation=c.correlation, rank=c.rank)
                for c in w.candidates
            )
            glob_wins.append(
                WindowEstimate(
                    center_time_s=w.center_time_s + margin,
                    quality=w.quality,
                    candidates=new_cands,
                    selected_offset_s=new_cands[0].offset_s,
                    selected_rank=1,
                    was_rescued=False,
                    retained=True,
                )
            )
        bs_fit, bs_upd, bs_resc, bs_glob, bs_inl20 = rescue_subperiod_peaks(glob_wins, cfg_bs)
        bs_pred_at_start = float(bs_fit.predict(t_c_start_pkl))

        # Plot diagnostics for this subject (2x2 figure)
        fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), dpi=180)
        # (0,0) Start tap xcorr
        axes[0, 0].plot(lags_s, xc_s, color="#0072B2", lw=1.2)
        axes[0, 0].set_title(f"{sid} Start ACC xcorr (off={off_start:.3f}s, pkl={pkl_offset:.3f}s, r={ratio_s:.1f})", fontsize=8.5)
        axes[0, 0].set_xlabel("Local lag (s)")
        axes[0, 0].grid(True, alpha=0.3)

        # (0,1) End tap xcorr
        axes[0, 1].plot(lags_e, xc_e, color="#D55E00", lw=1.2)
        axes[0, 1].set_title(f"{sid} End ACC xcorr (off={off_end:.3f}s, rho_tap={rho_tap_ppm:.1f} ppm, r={ratio_e:.1f})", fontsize=8.5)
        axes[0, 1].set_xlabel("Local lag (s)")
        axes[0, 1].grid(True, alpha=0.3)

        # (1,0) Window residual relative to pkl_offset (on raw streams)
        wt = np.array([w.center_time_s for w in bs_upd])
        w_top1 = np.array([w.top1_offset() for w in bs_upd]) - pkl_offset
        w_sel = np.array([w.selected_offset_s for w in bs_upd]) - pkl_offset
        w_ret = np.array([w.retained for w in bs_upd])
        w_res = np.array([w.was_rescued for w in bs_upd])
        axes[1, 0].scatter(wt[~w_ret], w_top1[~w_ret], s=10, color="#BBBBBB", label="Dropped")
        axes[1, 0].scatter(wt[w_ret], w_sel[w_ret], s=14, color="#0072B2", label="Retained sel")
        if np.any(w_res):
            axes[1, 0].scatter(wt[w_res], w_sel[w_res], s=26, facecolor="none", edgecolor="#009E73", lw=1.2, label="Rescued")
        if acc_win_t:
            axes[1, 0].scatter(acc_win_t, np.array(acc_win_off) - pkl_offset, marker="^", s=30, color="#D55E00", label="ACC win xcorr")
        t_line = np.linspace(wt.min(), wt.max(), 50)
        axes[1, 0].plot(t_line, bs_fit.predict(t_line) - pkl_offset, "k-", lw=1.4, label=f"BS fit ({bs_fit.drift_ppm:+.0f} ppm)")
        axes[1, 0].set_title(f"{sid} Raw window offsets - pkl_offset (diff at start={pkl_offset - bs_pred_at_start:.3f}s)", fontsize=8.5)
        axes[1, 0].set_xlabel("Chest raw time (s)")
        axes[1, 0].set_ylabel("Offset - pkl_offset (s)")
        axes[1, 0].set_ylim(-4.0, 1.5)
        axes[1, 0].legend(fontsize=7, loc="best")
        axes[1, 0].grid(True, alpha=0.3)

        # (1,1) Direct inside SX.pkl raw BVP - ECG lag over time (no PTT subtracted!)
        axes[1, 1].scatter(pkl_diag["pkl_win_times"], pkl_diag["pkl_win_lags"], s=14, color="#CC79A7")
        axes[1, 1].axhline(pkl_diag["pkl_raw_bvp_minus_ecg_med_s"], color="k", ls="--", lw=1.1,
                           label=f"Med={pkl_diag['pkl_raw_bvp_minus_ecg_med_s']:.3f}s, drift={pkl_diag['pkl_drift_ppm']:+.1f}ppm")
        axes[1, 1].set_title(f"{sid} Inside SX.pkl: Raw (t_BVP - t_ECG) lag (0 PTT)", fontsize=8.5)
        axes[1, 1].set_xlabel("SX.pkl time (s)")
        axes[1, 1].set_ylabel("t_BVP - t_ECG (s)")
        axes[1, 1].set_ylim(-0.5, 4.0)
        axes[1, 1].legend(fontsize=7, loc="best")
        axes[1, 1].grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(PLOT_DIR / f"{sid}_diagnosis.png", dpi=160)
        plt.close(fig)

        row = {
            "sid": sid,
            "bvp_acc_t0_diff_s": round(t0_bvp_unix - t0_acc_unix, 4),
            "dur_pkl_s": round(dur_pkl, 1),
            "pkl_offset_s": round(pkl_offset, 3),
            "acc_start_off_s": round(off_start, 3),
            "acc_start_minus_pkl_ms": round((off_start - pkl_offset) * 1000.0, 1),
            "acc_start_ratio": round(ratio_s, 2),
            "acc_end_off_s": round(off_end, 3),
            "acc_end_ratio": round(ratio_e, 2),
            "rho_tap_ppm": round(rho_tap_ppm, 1),
            "rho_acc_win_ppm": round(rho_acc_all_ppm, 1),
            "n_acc_wins": len(acc_win_t),
            "pkl_bvp_minus_ecg_med_s": round(pkl_diag["pkl_raw_bvp_minus_ecg_med_s"], 3),
            "pkl_bvp_minus_ecg_iqr_s": round(pkl_diag["pkl_raw_bvp_minus_ecg_iqr_s"], 3),
            "pkl_bvp_minus_ecg_coarse_s": round(pkl_diag["pkl_raw_bvp_minus_ecg_coarse_s"], 3),
            "pkl_cardiac_drift_ppm": round(pkl_diag["pkl_drift_ppm"], 1),
            "pkl_h1_drift_ppm": round(pkl_diag["pkl_h1_drift_ppm"], 1),
            "pkl_h2_drift_ppm": round(pkl_diag["pkl_h2_drift_ppm"], 1),
            "bs_raw_pred_start_s": round(bs_pred_at_start, 3),
            "pkl_minus_bs_s": round(pkl_offset - bs_pred_at_start, 3),
            "bs_raw_drift_ppm": round(bs_fit.drift_ppm, 1),
            "bs_raw_rescued": int(bs_resc),
            "bs_raw_mad_ms": round(bs_fit.mad_residual_s * 1000.0, 1),
        }
        rows.append(row)
        print(
            f"[{sid}] pkl_off={pkl_offset:.2f}s | acc_s-pkl={row['acc_start_minus_pkl_ms']:+.0f}ms (r={ratio_s:.1f}) | "
            f"rho_tap={rho_tap_ppm:+.1f}ppm (r={ratio_e:.1f}) | rho_acc_w={rho_acc_all_ppm:+.1f}ppm(n={len(acc_win_t)}) | "
            f"SX.pkl(BVP-ECG)={row['pkl_bvp_minus_ecg_med_s']:.3f}s (IQR={row['pkl_bvp_minus_ecg_iqr_s']:.3f}s, drift={row['pkl_cardiac_drift_ppm']:+.1f}ppm) | "
            f"BS_raw_diff={row['pkl_minus_bs_s']:.3f}s, BS_drift={row['bs_raw_drift_ppm']:+.1f}ppm ({time.time()-ts:.1f}s)",
            flush=True,
        )
        del d_pkl

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "d2_d3_summary.csv", index=False, encoding="utf-8-sig")
    print("\n=== D2 & D3 FULL SUMMARY ===")
    print(df.to_string(index=False))
    print(f"\nDone in {time.time() - t0:.1f}s. Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
