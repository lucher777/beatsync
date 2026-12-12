"""E9b: Segment-wise evaluation of the silent Galaxy Watch 5 clock step in GalaxyPPG P15.

The main E9 benchmark scores every session at a single ACC-energy-weighted reference time against one
session-level chest-wrist ACC lag. For P15 (silent -3.0 s watch clock step near t = 2350 s) that single
point lies after the step, so it cannot show how each method behaves on both sides of the step.

Here the independent chest-wrist ACC reference is re-estimated separately on the pre-step (0-2000 s) and
post-step (2500 s-end) ECG-clock segments, and each method's frozen prediction is scored at the
ACC-energy-weighted time of each segment. LOSO calibration reuses the median signed residual of the other
22 GalaxyPPG subjects for the same method (identical to E9). Parameters stay frozen (WESAD S2-S6).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_e9_galaxyppg as R

SEGMENTS = {"pre_step_0-2000s": (0.0, 2000.0), "post_step_2500s-end": (2500.0, 1e9)}


def main() -> None:
    cfg_aff, cfg_tv = R.load_frozen_cfg()
    p = R.GALAXY_DIR / "P15"
    df_ecg = pd.read_csv(p / "PolarH10/ECG.csv")
    df_pacc = pd.read_csv(p / "PolarH10/ACC.csv")
    df_gw = pd.read_csv(p / "GalaxyWatch/PPG.csv")
    df_gwacc = pd.read_csv(p / "GalaxyWatch/ACC.csv")

    s0 = float(df_ecg["sensorTimestamp"].iloc[0])
    anchor = float(df_ecg["phoneTimestamp"].iloc[0]) / 1000.0 - 32400.0
    t_ecg = anchor + (df_ecg["sensorTimestamp"].to_numpy(np.float64) - s0) / 1e9
    t_pacc = anchor + (df_pacc["sensorTimestamp"].to_numpy(np.float64) - s0) / 1e9
    t_gw = df_gw["timestamp"].to_numpy(np.float64) / 1000.0
    t_gwacc = df_gwacc["timestamp"].to_numpy(np.float64) / 1000.0
    t0_e, _, ecg_u = R.load_uniform(t_ecg, df_ecg["ecg"].to_numpy(np.float64), 130.0)
    t0_g, _, gw_u = R.load_uniform(t_gw, df_gw["ppg"].to_numpy(np.float64), 25.0)

    t_grid = np.arange(max(t_pacc[0], t_gwacc[0]) + 15.0, min(t_pacc[-1], t_gwacc[-1]) - 15.0, 1.0 / 25.0)

    def i3(t: np.ndarray, df: pd.DataFrame, cols: list[str]) -> np.ndarray:
        arr = df[cols].to_numpy(np.float64)
        o = np.argsort(t)
        return np.column_stack([np.interp(t_grid, t[o], arr[o, c]) for c in range(3)])

    pa = i3(t_pacc, df_pacc, ["X", "Y", "Z"])
    ga = i3(t_gwacc, df_gwacc, ["x", "y", "z"])
    t_ref = t_grid - t0_e

    ev = R.detect_cardiac_events(ecg_u, gw_u, 130.0, 25.0, subject_id="P15", refine_subsample=True)
    max_lag = 600.0
    fits = {
        "Sedys et al. (2026)": R.fit_sedys2026_baseline(ecg_u, gw_u, 130.0, 25.0, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s),
        "IBI-XCorr + Theil-Sen": R.fit_ibi_xcorr_affine_baseline(ev, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s),
        "HR-DTW + Affine": R.fit_hr_dtw_baseline(ev, max_lag_s=max_lag, pat_prior_s=cfg_aff.ptt_prior_s),
        "Event-Set RANSAC": R.fit_event_ransac_baseline(ev, cfg_aff),
        "Single-Scale Coarse (120 ms)": R.fit_single_scale_coarse_only(ev, cfg_aff),
        "Single-Scale Fine (35 ms)": R.fit_single_scale_fine_only(ev, cfg_aff),
    }
    preds = {k: (lambda t, ab=v: ab[0] + ab[1] * t) for k, v in fits.items()}
    m_ols = R.fit_ibi_ols_baseline(ev, cfg_aff)
    m_nor = R.fit_single_peak_baseline(ev, cfg_aff)
    r_aff = R.synchronize_clocks(events=ev, config=cfg_aff)
    r_tv = R.synchronize_clocks(events=ev, config=cfg_tv)
    preds["Coarse + Nearest-Beat OLS"] = lambda t: float(m_ols.predict(t))
    preds["Ablation: No Slip Rescue"] = lambda t: float(m_nor.predict(t))
    preds["beatsync (Affine)"] = lambda t: float(r_aff.predict_offset(t))
    preds["beatsync (Local-TV)"] = lambda t: float(r_tv.predict_offset(t))

    det = pd.read_csv(R.OUT_DIR / "e9_galaxyppg_23subj_detail.csv")
    det = det[(det["pair"] == "Polar_GW5") & (det["pid"] != "P15")]
    cal = det.groupby("method")["signed_res_05_s"].median().to_dict()

    rows = []
    for seg, (lo, hi) in SEGMENTS.items():
        m = (t_ref >= lo) & (t_ref < hi)
        pm, gm = pa[m], ga[m]
        l0, _ = R.xcorr_win(R.log_acc_env(pm, 25.0, 2.5), R.log_acc_env(gm, 25.0, 2.5), 25.0, 0.0, 15.0)
        lag, r = R.xcorr_win(R.log_acc_env(pm, 25.0, 0.5), R.log_acc_env(gm, 25.0, 0.5), 25.0, l0, 0.5)
        env = R.log_acc_env(pm, 25.0, 0.5)
        w = np.diff(env, prepend=env[0]) ** 2
        t_eff = float(np.sum(t_ref[m] * w) / np.sum(w))
        truth = (t0_g - t0_e) - lag
        for name, f in preds.items():
            res = truth - f(t_eff)
            rows.append({
                "segment": seg,
                "t_eff_s": round(t_eff, 1),
                "acc_lag_s": round(lag, 3),
                "acc_r": round(r, 3),
                "method": name,
                "loso_err_ms": round(abs(res - cal[name]) * 1000.0, 1),
            })
    out = pd.DataFrame(rows)
    out.to_csv(R.OUT_DIR / "e9b_p15_clock_step_segments.csv", index=False)
    print(out.pivot(index="method", columns="segment", values="loso_err_ms").to_string())
    print(out.drop_duplicates("segment")[["segment", "t_eff_s", "acc_lag_s", "acc_r"]].to_string(index=False))


if __name__ == "__main__":
    main()
