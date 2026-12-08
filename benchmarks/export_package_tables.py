"""Export the bundled benchmark tables of the beatsync package (v0.2.2) from the
revision experiment outputs in results/e1_e2_e3_wesad/.

- wesad_75seg_summary.csv: injection-recovery CONSISTENCY on 75 WESAD segments
  (each method referenced to its OWN native estimate; see run_e1_e2_e3_e8_wesad.py).
- wesad_15subj_raw_hardware.csv: absolute errors against the held-out start
  (official WESAD offset) and end (independent ACC double-tap) markers.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent
RES = EXP / "results" / "e1_e2_e3_wesad"
DATA = EXP.parent / "src" / "beatsync" / "data"

METHOD_IDS = {
    "Motion + Theil-Sen": "motion_theil_sen",
    "Sedys et al. (2026)": "sedys_2026",
    "IBI-XCorr + Theil-Sen": "ibi_xcorr_theil_sen",
    "HR-DTW + Affine": "hr_dtw_affine",
    "Coarse + Nearest-Beat OLS": "coarse_nearest_ols",
    "Event-Set RANSAC": "event_ransac",
    "Single-Scale Coarse (120 ms)": "ablation_coarse_only",
    "Single-Scale Fine (35 ms)": "ablation_fine_only",
    "Ablation: No Slip Rescue": "ablation_no_rescue",
    "beatsync (Affine)": "beatsync_affine",
    "beatsync (Local-TV)": "beatsync_local_tv",
}


def export_summary() -> None:
    det = pd.read_csv(RES / "e1_e8_wesad_75seg_detail.csv")
    rows = []
    for label, mid in METHOD_IDS.items():
        a = det[det["method"] == label]
        t = a[a["split"] == "test"]
        rows.append({
            "method_id": mid,
            "method_label": label,
            "metric": "injection_recovery_consistency_own_native_reference",
            "median_error_s": round(float(a["median_err_s"].median()), 6),
            "p95_error_s": round(float(a["median_err_s"].quantile(0.95)), 6),
            "rate_lt_100ms": round(float(a["ok_100ms"].mean()), 3),
            "rate_lt_50ms": round(float(a["ok_50ms"].mean()), 3),
            "med_drift_err_ppm": round(float(a["drift_err_ppm"].median()), 2),
            "heldout_median_error_s": round(float(t["median_err_s"].median()), 6),
            "heldout_p95_error_s": round(float(t["median_err_s"].quantile(0.95)), 6),
            "heldout_rate_lt_100ms": round(float(t["ok_100ms"].mean()), 3),
            "n_segments": int(len(a)),
            "n_heldout_segments": int(len(t)),
        })
    pd.DataFrame(rows).to_csv(DATA / "wesad_75seg_summary.csv", index=False)


def export_hardware() -> None:
    hw = pd.read_csv(RES / "e2_wesad_15raw_hardware.csv")
    out = pd.DataFrame({
        "subject_id": hw["sid"],
        "split": hw["split"],
        "duration_s": hw["dur_s"],
        "double_tap_offset_s": hw["double_tap_offset_s"],
        "v01_affine_start_s": hw["v01_pred_start_s"],
        "v02_local_tv_start_s": hw["v02_pred_start_s"],
        "residual_vs_doubletap_s": hw["v02_residual_vs_tap_s"],
        "end_tap_valid": hw["end_tap_valid"],
        "end_tap_wrist_cover_s": hw["end_tap_wrist_cover_s"],
        "end_tap_offset_s": hw["end_tap_offset_s"],
        "residual_vs_end_tap_s": hw["v02_residual_end_s"],
        "rho_tap_ppm": hw["rho_tap_pkl_ppm"],
        "raw_cardiac_drift_ppm": hw["raw_cardiac_drift_ppm"],
        "v01_drift_ppm": hw["v01_drift_ppm"],
        "v02_net_drift_ppm": hw["v02_net_drift_ppm"],
        "v02_vs_raw_cardiac_err_ms": hw["v02_vs_raw_cardiac_err_ms"],
        "acc_minus_raw_cardiac_s": hw["acc_minus_raw_cardiac_s"],
        "nonlin_walk_p95_p05_s": hw["nonlin_walk_p95_p05_s"],
        "v01_loso_abs_err_ms": hw["v01_loso_abs_err_ms"],
        "v02_loso_abs_err_ms": hw["v02_loso_abs_err_ms"],
        "v02_loso_end_abs_err_ms": hw["v02_loso_end_abs_err_ms"],
        "v02_rescued_windows": hw["v02_rescued_windows"],
        "v02_n_inliers": hw["v02_n_inliers"],
    })
    out.to_csv(DATA / "wesad_15subj_raw_hardware.csv", index=False)


if __name__ == "__main__":
    export_summary()
    export_hardware()
    print("exported", DATA)
