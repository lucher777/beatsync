"""E2b follow-up audit (v0.3.2): reproduces the end-of-session decomposition and clinical beat-scale counts.

1. E4 BVP vs. ACC stream end times from the raw E4 CSV headers (start timestamp + samples / fs).
2. Per-session decomposition of the LOSO end-tap error:
       end error = start-marker calibration error + (end residual - start residual)
   for sessions with a valid end tap, alongside the Stage-3 vs. direct 300-s cardiac-lag discrepancy.
3. Clinical shared-clock cohorts: beat-scale errors (> 300 ms) per method, exact McNemar and
   one-sided Wilcoxon of beatsync vs. event RANSAC / nearest-beat OLS.

Inputs: results/e1_e2_e3_wesad/e2_wesad_15raw_hardware.csv, results/e5_e6_external/e6*_detail.csv,
WESAD.zip (E4 CSV headers only). Outputs are written next to the inputs.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, wilcoxon

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
WESAD_ZIP = Path(os.environ.get("WESAD_ZIP", str(Path(os.environ.get("BEATSYNC_DATA", str(ROOT / "benchmarks" / "data"))) / "WESAD.zip")))
RES_HW = EXP / "results" / "e1_e2_e3_wesad"
RES_CL = EXP / "results" / "e5_e6_external"
SLIP_MS = 300.0


def e4_stream_endtimes(sids: list[str]) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(WESAD_ZIP) as z:
        for sid in sids:
            e4 = zipfile.ZipFile(io.BytesIO(z.read(f"WESAD/{sid}/{sid}_E4_Data.zip")))
            out = {}
            for name in ("ACC", "BVP"):
                lines = e4.read(f"{name}.csv").splitlines()
                t0 = float(lines[0].split(b",")[0])
                fs = float(lines[1].split(b",")[0])
                n = len(lines) - 2
                out[name] = (t0, t0 + n / fs)
            rows.append({
                "sid": sid,
                "bvp_minus_acc_start_s": round(out["BVP"][0] - out["ACC"][0], 4),
                "bvp_minus_acc_end_s": round(out["BVP"][1] - out["ACC"][1], 4),
            })
    return pd.DataFrame(rows)


def end_error_decomposition(hw: pd.DataFrame) -> pd.DataFrame:
    starts = hw["v02_residual_vs_tap_s"].to_numpy()
    cal = np.array([np.median(np.delete(starts, i)) for i in range(len(starts))])
    d = hw.assign(start_cal_err_ms=(starts - cal) * 1000.0)
    d = d[d["end_tap_valid"].astype(bool)].copy()
    d["end_minus_start_residual_ms"] = (d["v02_residual_end_s"] - d["v02_residual_vs_tap_s"]) * 1000.0
    d["end_minus_start_residual_ppm"] = d["end_minus_start_residual_ms"] / 1000.0 / d["dur_s"] * 1e6
    d["signed_end_err_ms"] = d["start_cal_err_ms"] + d["end_minus_start_residual_ms"]
    cols = ["sid", "split", "end_tap_ratio", "start_cal_err_ms", "end_minus_start_residual_ms",
            "end_minus_start_residual_ppm", "v02_vs_raw_cardiac_err_ms", "signed_end_err_ms",
            "v02_loso_end_abs_err_ms", "v01_loso_end_abs_err_ms"]
    return d[cols].round(1)


def clinical_beat_scale() -> dict:
    det = pd.concat([pd.read_csv(RES_CL / "e6a_bidmc_detail.csv"), pd.read_csv(RES_CL / "e6b_mimic_af_detail.csv")])
    out: dict = {"threshold_ms": SLIP_MS, "groups": {}}
    sinus = []
    for g, x in det.groupby("group"):
        p = x.pivot(index="sid", columns="method", values="loso_abs_err_ms")
        out["groups"][g] = {"n": int(len(p)), "beat_scale_errors": {m: int((p[m] > SLIP_MS).sum()) for m in p.columns}}
        res = {}
        for b in ("Event-Set RANSAC", "Coarse + Nearest-Beat OLS"):
            res[b] = {"wilcoxon_one_sided_p": float(wilcoxon(p["beatsync (Full)"], p[b], alternative="less").pvalue)}
        out["groups"][g]["beatsync_vs"] = res
        if g in ("BIDMC_15", "MIMIC_NonAF"):
            sinus.append(p)
    ps = pd.concat(sinus)
    pooled = {"n": int(len(ps)), "beat_scale_errors": {m: int((ps[m] > SLIP_MS).sum()) for m in ps.columns}, "beatsync_vs": {}}
    for b in ("Event-Set RANSAC", "Coarse + Nearest-Beat OLS"):
        a_ok_b_slip = int(((ps["beatsync (Full)"] <= SLIP_MS) & (ps[b] > SLIP_MS)).sum())
        a_slip_b_ok = int(((ps["beatsync (Full)"] > SLIP_MS) & (ps[b] <= SLIP_MS)).sum())
        p_exact = float(binomtest(a_ok_b_slip, a_ok_b_slip + a_slip_b_ok, 0.5).pvalue) if a_ok_b_slip + a_slip_b_ok else float("nan")
        pooled["beatsync_vs"][b] = {"discordant": [a_ok_b_slip, a_slip_b_ok], "exact_mcnemar_two_sided_p": p_exact}
    out["pooled_sinus_rhythm"] = pooled
    return out


if __name__ == "__main__":
    hw = pd.read_csv(RES_HW / "e2_wesad_15raw_hardware.csv")
    e4 = e4_stream_endtimes(hw["sid"].tolist())
    e4.to_csv(RES_HW / "e2b_e4_stream_endtimes.csv", index=False)
    print(e4.to_string(index=False))
    print(f"max |BVP-ACC end| = {e4['bvp_minus_acc_end_s'].abs().max():.3f} s")

    dec = end_error_decomposition(hw)
    dec = dec.merge(e4[["sid", "bvp_minus_acc_end_s"]], on="sid", how="left")
    dec.to_csv(RES_HW / "e2b_end_error_decomposition.csv", index=False)
    print("\n" + dec.to_string(index=False))
    test = dec[dec["split"] == "test"]
    print(f"n={len(dec)} | Local-TV end LOSO median={dec['v02_loso_end_abs_err_ms'].median():.1f} ms "
          f"(test n={len(test)}: {test['v02_loso_end_abs_err_ms'].median():.1f} ms) | "
          f"affine median={dec['v01_loso_end_abs_err_ms'].median():.1f} ms")

    cl = clinical_beat_scale()
    (RES_CL / "e6c_beat_scale_errors.json").write_text(json.dumps(cl, indent=2), encoding="utf-8")
    print(json.dumps(cl["pooled_sinus_rhythm"], indent=1))
