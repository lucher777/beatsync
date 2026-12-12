"""Generate publication-grade vector PDF + 600 DPI PNG figures for the revised
IEEE Sensors Letters manuscript (beatsync v0.2.3).
"""
from __future__ import annotations

import shutil
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = Path(__file__).resolve().parent
RES_DIR = EXP_DIR / "results"
OUT_EXP = EXP_DIR / "figures"
OUT_PACK = Path(os.environ["BEATSYNC_PAPER_FIGS"]) if os.environ.get("BEATSYNC_PAPER_FIGS") else None
OUT_EXP.mkdir(parents=True, exist_ok=True)
if OUT_PACK is not None:
    OUT_PACK.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.2,
        "ytick.labelsize": 7.2,
        "legend.fontsize": 6.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 600,
    }
)

BLUE = "#0072B2"
VERMILION = "#D55E00"
TEAL = "#009E73"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
SLATE = "#3B424D"
GRAY = "#7F8792"


def _save_both(fig: plt.Figure, stem: str) -> None:
    for ext in ("pdf", "png"):
        p1 = OUT_EXP / f"{stem}.{ext}"
        fig.savefig(p1, dpi=600, bbox_inches="tight", pad_inches=0.05)
        if OUT_PACK is not None:
            shutil.copy2(p1, OUT_PACK / f"{stem}.{ext}")


def build_graphical_abstract() -> None:
    """Native-scale (3.70 x 2.30 in) Graphical Abstract with generous padding and crisp arrows."""
    fig, ax = plt.subplots(figsize=(3.70, 2.30), dpi=600)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str, fs_t: float = 7.0, fs_s: float = 6.1) -> None:
        patch = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.010,rounding_size=0.025",
            facecolor=fc, edgecolor=ec, linewidth=1.1,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fs_t, fontweight="bold", color="#111111")
        ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=fs_s, color="#222222")

    def arr(x0: float, y0: float, x1: float, y1: float) -> None:
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32", lw=1.05, color="#222222", shrinkA=1, shrinkB=1),
        )

    # Four cleanly spaced rows (h=0.175, clear 0.085 vertical gaps for shafted arrows)
    box(0.02, 0.81, 0.45, 0.175, "Chest ECG (Ref)", "5\u201325 Hz, R-peaks", "#FFFFFF", SLATE, fs_t=6.9, fs_s=5.9)
    box(0.53, 0.81, 0.45, 0.175, "Wrist/Finger PPG", "0.7\u20133.5 Hz, IBI prune", "#FFFFFF", SLATE, fs_t=6.9, fs_s=5.9)
    arr(0.245, 0.795, 0.36, 0.735)
    arr(0.755, 0.795, 0.64, 0.735)

    box(
        0.02, 0.545, 0.96, 0.175,
        "Stage 1: Dual-Scale Gaussian Impulses",
        r"Wide ($\sigma_w = 120$ ms) coarse  |  Narrow ($\sigma_n = 35$ ms) fine",
        "#EDF5FB", BLUE, fs_t=6.9, fs_s=6.0,
    )
    arr(0.50, 0.530, 0.50, 0.470)

    box(
        0.02, 0.28, 0.96, 0.175,
        "Stage 2: FFT Coarse Lock & Multi-Peak",
        r"Overlap-norm FFT + top-$K$ parabolic ($\tau_{\mathrm{PAT}}=0.25$ s)",
        "#EDF5FB", BLUE, fs_t=6.9, fs_s=5.9,
    )
    arr(0.50, 0.265, 0.50, 0.205)

    box(
        0.02, 0.015, 0.96, 0.175,
        "Stage 3: Slip Rescue & Time-Varying Drift",
        r"Sub-period consensus + local MAD Theil" + "\u2013" + r"Sen $\hat{\delta}(t)$",
        "#EBF7F2", TEAL, fs_t=6.9, fs_s=6.0,
    )

    _save_both(fig, "GA_beatsync")
    plt.close(fig)


def build_fig1_identifiability_sensitivity() -> None:
    """Single-column 2-panel Figure 1: (a) Cross-cohort uncalibrated device lag vs LOSO calibration, (b) sigma_w x sigma_n heatmap."""
    df_hw = pd.read_csv(RES_DIR / "e1_e2_e3_wesad" / "e2_wesad_15raw_hardware.csv")
    df_g = pd.read_csv(RES_DIR / "e9_galaxyppg" / "e9_galaxyppg_23subj_detail.csv")
    df_b = pd.read_csv(RES_DIR / "e5_e6_external" / "e6a_bidmc_detail.csv")
    df_m = pd.read_csv(RES_DIR / "e5_e6_external" / "e6b_mimic_af_detail.csv")
    df_k = pd.read_csv(RES_DIR / "dev_freeze" / "dev_kernel_grid.csv")

    fig = plt.figure(figsize=(3.68, 2.18), dpi=600)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1.12], wspace=0.40)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.text(-0.23, 1.05, "a", transform=ax1.transAxes, fontsize=9.5, fontweight="bold", va="bottom")

    ge_bs = df_g[(df_g["pair"] == "Polar_E4") & (df_g["method"] == "beatsync (Local-TV)")]
    gw_bs = df_g[(df_g["pair"] == "Polar_GW5") & (df_g["method"] == "beatsync (Local-TV)")]
    b_bs = df_b[df_b["method"] == "beatsync (Full)"]
    ma_bs = df_m[(df_m["group"] == "MIMIC_AF") & (df_m["method"] == "beatsync (Full)")]
    mn_bs = df_m[(df_m["group"] == "MIMIC_NonAF") & (df_m["method"] == "beatsync (Full)")]

    cohorts = [
        ("W-E4\n(15)", np.abs(df_hw["v02_residual_vs_tap_s"].to_numpy()) * 1000.0, df_hw["v02_loso_abs_err_ms"].to_numpy()),
        ("G-E4\n(23)", ge_bs["uncal_abs_err_ms"].to_numpy(), ge_bs["loso_err_ms"].to_numpy()),
        ("GW5\n(23)", gw_bs["uncal_abs_err_ms"].to_numpy(), gw_bs["loso_err_ms"].to_numpy()),
        ("BIDMC\n(15)", b_bs["uncal_abs_err_ms"].to_numpy(), b_bs["loso_abs_err_ms"].to_numpy()),
        ("M-AF\n(19)", ma_bs["uncal_abs_err_ms"].to_numpy(), ma_bs["loso_abs_err_ms"].to_numpy()),
        ("NonAF\n(17)", mn_bs["uncal_abs_err_ms"].to_numpy(), mn_bs["loso_abs_err_ms"].to_numpy()),
    ]
    rng_jit = np.random.default_rng(42)
    for idx, (lbl, u_vals, c_vals) in enumerate(cohorts):
        u_clip = np.maximum(u_vals, 2.5)
        c_clip = np.maximum(c_vals, 2.5)
        ju = rng_jit.uniform(-0.05, 0.05, size=u_clip.size)
        jc = rng_jit.uniform(-0.05, 0.05, size=c_clip.size)
        ax1.scatter(idx - 0.16 + ju, u_clip, s=8, color=VERMILION, alpha=0.62, edgecolor="none", zorder=3,
                    label="Uncal." if idx == 0 else None)
        ax1.scatter(idx + 0.16 + jc, c_clip, s=8, color=BLUE, alpha=0.68, edgecolor="none", zorder=4,
                    label="LOSO cal." if idx == 0 else None)
        mu, mc = float(np.median(u_vals)), float(np.median(c_vals))
        ax1.plot([idx - 0.30, idx - 0.03], [mu, mu], color="#111111", lw=1.5, zorder=5)
        ax1.plot([idx + 0.03, idx + 0.30], [mc, mc], color="#111111", lw=1.5, zorder=5)
    ax1.axhline(100.0, color="#666666", ls=":", lw=0.85)
    ax1.set_yscale("log")
    ax1.set_ylim(1.5, 11000.0)
    ax1.set_xlim(-0.52, len(cohorts) - 0.48)
    ax1.set_xticks(range(len(cohorts)))
    ax1.set_xticklabels([c[0] for c in cohorts], fontsize=4.7)
    ax1.set_yticks([10, 100, 1000])
    ax1.set_yticklabels([r"$10^1$", r"$10^2$", r"$10^3$"])
    ax1.set_ylabel("Abs. Error vs. Truth (ms, log)")
    ax1.grid(True, axis="y", which="major", color="#EAEAEA", lw=0.6)
    ax1.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.03, 1.03), ncol=2,
               fontsize=5.2, handletextpad=0.12, columnspacing=0.45, borderaxespad=0.1)

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.text(-0.22, 1.05, "b", transform=ax2.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
    sw_vals = sorted(df_k["sigma_w_ms"].unique())
    sn_vals = sorted(df_k["sigma_n_ms"].unique())
    mat = np.full((len(sw_vals), len(sn_vals)), np.nan)
    for _, r in df_k.iterrows():
        mat[sw_vals.index(int(r["sigma_w_ms"])), sn_vals.index(int(r["sigma_n_ms"]))] = float(r["median_err_ms"])
    im = ax2.imshow(mat, origin="lower", aspect="auto", cmap="viridis_r", vmin=11.0, vmax=26.0)
    for i in range(len(sw_vals)):
        for j in range(len(sn_vals)):
            if np.isfinite(mat[i, j]):
                txt_col = "white" if mat[i, j] > 17.5 else "#111111"
                ax2.text(j, i, f"{mat[i, j]:.1f}", ha="center", va="center", fontsize=5.0, color=txt_col,
                         fontweight="bold" if (sw_vals[i] == 120 and sn_vals[j] == 35) else "normal")
            else:
                ax2.text(j, i, "\u2014", ha="center", va="center", fontsize=6.4, color="#555555")
    rect = patches.Rectangle((sn_vals.index(35) - 0.48, sw_vals.index(120) - 0.48), 0.96, 0.96, fill=False, edgecolor=VERMILION, lw=1.6)
    ax2.add_patch(rect)
    ax2.set_xticks(range(len(sn_vals)))
    ax2.set_xticklabels([str(v) for v in sn_vals])
    ax2.set_yticks(range(len(sw_vals)))
    ax2.set_yticklabels([str(v) for v in sw_vals])
    ax2.set_xlabel(r"Fine $\sigma_n$ (ms)")
    ax2.set_ylabel(r"Coarse $\sigma_w$ (ms)")
    ax2.spines["top"].set_visible(True)
    ax2.spines["right"].set_visible(True)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.055, pad=0.04)
    cbar.ax.tick_params(labelsize=6.0)
    cbar.set_label("Med. err (ms)", fontsize=6.4)

    _save_both(fig, "Fig1_identifiability_sensitivity")
    plt.close(fig)


def build_fig2_multicohort_hardware() -> None:
    """Full-width 3-panel Figure 2 — zero overlaps, balanced margins, clean typography."""
    df_det = pd.read_csv(RES_DIR / "e1_e2_e3_wesad" / "e1_e8_wesad_75seg_detail.csv")
    df_hw = pd.read_csv(RES_DIR / "e1_e2_e3_wesad" / "e2_wesad_15raw_hardware.csv")
    df_act = pd.read_csv(RES_DIR / "e5_e6_external" / "e5a_ppg_dalia_activity_summary.csv")
    df_e5b = pd.read_csv(RES_DIR / "e5_e6_external" / "e5b_motion_cadence_stress.csv")

    fig = plt.figure(figsize=(7.25, 2.68), dpi=600)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.06, 1.08], wspace=0.38)

    # Panel a: Held-out WESAD Test-50 Error ECDF (legend placed cleanly in open bottom-right x > 2e3)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.text(-0.18, 1.04, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    sub_t = df_det[df_det["split"] == "test"]
    curves = [
        ("beatsync (Local-TV)", "beatsync (TV)", BLUE, "-", 2.0),
        ("beatsync (Affine)", "beatsync (Aff.)", SKY, "-", 1.35),
        ("Single-Scale Fine (35 ms)", "Fine-only", TEAL, "--", 1.15),
        ("Single-Scale Coarse (120 ms)", "Coarse-only", TEAL, "-.", 1.15),
        ("Event-Set RANSAC", "RANSAC", GRAY, "--", 1.2),
        ("Coarse + Nearest-Beat OLS", "NB-OLS", "#000000", "-.", 1.0),
        ("IBI-XCorr + Theil-Sen", "IBI-XCorr", ORANGE, "-", 1.15),
        ("Sedys et al. (2026)", "\u0160edys [9]", VERMILION, "-", 1.2),
        ("HR-DTW + Affine", "HR-DTW", PURPLE, ":", 1.2),
    ]
    for m_key, label, col, ls, lw in curves:
        vals = np.sort(sub_t[sub_t["method"] == m_key]["median_err_s"].to_numpy() * 1000.0)
        y = np.arange(1, vals.size + 1) / vals.size * 100.0
        ax_a.step(np.clip(vals, 1.0, 3e5), y, where="post", color=col, ls=ls, lw=lw, label=label)
    ax_a.axvline(100.0, color="#666666", ls=":", lw=0.9)
    ax_a.text(100.0, 106.5, "100 ms", ha="center", va="bottom", fontsize=5.6, color="#555555", clip_on=False)
    ax_a.set_xscale("log")
    ax_a.set_xlim(2.5, 4e5)
    ax_a.set_ylim(0.0, 105.0)
    ax_a.set_xticks([10, 100, 1000, 10000, 100000])
    ax_a.set_xticklabels([r"$10^1$", r"$10^2$", r"$10^3$", r"$10^4$", r"$10^5$"])
    ax_a.set_xlabel("Injection-Recovery Error (ms, log)")
    ax_a.set_ylabel("Cumulative Segments (%)")
    ax_a.grid(True, which="major", color="#EAEAEA", lw=0.6)
    ax_a.legend(
        frameon=True, facecolor="white", edgecolor="#E2E5E9", framealpha=0.96,
        loc="lower right", bbox_to_anchor=(0.99, 0.02),
        fontsize=5.2, handlelength=1.20, labelspacing=0.14, borderpad=0.24,
    )

    # Panel b: 15 raw WESAD hardware 3-way audit (Affine start, Local-TV start, Local-TV vs raw ECG-BVP end, Local-TV vs ACC end)
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.22, 1.04, "b", transform=ax_b.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    v01 = np.maximum(df_hw["v01_loso_abs_err_ms"].to_numpy(), 2.5)
    v02 = np.maximum(df_hw["v02_loso_abs_err_ms"].to_numpy(), 2.5)
    v02c = np.maximum(df_hw["v02_vs_raw_cardiac_err_ms"].to_numpy(dtype=float), 2.5)
    v02e = np.maximum(df_hw["v02_loso_end_abs_err_ms"].to_numpy(dtype=float), 2.5)
    has_end = np.isfinite(df_hw["v02_loso_end_abs_err_ms"].to_numpy(dtype=float))
    is_test = (df_hw["split"] == "test").to_numpy()
    xs = (0.0, 1.0, 2.0, 3.0)
    for i in range(len(v01)):
        col_line = BLUE if is_test[i] else "#99A3AD"
        ax_b.plot([xs[0], xs[1]], [v01[i], v02[i]], "-", color=col_line, lw=0.75, alpha=0.50 if is_test[i] else 0.35, zorder=2)
    cols_pts = [
        (xs[0], v01, None, BLUE),
        (xs[1], v02, None, BLUE),
        (xs[2], v02c, None, BLUE),
        (xs[3], v02e, has_end, BLUE),
    ]
    for xx, vv, msk, tcol in cols_pts:
        m_dev = ~is_test if msk is None else (~is_test & msk)
        m_tst = is_test if msk is None else (is_test & msk)
        ax_b.scatter(np.full(np.sum(m_dev), xx), vv[m_dev], s=14, color="#8D99AE", edgecolor="white", lw=0.35, zorder=3,
                     label="Dev (S2-S6)" if xx == xs[0] else None)
        ax_b.scatter(np.full(np.sum(m_tst), xx), vv[m_tst], s=19, color=tcol, edgecolor="white", lw=0.35, zorder=4,
                     label=("Test (S7-S17)" if xx == xs[1] else None))
    meds = (
        float(np.median(df_hw["v01_loso_abs_err_ms"])),
        float(np.median(df_hw["v02_loso_abs_err_ms"])),
        float(np.median(df_hw["v02_vs_raw_cardiac_err_ms"])),
        float(np.nanmedian(df_hw["v02_loso_end_abs_err_ms"].to_numpy(dtype=float))),
    )
    for xx, mm in zip(xs, meds):
        ax_b.plot([xx - 0.18, xx + 0.18], [mm, mm], color="#111111", lw=1.9, zorder=5)
        ax_b.text(xx, 11000.0, f"{mm:.0f}" if mm >= 100 else f"{mm:.1f}", ha="center", va="center",
                  fontsize=5.8, fontweight="bold", color="#111111")
    ax_b.text(1.5, 27000.0, "Median (ms)", ha="center", va="center", fontsize=5.4, color="#444444")
    ax_b.axhline(100.0, color="#666666", ls=":", lw=0.9)
    ax_b.set_yscale("log")
    ax_b.set_ylim(1.5, 2.2e5)
    ax_b.set_xlim(-0.45, 3.45)
    ax_b.set_xticks(list(xs))
    ax_b.set_xticklabels(["Aff.\nstart", "TV\nstart", "TV vs.\nECG-BVP", "TV vs.\nACC end"], fontsize=5.8)
    ax_b.set_ylabel("Abs. Error (ms, log)")
    ax_b.grid(True, axis="y", which="major", color="#EAEAEA", lw=0.6)
    ax_b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
                fontsize=5.2, handletextpad=0.15, columnspacing=0.55, borderaxespad=0.1)
    # Panel c: Gait cadence false-lock vs ACC gating + PPG-DaLiA inset (all text strictly in open top/bottom zones)
    ax_c = fig.add_subplot(gs[0, 2])
    ax_c.text(-0.20, 1.04, "c", transform=ax_c.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    sub_cad = df_e5b[df_e5b["test_type"] == "gait_cadence_1.85_2.15Hz"].copy()
    snrs = [10, 5, 0, -5, -10]
    fl_raw = sub_cad["false_lock_pct"].to_numpy()
    fl_acc = sub_cad["acc_gated_false_lock_pct"].to_numpy()
    ax_c.plot(snrs, fl_raw, "o-", color=VERMILION, lw=1.6, ms=4.0, label="PPG-only")
    ax_c.plot(snrs, fl_acc, "s-", color=TEAL, lw=1.6, ms=4.0, label="Known gate")
    ax_c.fill_between(snrs, fl_acc, fl_raw, color=VERMILION, alpha=0.10)
    ax_c.invert_xaxis()
    ax_c.set_xlim(11.5, -11.5)
    ax_c.set_xticks(snrs)
    ax_c.set_xticklabels(["0" if s == 0 else f"{s:+d}" for s in snrs])
    ax_c.set_ylim(-6.0, 112.0)
    ax_c.set_yticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel("Injected Cadence SNR (dB)")
    ax_c.set_ylabel("False Locks per Input Window (%)")
    ax_c.grid(True, color="#EAEAEA", lw=0.6)
    ax_c.annotate(
        "All rejected\nat SNR \u2264 0 dB",
        xy=(-5.0, 2.0), xytext=(-4.5, 34.0),
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.85),
        ha="center", va="center", fontsize=6.0, fontweight="bold", color=TEAL,
    )
    sit_r = float(df_act[df_act["activity"] == "Sitting"]["rate_100ms_pct"].iloc[0])
    drv_r = float(df_act[df_act["activity"] == "Driving"]["rate_100ms_pct"].iloc[0])
    cyc_r = float(df_act[df_act["activity"] == "Cycling"]["rate_100ms_pct"].iloc[0])
    wlk_r = float(df_act[df_act["activity"] == "Walking"]["rate_100ms_pct"].iloc[0])
    ax_c.text(
        0.02, 0.97,
        f"DaLiA (<100 ms):\nSit {sit_r:.0f}% | Drv {drv_r:.0f}%\nCyc {cyc_r:.0f}% | Wlk {wlk_r:.0f}%",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=5.2,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#F6F8FA", edgecolor="#D0D7DE", lw=0.6),
    )
    ax_c.legend(frameon=False, loc="upper right", bbox_to_anchor=(1.03, 1.01), fontsize=5.3, handlelength=1.5, handletextpad=0.45, labelspacing=0.18)

    _save_both(fig, "Fig2_multicohort_hardware")
    plt.close(fig)


if __name__ == "__main__":
    build_graphical_abstract()
    build_fig1_identifiability_sensitivity()
    build_fig2_multicohort_hardware()
    print("ALL 3 POLISHED FIGURES REGENERATED")
