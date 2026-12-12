# beatsync

**Dual-scale cardiac event cross-correlation and cycle-slip-resilient clock synchronization for asynchronous multi-device wearables.**

`beatsync` (v0.2.3) recovers large startup clock offsets (search range +/-30 minutes; real WESAD offsets of 15-24 minutes and real GalaxyPPG offsets up to 8.7 minutes recovered), linear or slowly time-varying oscillator crystal drift, and clock jumps between independent chest electrocardiography (ECG) and peripheral photoplethysmography (PPG) devices without requiring shared hardware master clocks, synchronization taps, or motion-rich intervals.

> **Identifiability Note**: From asynchronous cardiac events alone, the recovered startup intercept lumps unknown hardware pipeline delay and physiological pulse arrival time (PAT) into a single constant (`a_est = delta_0 - d_hw - tau_PAT + tau_0`). Drift rate (`b`), relative alignment, and time-varying drift trajectory are identifiable without external calibration while PAT + device delay remain stable; absolute alignment requires a one-time per-device calibration of the combined delay. On raw 89-120 min WESAD sessions (`n = 15`), calibrated local-tracking error is `32.6 ms` at the official start marker and `223 ms` against independent end-of-session wrist-ACC double-taps (`n = 9`). On raw 62-72 min GalaxyPPG sessions (`n = 23`), calibrated local-tracking error against independent chest-wrist ACC cross-correlation is `26.4 ms` (`100% < 100 ms`) on 25-Hz Samsung Galaxy Watch 5 and `25.7 ms` (`91.3% < 100 ms`) on Empatica E4 (`24.6 ms` zero-shot using WESAD's E4 calibration constant).

## Core Methodology

1. **Stage 1 — Cardiac Event Extraction & Dual-Scale Gaussian Impulse Encoding (`events.py`)**
   Zero-phase Butterworth bandpass filtering (`5-25 Hz` ECG, `0.7-3.5 Hz` PPG), configurable PPG fiducial detection (`systolic`, `max_slope`, `foot`), non-interpolating short-IBI artifact suppression (`< 0.50 * median_IBI`), and projection onto uniform 64 Hz impulse grids convolved with both a drift-tolerant wide Gaussian kernel (`sigma_w = 120 ms`) and a sub-sample narrow kernel (`sigma_n = 35 ms`).
2. **Stage 2 — Coarse Global FFT Lock & Sub-Period Multi-Peak Rescue (`xcorr.py`, `trajectory.py`)**
   Overlap-normalized power-of-two real FFT cross-correlation locks global startup offset `delta_0`, followed by PAT-compensated (`tau_0 = 0.25 s`) sliding windows extracting top-K parabolic sub-sample peaks. When wrist motion induces integer-period cycle slips (`+/- 1 IBI`), cross-half anchor consensus scoring and secondary-peak rescue recover the true physiological trajectory.
3. **Stage 3 — Affine Theil-Sen or Local Time-Varying Robust Trajectory & Jump Segmentation (`trajectory.py`, `segments.py`)**
   - `trajectory_mode="affine"` (default for stationary 10-30 min windows): Iterative-MAD Theil-Sen drift fitting with physical oscillator bounds (`+/- 1000 ppm`) and percentile bootstrap 95% CIs.
   - `trajectory_mode="local_robust"` (v0.2.0+, recommended for multi-hour recordings with non-stationary relative drift): Overlapping local robust block estimation (`900 s` blocks, `300 s` step) with local iterative-MAD Theil-Sen regression (`|t - t_q| <= B = 480 s`).
   - Automatic forward/backward clock-jump segmentation (`synchronize_segmented_streams`).

## Multi-Cohort Validation Highlights (v0.2.3, Frozen Parameters)

- **WESAD Held-Out Test (50 cubic-spline-warped segments, 10 unseen subjects, +/-90 s, +/-400 ppm)**: `beatsync (Local-TV)` achieves `8.92 ms` median injection-recovery error (`96.0% < 100 ms`, `P95 = 16.5 ms`, `13.2 ppm` drift error; subject-level one-sided Wilcoxon `p_Holm = 0.0098` vs. all six baselines), and `beatsync (Affine)` achieves `11.05 ms` (`96.0% < 100 ms`, `14.1 ppm`, `p_Holm = 0.0088`). This is consistency against each method's own native-stream estimate, not absolute accuracy. Six baselines range from `20.4 ms` (event RANSAC) and `27.8 ms` (nearest-beat OLS) to `50.4 s` (motion-only).
- **WESAD 15 Unsynchronized Raw Hardware Sessions (89-120 min)**: Trimming 180 s from both ends of the raw ECG while retaining the full BVP for global locking (no ACC signals or tap times enter the cardiac fit), `local_robust` tracks 0.21-3.36 s of non-linear relative-timebase wander, cutting LOSO calibrated error at the official start marker **9.2x** vs. global affine (`32.6 ms` vs. `298.9 ms`; `28.9 ms` with development-only calibration). Against a direct 300-s start-to-end ECG-BVP lag check sharing Stage-1/2 primitives without Stage-3 regression, median disagreement is `45.8 ms` (`11.6x` below affine's `530.8 ms`; 13/15 within 66 ms, S5/S10 off by about one beat). Against independent end-of-session wrist-ACC double-taps (valid in 9/15 sessions; S13 excluded because its E4 stream ends ~25 s before its tap), LOSO error is `223 ms` (`170 ms` on 6 test sessions; `350 ms` affine): `<= 83 ms` in 4/9 sessions and `223-416 ms` in five (S3, S6-S9) where the fitted shift differs from the tap-based shift by `0.28-0.38 s` (changes in combined PAT + device delay could contribute).
- **GalaxyPPG 23 Unsynchronized Raw Consumer-Smartwatch & Wristband Sessions (62-72 min, Second Raw Hardware Cohort, Zero Re-Tuning)**: Evaluated against independent non-cardiac chest-wrist ACC envelope cross-correlation (`r = 0.91-0.99`, median `0.969` GW5 / `0.955` E4) using Polar H10's internal nanosecond clock (`sensorTimestamp`) with hidden cold-start offsets up to `524.9 s`:
  - *Polar H10 (130 Hz) + Samsung Galaxy Watch 5 (25 Hz, 40-ms interval, `n = 23`, `P02-P24`)*: `beatsync (Local-TV)` achieves `26.4 ms` [7.5, 47.3] LOSO error (`P90 = 57.3 ms`, `max = 96.7 ms`, `100.0% < 100 ms`, `0/23 > 300 ms`), following a silent `-3.0 s` mid-session smartwatch clock step in `P15` (`130 / 20 ms` before / after the step against segment-wise ACC references, whereas event-based affine fits are `2.65-3.08 s` off after it; `benchmarks/e9b_p15_clock_step_segments.py`) and outperforming Šedys et al. (`3160.8 ms`, `p_Holm = 1.1e-6`), IBI-XCorr (`329.8 ms`, `p_Holm = 2.8e-5`), and HR-DTW (`19.4 s`, `p_Holm = 1.1e-6`).
  - *Polar H10 (130 Hz) + Empatica E4 (64 Hz, `n = 23`)*: `beatsync (Local-TV)` achieves `25.7 ms` [15.5, 32.5] (`91.3% < 100 ms`, `0/23 > 300 ms` vs. `4/23` beat-scale cycle slips of `457-727 ms` for Event RANSAC and NB-OLS; `p_Holm = 0.016` vs. NB-OLS). Applying WESAD's E4 calibration constant (`1.377 s` from WESAD `S2-S6`, a different laboratory and chest ECG device) zero-shot to all 23 GalaxyPPG sessions yields `24.6 ms` [13.5, 47.0] (`91.3% < 100 ms`), confirming cross-lab portability of per-device delay calibration.
- **Clinical & Arrhythmia Cohorts (Zero Re-Tuning, shared-clock truth)**: PhysioNet BIDMC (`n=15`, fingertip PPG) `35.4 ms` LOSO (`86.7% < 100 ms`); PhysioNet MIMIC PERform AF (`n=19` AF / `n=17` Non-AF) `28.7 ms` (`94.7% < 100 ms`) and `29.3 ms` (`76.5% < 100 ms`). Event RANSAC is close on clean/AF segments (`36.1 / 26.9 / 49.6 ms`) but exhibits more beat-scale errors (`>300 ms`) on BIDMC and MIMIC Non-AF (`8/32` vs. `1/32` for `beatsync`).
- **Ambulatory Motion (PPG-DaLiA, `n=15`) & Simulated Cadence Gating (`benchmarks/`)**: `100%` sitting, `93.3%` driving, `80.0%` cycling, `71.4-73.3%` walking/stairs. Under simulated 1.85-2.15 Hz gait cadence (`SNR <= 0 dB`), PPG-only false locks reach `60.0-72.5%`; in the benchmark simulation (`benchmarks/run_e5_e6_external_cohorts.py`), a spectral gate supplied with the known injected cadence rejects all `40/40` windows per condition at `0, -5, -10 dB` (retaining `39/40` at `+10 dB` and `27/40` at `+5 dB`).

## Installation

```bash
pip install beatsync
```

For local development with test and plotting extras:

```bash
pip install -e .[dev]
pytest -v
```

## Five-Minute Quickstart (Real Bundled WESAD Data)

```python
from beatsync import (
    SyncConfig,
    evaluate_alignment_accuracy,
    inject_waveform_distortion,
    load_wesad_waveform_slice,
    synchronize_clocks,
)

sl = load_wesad_waveform_slice()
cfg = SyncConfig(ptt_prior_s=0.250)
native = synchronize_clocks(
    ecg=sl["ecg"],
    ppg=sl["bvp"],
    fs_ecg_hz=sl["fs_ecg_hz"],
    fs_ppg_hz=sl["fs_bvp_hz"],
    config=cfg,
)

ecg_in, ppg_dist, t_eval = inject_waveform_distortion(
    sl["ecg"], sl["bvp"], sl["fs_ecg_hz"], sl["fs_bvp_hz"],
    offset_s=-48.5, drift_ppm=240.0,
)
result = synchronize_clocks(
    ecg=ecg_in,
    ppg=ppg_dist,
    fs_ecg_hz=sl["fs_ecg_hz"],
    fs_ppg_hz=sl["fs_bvp_hz"],
    config=cfg,
)
print(result.summary())
print(evaluate_alignment_accuracy(result, t_eval, -48.5, 240.0, baseline_result=native))
```

## Command-Line Interface

```bash
beatsync demo --offset -48.5 --drift-ppm 240
beatsync benchmark
beatsync equiv
beatsync sync --ecg chest.csv --ppg wrist.csv --fs-ecg 250 --fs-ppg 64 --out-json sync.json
```

## Cross-Package Numerical Verification

`beatsync.verify_scipy_equivalence()` verifies:
- `fft_xcorr` agrees with `scipy.signal.correlate(..., method="direct")` within `< 1e-12` while achieving `> 100x` speedup on multi-minute recordings.
- `fit_theil_sen_drift` matches `scipy.stats.theilslopes` within `< 1e-14`.
- `bandpass_zero_phase` matches `scipy.signal.butter` + `filtfilt` identically (`< 1e-12`).

## Reproducing the Paper

`benchmarks/` contains every script behind the revised IEEE Sensors Letters manuscript (development-split freezing, six baselines and ablations, raw WESAD start/end audit, raw GalaxyPPG Polar H10 + Galaxy Watch 5 / E4 validation, BIDMC, MIMIC PERform AF, PPG-DaLiA, non-ideal clock tests, figures), together with the result tables and figures used in the paper. Datasets are not redistributed; see `benchmarks/README.md` for sources, the expected data layout and the run order.

**Sub-sample refinement.** The paper's Stage 1 uses parabolic sub-sample peak refinement: all paper benchmarks call `detect_cardiac_events(..., refine_subsample=True)`. The library default is `refine_subsample=False` (kept for backward compatibility; the `d2`/`d3` raw-WESAD diagnostics use it), so pass `refine_subsample=True` explicitly to reproduce the reported accuracy.

## Documentation & Contributing

Full tutorials and API documentation are maintained in `docs/` (`mkdocs.yml`). See `CONTRIBUTING.md` for developer setup and test verification instructions.

## Citation

If you use `beatsync` in academic work, please cite `CITATION.cff` and the accompanying dataset attributions (WESAD: Schmidt et al., 2018, doi:10.1145/3242969.3242985; GalaxyPPG: Park et al., 2025, doi:10.1038/s41597-025-05152-z).
