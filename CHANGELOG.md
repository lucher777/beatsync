# Changelog

All notable changes to `beatsync` are documented in this file.

## [0.2.3] - 2026-12-12

Reproducibility and reporting corrections. The core `beatsync` algorithm, its frozen parameters (`frozen_config.json`) and all previously released result tables are unchanged.

### Added
- `benchmarks/e9b_p15_clock_step_segments.py` and `results/e9_galaxyppg/e9b_p15_clock_step_segments.csv`: scores the silent `-3.0 s` Galaxy Watch 5 clock step in GalaxyPPG `P15` separately before (0-2000 s) and after (2500 s-end) the step against segment-wise chest-wrist ACC references. Local-TV: `130.0 ms` before / `19.9 ms` after; event-based affine fits: `84-137 ms` before / `2.65-3.08 s` after; Šedys et al., IBI-XCorr and HR-DTW: `> 330 s` on both segments. This replaces the earlier single-point summary (`47.3 ms` vs. `2.68-3.08 s` for "every affine method").
- `results/dev_freeze/dev_fiducial_raw_hw.csv`: PPG fiducial comparison on S2-S6 raw hardware (`B = 480 s`): systolic `34.2 ms`, maximum upslope `71.3 ms`, tangent foot `70.0 ms` LOSO median.

### Changed
- `dev_freeze_and_ablate.py`: the Local-TV bandwidth is now chosen by an explicit dev-only rule (`select_bandwidth`: smallest cross-subject span among bandwidths within 2 ms of the best dev LOSO median), which reproduces the frozen `480 s`; the previous median-first sort would have written `600 s`. Raw-hardware scans are factored into `scan_dev_raw_hardware()` (bandwidth table unchanged byte for byte) and can be rerun with `--raw-hw-only`.
- Documentation: raw WESAD session length corrected to 89-120 min; clinical beat-scale comparison described as BIDMC + MIMIC Non-AF (BIDMC carries no rhythm labels); `docs/api.md` now states the actual `refine_subsample=False` defaults, and `README.md` notes that paper benchmarks pass `refine_subsample=True`.

## [0.2.2] - 2026-12-08

Second raw asynchronous wearable hardware cohort validation (GalaxyPPG) and manuscript figure updates. The core `beatsync` synchronization algorithm and its frozen default parameters are unchanged from `0.2.0`.

### Added
- **GalaxyPPG raw asynchronous hardware benchmark (`benchmarks/run_e9_galaxyppg.py`, `benchmarks/results/e9_galaxyppg/`)**: evaluates frozen WESAD development-split parameters without re-tuning across `n = 23` paired 62-72 min multi-device sessions (`P02-P24`, Park et al., *Sci. Data* 2025) against independent non-cardiac chest-wrist ACC cross-correlation:
  - *Polar H10 (130 Hz) + Samsung Galaxy Watch 5 (25 Hz)*: `beatsync (Local-TV)` achieves `26.4 ms` [7.5, 47.3] LOSO error (`P90 = 57.3 ms`, `max = 96.7 ms`, `100.0% < 100 ms`, `0/23 > 300 ms`), tracking a silent `-3.0 s` mid-session watch clock step in `P15` (`47.3 ms` vs. `2.68-3.08 s` for affine methods) and outperforming Šedys et al. (`3160.8 ms`, `p_Holm = 1.1e-6`), IBI-XCorr (`329.8 ms`, `p_Holm = 2.8e-5`), and HR-DTW (`19.4 s`, `p_Holm = 1.1e-6`).
  - *Polar H10 (130 Hz) + Empatica E4 (64 Hz)*: `beatsync (Local-TV)` achieves `25.7 ms` [15.5, 32.5] (`91.3% < 100 ms`, `0/23 > 300 ms` vs. `4/23` beat-scale errors `457-727 ms` for Event RANSAC and NB-OLS; `p_Holm = 0.016` vs. NB-OLS).
  - *Cross-lab zero-shot E4 calibration transfer*: applying the WESAD `S2-S6` E4 delay constant (`1.377 s`) directly to all 23 GalaxyPPG Polar-E4 sessions yields `24.6 ms` [13.5, 47.0] (`91.3% < 100 ms`, `P90 = 81.8 ms`).

### Changed
- **Manuscript figures (`benchmarks/figures/`, `benchmarks/make_revision_figures.py`)**: expanded Fig. 1a to 6 cohorts / 89 subjects / 112 sensor-pair sessions (adding GalaxyPPG E4 and Galaxy Watch 5 groups), updated Fig. 1b/2/GA typography, and added GalaxyPPG documentation to `README.md` and `benchmarks/README.md`.

## [0.2.1] - 2026-12-07

Evaluation, baseline bug-fix, and documentation updates accompanying the revised IEEE Sensors Letters manuscript. The core `beatsync` synchronization algorithm and its defaults are unchanged from 0.2.0.

### Added
- **`benchmarks/`**: all evaluation scripts of the revised manuscript, with result tables (`benchmarks/results/`) and figures (`benchmarks/figures/`). Datasets are read from `$BEATSYNC_DATA` (default `benchmarks/data/`, git-ignored); see `benchmarks/README.md`.

### Fixed
- **PAT sign-convention bug in `fit_ibi_ols_baseline` (`segments.py`)**: shifted PPG event times and paired residuals previously applied `ptt_prior_s` with the opposite sign (a 500 ms offset relative to Eq. 4). Fixed to match `synchronize_clocks` and locked with a unit test in `tests/test_v02_sign_and_timevarying.py`.

### Changed
- **Method-specific native references & Local-TV row in the bundled WESAD benchmark**: every method in `wesad_75seg_summary.csv` (beatsync Affine and Local-TV, six bug-free baselines, three ablations) is scored against its own estimate on the undistorted native stream (`injection_recovery_consistency_own_native_reference`). Held-out Test-50 medians are `8.92 ms` (`beatsync Local-TV`, `P95 = 16.5 ms`), `11.05 ms` (`beatsync Affine`), and `20.4 ms`–`50.4 s` across the six baselines over `+/-90 s` and `+/-400 ppm`.
- **Subject-level statistics**: baseline comparisons use one-sided Wilcoxon tests paired at the subject level (`n = 10`) with Holm correction (`p_Holm = 0.0098` for Local-TV and `0.0088` for Affine vs. each baseline). The earlier segment-level value (`p_Holm <= 1.96e-10`) overstated the effective sample size and was removed from the README.
- **Three-way raw-hardware audit table**: `wesad_15subj_raw_hardware.csv` adds both an independent end-of-session wrist-ACC double-tap (`end_tap_valid`, `end_tap_offset_s`, `residual_vs_end_tap_s`, `rho_tap_ppm`, `v02_loso_end_abs_err_ms`) and a direct 300-s ECG-BVP start-to-end cardiac lag reference computed with the same Stage-1/2 primitives but no Stage 3 (`raw_cardiac_drift_ppm`, `v02_vs_raw_cardiac_err_ms`, `acc_minus_raw_cardiac_s`). Local-TV follows this reference within `45.8 ms` across all 15 sessions (vs. `530.8 ms` affine). End taps additionally require the wrist stream to cover the tap (`end_tap_wrist_cover_s`), which excludes S13 (9/15 valid). Against independent ACC end taps, LOSO error is `223 ms` (`350 ms` affine), with `223-416 ms` in five sessions where the fitted shift differs from the tap-based shift by `0.28-0.38 s`.
- **Simulated cadence-gate retention reporting**: `benchmarks/run_e5_e6_external_cohorts.py` and `e5b_motion_cadence_stress.csv` explicitly log `retained_windows` and `retained_pct` alongside false locks per input window (`0/40` retained at `0, -5, -10 dB`; `39/40` and `27/40` at `+10` and `+5 dB` under known-cadence gating).
- **Wording**: removed the unsupported attribution of the non-linear relative-timebase wander to thermal oscillator effects (README, `fit_local_robust_trajectory` docstring).

### Removed
- The wide cold-start (+/-900-1500 s) synthetic result from the README, because no script in the repository regenerates it. Real WESAD cold-start offsets of -1413.8 to -918.8 s are still covered by the raw-hardware table.

## [0.2.0] - 2026-12-07

### Added
- **Local time-varying robust trajectory (`fit_local_robust_trajectory`, `TimeVaryingTrajectory`)**: Tracks smooth non-stationary thermal oscillator wander in multi-hour dual-device recordings via `SyncConfig(trajectory_mode="local_robust")`, reducing 15-session raw WESAD leave-one-subject-out (LOSO) alignment error 9.2x (from 298.9 ms to 32.6 ms).
- **Configurable PPG fiducial extraction (`fiducial="systolic" | "max_slope" | "foot"`)**: Exposed in `detect_ppg_peaks`, `extract_cardiac_events`, `SyncConfig`, and `beatsync sync --fiducial`.
- **CLI trajectory-mode and fiducial flags**: Added optional `--trajectory-mode` (`affine` / `local_robust`) and `--fiducial` (`systolic` / `max_slope` / `foot`) options to `beatsync sync` (backward compatible with v0.1 defaults).
- **Regression and sign-convention test suite (`tests/test_v02_sign_and_timevarying.py`)**: Locks the Eq. (4) intercept sign convention, verifies sinusoidal non-stationary drift tracking, and validates all three PPG fiducial extractors.

### Changed
- **Unconfounded hardware residual column naming**: Replaced `e4_channel_lag_s` in bundled `wesad_15subj_raw_hardware.csv` with `residual_vs_doubletap_s` (explicitly noting that the recovered intercept lumps unknown hardware pipeline delay and physiological pulse arrival time unless calibrated).
- **Updated bundled benchmark tables**: Refreshed `wesad_75seg_summary.csv` and `wesad_15subj_raw_hardware.csv` to reflect the strict 5-subject dev / 10-subject held-out test split, waveform-re-detected cubic-spline evaluation, and 6 literature baselines.

## [0.1.0] - 2026-11-16

### Added
- Initial release of `beatsync` with dual-scale Gaussian cardiac event cross-correlation, cycle-slip secondary-peak rescue, iterative-MAD Theil-Sen drift estimation, timestamp-jump segmentation, SciPy numerical equivalence suite, and bundled WESAD excerpts.
