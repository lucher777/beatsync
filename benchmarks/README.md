# Benchmarks for the revised IEEE Sensors Letters manuscript

These scripts produce every number, table and figure of the revised `beatsync` letter and its
supplementary tables (S1–S6). `results/` holds the outputs used in the paper and `figures/` the
rendered figures, so you can check the reported values without rerunning anything.

All scripts run from the repository root with the installed package (`pip install -e .`) or with
`PYTHONPATH=src`. Extra dependencies: `matplotlib`, `scikit-learn`, `wfdb` (download script only).

## Data

None of the datasets is redistributed here. Put them under one data root, `benchmarks/data/` by
default, or point `BEATSYNC_DATA` at another folder:

| Dataset | Source | Expected layout under the data root |
|---|---|---|
| WESAD | Schmidt et al., ICMI 2018 (public download from the authors) | `WESAD.zip` (raw archive, used for the unclipped E4/RespiBAN streams) and `WESAD/S2/S2.pkl` … `WESAD/S17/S17.pkl` (extracted) |
| BIDMC PPG and Respiration | PhysioNet `bidmc` 1.0.0 (CSV export) | `bidmc_ppg/bidmc_01_Signals.csv` … `bidmc_53_Signals.csv` |
| MIMIC PERform AF / Non-AF | PhysioNet `mimic3wdb-matched` 1.0, record list of Charlton's MIMIC PERform AF dataset | `mimic_perform_af/mimic_*.npz`, created by `python benchmarks/download_mimic_af.py` |
| PPG-DaLiA | Reiss et al., Sensors 2019 | `ppg_dalia/PPG_FieldStudy/S1/S1.pkl` … `S15/S15.pkl` |
| GalaxyPPG | Park et al., *Sci. Data* 2025 (Zenodo `10.5281/zenodo.14635823`, CC BY 4.0) | `galaxy_ppg/Dataset/P01` … `P24/` (`PolarH10/`, `GalaxyWatch/`, `E4/`; `P01` lacks `GalaxyWatch/`) |

`WESAD_ZIP`, `WESAD_DIR`, and `GALAXYPPG_DIR` override the WESAD and GalaxyPPG paths individually.

## Run order

| Step | Script | Writes | Used for |
|---|---|---|---|
| 1 | `dev_freeze_and_ablate.py` | `results/dev_freeze/` (incl. `frozen_config.json`) | Parameter selection on the S2–S6 development split only, including the raw-hardware Local-TV bandwidth rule (`select_bandwidth`) and PPG fiducial comparison (`dev_fiducial_raw_hw.csv`); Fig. 1b, Table S1. `--raw-hw-only` reruns just these raw-hardware scans without touching `frozen_config.json` |
| 2 | `run_e1_e2_e3_e8_wesad.py` | `results/e1_e2_e3_wesad/` | 50 held-out warped segments (Table 1 WESAD column, Fig. 2a, Table S5); 15 raw sessions with start/end markers (Sec. III-B, Fig. 1a WESAD column, Fig. 2b, Table S2); PAT sweep (Table S1) |
| 3 | `e2b_end_tap_followup.py` | `results/e1_e2_e3_wesad/e2b_*.csv`, `results/e5_e6_external/e6c_beat_scale_errors.json` | E4 BVP/ACC stream end times, per-session end-error decomposition, clinical beat-scale error counts and McNemar test |
| 4 | `run_e5_e6_external_cohorts.py` | `results/e5_e6_external/` | BIDMC and MIMIC PERform AF/Non-AF (Table 1, Fig. 1a), PPG-DaLiA activities and motion/cadence stress (Fig. 2c, Table S3) |
| 5 | `run_e7_nonideal_clocks.py` | `results/e7_nonideal/` | Time-varying drift, jitter, packet loss, clock jumps (Table S4) |
| 6 | `run_e9_galaxyppg.py` | `results/e9_galaxyppg/` | Second raw asynchronous wearable cohort: Polar H10 + 25-Hz Galaxy Watch 5 and Polar H10 + 64-Hz E4, plus WESAD-to-GalaxyPPG zero-shot E4 transfer (Table 1 Galaxy-GW5 column, Fig. 1a GalaxyPPG groups, Sec. III-B, Table S6) |
| 6b | `e9b_p15_clock_step_segments.py` | `results/e9_galaxyppg/e9b_p15_clock_step_segments.csv` | Segment-wise (pre-/post-step) evaluation of the silent −3.0 s Galaxy Watch 5 clock step in P15 (Sec. III-B, Table S6 note 2); run after step 6 |
| 7 | `make_revision_figures.py` | `figures/` | Graphical abstract, Fig. 1, Fig. 2 (set `BEATSYNC_PAPER_FIGS` to also copy them elsewhere) |
| 8 | `export_package_tables.py` | `src/beatsync/data/*.csv` | Bundled tables used by `beatsync benchmark` |

Helpers: `baselines.py` (six bug-fixed baselines and single-scale ablations, identical inputs for every
method), `nonideal_and_stats.py` (cluster bootstrap, Holm-corrected Wilcoxon tests, waveform-level clock
distortions). Diagnostics: `d2_d3_diagnose_wesad_raw.py` (accelerometer double-tap detection; the tap
detector itself uses no `beatsync` code) and `d3_verify_nonstationary_drift.py` (global vs. time-varying fit on
raw sessions).

Every evaluation step after step 1 reads `results/dev_freeze/frozen_config.json` and does no further tuning.
Step 2 takes about 15 min for the raw-session part on 4 CPU threads.

## Ground truth used

- **Injection tests (WESAD, 50 segments):** each method's estimate on the warped stream is compared with the
  same method's estimate on the native stream. This is consistency, not absolute accuracy.
- **Raw WESAD sessions:** the official WESAD start alignment, plus an end-of-session accelerometer double tap
  detected independently (quality ratio ≥ 2.5 and wrist data covering the tap; the coverage check excludes
  S13, whose wrist record ends before its tap).
- **Raw GalaxyPPG sessions (23 subjects, `P02`–`P24`):** Polar H10 ECG and ACC share the Polar internal nanosecond
  clock (`sensorTimestamp`), removing Android BLE `phoneTimestamp` lag, while Galaxy Watch 5 PPG/ACC and E4 BVP/ACC
  share their respective wrist clocks. Cross-correlating log-compressed dynamic chest–wrist ACC envelopes
  (`2.5 s` coarse → `0.5 s` refined, median `r = 0.969` GW5 / `0.955` E4) provides an independent non-cardiac
  reference; all cardiac methods receive only single-device local-clock waveforms starting at `t = 0`.
- **BIDMC / MIMIC:** ECG and PPG share one monitor clock, so the true offset is zero before the synthetic
  offset and drift are applied.
