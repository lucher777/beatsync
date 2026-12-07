"""Unit tests for v0.2.0 sign convention, PAT identifiability, fiducials, and time-varying tracking."""
from __future__ import annotations

import numpy as np
import pytest

from beatsync import (
    CardiacEvents,
    SyncConfig,
    detect_ppg_peaks,
    fit_ibi_ols_baseline,
    synchronize_clocks,
)


def test_eq4_sign_convention_positive_pat_shifts_offset_positively() -> None:
    """Lock sign convention (R1-minor Eq. 4):
    If true clock offset delta = t_ref - t_target = a (so target arrives at t_target = r + PAT - a),
    then passing ptt_prior_s = PAT must recover intercept == a (within < 2 ms), and increasing
    ptt_prior_s by +delta_tau must shift the recovered offset by exactly +delta_tau.
    """
    rng = np.random.default_rng(7)
    dur = 300.0
    ibis = 0.80 + 0.08 * np.sin(np.linspace(0.0, 14.0 * np.pi, 360)) + rng.normal(0.0, 0.02, 360)
    r_peaks = np.cumsum(ibis)
    r_peaks = r_peaks[r_peaks < dur - 5.0]
    true_offset_a = -12.35
    true_pat = 0.250
    # delta = t_ref - t_target = a => t_target(pulse) = (r + true_pat) - a
    p_peaks = r_peaks + true_pat - true_offset_a
    ev = CardiacEvents(
        ecg_rpeaks_s=r_peaks,
        ppg_peaks_s=p_peaks,
        ref_duration_s=dur,
        target_duration_s=float(p_peaks[-1] + 5.0),
    )

    res_pat = synchronize_clocks(events=ev, config=SyncConfig(ptt_prior_s=true_pat, bootstrap_draws=0))
    res_zero = synchronize_clocks(events=ev, config=SyncConfig(ptt_prior_s=0.0, bootstrap_draws=0))
    res_plus = synchronize_clocks(events=ev, config=SyncConfig(ptt_prior_s=0.400, bootstrap_draws=0))

    assert abs(res_pat.drift_fit.intercept_s - true_offset_a) < 0.005
    # Pure additive shift with exact unit slope: delta(tau2) - delta(tau1) == tau2 - tau1
    assert abs((res_pat.drift_fit.intercept_s - res_zero.drift_fit.intercept_s) - true_pat) < 1e-6
    assert abs((res_plus.drift_fit.intercept_s - res_zero.drift_fit.intercept_s) - 0.400) < 1e-6

    # Baseline sign-convention parity: fit_ibi_ols_baseline must match Eq. (4) convention (no 2*PAT sign flip)
    ibi_pat = fit_ibi_ols_baseline(ev, config=SyncConfig(ptt_prior_s=true_pat, bootstrap_draws=0))
    assert abs(ibi_pat.intercept_s - true_offset_a) < 0.005


def test_local_robust_trajectory_tracks_sinusoidal_nonstationary_drift() -> None:
    """Verify local_robust mode outperforms global affine under sinusoidal time-varying thermal drift."""
    rng = np.random.default_rng(11)
    dur = 2400.0  # 40 min
    # Realistic non-repeating AR(1) HRV process (so coarse lock has unique cardiac fingerprint)
    n_beats = 3100
    ar = np.zeros(n_beats, dtype=np.float64)
    for i in range(1, n_beats):
        ar[i] = 0.96 * ar[i - 1] + rng.normal(0.0, 0.025)
    ibis = np.clip(0.82 + ar, 0.55, 1.15)
    r_peaks = np.cumsum(ibis)
    r_peaks = r_peaks[r_peaks < dur - 10.0]

    # Non-stationary sinusoidal thermal drift (+/- 0.30 s walk + 120 ppm -> max instant slope ~905 ppm < 1000 ppm)
    def true_delta(t: np.ndarray) -> np.ndarray:
        return -18.5 + 0.30 * np.sin(2.0 * np.pi * t / dur) + 120e-6 * t

    p_peaks = r_peaks + 0.250 - true_delta(r_peaks)
    ev = CardiacEvents(
        ecg_rpeaks_s=r_peaks,
        ppg_peaks_s=p_peaks,
        ref_duration_s=dur,
        target_duration_s=float(p_peaks[-1] + 20.0),
    )
    cfg_aff = SyncConfig(trajectory_mode="affine", bootstrap_draws=0)
    cfg_tv = SyncConfig(trajectory_mode="local_robust", local_bandwidth_s=480.0, bootstrap_draws=0)

    res_aff = synchronize_clocks(events=ev, config=cfg_aff)
    res_tv = synchronize_clocks(events=ev, config=cfg_tv)

    tq = np.linspace(60.0, dur - 60.0, 50)
    err_aff = float(np.median(np.abs(res_aff.predict_offset(tq) - true_delta(tq))))
    err_tv = float(np.median(np.abs(res_tv.predict_offset(tq) - true_delta(tq))))
    assert err_tv < 0.035  # sub-35 ms tracking of 0.60 s peak-to-peak nonlinear walk
    assert err_tv < err_aff * 0.35


@pytest.mark.parametrize("fid", ["systolic", "max_slope", "foot"])
def test_ppg_fiducial_modes_detect_clean_pulses(fid: str) -> None:
    fs = 64.0
    t = np.arange(int(60 * fs)) / fs
    ppg = np.sin(2.0 * np.pi * 1.2 * t) + 0.25 * np.sin(4.0 * np.pi * 1.2 * t - 0.6)
    pks = detect_ppg_peaks(ppg, fs_ppg_hz=fs, refine_subsample=True, fiducial=fid)
    assert 60 <= pks.size <= 80
