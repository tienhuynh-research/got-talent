import numpy as np
import pytest

from src.calibration_shift import (
    CalibrationGateDecision,
    DistPFNPosteriorCorrector,
    SelectiveCalibrationGate,
    ShiftDiagnostics,
    ShiftDiagnosticsReport,
    scores_to_calibrated_probs,
)
from src.metrics_suite import compute_calibration_metrics


def test_scores_to_calibrated_probs_supervised_and_unsupervised():
    rng = np.random.default_rng(123)
    val_scores = np.concatenate([rng.normal(0.0, 1.0, 200), rng.normal(3.0, 1.0, 50)])
    val_labels = np.concatenate([np.zeros(200, dtype=int), np.ones(50, dtype=int)])
    test_scores = np.linspace(-2.0, 5.0, 30)

    p_sup = scores_to_calibrated_probs(test_scores, val_scores, val_labels)
    assert p_sup.shape == test_scores.shape
    assert np.all((p_sup >= 1e-6) & (p_sup <= 1.0 - 1e-6))
    assert np.all(np.diff(p_sup) >= -1e-12)
    assert p_sup[-1] > 0.8 and p_sup[0] < 0.2

    p_unsup = scores_to_calibrated_probs(test_scores, val_scores[:200], None)
    assert p_unsup.shape == test_scores.shape
    assert np.all((p_unsup >= 1e-6) & (p_unsup <= 1.0 - 1e-6))
    assert np.all(np.diff(p_unsup) >= -1e-12)

    # Constant val_scores must not produce NaN/Inf
    const_val = np.zeros(50)
    p_const = scores_to_calibrated_probs(np.array([0.0, 1.0, -1.0]), const_val, None)
    assert np.all(np.isfinite(p_const))
    assert np.all((p_const >= 1e-6) & (p_const <= 1.0 - 1e-6))


def test_distpfn_em_prior_recovery_and_temperature_softening():
    rng = np.random.default_rng(42)
    pi_s = 0.05
    pi_t_true = 0.30
    n_target = 2000

    # Generate Bayes-optimal source posteriors under label shift:
    # Draw y_t ~ Bernoulli(pi_t_true), x|y ~ N(mu_y, 1), compute true source posterior p_s(y=1|x)
    y_t = rng.binomial(1, pi_t_true, size=n_target)
    mu0, mu1 = 0.0, 2.2
    x_t = np.where(y_t == 1, rng.normal(mu1, 1.0, n_target), rng.normal(mu0, 1.0, n_target))

    # Source log-odds = log(pi_s/(1-pi_s)) + (x - 0.5*(mu0+mu1))*(mu1-mu0)
    log_odds_s = np.log(pi_s / (1.0 - pi_s)) + (x_t - 0.5 * (mu0 + mu1)) * (mu1 - mu0)
    source_probs = 1.0 / (1.0 + np.exp(-log_odds_s))

    corrector = DistPFNPosteriorCorrector(temperature=1.0)
    pi_hat_t = corrector.estimate_target_prior(source_probs, pi_s=pi_s, max_iter=50, tol=1e-6)
    assert abs(pi_hat_t - pi_t_true) < 0.04

    ci_low, ci_high = corrector.bootstrap_prior_ci(
        source_probs, pi_s=pi_s, n_bootstrap=80, alpha=0.05, seed=42
    )
    assert 0.0 < ci_low <= pi_hat_t <= ci_high < 1.0

    corrected = corrector.correct_posteriors(source_probs, pi_s=pi_s, pi_t=pi_hat_t)
    m_before = compute_calibration_metrics(source_probs, y_t)
    m_after = compute_calibration_metrics(corrected, y_t)
    assert m_after["nll"] < m_before["nll"]
    assert m_after["brier"] < m_before["brier"]

    # Temperature softening T >= 1.0 moves probabilities closer to 0.5 (higher entropy)
    soft_corrector = DistPFNPosteriorCorrector(temperature=2.5)
    soft_probs = soft_corrector.correct_posteriors(source_probs, pi_s=pi_s, pi_t=pi_hat_t)
    assert np.mean(np.abs(soft_probs - 0.5)) < np.mean(np.abs(corrected - 0.5))

    with pytest.raises(ValueError):
        DistPFNPosteriorCorrector(temperature=0.5)


def test_selective_calibration_gate_accepts_beneficial_and_rejects_harmful():
    rng = np.random.default_rng(99)
    n = 400
    pi_s = 0.05
    pi_t = 0.30
    y_cal = rng.binomial(1, pi_t, size=n)
    x = np.where(y_cal == 1, rng.normal(2.2, 1.0, n), rng.normal(0.0, 1.0, n))
    # Bayes source posterior trained at prior pi_s=0.05
    log_odds_s = np.log(pi_s / (1.0 - pi_s)) + (x - 1.1) * 2.2
    base_probs = np.clip(1.0 / (1.0 + np.exp(-log_odds_s)), 1e-6, 1.0 - 1e-6)
    # DistPFN corrected posterior (beneficial) vs miscalibrated over-shift (harmful)
    corrector = DistPFNPosteriorCorrector(temperature=1.0)
    pi_hat_t = corrector.estimate_target_prior(base_probs, pi_s=pi_s)
    good_probs = corrector.correct_posteriors(base_probs, pi_s=pi_s, pi_t=pi_hat_t)
    harmful_probs = corrector.correct_posteriors(base_probs, pi_s=pi_s, pi_t=0.95)

    gate = SelectiveCalibrationGate(
        min_improvement=0.005, max_harm_prob=0.10, max_f1_drop=0.005, n_bootstrap=100, seed=42
    )

    dec_good = gate.evaluate(base_probs, good_probs, y_cal, pi_s=0.05)
    assert isinstance(dec_good, CalibrationGateDecision)
    assert dec_good.accepted is True
    assert dec_good.delta_nll < -0.005
    assert dec_good.harm_rate <= 0.10

    dec_bad = gate.evaluate(base_probs, harmful_probs, y_cal, pi_s=0.05)
    assert dec_bad.accepted is False
    assert dec_bad.delta_nll > 0.0
    assert dec_bad.harm_rate > 0.10
    assert len(dec_bad.reason) > 0


def test_shift_diagnostics_covariate_prior_and_concept_warning():
    rng = np.random.default_rng(7)
    x_src = rng.normal(0.0, 1.0, size=(300, 4))
    # Include a constant zero-variance channel (Failure Mode #3 compatibility)
    x_src[:, 3] = 5.0

    x_same = rng.normal(0.0, 1.0, size=(300, 4))
    x_same[:, 3] = 5.0

    x_shifted = rng.normal(1.5, 1.8, size=(300, 4))
    x_shifted[:, 3] = 5.0

    diag = ShiftDiagnostics(seed=7)
    rep_same = diag.diagnose(x_src, x_same)
    rep_shift = diag.diagnose(
        x_src,
        x_shifted,
        source_probs=np.concatenate([np.full(200, 0.1), np.full(100, 0.8)]),
        pi_s=0.05,
    )

    assert isinstance(rep_same, ShiftDiagnosticsReport)
    assert rep_shift.ks_stat_max > rep_same.ks_stat_max
    assert rep_shift.psi_mean > rep_same.psi_mean
    assert rep_shift.mmd_rbf > rep_same.mmd_rbf
    assert rep_shift.prior_shift > 0.0
    assert np.isfinite(rep_same.ks_stat_max) and np.isfinite(rep_same.psi_mean)
    assert np.isfinite(rep_same.mmd_rbf)

    # Explicit impossibility bound citation for pure concept shift P(Y|X)
    warning_lower = rep_shift.concept_shift_warning.lower()
    assert "ben-david" in warning_lower or "cald" in warning_lower
    assert "p(y|x)" in warning_lower or "concept shift" in warning_lower
