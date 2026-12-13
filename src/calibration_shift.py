"""Calibration, label-shift posterior correction (DistPFN), and shift diagnostics.

Implements Tabular_Survey Slides 20-23, 30, 45:
- `scores_to_calibrated_probs`: supervised Platt scaling or unsupervised robust calibration.
- `DistPFNPosteriorCorrector`: Bayes label-shift posterior adjustment with temperature
  softening `T >= 1.0`, EM/MLLS prior estimation, and bootstrap prior confidence intervals.
- `SelectiveCalibrationGate` (RQ3): disjoint held-out calibration acceptance gate requiring
  margin improvement AND low bootstrap harm rate.
- `ShiftDiagnostics`: covariate shift (`ks_stat_max`, `psi_mean`, `mmd_rbf`), label prior shift,
  and explicit Ben-David / CALD impossibility bound warning for pure concept shift `P(Y|X)`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression

from src.metrics_suite import _binary_prf, compute_calibration_metrics

_PROB_EPS = 1e-6


def _clip_probs(probs: np.ndarray) -> np.ndarray:
    return np.clip(
        np.nan_to_num(np.asarray(probs, dtype=float), nan=0.5), _PROB_EPS, 1.0 - _PROB_EPS
    )


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    clipped = np.clip(logits, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def scores_to_calibrated_probs(
    scores: np.ndarray,
    val_scores: np.ndarray,
    val_labels: np.ndarray | None = None,
) -> np.ndarray:
    """Map raw anomaly scores to calibrated probabilities strictly in [1e-6, 1 - 1e-6]."""
    s = np.nan_to_num(np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6)
    vs = np.nan_to_num(
        np.asarray(val_scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6
    )
    if s.size == 0:
        return np.empty(0, dtype=float)
    if vs.size == 0:
        return np.full(s.shape, 0.5, dtype=float)

    if val_labels is not None:
        vl = (np.asarray(val_labels).ravel() != 0).astype(int)
        if vl.shape == vs.shape and len(np.unique(vl)) >= 2 and np.std(vs) > 1e-12:
            clf = LogisticRegression(C=1.0, solver="lbfgs")
            clf.fit(vs.reshape(-1, 1), vl)
            probs = clf.predict_proba(s.reshape(-1, 1))[:, 1]
            return _clip_probs(probs)

    med = float(np.median(vs))
    mad = float(np.median(np.abs(vs - med)) * 1.4826)
    std = float(np.std(vs))
    scale = max(mad if mad > 1e-8 else std, 1e-6)
    z = (s - med) / scale
    return _clip_probs(_sigmoid(z - 2.0))


class DistPFNPosteriorCorrector:
    """DistPFN label-shift posterior corrector with temperature softening (DistPFN-T)."""

    def __init__(self, temperature: float = 1.0, eps: float = 1e-6) -> None:
        if temperature < 1.0:
            raise ValueError(
                f"temperature must be >= 1.0 for DistPFN-T softening, got {temperature}"
            )
        self.temperature = float(temperature)
        self.eps = float(eps)

    def estimate_target_prior(
        self,
        source_probs: np.ndarray,
        pi_s: float,
        max_iter: int = 50,
        tol: float = 1e-6,
    ) -> float:
        """Estimate target positive class prior `pi_hat_t` via EM / MLLS."""
        p_s = _clip_probs(source_probs)
        pi_s_c = float(np.clip(pi_s, 1e-4, 1.0 - 1e-4))
        pi_t = pi_s_c

        for _ in range(max(1, int(max_iter))):
            w_pos = p_s * (pi_t / pi_s_c)
            w_neg = (1.0 - p_s) * ((1.0 - pi_t) / (1.0 - pi_s_c))
            denom = np.maximum(w_pos + w_neg, 1e-12)
            post_t = w_pos / denom
            pi_new = float(np.clip(np.mean(post_t), 1e-4, 1.0 - 1e-4))
            if abs(pi_new - pi_t) < tol:
                pi_t = pi_new
                break
            pi_t = pi_new
        return float(pi_t)

    def bootstrap_prior_ci(
        self,
        source_probs: np.ndarray,
        pi_s: float,
        n_bootstrap: int = 100,
        alpha: float = 0.05,
        max_iter: int = 50,
        tol: float = 1e-6,
        seed: int = 42,
    ) -> tuple[float, float]:
        """Compute percentile bootstrap confidence interval `(ci_low, ci_high)` for `pi_hat_t`."""
        p_s = _clip_probs(source_probs)
        n = p_s.size
        if n == 0:
            pi_c = float(np.clip(pi_s, 1e-4, 1.0 - 1e-4))
            return pi_c, pi_c

        rng = np.random.default_rng(seed)
        ests = np.empty(max(1, int(n_bootstrap)), dtype=float)
        for idx in range(ests.size):
            sample = p_s[rng.integers(0, n, size=n)]
            ests[idx] = self.estimate_target_prior(sample, pi_s=pi_s, max_iter=max_iter, tol=tol)
        lo = float(np.quantile(ests, alpha / 2.0))
        hi = float(np.quantile(ests, 1.0 - alpha / 2.0))
        return lo, hi

    def correct_posteriors(
        self,
        source_probs: np.ndarray,
        pi_s: float,
        pi_t: float,
        temperature: float | None = None,
    ) -> np.ndarray:
        """Apply Bayes label-shift correction with optional temperature softening `T >= 1.0`."""
        temp = self.temperature if temperature is None else float(temperature)
        if temp < 1.0:
            raise ValueError(f"temperature must be >= 1.0, got {temp}")
        p_s = _clip_probs(source_probs)
        pi_s_c = float(np.clip(pi_s, 1e-4, 1.0 - 1e-4))
        pi_t_c = float(np.clip(pi_t, 1e-4, 1.0 - 1e-4))

        log_odds_s = np.log(p_s / (1.0 - p_s))
        log_prior_ratio = np.log((pi_t_c / pi_s_c) / ((1.0 - pi_t_c) / (1.0 - pi_s_c)))
        logits_t = (log_odds_s + log_prior_ratio) / temp
        return _clip_probs(_sigmoid(logits_t))


@dataclass
class CalibrationGateDecision:
    """Decision record emitted by `SelectiveCalibrationGate` (RQ3)."""

    accepted: bool
    reason: str
    delta_nll: float
    delta_brier: float
    delta_f1: float
    harm_rate: float
    ci_prior: tuple[float, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SelectiveCalibrationGate:
    """RQ3 gate: accepts calibration ONLY if held-out gain exceeds margin and harm rate <= bound."""

    def __init__(
        self,
        min_improvement: float = 0.002,
        max_harm_prob: float = 0.10,
        max_f1_drop: float = 0.005,
        n_bootstrap: int = 200,
        seed: int = 42,
    ) -> None:
        self.min_improvement = float(min_improvement)
        self.max_harm_prob = float(max_harm_prob)
        self.max_f1_drop = float(max_f1_drop)
        self.n_bootstrap = int(n_bootstrap)
        self.seed = int(seed)

    def evaluate(
        self,
        base_probs: np.ndarray,
        candidate_probs: np.ndarray,
        cal_labels: np.ndarray,
        pi_s: float | None = None,
        threshold: float = 0.5,
    ) -> CalibrationGateDecision:
        """Evaluate candidate calibration on a disjoint held-out labeled calibration fold."""
        p_base = _clip_probs(base_probs).ravel()
        p_cand = _clip_probs(candidate_probs).ravel()
        y_cal = (np.asarray(cal_labels).ravel() != 0).astype(int)
        if not (p_base.shape == p_cand.shape == y_cal.shape):
            raise ValueError(
                "base_probs, candidate_probs, and cal_labels must share the same length"
            )

        n = y_cal.size
        if n == 0:
            return CalibrationGateDecision(
                accepted=False,
                reason="Rejected: empty held-out calibration fold.",
                delta_nll=0.0,
                delta_brier=0.0,
                delta_f1=0.0,
                harm_rate=1.0,
                ci_prior=(0.0, 0.0),
            )

        m_base = compute_calibration_metrics(p_base, y_cal)
        m_cand = compute_calibration_metrics(p_cand, y_cal)
        f1_base, _, _ = _binary_prf((p_base >= threshold).astype(int), y_cal)
        f1_cand, _, _ = _binary_prf((p_cand >= threshold).astype(int), y_cal)

        delta_nll = float(m_cand["nll"] - m_base["nll"])
        delta_brier = float(m_cand["brier"] - m_base["brier"])
        delta_f1 = float(f1_cand - f1_base)

        # Bootstrap harm probability over the held-out calibration fold
        rng = np.random.default_rng(self.seed)
        y_f = y_cal.astype(float)
        nll_base_pt = -(y_f * np.log(p_base) + (1.0 - y_f) * np.log(1.0 - p_base))
        nll_cand_pt = -(y_f * np.log(p_cand) + (1.0 - y_f) * np.log(1.0 - p_cand))
        brier_base_pt = (p_base - y_f) ** 2
        brier_cand_pt = (p_cand - y_f) ** 2

        harm_count = 0
        n_boot = max(1, self.n_bootstrap)
        for _ in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_dnll = float(np.mean(nll_cand_pt[idx] - nll_base_pt[idx]))
            boot_dbrier = float(np.mean(brier_cand_pt[idx] - brier_base_pt[idx]))
            if boot_dnll > 0.0 or boot_dbrier > 0.0:
                harm_count += 1
        harm_rate = float(harm_count / n_boot)

        if pi_s is not None:
            corrector = DistPFNPosteriorCorrector(temperature=1.0)
            ci_prior = corrector.bootstrap_prior_ci(
                p_base, pi_s=pi_s, n_bootstrap=min(80, n_boot), seed=self.seed
            )
        else:
            p_mean = float(np.mean(y_f))
            se = float(np.sqrt(p_mean * (1.0 - p_mean) / max(n, 1)))
            ci_prior = (max(0.0, p_mean - 1.96 * se), min(1.0, p_mean + 1.96 * se))

        improved_enough = (delta_nll <= -self.min_improvement) and (delta_brier <= 0.0)
        f1_safe = delta_f1 >= -self.max_f1_drop
        harm_safe = harm_rate <= self.max_harm_prob

        if improved_enough and f1_safe and harm_safe:
            return CalibrationGateDecision(
                accepted=True,
                reason=(
                    f"Accepted: delta_nll={delta_nll:.5f}, delta_brier={delta_brier:.5f}, "
                    f"delta_f1={delta_f1:.5f}, harm_rate={harm_rate:.3f} <= {self.max_harm_prob:.3f}."
                ),
                delta_nll=delta_nll,
                delta_brier=delta_brier,
                delta_f1=delta_f1,
                harm_rate=harm_rate,
                ci_prior=ci_prior,
            )

        reasons = []
        if not improved_enough:
            reasons.append(
                f"insufficient improvement (delta_nll={delta_nll:.5f} > -{self.min_improvement:.5f} "
                f"or delta_brier={delta_brier:.5f} > 0)"
            )
        if not f1_safe:
            reasons.append(f"F1 regression (delta_f1={delta_f1:.5f} < -{self.max_f1_drop:.5f})")
        if not harm_safe:
            reasons.append(
                f"bootstrap harm_rate={harm_rate:.3f} > max_harm_prob={self.max_harm_prob:.3f}"
            )

        return CalibrationGateDecision(
            accepted=False,
            reason="Rejected: " + "; ".join(reasons) + ".",
            delta_nll=delta_nll,
            delta_brier=delta_brier,
            delta_f1=delta_f1,
            harm_rate=harm_rate,
            ci_prior=ci_prior,
        )


@dataclass
class ShiftDiagnosticsReport:
    """Covariate, prior, and concept-shift impossibility diagnostic report."""

    ks_stat_max: float
    psi_mean: float
    mmd_rbf: float
    prior_shift: float
    pi_s: float
    pi_hat_t: float
    concept_shift_warning: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ShiftDiagnostics:
    """Diagnose covariate shift P(X), label prior shift P(Y), and flag concept shift limits."""

    CONCEPT_SHIFT_IMPOSSIBILITY_WARNING = (
        "Ben-David / CALD impossibility bound: unlabeled target features X alone cannot detect or "
        "bound pure concept shift P(Y|X). When P(Y|X) shifts without covariate/prior evidence, "
        "labeled held-out calibration checks (SelectiveCalibrationGate) are required."
    )

    def __init__(self, n_psi_bins: int = 10, max_mmd_samples: int = 512, seed: int = 42) -> None:
        self.n_psi_bins = int(n_psi_bins)
        self.max_mmd_samples = int(max_mmd_samples)
        self.seed = int(seed)

    @staticmethod
    def _to_2d(x: np.ndarray) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 1:
            return arr.reshape(-1, 1)
        if arr.ndim > 2:
            return arr.reshape(-1, arr.shape[-1])
        return arr

    def _compute_psi(self, src_col: np.ndarray, tgt_col: np.ndarray) -> float:
        if np.std(src_col) < 1e-10 and np.std(tgt_col) < 1e-10:
            return 0.0 if abs(float(np.mean(src_col) - np.mean(tgt_col))) < 1e-10 else 1.0
        quantiles = np.linspace(0.0, 1.0, self.n_psi_bins + 1)
        edges = np.unique(np.quantile(src_col, quantiles))
        if edges.size < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        s_hist, _ = np.histogram(src_col, bins=edges)
        t_hist, _ = np.histogram(tgt_col, bins=edges)
        s_pct = np.clip(s_hist / max(float(src_col.size), 1.0), 1e-6, 1.0)
        t_pct = np.clip(t_hist / max(float(tgt_col.size), 1.0), 1e-6, 1.0)
        return float(np.sum((t_pct - s_pct) * np.log(t_pct / s_pct)))

    def _compute_mmd_rbf(self, x_s: np.ndarray, x_t: np.ndarray) -> float:
        rng = np.random.default_rng(self.seed)
        if x_s.shape[0] > self.max_mmd_samples:
            x_s = x_s[rng.choice(x_s.shape[0], size=self.max_mmd_samples, replace=False)]
        if x_t.shape[0] > self.max_mmd_samples:
            x_t = x_t[rng.choice(x_t.shape[0], size=self.max_mmd_samples, replace=False)]

        combined = np.vstack([x_s, x_t])
        # Robust median-heuristic bandwidth
        sq_norms = np.sum(combined**2, axis=1, keepdims=True)
        dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (combined @ combined.T), 0.0)
        med = float(np.median(dists))
        gamma = 1.0 / max(med, 1e-6)

        def rbf(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            na = np.sum(a**2, axis=1, keepdims=True)
            nb = np.sum(b**2, axis=1, keepdims=True)
            d2 = np.maximum(na + nb.T - 2.0 * (a @ b.T), 0.0)
            return np.exp(-gamma * d2)

        k_ss = rbf(x_s, x_s)
        k_tt = rbf(x_t, x_t)
        k_st = rbf(x_s, x_t)
        mmd2 = float(np.mean(k_ss) + np.mean(k_tt) - 2.0 * np.mean(k_st))
        return float(np.sqrt(max(0.0, mmd2)))

    def diagnose(
        self,
        x_source: np.ndarray,
        x_target: np.ndarray,
        source_probs: np.ndarray | None = None,
        pi_s: float | None = None,
    ) -> ShiftDiagnosticsReport:
        """Compute covariate shift on P(X), prior shift on P(Y), and concept shift warning."""
        xs = self._to_2d(x_source)
        xt = self._to_2d(x_target)
        if xs.shape[1] != xt.shape[1]:
            raise ValueError(f"Feature dim mismatch: {xs.shape[1]} vs {xt.shape[1]}")

        ks_stats = []
        psis = []
        for col in range(xs.shape[1]):
            s_col, t_col = xs[:, col], xt[:, col]
            if (
                np.std(s_col) < 1e-12
                and np.std(t_col) < 1e-12
                and abs(float(np.mean(s_col) - np.mean(t_col))) < 1e-12
            ):
                ks_stats.append(0.0)
            else:
                ks_stats.append(float(ks_2samp(s_col, t_col).statistic))
            psis.append(self._compute_psi(s_col, t_col))

        ks_stat_max = float(max(ks_stats)) if ks_stats else 0.0
        psi_mean = float(np.mean(psis)) if psis else 0.0
        mmd_rbf = self._compute_mmd_rbf(xs, xt)

        if source_probs is not None and pi_s is not None:
            pi_s_val = float(np.clip(pi_s, 1e-4, 1.0 - 1e-4))
            pi_hat_t = DistPFNPosteriorCorrector().estimate_target_prior(
                source_probs, pi_s=pi_s_val
            )
            prior_shift = abs(pi_hat_t - pi_s_val)
        else:
            pi_s_val = float(pi_s) if pi_s is not None else 0.0
            pi_hat_t = pi_s_val
            prior_shift = 0.0

        return ShiftDiagnosticsReport(
            ks_stat_max=ks_stat_max,
            psi_mean=psi_mean,
            mmd_rbf=mmd_rbf,
            prior_shift=float(prior_shift),
            pi_s=pi_s_val,
            pi_hat_t=float(pi_hat_t),
            concept_shift_warning=self.CONCEPT_SHIFT_IMPOSSIBILITY_WARNING,
        )
