"""Tests for Tabular TFM TSAD baselines and window-to-tabular feature extraction."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.tabular_tfm_baseline import (
    BaseTabularTSADScorer,
    ExternalTFMAdapter,
    LoCalPFNRetrievalScorer,
    TabFlexLinearICLScorer,
    TACOLatentICLScorer,
    build_tabular_scorer,
    run_tabular_tfm_tsad,
    window_to_tabular,
)

ALL_OFFLINE_METHODS = [
    "tabflex",
    "taco",
    "localpfn",
    "tabicl_row",
    "tabm",
    "fast_tree",
]


def _make_synthetic_windows(
    n_samples: int = 32,
    win_size: int = 48,
    n_channels: int = 4,
    seed: int = 42,
    include_constant_channel: bool = True,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 4.0 * np.pi, win_size, dtype=np.float32)
    windows = np.zeros((n_samples, win_size, n_channels), dtype=np.float32)
    for c in range(n_channels):
        if include_constant_channel and c == n_channels - 1:
            windows[:, :, c] = 3.5
        else:
            freq = 1.0 + 0.5 * c
            phase = rng.uniform(0.0, 2.0 * np.pi, size=(n_samples, 1))
            noise = rng.normal(0.0, 0.05, size=(n_samples, win_size))
            windows[:, :, c] = np.sin(freq * t[None, :] + phase) + noise
    return windows


def test_window_to_tabular_shape() -> None:
    """Verify 2D float32 shape, no NaN/Inf, constant-channel safety, and C=1 vs C>1."""
    windows_mc = _make_synthetic_windows(n_samples=16, win_size=48, n_channels=4)
    X_mc, names_mc = window_to_tabular(windows_mc)

    assert X_mc.ndim == 2
    assert X_mc.shape[0] == 16
    assert X_mc.shape[1] == len(names_mc)
    assert X_mc.dtype == np.float32
    assert np.all(np.isfinite(X_mc))

    # Constant channel (channel 3) normalized/ratio/haar/autocorr features must be 0.0
    const_prefix = "ch3_"
    zero_expected_suffixes = (
        "std",
        "iqr",
        "max_abs_diff",
        "lag1_autocorr",
        "low_band_ratio",
        "mid_band_ratio",
        "high_band_ratio",
        "spectral_entropy",
        "dominant_freq_mag",
        "haar_l1_energy",
        "haar_l2_energy",
    )
    for idx, fname in enumerate(names_mc):
        if fname.startswith(const_prefix) and fname.endswith(zero_expected_suffixes):
            assert np.allclose(X_mc[:, idx], 0.0, atol=1e-6), f"{fname} not zero on constant ch"

    # Cross-channel features exist when C > 1, absent when C == 1
    assert any(name.startswith("xcorr_") for name in names_mc)

    windows_1c = _make_synthetic_windows(
        n_samples=8, win_size=48, n_channels=1, include_constant_channel=False
    )
    X_1c, names_1c = window_to_tabular(torch.from_numpy(windows_1c))
    assert X_1c.shape == (8, len(names_1c))
    assert X_1c.dtype == np.float32
    assert np.all(np.isfinite(X_1c))
    assert not any(name.startswith("xcorr_") for name in names_1c)

    # All-constant tensor + NaN/Inf input must remain finite and deterministic
    const_nan = np.full((4, 33, 2), 7.0, dtype=np.float32)
    const_nan[0, 5, 0] = np.nan
    const_nan[1, 3, 1] = np.inf
    X_cn1, _ = window_to_tabular(const_nan)
    X_cn2, _ = window_to_tabular(const_nan)
    assert np.all(np.isfinite(X_cn1))
    assert np.array_equal(X_cn1, X_cn2)


@pytest.mark.parametrize("method", ALL_OFFLINE_METHODS)
def test_cold_vs_warm_separation_and_shapes(method: str) -> None:
    """Every scorer enforces fit_cold before score_warm and returns valid timings/shapes."""
    X_all, _ = window_to_tabular(_make_synthetic_windows(n_samples=40, win_size=48, n_channels=3))
    X_support, X_query = X_all[:28], X_all[28:]

    scorer = build_tabular_scorer(method, seed=42)
    assert isinstance(scorer, BaseTabularTSADScorer)

    with pytest.raises(RuntimeError):
        scorer.score_warm(X_query)

    cold_ms = scorer.fit_cold(X_support)
    assert isinstance(cold_ms, float)
    assert np.isfinite(cold_ms) and cold_ms >= 0.0

    scores, warm_ms = scorer.score_warm(X_query, batch_size=5)
    assert isinstance(warm_ms, float)
    assert np.isfinite(warm_ms) and warm_ms >= 0.0
    assert scores.shape == (len(X_query),)
    assert np.all(np.isfinite(scores))


def test_tabflex_positive_kernel_and_cached_state() -> None:
    """TabFlex caches (S, z) in fit_cold and uses positive phi(x) = elu(x) + 1."""
    scorer = TabFlexLinearICLScorer(seed=42)
    x_probe = np.array([-10.0, -1.0, 0.0, 2.0], dtype=np.float64)
    phi_probe = scorer.positive_feature_map(x_probe)
    assert np.all(phi_probe > 0.0)
    assert np.allclose(phi_probe, np.where(x_probe > 0, x_probe, np.expm1(x_probe)) + 1.0)

    X_all, _ = window_to_tabular(_make_synthetic_windows(n_samples=30, win_size=48, n_channels=3))
    scorer.fit_cold(X_all[:20])
    assert scorer.S_ is not None and scorer.z_ is not None
    assert scorer.S_.shape == (X_all.shape[1], X_all.shape[1])
    assert scorer.z_.shape == (X_all.shape[1],)


def test_taco_atomic_cache_swap_and_localpfn_timings() -> None:
    """TACO caches K latent rows with atomic swap; LoCalPFN tracks search vs score ms."""
    X_all, _ = window_to_tabular(_make_synthetic_windows(n_samples=36, win_size=48, n_channels=3))
    X_sup, X_q = X_all[:24], X_all[24:]

    taco = TACOLatentICLScorer(n_latent_rows=8, d_latent=16, seed=42)
    taco.fit_cold(X_sup)
    assert taco.latent_keys is not None and taco.latent_keys.shape == (8, 16)
    s1, _ = taco.score_warm(X_q)

    # Atomic swap with modified cache changes warm predictions cleanly
    new_keys = taco.latent_keys * 0.5
    taco.swap_latent_cache(
        latent_keys=new_keys,
        latent_values=taco.latent_values,
        latent_targets=taco.latent_targets,
    )
    assert taco.latent_keys.shape == (8, 16)
    s2, _ = taco.score_warm(X_q)
    assert np.all(np.isfinite(s2)) and not np.allclose(s1, s2)

    localpfn = LoCalPFNRetrievalScorer(n_neighbors=6, seed=42)
    localpfn.fit_cold(X_sup)
    _, warm_ms = localpfn.score_warm(X_q, batch_size=4)
    assert localpfn.last_search_ms >= 0.0
    assert localpfn.last_score_ms >= 0.0
    assert warm_ms >= 0.0


def test_external_tfm_adapter_license_note() -> None:
    """ExternalTFMAdapter exposes non-commercial license audit metadata."""
    adapter = ExternalTFMAdapter(backend="tabpfn")
    assert hasattr(adapter, "license_audit_note")
    assert "non-commercial" in adapter.license_audit_note.lower()
    assert isinstance(adapter.is_available(), bool)


@pytest.mark.parametrize("method", ALL_OFFLINE_METHODS)
def test_strict_query_row_independence(method: str) -> None:
    """Single-row scoring X[i:i+1] MUST equal batched scoring X[:B][i] within 1e-5."""
    X_sup, _ = window_to_tabular(
        _make_synthetic_windows(n_samples=40, win_size=48, n_channels=3, seed=10)
    )
    X_query, _ = window_to_tabular(
        _make_synthetic_windows(n_samples=12, win_size=48, n_channels=3, seed=99)
    )
    # Inject strong anomaly on row 5 to test adversarial cross-row contamination
    X_query[5] = X_query[5] + 50.0

    scorer = build_tabular_scorer(method, seed=42)
    scorer.fit_cold(X_sup)

    batched_scores, _ = scorer.score_warm(X_query, batch_size=6)
    single_scores = np.array(
        [scorer.score_warm(X_query[i : i + 1], batch_size=1)[0][0] for i in range(len(X_query))],
        dtype=np.float32,
    )
    assert np.allclose(single_scores, batched_scores, atol=1e-5, rtol=1e-5), (
        f"{method}: single-row vs batched mismatch max={np.max(np.abs(single_scores - batched_scores))}"
    )

    # Perturbing row 0 massively must NOT affect row 1
    X_perturbed = X_query.copy()
    X_perturbed[0] = X_perturbed[0] + 1e4
    perturbed_scores, _ = scorer.score_warm(X_perturbed, batch_size=6)
    assert abs(float(perturbed_scores[1]) - float(batched_scores[1])) < 1e-5


@pytest.mark.parametrize("method", ALL_OFFLINE_METHODS)
def test_scorers_separate_synthetic_outliers(method: str) -> None:
    """Outlier windows with large spike/shift receive higher anomaly scores than normal windows."""
    w_norm = _make_synthetic_windows(n_samples=48, win_size=48, n_channels=3, seed=7)
    w_anom = _make_synthetic_windows(n_samples=8, win_size=48, n_channels=3, seed=77)
    w_anom[:, 10:25, 0] += 8.0
    w_anom[:, :, 1] *= 5.0

    X_norm, _ = window_to_tabular(w_norm)
    X_anom, _ = window_to_tabular(w_anom)

    scorer = build_tabular_scorer(method, seed=42)
    scorer.fit_cold(X_norm[:36])
    s_norm, _ = scorer.score_warm(X_norm[36:])
    s_anom, _ = scorer.score_warm(X_anom)
    assert float(np.mean(s_anom)) > float(np.mean(s_norm))


def test_run_tabular_tfm_tsad_synthetic() -> None:
    """End-to-end Tabular TFM evaluation on SYNTHETIC returns a valid ProfileReport."""
    report = run_tabular_tfm_tsad(
        name="SYNTHETIC",
        method="tabflex",
        win_size=48,
        step=48,
        repeats=1,
        seed=42,
    )
    assert report.dataset == "SYNTHETIC"
    assert "tabflex" in report.model_name.lower()
    assert np.isfinite(report.cold_ms) and report.cold_ms >= 0.0
    assert np.isfinite(report.ms_per_win) and report.ms_per_win >= 0.0
    assert np.isfinite(report.win_per_sec) and report.win_per_sec >= 0.0
    for attr in ("f1", "raw_f1", "aff_f1", "v_roc", "v_pr", "nll", "brier", "ece"):
        val = getattr(report, attr)
        assert np.isfinite(val), f"Non-finite {attr}={val}"
