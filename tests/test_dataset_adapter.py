"""Tests for TSAD dataset adapter, SafeStandardScaler, and failure modes #1/#3."""

import subprocess
import sys

import numpy as np
import pytest
import torch

from src.dataset_adapter import (
    SafeStandardScaler,
    SlidingWindowDataset,
    TSADDatasetBundle,
    load_tsad_dataset,
    load_tsad_splits,
    reconstruct_point_scores,
)


def test_safe_standard_scaler_constant_and_nan() -> None:
    """Failure Mode #3: zero-variance channel & NaN/Inf handled without train/test leakage."""
    train = np.array(
        [
            [1.0, 7.0, 10.0],
            [2.0, 7.0, np.nan],
            [3.0, 7.0, 20.0],
            [4.0, 7.0, np.inf],
        ],
        dtype=np.float32,
    )
    test = np.array(
        [
            [2.5, 7.0, np.nan],
            [5.0, 9.0, -np.inf],
        ],
        dtype=np.float32,
    )
    scaler = SafeStandardScaler().fit(train)
    train_scaled = scaler.transform(train)
    test_scaled = scaler.transform(test)

    assert np.isfinite(train_scaled).all()
    assert np.isfinite(test_scaled).all()
    # Constant channel in train must have std_ == 1.0 and map train values to 0.0
    assert scaler.std_[1] == pytest.approx(1.0)
    assert np.allclose(train_scaled[:, 1], 0.0)
    # Test NaN in col 2 replaced by train median (15.0) before scaling
    expected_med = (15.0 - scaler.mean_[2]) / scaler.std_[2]
    assert test_scaled[0, 2] == pytest.approx(expected_med, abs=1e-5)


@pytest.mark.parametrize(
    "orig_len,win_size,step",
    [
        (100, 32, 32),  # non-divisible non-overlapping (FM1)
        (157, 48, 16),  # non-divisible overlapping (FM1)
        (50, 96, 96),  # shorter than win_size (FM1)
        (192, 96, 96),  # exact multiple
    ],
)
def test_sliding_window_non_divisible_and_reconstruct(
    orig_len: int, win_size: int, step: int
) -> None:
    """Failure Mode #1: non-divisible lengths reconstruct exact orig_len with zero NaN/Inf."""
    rng = np.random.default_rng(123)
    data = rng.normal(size=(orig_len, 3)).astype(np.float32)
    labels = (rng.random(orig_len) > 0.9).astype(np.float32)

    ds = SlidingWindowDataset(data, labels=labels, win_size=win_size, step=step)
    assert len(ds) >= 1
    w0, y0 = ds[0]
    assert w0.shape == (win_size, 3)
    assert y0.shape == (win_size,)

    # Simulate per-point scores per window
    win_scores = np.stack([np.ones(win_size) * (i + 1) for i in range(len(ds))], axis=0)
    point_scores = reconstruct_point_scores(
        win_scores, orig_len=orig_len, win_size=win_size, step=step
    )
    assert point_scores.shape == (orig_len,)
    assert np.isfinite(point_scores).all()

    # If 1D window scores are passed, broadcasting also produces exact orig_len
    win_scores_1d = np.arange(1, len(ds) + 1, dtype=np.float32)
    point_scores_1d = reconstruct_point_scores(
        win_scores_1d, orig_len=orig_len, win_size=win_size, step=step
    )
    assert point_scores_1d.shape == (orig_len,)
    assert np.isfinite(point_scores_1d).all()


def test_adapter_no_nan_and_exact_length() -> None:
    """Validates SYNTHETIC bundle: FM1 non-divisible test length, FM3 constant channel, embargo."""
    bundle = load_tsad_splits("SYNTHETIC", win_size=96, step=96, batch_size=16, seed=42)
    assert isinstance(bundle, TSADDatasetBundle)
    assert bundle.orig_test_len % bundle.win_size != 0
    assert len(bundle.y_test) == bundle.orig_test_len
    assert bundle.metadata["embargo_gap"] == bundle.win_size
    assert len(bundle.metadata["zero_variance_channels"]) >= 1

    # Check all loaders produce finite tensors and exact reconstructed test length
    all_win_scores = []
    for loader in (bundle.train_loader, bundle.val_loader):
        for x, y in loader:
            assert x.ndim == 3 and x.shape[1:] == (bundle.win_size, bundle.n_channels)
            assert torch.isfinite(x).all()
            assert torch.isfinite(y).all()

    for x, _ in bundle.test_loader:
        assert torch.isfinite(x).all()
        all_win_scores.append(x.abs().mean(dim=-1).numpy())

    win_scores = np.concatenate(all_win_scores, axis=0)
    point_scores = reconstruct_point_scores(
        win_scores, orig_len=bundle.orig_test_len, win_size=bundle.win_size, step=bundle.step
    )
    assert len(point_scores) == len(bundle.y_test)
    assert np.isfinite(point_scores).all()

    # Also test convenience wrapper load_tsad_dataset
    tr_loader, te_loader, y_test = load_tsad_dataset(
        "SYNTHETIC", win_size=96, step=96, batch_size=16, seed=42
    )
    assert len(tr_loader) > 0 and len(te_loader) > 0
    assert len(y_test) == bundle.orig_test_len


def test_mix_dataset_loads_from_vendored_csv() -> None:
    bundle = load_tsad_splits(
        "MIX",
        win_size=96,
        step=96,
        batch_size=32,
        data_root="external/TFCdetector/data",
        max_rows=2000,
    )
    assert bundle.name == "MIX"
    assert bundle.n_channels == 4
    assert len(bundle.y_test) == bundle.orig_test_len
    assert bundle.orig_test_len > 0
    assert set(np.unique(bundle.y_test)).issubset({0.0, 1.0})


def test_missing_benchmark_dataset_raises_clear_error() -> None:
    with pytest.raises(FileNotFoundError, match="prepare_data.py"):
        load_tsad_splits("SWaT", data_root="external/TFCdetector/data")


def test_prepare_data_cli_check() -> None:
    proc = subprocess.run(
        [sys.executable, "scripts/prepare_data.py", "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "SYNTHETIC" in proc.stdout
    assert "MIX" in proc.stdout
