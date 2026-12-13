"""Shared deterministic pytest fixtures for TFCdetector test suite."""

import pytest
import torch

from src.dataset_adapter import TSADDatasetBundle, load_tsad_splits
from src.upstream_compat import UpstreamTFCBaseline


@pytest.fixture
def tiny_tsad_bundle() -> TSADDatasetBundle:
    """Fast deterministic SYNTHETIC dataset bundle with constant channel & non-divisible length."""
    return load_tsad_splits(
        "SYNTHETIC",
        win_size=96,
        step=96,
        batch_size=8,
        val_ratio=0.2,
        seed=42,
        train_len=480,
        test_len=211,
        n_channels=4,
    )


@pytest.fixture
def tiny_windows() -> torch.Tensor:
    """Deterministic tiny window batch of shape (4, 96, 4) with 1 constant channel."""
    gen = torch.Generator().manual_seed(42)
    x = torch.randn(4, 96, 4, generator=gen, dtype=torch.float32)
    x[:, :, -1] = 2.5  # explicit zero-variance constant channel
    return x


@pytest.fixture
def tiny_baseline_model() -> UpstreamTFCBaseline:
    """Fast tiny UpstreamTFCBaseline model for unit tests."""
    torch.manual_seed(42)
    return UpstreamTFCBaseline(
        win_size=96,
        enc_in=4,
        c_out=4,
        n_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        dropout=0.0,
    )
