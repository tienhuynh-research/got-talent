"""TDD tests for src/profiler_benchmark.py."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.profiler_benchmark import (
    BlockProfiler,
    ComplexityAnalyzer,
    ProfileReport,
    profile_model,
)


class _DummyBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, delay_s: float = 0.0) -> None:
        super().__init__()
        self.proj = nn.Linear(in_dim, out_dim)
        self.delay_s = delay_s

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        return self.proj(x)


class _MockTFCModel(nn.Module):
    """Minimal mock model with canonical TFC submodule names + cold warmup simulation."""

    def __init__(self, win_size: int = 32, n_channels: int = 4, d_model: int = 16) -> None:
        super().__init__()
        self.win_size = win_size
        self.n_channels = n_channels
        self.d_model = d_model
        self.calls = 0

        self.dwt = _DummyBlock(n_channels, n_channels)
        self.batched_tfab = _DummyBlock(n_channels, n_channels, delay_s=0.002)
        self.encoder = _DummyBlock(n_channels, d_model, delay_s=0.001)
        self.mem_module = _DummyBlock(d_model, d_model)
        self.weak_decoder = _DummyBlock(d_model, n_channels)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        self.calls += 1
        # Simulate expensive first-call cold compilation/init overhead
        if self.calls == 1:
            time.sleep(0.025)
        h = self.dwt(x)
        h = self.batched_tfab(h)
        h = self.encoder(h)
        h = self.mem_module(h)
        out = self.weak_decoder(h)
        return {"out": out}

    def compute_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward(x)["out"]
        return torch.mean((out - x) ** 2, dim=-1)


def test_profile_report_fields_and_to_dict() -> None:
    report = ProfileReport(
        f1=0.81,
        raw_f1=0.72,
        aff_f1=0.85,
        aff_p=0.84,
        aff_r=0.86,
        v_roc=0.91,
        v_pr=0.88,
        r_auc_roc=0.90,
        r_auc_pr=0.87,
        ms_per_win=0.5,
        win_per_sec=2000.0,
        peak_vram_mb=12.5,
        model_name="TFCdetector_Accelerated",
        dataset="SYNTHETIC",
        cold_ms=25.0,
        p50_ms_per_win=0.49,
        p95_ms_per_win=0.55,
        p99_ms_per_win=0.60,
        train_s_per_epoch=1.2,
        exit_rate=0.45,
        nll=0.22,
        brier=0.08,
        ece=0.03,
        block_breakdown_pct={
            "AMFB": 10.0,
            "TFAB": 40.0,
            "TemporalEncoder": 30.0,
            "MemoryStorage": 10.0,
            "WeakDecoder": 10.0,
        },
        attention_pairs=5000,
        estimated_flops_per_win=1.5e6,
        device="cpu",
        metadata={"seed": 42},
    )
    as_dict = report.to_dict()
    expected_keys = {
        "f1",
        "raw_f1",
        "aff_f1",
        "aff_p",
        "aff_r",
        "v_roc",
        "v_pr",
        "r_auc_roc",
        "r_auc_pr",
        "ms_per_win",
        "win_per_sec",
        "peak_vram_mb",
        "model_name",
        "dataset",
        "cold_ms",
        "p50_ms_per_win",
        "p95_ms_per_win",
        "p99_ms_per_win",
        "train_s_per_epoch",
        "exit_rate",
        "nll",
        "brier",
        "ece",
        "block_breakdown_pct",
        "attention_pairs",
        "estimated_flops_per_win",
        "device",
        "metadata",
    }
    assert expected_keys.issubset(as_dict.keys())
    assert as_dict["model_name"] == "TFCdetector_Accelerated"
    assert as_dict["exit_rate"] == pytest.approx(0.45)


def test_block_profiler_captures_canonical_blocks() -> None:
    model = _MockTFCModel()
    x = torch.randn(4, 32, 4)

    with BlockProfiler(model) as bp:
        _ = model(x)

    breakdown = bp.summary()
    assert "pct" in breakdown and "ms" in breakdown
    for block_name in ("AMFB", "TFAB", "TemporalEncoder", "MemoryStorage", "WeakDecoder"):
        assert block_name in breakdown["pct"]
        assert block_name in breakdown["ms"]
        assert breakdown["ms"][block_name] >= 0.0

    total_pct = sum(breakdown["pct"].values())
    assert total_pct == pytest.approx(100.0, abs=1e-2)
    assert breakdown["pct"]["TFAB"] > 0.0


def test_complexity_analyzer_compares_quadratic_accel_tfm() -> None:
    analyzer = ComplexityAnalyzer()
    quad = analyzer.analyze_quadratic_tfc(
        win_size=96, n_channels=25, d_model=512, e_layers=3, n_memory=10
    )
    accel = analyzer.analyze_accelerated_tfc(
        win_size=96,
        n_channels=25,
        d_model=512,
        e_layers=3,
        n_compressed_memory=6,
        attn_mode="linear",
        exit_rate=0.4,
    )
    tfm = analyzer.analyze_tabular_tfm(
        n_support=500, n_features=200, method="taco", n_latent_rows=64
    )

    assert accel["attention_pairs"] < quad["attention_pairs"]
    assert accel["estimated_flops_per_win"] < quad["estimated_flops_per_win"]
    assert tfm["attention_pairs"] > 0
    assert tfm["estimated_flops_per_win"] > 0


def test_profiler_measures_latency_after_warmup() -> None:
    torch.manual_seed(0)
    win_size = 32
    n_channels = 4
    n_windows = 8
    orig_len = n_windows * win_size

    x = torch.randn(n_windows, win_size, n_channels)
    y_test = np.zeros(orig_len, dtype=np.int64)
    y_test[40:55] = 1

    loader = DataLoader(TensorDataset(x), batch_size=4, shuffle=False)
    model = _MockTFCModel(win_size=win_size, n_channels=n_channels, d_model=16)

    report = profile_model(
        model=model,
        test_loader=loader,
        y_test=y_test,
        warmup_iters=2,
        repeats=3,
        orig_len=orig_len,
        win_size=win_size,
        step=win_size,
        model_name="MockTFC",
        dataset="SYNTHETIC",
    )

    assert isinstance(report, ProfileReport)
    assert report.model_name == "MockTFC"
    assert report.dataset == "SYNTHETIC"
    assert report.cold_ms > report.ms_per_win
    assert report.ms_per_win > 0.0
    assert report.p50_ms_per_win > 0.0
    assert report.p95_ms_per_win >= report.p50_ms_per_win
    assert report.p99_ms_per_win >= report.p95_ms_per_win
    assert report.win_per_sec == pytest.approx(1000.0 / report.ms_per_win, rel=1e-3)
    assert report.peak_vram_mb >= 0.0
    assert 0.0 <= report.f1 <= 1.0
    assert 0.0 <= report.raw_f1 <= 1.0
    assert 0.0 <= report.aff_f1 <= 1.0
    assert report.attention_pairs > 0
    assert report.estimated_flops_per_win > 0.0
    assert set(report.block_breakdown_pct.keys()) >= {
        "AMFB",
        "TFAB",
        "TemporalEncoder",
        "MemoryStorage",
        "WeakDecoder",
    }
