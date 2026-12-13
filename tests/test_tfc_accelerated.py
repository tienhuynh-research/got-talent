"""TDD test suite for accelerated TFCdetector modules, detector, and two-phase trainer."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.tfc_accelerated import (
    AcceleratedTFCConfig,
    AcceleratedTFCdetector,
    BatchedTwinFrequencyAttention,
    EnergyEarlyExitGate,
    LinearAttentionLayer,
    LinearMultiHeadAttention,
    TabFlexLinearAttention,
    TACOMemoryBank,
)


def test_tabflex_linear_attention_positivity_and_shapes() -> None:
    torch.manual_seed(42)
    kernel = TabFlexLinearAttention(eps=1e-6)
    x = torch.randn(2, 16, 8)
    phi_x = kernel.feature_map(x)
    assert phi_x.shape == x.shape
    assert torch.all(phi_x > 0.0)
    assert torch.isfinite(phi_x).all()

    attn = LinearAttentionLayer(window_size=16, d_model=32, n_heads=4, dropout=0.0)
    assert hasattr(attn, "W_Q")
    assert hasattr(attn, "W_K")
    assert hasattr(attn, "W_V")
    assert hasattr(attn, "out_proj")
    out = attn(torch.randn(3, 16, 32))
    assert out.shape == (3, 16, 32)
    assert torch.isfinite(out).all()

    # Zero input safety (FM3)
    out_zero = attn(torch.zeros(2, 16, 32))
    assert torch.isfinite(out_zero).all()

    mha = LinearMultiHeadAttention(n_head=4, d_model=32, d_k=8, d_v=8, dropout=0.0)
    assert hasattr(mha, "w_qs")
    assert hasattr(mha, "w_ks")
    assert hasattr(mha, "w_vs")
    assert hasattr(mha, "fc")
    assert hasattr(mha, "layer_norm")
    q = torch.randn(2, 10, 32)
    mha_out, _mha_attn = mha(q, q, q)
    assert mha_out.shape == (2, 10, 32)
    assert torch.isfinite(mha_out).all()


@pytest.mark.parametrize("attn_mode", ["linear", "softmax"])
@pytest.mark.parametrize("shape", [(4, 5, 96), (1, 1, 96), (2, 3, 48)])
def test_batched_tfab_vectorized_and_b1_c1_safe(
    attn_mode: str, shape: tuple[int, int, int]
) -> None:
    torch.manual_seed(0)
    bsz, n_ch, win_size = shape
    tfab = BatchedTwinFrequencyAttention(win_size=win_size, attn_mode=attn_mode, dropout=0.0)
    x = torch.randn(bsz, n_ch, win_size)
    # Inject a constant zero-variance channel if n_ch > 1 (FM3)
    if n_ch > 1:
        x[:, 0, :] = 3.14
    out = tfab(x)
    assert out.shape == (bsz, n_ch, win_size)
    assert torch.isfinite(out).all()


def test_taco_memory_bank_cold_warm_and_atomic_swap() -> None:
    torch.manual_seed(7)
    bank = TACOMemoryBank(n_memory=10, n_compressed_memory=6, fea_dim=32, shrink_thres=0.0)
    cold_ms = bank.compress_and_cache()
    assert isinstance(cold_ms, float)
    assert cold_ms >= 0.0
    assert bank.cached_mem.shape == (6, 32)

    norms = torch.linalg.norm(bank.cached_mem, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    query = torch.randn(4, 16, 32)
    warm_out = bank.read_cached(query)
    assert warm_out["output"].shape == (4, 16, 64)
    assert warm_out["attn"].shape == (4, 16, 6)
    assert torch.isfinite(warm_out["output"]).all()

    # Atomic swap with updated source memory
    new_source = torch.randn(10, 32) * 2.0
    prev_cache = bank.cached_mem.clone()
    bank.compress_and_cache(source_mem=new_source)
    assert not torch.allclose(prev_cache, bank.cached_mem)

    # Training-mode gated update
    bank.train()
    train_out = bank(query)
    assert train_out["output"].shape == (4, 16, 64)
    assert torch.isfinite(train_out["output"]).all()


def test_accelerated_config_defaults() -> None:
    cfg = AcceleratedTFCConfig()
    assert cfg.win_size == 96
    assert cfg.enc_in == 25
    assert cfg.c_out == 25
    assert cfg.n_memory == 10
    assert cfg.n_compressed_memory == 6
    assert cfg.d_model == 512
    assert cfg.n_heads == 8
    assert cfg.e_layers == 3
    assert cfg.d_ff == 512
    assert cfg.dropout == 0.1
    assert cfg.attn_mode == "linear"
    assert cfg.use_batched_tfab is True
    assert cfg.use_taco_memory is True
    assert cfg.use_early_exit is True
    assert cfg.energy_thresh is None
    assert cfg.use_amp is True
    assert cfg.max_chunk_size == 64
    assert cfg.use_torch_compile is False
    assert cfg.temperature == 0.1


def test_energy_early_exit_gate_edge_cases() -> None:
    torch.manual_seed(11)
    gate = EnergyEarlyExitGate()
    x_normal = torch.randn(4, 32, 5) * 0.1
    x_const = torch.zeros(4, 32, 5)
    for x in (x_normal, x_const):
        e_fast, s_fast = gate(x)
        assert e_fast.shape == (4,)
        assert s_fast.shape == (4, 32)
        assert torch.isfinite(e_fast).all()
        assert torch.isfinite(s_fast).all()
        assert torch.all(e_fast >= 0.0)

    cfg = AcceleratedTFCConfig(
        win_size=32,
        enc_in=5,
        c_out=5,
        n_memory=6,
        n_compressed_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        max_chunk_size=3,
    )
    model = AcceleratedTFCdetector(cfg)
    model.eval()
    x_in = torch.randn(5, 32, 5)

    # 0% exit edge case
    scores_0, exit_0 = model.forward_fast(x_in, energy_thresh=-1.0)
    assert scores_0.shape == (5, 32)
    assert exit_0 == pytest.approx(0.0)
    assert torch.isfinite(scores_0).all()

    # 100% exit edge case
    scores_100, exit_100 = model.forward_fast(x_in, energy_thresh=1e9)
    assert scores_100.shape == (5, 32)
    assert exit_100 == pytest.approx(1.0)
    assert torch.isfinite(scores_100).all()


def test_accelerated_detector_chunking_and_amp_fm4() -> None:
    torch.manual_seed(3)
    cfg = AcceleratedTFCConfig(
        win_size=32,
        enc_in=6,
        c_out=6,
        n_memory=6,
        n_compressed_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        max_chunk_size=4,
        use_amp=True,
    )
    model = AcceleratedTFCdetector(cfg)
    model.eval()
    x = torch.randn(10, 32, 6)
    x[:, :, 0] = 5.0  # constant sensor channel (FM3)
    scores, exit_rate = model.forward_fast(x)
    assert scores.shape == (10, 32)
    assert 0.0 <= exit_rate <= 1.0
    assert torch.isfinite(scores).all()

    out_dict = model(x[:2])
    for key in (
        "out",
        "memory_item_embedding",
        "queries",
        "mem",
        "attn",
        "new_series",
        "de_loss",
        "exit_rate",
    ):
        assert key in out_dict


def test_from_baseline_weight_transfer() -> None:
    from src.upstream_compat import UpstreamTFCBaseline

    torch.manual_seed(5)
    baseline = UpstreamTFCBaseline(
        win_size=96,
        enc_in=8,
        c_out=8,
        n_memory=6,
        d_model=32,
        n_heads=4,
        e_layers=2,
        d_ff=64,
        dropout=0.0,
    )
    baseline.eval()
    cfg = AcceleratedTFCConfig(
        win_size=96,
        enc_in=8,
        c_out=8,
        n_memory=6,
        n_compressed_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=2,
        d_ff=64,
        dropout=0.0,
    )
    accel = AcceleratedTFCdetector.from_baseline(baseline, cfg)
    accel.eval()

    # Check exact weight transfer on shared layers
    assert torch.allclose(
        accel.encoder.attn_layers[0].attn_layer.W_Q.weight,
        baseline.encoder.attn_layers[0].attn_layer.W_Q.weight,
    )
    assert torch.allclose(
        accel.weak_decoder.weight,
        baseline.weak_decoder.weight,
    )
    assert torch.allclose(
        accel.tfab.fuse_linear.weight,
        baseline.fuse_linear.weight,
    )

    x = torch.randn(2, 96, 8)
    out = accel(x)
    assert out["out"].shape == (2, 96, 8)
    assert torch.isfinite(out["out"]).all()


def test_calibration_safety_fm2() -> None:
    torch.manual_seed(17)
    cfg = AcceleratedTFCConfig(
        win_size=32,
        enc_in=4,
        c_out=4,
        n_memory=4,
        n_compressed_memory=3,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
    )
    model = AcceleratedTFCdetector(cfg)
    model.eval()

    # Validation data: normal windows low amplitude, anomalous segment high amplitude
    n_win = 12
    x_val = torch.randn(n_win, 32, 4) * 0.05
    y_val = np.zeros(n_win * 32, dtype=np.int64)
    x_val[10:] = torch.randn(2, 32, 4) * 5.0
    y_val[10 * 32 :] = 1
    val_loader = DataLoader(TensorDataset(x_val, torch.zeros(n_win)), batch_size=4)

    res = model.calibrate_early_exit_threshold(
        val_loader=val_loader,
        val_labels=y_val,
        max_f1_drop=0.005,
        orig_len=len(y_val),
        step=32,
    )
    assert "energy_thresh" in res
    assert "delta_f1" in res
    assert res["delta_f1"] >= -0.005 or res["energy_thresh"] == float("-inf")

    # Verify -inf fallback when no quantile satisfies max_f1_drop (e.g., inverted baseline_scores)
    perfect_win_scores = np.zeros((n_win, 32), dtype=np.float32)
    perfect_win_scores[10:] = 100.0
    # Make fast scores constant zeros so any fast exit destroys F1 on anomalous windows
    x_flat = torch.zeros(n_win, 32, 4)
    val_flat_loader = DataLoader(TensorDataset(x_flat, torch.zeros(n_win)), batch_size=4)
    res_unsafe = model.calibrate_early_exit_threshold(
        val_loader=val_flat_loader,
        val_labels=y_val,
        baseline_scores=perfect_win_scores,
        max_f1_drop=0.005,
        orig_len=len(y_val),
        step=32,
    )
    assert res_unsafe["energy_thresh"] == float("-inf")
    assert res_unsafe["exit_rate"] == 0.0


def test_accelerated_faster_and_valid() -> None:
    import time

    from src.upstream_compat import UpstreamTFCBaseline

    torch.manual_seed(21)
    baseline = UpstreamTFCBaseline(
        win_size=96,
        enc_in=25,
        c_out=25,
        n_memory=10,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_ff=128,
        dropout=0.0,
    )
    baseline.eval()

    cfg = AcceleratedTFCConfig(
        win_size=96,
        enc_in=25,
        c_out=25,
        n_memory=10,
        n_compressed_memory=6,
        d_model=64,
        n_heads=4,
        e_layers=2,
        d_ff=128,
        dropout=0.0,
        max_chunk_size=64,
        use_amp=False,
    )
    accel = AcceleratedTFCdetector.from_baseline(baseline, cfg)
    accel.eval()

    # Calibrate early-exit threshold on normal data + slight spike so normal windows exit > 0.3
    x_normal = torch.randn(16, 96, 25) * 0.1
    e_fast, _ = accel.early_exit_gate(x_normal)
    accel.config.energy_thresh = float(torch.quantile(e_fast, 0.75).item()) + 1e-4

    # Warmup both models
    with torch.no_grad():
        _ = baseline.compute_anomaly_score(x_normal[:4])
        _ = accel.forward_fast(x_normal[:4])

    t0 = time.perf_counter()
    with torch.no_grad():
        base_scores = baseline.compute_anomaly_score(x_normal)
    base_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with torch.no_grad():
        fast_scores, exit_rate = accel.forward_fast(x_normal)
    fast_ms = (time.perf_counter() - t1) * 1000.0

    assert base_scores.shape == (16, 96)
    assert fast_scores.shape == (16, 96)
    assert torch.isfinite(fast_scores).all()
    assert exit_rate > 0.3
    assert fast_ms < base_ms


def test_trainer_and_train_tfc_dry_run(tmp_path: Path) -> None:
    from src.trainer import TrainerConfig, TwoPhaseTFCTrainer

    cfg = TrainerConfig(
        dataset="SYNTHETIC",
        win_size=32,
        step=32,
        batch_size=8,
        phase1_epochs=1,
        phase2_epochs=1,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        n_memory=6,
        n_compressed_memory=4,
        max_steps_per_epoch=1,
        save_dir=str(tmp_path),
        seed=42,
    )
    trainer = TwoPhaseTFCTrainer(cfg)
    result = trainer.run()
    assert "phase1_loss" in result
    assert "phase2_loss" in result
    assert "cold_compress_ms" in result
    assert "calibrated_thresh" in result
    assert np.isfinite(result["phase2_loss"])

    env = os.environ.copy()
    env["PYTHONPYCACHEPREFIX"] = r"D:\antigravity\.cache\pycache"
    proc = subprocess.run(
        [
            sys.executable,
            "scripts/train_tfc.py",
            "--dry-run",
            "--save-dir",
            str(tmp_path / "cli"),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
