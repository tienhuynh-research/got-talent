"""Tests for pure-PyTorch upstream compatibility layer and baseline model."""

import numpy as np
import pytest
import pywt
import torch

from src.upstream_compat import (
    HaarDWT1DForward,
    HaarDWT1DInverse,
    UpstreamTFCBaseline,
    build_dwt_pair,
    gauss_filter,
    k_means_clustering,
    residual_loss_fn,
    winsorization,
)


@pytest.mark.parametrize("length", [96, 95, 64, 48, 33, 17])
def test_haar_dwt_idwt_exact_even_and_odd_lengths(length: int) -> None:
    torch.manual_seed(0)
    dwt, idwt = build_dwt_pair(wave="haar", J=3, mode="symmetric")
    assert isinstance(dwt, HaarDWT1DForward)
    assert isinstance(idwt, HaarDWT1DInverse)

    x = torch.randn(2, 3, length, dtype=torch.float32, requires_grad=True)
    yl, yh = dwt(x)

    assert len(yh) == 3
    # Ordered finest -> coarsest
    expected_l1 = (length + 1) // 2
    expected_l2 = (expected_l1 + 1) // 2
    expected_l3 = (expected_l2 + 1) // 2
    assert yh[0].shape == (2, 3, expected_l1)
    assert yh[1].shape == (2, 3, expected_l2)
    assert yh[2].shape == (2, 3, expected_l3)
    assert yl.shape == (2, 3, expected_l3)

    # Cross-check against PyWavelets
    coeffs_pywt = pywt.wavedec(x.detach().numpy(), "haar", mode="symmetric", level=3, axis=-1)
    np.testing.assert_allclose(yl.detach().numpy(), coeffs_pywt[0], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(yh[0].detach().numpy(), coeffs_pywt[3], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(yh[1].detach().numpy(), coeffs_pywt[2], atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(yh[2].detach().numpy(), coeffs_pywt[1], atol=1e-5, rtol=1e-5)

    x_rec = idwt((yl, yh))
    assert x_rec.shape == x.shape
    max_err = (x - x_rec).abs().max().item()
    assert max_err < 1e-5, f"Reconstruction error too high for L={length}: {max_err}"

    # Verify differentiability
    x_rec.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_reconstructed_upstream_helpers() -> None:
    torch.manual_seed(7)
    # residual_loss_fn with constant zero-variance channel (FM3)
    res = torch.randn(3, 48, 4, requires_grad=True)
    res_mod = res.clone()
    res_mod[:, :, -1] = 5.0  # constant channel
    loss = residual_loss_fn(res_mod, lambda_mse=0.1, lambda_acf=1.0, acf_cutoff=2)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert loss.item() >= 0.0
    loss.backward()
    assert res.grad is not None and torch.isfinite(res.grad).all()

    # Exact zero residual gives zero loss
    zero_res = torch.zeros(2, 32, 3)
    assert residual_loss_fn(zero_res, lambda_mse=0.0, lambda_acf=1.0, acf_cutoff=2).item() == 0.0

    # winsorization on numpy and torch
    arr = np.array([[0.0, 1.0, 2.0, 3.0, 100.0], [5.0, 5.0, 5.0, 5.0, 5.0]], dtype=np.float32)
    w_np = winsorization(arr, lower_q=0.05, upper_q=0.95)
    assert isinstance(w_np, np.ndarray)
    assert w_np.shape == arr.shape
    assert np.isfinite(w_np).all()
    assert w_np[0, -1] < 100.0
    assert np.allclose(w_np[1], 5.0)

    t_in = torch.from_numpy(arr)
    w_t = winsorization(t_in, lower_q=0.05, upper_q=0.95)
    assert isinstance(w_t, torch.Tensor)
    assert w_t.shape == t_in.shape
    assert torch.isfinite(w_t).all()

    # gauss_filter on numpy and torch
    sig = torch.zeros(2, 3, 32)
    sig[:, :, 16] = 10.0
    sm_t = gauss_filter(sig, kernel_size=5, sigma=1.0)
    assert isinstance(sm_t, torch.Tensor) and sm_t.shape == sig.shape
    assert sm_t[0, 0, 16] < 10.0 and sm_t[0, 0, 15] > 0.0

    sm_np = gauss_filter(sig.numpy(), kernel_size=5, sigma=1.0)
    assert isinstance(sm_np, np.ndarray) and sm_np.shape == sig.shape

    # k_means_clustering
    feats = torch.randn(4, 12, 16)
    centers = k_means_clustering(feats, n_mem=5, d_model=16, seed=42)
    assert centers.shape == (5, 16)
    assert centers.device == feats.device
    assert torch.isfinite(centers).all()

    # Edge case: fewer samples than n_mem
    tiny_feats = torch.randn(2, 16)
    centers_tiny = k_means_clustering(tiny_feats, n_mem=5, d_model=16, seed=42)
    assert centers_tiny.shape == (5, 16)
    assert torch.isfinite(centers_tiny).all()


@pytest.mark.parametrize("batch_size,channels,win_size", [(2, 4, 96), (1, 1, 96), (2, 3, 48)])
def test_upstream_tfc_baseline_forward_and_score(
    batch_size: int, channels: int, win_size: int
) -> None:
    torch.manual_seed(42)
    model = UpstreamTFCBaseline(
        win_size=win_size,
        enc_in=channels,
        c_out=channels,
        n_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=2,
        d_ff=64,
        dropout=0.0,
    )
    x = torch.randn(batch_size, win_size, channels)
    if channels > 1:
        x[:, :, -1] = 3.0  # constant channel (FM3)

    model.train()
    out_dict = model(x)
    expected_keys = {
        "out",
        "memory_item_embedding",
        "queries",
        "mem",
        "attn",
        "new_series",
        "de_loss",
    }
    assert expected_keys.issubset(out_dict.keys())
    assert out_dict["out"].shape == (batch_size, win_size, channels)
    assert out_dict["queries"].shape == (batch_size, win_size, 32)
    assert out_dict["mem"].shape == (4, 32)
    assert out_dict["attn"].shape == (batch_size, win_size, 4)
    assert out_dict["new_series"].shape == (batch_size, win_size, channels)
    assert torch.isfinite(out_dict["out"]).all()
    assert torch.isfinite(out_dict["de_loss"])

    # Two consecutive backward steps must not fail with stale graph error
    loss1 = out_dict["out"].pow(2).mean() + out_dict["de_loss"]
    loss1.backward()
    out_dict2 = model(x)
    loss2 = out_dict2["out"].pow(2).mean() + out_dict2["de_loss"]
    loss2.backward()

    # Eval mode must not mutate memory and compute_anomaly_score returns [B, L]
    model.eval()
    mem_before = model.mem_module.mem.clone()
    scores = model.compute_anomaly_score(x, temperature=0.1)
    assert scores.shape == (batch_size, win_size)
    assert torch.isfinite(scores).all()
    assert (scores >= 0).all()
    assert torch.allclose(mem_before, model.mem_module.mem)


def test_upstream_baseline_memory_initial_and_state_dict_load(
    tiny_baseline_model: UpstreamTFCBaseline, tiny_windows: torch.Tensor
) -> None:
    model_init = UpstreamTFCBaseline(
        win_size=96,
        enc_in=4,
        c_out=4,
        n_memory=4,
        d_model=32,
        n_heads=4,
        e_layers=1,
        d_ff=64,
        memory_initial=True,
    )
    out = model_init(tiny_windows)
    assert out["memory_item_embedding"] is None
    assert out["queries"].shape == (4, 96, 32)

    # load_upstream_state_dict with strict=False (including module. prefix stripping)
    sd = {f"module.{k}": v.clone() for k, v in tiny_baseline_model.state_dict().items()}
    sd["unexpected.weight"] = torch.zeros(1)
    result = tiny_baseline_model.load_upstream_state_dict(sd, strict=False)
    assert "unexpected.weight" in result.unexpected_keys
