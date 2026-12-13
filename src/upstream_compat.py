"""Device-agnostic upstream TFCdetector compatibility layer and reconstructed helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import nn

ArrayOrTensor = np.ndarray | torch.Tensor

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


class HaarDWT1DForward(nn.Module):
    """Pure-PyTorch 1D Haar Discrete Wavelet Transform with symmetric boundary padding."""

    def __init__(self, wave: str = "haar", J: int = 3, mode: str = "symmetric") -> None:
        super().__init__()
        if wave.lower() != "haar":
            raise ValueError(f"HaarDWT1DForward only supports wave='haar', got {wave!r}")
        if mode.lower() != "symmetric":
            raise ValueError(f"HaarDWT1DForward only supports mode='symmetric', got {mode!r}")
        if J < 1:
            raise ValueError(f"J must be >= 1, got {J}")
        self.wave = "haar"
        self.J = int(J)
        self.mode = "symmetric"

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Decompose `(B, C, L)` into `(yl, yh)` where `yh` is finest -> coarsest."""
        if x.ndim < 1:
            raise ValueError(f"Expected tensor with ndim >= 1, got shape {tuple(x.shape)}")
        orig_len = x.shape[-1]
        yh: list[torch.Tensor] = []
        curr = x
        for _ in range(self.J):
            if curr.shape[-1] % 2 != 0:
                curr = torch.cat((curr, curr[..., -1:]), dim=-1)
            even = curr[..., 0::2]
            odd = curr[..., 1::2]
            lo = (even + odd) * _INV_SQRT2
            hi = (even - odd) * _INV_SQRT2
            yh.append(hi)
            curr = lo
        if not torch.jit.is_scripting():
            curr._dwt_orig_len = orig_len  # type: ignore[attr-defined]
        return curr, yh


class HaarDWT1DInverse(nn.Module):
    """Pure-PyTorch 1D Inverse Haar Discrete Wavelet Transform."""

    def __init__(self, wave: str = "haar", mode: str = "symmetric") -> None:
        super().__init__()
        if wave.lower() != "haar":
            raise ValueError(f"HaarDWT1DInverse only supports wave='haar', got {wave!r}")
        if mode.lower() != "symmetric":
            raise ValueError(f"HaarDWT1DInverse only supports mode='symmetric', got {mode!r}")
        self.wave = "haar"
        self.mode = "symmetric"

    def forward(
        self,
        coeffs: tuple[torch.Tensor, Sequence[torch.Tensor]],
        output_len: int | None = None,
    ) -> torch.Tensor:
        """Reconstruct signal from `(yl, yh)` where `yh` is ordered finest -> coarsest."""
        yl, yh = coeffs
        if not yh:
            return yl
        curr = yl
        n_levels = len(yh)
        for idx in range(n_levels - 1, -1, -1):
            hi = yh[idx]
            even = (curr + hi) * _INV_SQRT2
            odd = (curr - hi) * _INV_SQRT2
            rec = torch.stack((even, odd), dim=-1).reshape(*curr.shape[:-1], curr.shape[-1] * 2)
            if idx > 0:
                target_len = yh[idx - 1].shape[-1]
                curr = rec[..., :target_len]
            else:
                curr = rec

        target_out = output_len if output_len is not None else getattr(yl, "_dwt_orig_len", None)
        if target_out is not None:
            curr = curr[..., :target_out]
        return curr


def build_dwt_pair(
    wave: str = "haar", J: int = 3, mode: str = "symmetric"
) -> tuple[HaarDWT1DForward, HaarDWT1DInverse]:
    """Create matched pure-PyTorch forward and inverse Haar DWT1D modules."""
    return HaarDWT1DForward(wave=wave, J=J, mode=mode), HaarDWT1DInverse(wave=wave, mode=mode)


def residual_loss_fn(
    residual: torch.Tensor,
    lambda_mse: float = 0.0,
    lambda_acf: float = 1.0,
    acf_cutoff: int = 2,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reconstructed upstream residual whiteness (ACF + optional MSE) loss.

    Safe for zero-variance constant channels via `eps=1e-6` denominator floor.
    """
    if residual.ndim == 2:
        res = residual.unsqueeze(0)
    else:
        res = residual

    mse = torch.mean(res * res)
    centered = res - res.mean(dim=1, keepdim=True)
    var = (centered * centered).sum(dim=1)  # (B, C)

    acf_terms: list[torch.Tensor] = []
    seq_len = res.shape[1]
    for lag in range(1, min(acf_cutoff + 1, seq_len)):
        cov_k = (centered[:, :-lag, :] * centered[:, lag:, :]).sum(dim=1)
        acf_k = cov_k / (var + eps)
        acf_terms.append(acf_k * acf_k)

    acf_loss = torch.stack(acf_terms, dim=0).mean() if acf_terms else res.new_zeros(())
    return lambda_mse * mse + lambda_acf * acf_loss


def winsorization(x: ArrayOrTensor, lower_q: float = 0.01, upper_q: float = 0.99) -> ArrayOrTensor:
    """Clip extreme values along the last dimension using empirical quantiles."""
    if isinstance(x, np.ndarray):
        clean = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        lo = np.quantile(clean, lower_q, axis=-1, keepdims=True)
        hi = np.quantile(clean, upper_q, axis=-1, keepdims=True)
        return np.clip(clean, lo, hi).astype(x.dtype, copy=False)

    if isinstance(x, torch.Tensor):
        clean = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        lo = torch.quantile(clean.float(), lower_q, dim=-1, keepdim=True).to(clean.dtype)
        hi = torch.quantile(clean.float(), upper_q, dim=-1, keepdim=True).to(clean.dtype)
        return torch.clamp(clean, min=lo, max=hi)

    raise TypeError(f"Expected np.ndarray or torch.Tensor, got {type(x)}")


def gauss_filter(x: ArrayOrTensor, kernel_size: int = 5, sigma: float = 1.0) -> ArrayOrTensor:
    """Apply 1D Gaussian smoothing along the last axis on NumPy arrays or PyTorch tensors."""
    if kernel_size < 1:
        raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")
    if kernel_size % 2 == 0:
        kernel_size += 1
    if kernel_size == 1:
        return x.copy() if isinstance(x, np.ndarray) else x.clone()

    is_numpy = isinstance(x, np.ndarray)
    t = torch.from_numpy(x) if is_numpy else x
    orig_ndim = t.ndim
    orig_dtype = t.dtype

    if orig_ndim == 1:
        t_3d = t.unsqueeze(0).unsqueeze(0)
    elif orig_ndim == 2:
        t_3d = t.unsqueeze(0)
    elif orig_ndim == 3:
        t_3d = t
    else:
        t_3d = t.reshape(-1, 1, t.shape[-1])

    t_float = t_3d.float()
    channels = t_float.shape[1]
    half = kernel_size // 2
    coords = torch.arange(-half, half + 1, device=t_float.device, dtype=torch.float32)
    kernel_1d = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()
    weight = kernel_1d.view(1, 1, kernel_size).expand(channels, 1, kernel_size).contiguous()

    padded = F.pad(t_float, (half, half), mode="replicate")
    smoothed = F.conv1d(padded, weight, groups=channels)

    if orig_ndim == 1:
        out = smoothed.squeeze(0).squeeze(0)
    elif orig_ndim == 2:
        out = smoothed.squeeze(0)
    elif orig_ndim == 3:
        out = smoothed
    else:
        out = smoothed.reshape(t.shape)

    out = out.to(orig_dtype)
    return out.cpu().numpy() if is_numpy else out


def k_means_clustering(x: ArrayOrTensor, n_mem: int, d_model: int, seed: int = 42) -> torch.Tensor:
    """Device-safe K-Means memory initialization using scikit-learn."""
    if isinstance(x, torch.Tensor):
        device = x.device
        arr = x.detach().reshape(-1, d_model).cpu().numpy().astype(np.float64)
    else:
        device = torch.device("cpu")
        arr = np.asarray(x, dtype=np.float64).reshape(-1, d_model)

    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = arr.shape[0]
    if n_samples == 0:
        centers = np.zeros((n_mem, d_model), dtype=np.float32)
    elif n_samples < n_mem:
        n_clusters = max(1, n_samples)
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
        km.fit(arr)
        reps = math.ceil(n_mem / n_clusters)
        centers = np.tile(km.cluster_centers_, (reps, 1))[:n_mem].astype(np.float32)
    else:
        km = KMeans(n_clusters=n_mem, random_state=seed, n_init=10)
        km.fit(arr)
        centers = km.cluster_centers_.astype(np.float32)

    return torch.from_numpy(centers).to(device=device, dtype=torch.float32)


class ConvBlock1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Encoder1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        self.conv = ConvBlock1d(in_channels, out_channels)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.pool is not None:
            x = self.pool(x)
        return x


class Decoder1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = ConvBlock1d(in_channels, out_channels)

    def forward(self, x1: torch.Tensor) -> torch.Tensor:
        x1 = self.upsample(x1)
        return self.conv(x1)


class UNet1d(nn.Module):
    """1D U-Net for wavelet coefficient processing with device-safe padding for arbitrary length."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.inc = ConvBlock1d(in_channels, 16)
        self.enc1 = Encoder1d(16, 32, pool=True)
        self.enc2 = Encoder1d(32, 64, pool=True)
        self.center = ConvBlock1d(64, 64)
        self.dec2 = Decoder1d(64, 32)
        self.dec1 = Decoder1d(32, 16)
        self.outc = nn.Conv1d(16, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_len = x.shape[-1]
        pad_len = (4 - (orig_len % 4)) % 4
        if orig_len < 4:
            pad_len = 4 - orig_len
        if pad_len > 0:
            x = F.pad(x, (0, pad_len), mode="replicate")

        x1 = self.inc(x)
        x2 = self.enc1(x1)
        x3 = self.enc2(x2)
        x4 = self.center(x3)
        x5 = self.dec2(x4)
        x6 = self.dec1(x5)
        x7 = self.outc(x6)
        return x7[..., :orig_len]


class Attention(nn.Module):
    def __init__(
        self,
        window_size: int,
        mask_flag: bool = False,
        scale: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.mask_flag = mask_flag
        self.scale = scale
        self.dropout = nn.Dropout(p=dropout)

    def forward(
        self,
        queries: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _, _, _, head_dim = queries.shape
        scale = self.scale if self.scale is not None else 1.0 / math.sqrt(head_dim)
        attn_scores = torch.einsum("nlhd,nshd->nhls", queries, keys)
        attn_weights = self.dropout(torch.softmax(scale * attn_scores, dim=-1))
        updated_values = torch.einsum("nhls,nshd->nlhd", attn_weights, values)
        return updated_values.contiguous()


class AttentionLayer(nn.Module):
    def __init__(
        self,
        window_size: int,
        d_model: int,
        n_heads: int,
        d_keys: int | None = None,
        d_values: int | None = None,
        mask_flag: bool = False,
        scale: float | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_keys = d_keys if d_keys is not None else (d_model // n_heads)
        self.d_values = d_values if d_values is not None else (d_model // n_heads)
        self.n_heads = n_heads
        self.d_model = d_model

        self.W_Q = nn.Linear(self.d_model, self.n_heads * self.d_keys)
        self.W_K = nn.Linear(self.d_model, self.n_heads * self.d_keys)
        self.W_V = nn.Linear(self.d_model, self.n_heads * self.d_values)
        self.out_proj = nn.Linear(self.n_heads * self.d_values, self.d_model)
        self.attn = Attention(
            window_size=window_size, mask_flag=mask_flag, scale=scale, dropout=dropout
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n_batch, seq_len, _ = x.shape
        q = self.W_Q(x).contiguous().view(n_batch, seq_len, self.n_heads, -1)
        k = self.W_K(x).contiguous().view(n_batch, seq_len, self.n_heads, -1)
        v = self.W_V(x).contiguous().view(n_batch, seq_len, self.n_heads, -1)
        updated_v = self.attn(q, k, v)
        out = updated_v.view(n_batch, seq_len, -1)
        return self.out_proj(out)


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature: float, attn_dropout: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)
        self.softmax = nn.Softmax(dim=2)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn = torch.bmm(q, k.transpose(1, 2)) / self.temperature
        attn = self.dropout(self.softmax(attn))
        output = torch.bmm(attn, v)
        return output, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k)
        self.w_ks = nn.Linear(d_model, n_head * d_k)
        self.w_vs = nn.Linear(d_model, n_head * d_v)
        nn.init.normal_(self.w_qs.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_v)))
        self.attention = ScaledDotProductAttention(temperature=math.sqrt(d_k))
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(n_head * d_v, d_model)
        nn.init.xavier_normal_(self.fc.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, _ = q.size()
        len_k, len_v = k.size(1), v.size(1)
        residual = q
        q = self.w_qs(q).view(sz_b, len_q, n_head, d_k)
        k = self.w_ks(k).view(sz_b, len_k, n_head, d_k)
        v = self.w_vs(v).view(sz_b, len_v, n_head, d_v)
        q = q.permute(2, 0, 1, 3).contiguous().view(-1, len_q, d_k)
        k = k.permute(2, 0, 1, 3).contiguous().view(-1, len_k, d_k)
        v = v.permute(2, 0, 1, 3).contiguous().view(-1, len_v, d_v)
        output, attn = self.attention(q, k, v)
        output = output.view(n_head, sz_b, len_q, d_v)
        output = output.permute(1, 2, 0, 3).contiguous().view(sz_b, len_q, -1)
        output = self.dropout(self.fc(output))
        output = self.layer_norm(output + residual)
        return output, attn


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_in: int, d_hid: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = self.w_2(F.relu(self.w_1(x.transpose(1, 2)))).transpose(1, 2)
        output = self.dropout(output)
        return self.layer_norm(output + residual)


class EncoderLayer_selfattn(nn.Module):
    def __init__(
        self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v, dropout=dropout)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        enc_output, enc_slf_attn = self.slf_attn(enc_input, enc_input, enc_input)
        enc_output = self.pos_ffn(enc_output)
        return enc_output, enc_slf_attn


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros((max_len, d_model), dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        _2i = torch.arange(0, d_model, step=2, dtype=torch.float32)
        div_term = 10000.0 ** (_2i / d_model)
        pe[:, 0::2] = torch.sin(pos / div_term)
        if d_model > 1:
            pe[:, 1::2] = torch.cos(pos / div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, in_dim: int, d_model: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels=in_dim,
            out_channels=d_model,
            kernel_size=3,
            padding=1,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.permute(0, 2, 1)).transpose(1, 2)


class InputEmbedding(nn.Module):
    def __init__(
        self,
        in_dim: int,
        d_model: int,
        device: torch.device | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.device = device
        self.token_embedding = TokenEmbedding(in_dim=in_dim, d_model=d_model)
        self.pos_embedding = PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.pos_embedding(x).to(device=x.device, dtype=x.dtype)
        return self.dropout(self.token_embedding(x) + pos)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        attn: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        d_ff = d_ff if d_ff is not None else 4 * d_model
        self.attn_layer = attn
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.attn_layer(x)
        x = x + self.dropout(out)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))
        return self.norm2(x + y)


class Encoder(nn.Module):
    def __init__(self, attn_layers: list[nn.Module], norm_layer: nn.Module | None = None) -> None:
        super().__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for attn_layer in self.attn_layers:
            x = attn_layer(x)
        if self.norm is not None:
            x = self.norm(x)
        return x


class MemoryModule(nn.Module):
    """Device-agnostic MemoryModule with registered `mem` buffer."""

    def __init__(
        self,
        n_memory: int,
        fea_dim: int,
        shrink_thres: float = 0.0025,
        device: torch.device | None = None,
        memory_init_embedding: torch.Tensor | None = None,
        phase_type: str | None = None,
        dataset_name: str | None = None,
    ) -> None:
        super().__init__()
        self.n_memory = n_memory
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.device = device
        self.phase_type = phase_type
        self.dataset_name = dataset_name

        self.U = nn.Linear(fea_dim, fea_dim)
        self.W = nn.Linear(fea_dim, fea_dim)

        if memory_init_embedding is not None:
            init_mem = memory_init_embedding.detach().clone().float()
        else:
            init_mem = F.normalize(torch.rand((n_memory, fea_dim), dtype=torch.float32), dim=1)
        self.register_buffer("mem", init_mem)

    def hard_shrink_relu(
        self, x: torch.Tensor, lambd: float = 0.0025, epsilon: float = 1e-12
    ) -> torch.Tensor:
        return (F.relu(x - lambd) * x) / (torch.abs(x - lambd) + epsilon)

    def get_attn_score(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        attn = torch.matmul(query, key.to(device=query.device, dtype=query.dtype).t())
        attn = F.softmax(attn, dim=-1)
        if self.shrink_thres > 0:
            attn = self.hard_shrink_relu(attn, self.shrink_thres)
            attn = F.normalize(attn, p=1, dim=1)
        return attn

    def read(self, query: torch.Tensor, mem: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        mem_ref = (
            (self.mem if mem is None else mem).detach().to(device=query.device, dtype=query.dtype)
        )
        attn = self.get_attn_score(query, mem_ref)
        add_memory = torch.matmul(attn, mem_ref)
        read_query = torch.cat((query, add_memory), dim=1)
        return {"output": read_query, "attn": attn}

    def update(self, query: torch.Tensor) -> torch.Tensor:
        mem_cur = self.mem.detach().to(device=query.device, dtype=query.dtype)
        attn = self.get_attn_score(mem_cur, query.detach())
        add_mem = torch.matmul(attn, query.detach())
        update_gate = torch.sigmoid(self.U(mem_cur) + self.W(add_mem))
        new_mem = (1.0 - update_gate) * mem_cur + update_gate * add_mem
        with torch.no_grad():
            self.mem.copy_(new_mem.detach().to(device=self.mem.device, dtype=self.mem.dtype))
        return new_mem

    def forward(self, query: torch.Tensor) -> dict[str, torch.Tensor]:
        s = query.shape
        ndim = len(s)
        flat_q = query.contiguous().view(-1, s[-1])

        if self.training and self.phase_type != "test":
            self.update(flat_q)

        outs = self.read(flat_q)
        read_query, attn = outs["output"], outs["attn"]

        if ndim == 2:
            pass
        elif ndim == 3:
            read_query = read_query.view(s[0], s[1], 2 * s[2])
            attn = attn.view(s[0], s[1], self.n_memory)
        else:
            raise TypeError(f"Expected 2D or 3D query tensor, got {ndim}D")

        return {
            "output": read_query,
            "attn": attn,
            "memory_init_embedding": self.mem,
        }


class UpstreamTFCBaseline(nn.Module):
    """Faithful device-agnostic re-implementation of upstream TFCdetector's `TransformerVar`."""

    def __init__(
        self,
        win_size: int = 96,
        enc_in: int = 25,
        c_out: int = 25,
        n_memory: int = 10,
        shrink_thres: float = 0.0,
        d_model: int = 512,
        n_heads: int = 8,
        e_layers: int = 3,
        d_ff: int = 512,
        dropout: float = 0.1,
        activation: str = "gelu",
        device: torch.device | None = None,
        memory_init_embedding: torch.Tensor | None = None,
        memory_initial: bool = False,
        phase_type: str | None = None,
        dataset_name: str | None = None,
    ) -> None:
        super().__init__()
        self.win_size = int(win_size)
        self.enc_in = int(enc_in)
        self.c_out = int(c_out)
        self.n_memory = int(n_memory)
        self.d_model = int(d_model)
        self.memory_initial = bool(memory_initial)

        self.embedding = InputEmbedding(
            in_dim=enc_in, d_model=d_model, dropout=dropout, device=device
        )
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(win_size, d_model, n_heads, dropout=dropout),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
        )
        self.mem_module = MemoryModule(
            n_memory=n_memory,
            fea_dim=d_model,
            shrink_thres=shrink_thres,
            device=device,
            memory_init_embedding=memory_init_embedding,
            phase_type=phase_type,
            dataset_name=dataset_name,
        )
        self.weak_decoder = nn.Linear(2 * d_model, c_out)

        # AMFB: Pure-PyTorch Haar DWT J=3 + 4x UNet1d
        self.dwt, self.idwt = build_dwt_pair(wave="haar", J=3, mode="symmetric")
        self.unet1d_model = nn.ModuleList([UNet1d(enc_in, enc_in) for _ in range(4)])

        # TFAB: Global and local frequency attention
        self.atten_l = nn.ModuleList(
            [EncoderLayer_selfattn(256, 512, 8, 64, 64, dropout=0.1) for _ in range(1)]
        )
        self.atten_g = nn.ModuleList(
            [EncoderLayer_selfattn(256, 512, 8, 64, 64, dropout=0.1) for _ in range(1)]
        )

        # Dynamic TFAB shapes (identical to upstream for win_size=96)
        global_rfft_bins = (max(self.win_size - 1, 1) // 2) + 1
        global_in_dim = 2 * global_rfft_bins

        if self.win_size >= 24:
            local_kernel, local_stride = 24, 8
        else:
            local_kernel = max(2, self.win_size // 2)
            local_stride = max(1, local_kernel // 3)
        self._local_unfold = nn.Unfold(
            kernel_size=(1, local_kernel), dilation=1, padding=0, stride=(1, local_stride)
        )
        n_patches = (self.win_size - local_kernel) // local_stride + 1
        local_in_dim = 2 * (local_kernel // 2 + 1)

        self.emb_local = nn.Sequential(nn.Linear(local_in_dim, 256), nn.Tanh())
        self.f_local_ad = nn.Conv1d(in_channels=n_patches, out_channels=1, kernel_size=1)
        self.fuse_linear = nn.Linear(self.win_size * 2, self.win_size)
        self.out_linear_l = nn.Sequential(nn.Linear(256, self.win_size), nn.Tanh())
        self.emb_global = nn.Sequential(nn.Linear(global_in_dim, 256), nn.Tanh())
        self.out_linear_g = nn.Sequential(nn.Linear(256, self.win_size), nn.Tanh())

    def get_conditon(self, x: torch.Tensor) -> torch.Tensor:
        """Channel-level global & local FFT attention (upstream TFAB)."""
        f_global = torch.fft.rfft(x[:, :, :-1], dim=-1)
        f_global = torch.cat((f_global.real, f_global.imag), dim=-1)
        f_global = self.emb_global(f_global)
        for enc_layer in self.atten_g:
            f_global, _ = enc_layer(f_global)
        f_global = self.out_linear_g(f_global)

        x_l = x.view(x.shape[0], 1, 1, -1).clone()
        x_l[:, :, :, -1] = 0
        unfold_x = self._local_unfold(x_l).transpose(1, 2)
        f_local = torch.fft.rfft(unfold_x, dim=-1)
        f_local = torch.cat((f_local.real, f_local.imag), dim=-1)
        f_local = self.emb_local(f_local)
        for enc_layer in self.atten_l:
            f_local, _ = enc_layer(f_local)
        f_local = self.out_linear_l(f_local)
        f_local = self.f_local_ad(f_local)

        return self.fuse_linear(torch.cat((f_local, f_global), dim=-1))

    def forward(self, x: torch.Tensor) -> dict[str, Any]:
        """Forward pass matching upstream `TransformerVar` dictionary output."""
        seq_len = x.shape[1]
        tmp = x.permute(0, 2, 1)  # (B, C, L)

        # AMFB: Wavelet decomposition + per-band UNet1d
        tmp_l, tmp_h = self.dwt(tmp)
        tmp_coefs = [tmp_l] + list(tmp_h)
        new_coefs: list[torch.Tensor] = []
        de_loss = x.new_zeros(())
        for i, series in enumerate(tmp_coefs):
            series_unet = self.unet1d_model[i](series)
            new_coefs.append(series_unet)
            de_loss = de_loss + torch.pow(series_unet - series, 2).mean()

        new_series_out_wave = self.idwt((new_coefs[0], new_coefs[1:]), output_len=seq_len)

        # TFAB: O(C) channel loop (faithfully preserved for baseline comparison)
        new_series_channels = torch.unbind(new_series_out_wave, dim=1)
        frequent_series_out = [
            self.get_conditon(series.unsqueeze(1)) for series in new_series_channels
        ]
        # squeeze(2) preserves B=1 and C=1 unlike upstream .squeeze()
        new_series_out = torch.stack(frequent_series_out, dim=1).squeeze(2)
        x_tf = new_series_out.permute(0, 2, 1)  # (B, L, C)

        emb = self.embedding(x_tf)
        queries = out = self.encoder(emb)

        outputs = self.mem_module(out)
        out, attn, memory_item_embedding = (
            outputs["output"],
            outputs["attn"],
            outputs["memory_init_embedding"],
        )
        mem = self.mem_module.mem

        if self.memory_initial:
            return {
                "out": out,
                "memory_item_embedding": None,
                "queries": queries,
                "mem": mem,
                "new_series": new_series_out_wave.permute(0, 2, 1),
            }

        out = self.weak_decoder(out)
        return {
            "out": out,
            "memory_item_embedding": memory_item_embedding,
            "queries": queries,
            "mem": mem,
            "attn": attn,
            "new_series": new_series_out_wave.permute(0, 2, 1),
            "de_loss": de_loss,
        }

    def compute_anomaly_score(self, x: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
        """Compute per-timestep anomaly score `(B, L)` matching upstream `solver.py`."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            out_dict = self.forward(x)
            output = out_dict["out"]
            queries = out_dict["queries"]
            mem_items = out_dict["mem"]

            rec_loss = torch.mean(torch.abs(x - output), dim=-1)  # (B, L)

            bsz, seq_len, d_model = queries.shape
            flat_q = queries.contiguous().view(-1, d_model)
            mem_ref = mem_items.to(device=flat_q.device, dtype=flat_q.dtype)
            sim = torch.softmax(torch.matmul(flat_q, mem_ref.t()), dim=-1)
            _, nearest_idx = torch.topk(sim, 1, dim=1)
            nearest_mem = mem_ref[nearest_idx.squeeze(1)]
            gathering_loss = torch.sum((flat_q - nearest_mem) ** 2, dim=-1).view(bsz, seq_len)

            latent_score = torch.softmax(gathering_loss / max(temperature, 1e-6), dim=-1)
            scores = latent_score * rec_loss
            scores = torch.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        if was_training:
            self.train()
        return scores

    def load_upstream_state_dict(
        self, state_dict: dict[str, torch.Tensor], strict: bool = False
    ) -> Any:
        """Load an upstream checkpoint dict (stripping `module.` prefixes cleanly)."""
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            key = k.removeprefix("module.")
            if key == "mem_module.mem" and v.shape == self.mem_module.mem.shape:
                with torch.no_grad():
                    self.mem_module.mem.copy_(v.to(self.mem_module.mem.device))
            cleaned[key] = v
        return self.load_state_dict(cleaned, strict=strict)
