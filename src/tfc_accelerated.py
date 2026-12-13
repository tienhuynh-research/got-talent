"""Accelerated TFCdetector implementation with TabFlex linear attention,
Batched Twin-Frequency Attention, TACO Memory Compression, and Energy Early-Exit.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class AcceleratedTFCConfig:
    """Configuration for ``AcceleratedTFCdetector``."""

    win_size: int = 96
    enc_in: int = 25
    c_out: int = 25
    n_memory: int = 10
    n_compressed_memory: int = 6
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 3
    d_ff: int = 512
    dropout: float = 0.1
    attn_mode: str = "linear"
    use_batched_tfab: bool = True
    use_taco_memory: bool = True
    use_early_exit: bool = True
    energy_thresh: float | None = None
    use_amp: bool = True
    max_chunk_size: int = 64
    use_torch_compile: bool = False
    temperature: float = 0.1
    shrink_thres: float = 0.0
    activation: str = "gelu"


# ---------------------------------------------------------------------------
# Pure-PyTorch Haar DWT / IDWT (J=3, symmetric) for standalone & device-safe use
# ---------------------------------------------------------------------------


def _sym_pad_1d(x: torch.Tensor, pad_left: int, pad_right: int) -> torch.Tensor:
    """Symmetric 1D reflection-style padding safe for short signals on CPU/GPU."""
    length = x.shape[-1]
    if pad_left == 0 and pad_right == 0:
        return x
    idx = torch.arange(-pad_left, length + pad_right, device=x.device)
    # Mirror indices at boundaries: ..., 1, 0, 0, 1, ..., L-1, L-1, L-2, ...
    period = 2 * length
    idx = idx.remainder(period)
    idx = torch.where(idx >= length, period - 1 - idx, idx)
    return x.index_select(-1, idx)


class _PureHaarDWT1DForward(nn.Module):
    """Pure-PyTorch 1D Haar DWT matching ``pytorch_wavelets.DWT1DForward`` shapes."""

    def __init__(self, J: int = 3) -> None:
        super().__init__()
        self.J = J
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.register_buffer("lo", torch.tensor([inv_sqrt2, inv_sqrt2], dtype=torch.float32))
        self.register_buffer("hi", torch.tensor([-inv_sqrt2, inv_sqrt2], dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        # x: (B, C, L)
        yh: list[torch.Tensor] = []
        cur = x
        lo = self.lo.to(dtype=x.dtype, device=x.device).view(1, 1, 2)
        hi = self.hi.to(dtype=x.dtype, device=x.device).view(1, 1, 2)
        for _ in range(self.J):
            if cur.shape[-1] % 2 != 0:
                cur = _sym_pad_1d(cur, 0, 1)
            b, c, length = cur.shape
            flat = cur.reshape(b * c, 1, length)
            yl_flat = F.conv1d(flat, lo, stride=2)
            yh_flat = F.conv1d(flat, hi, stride=2)
            cur = yl_flat.reshape(b, c, -1)
            yh.append(yh_flat.reshape(b, c, -1))
        return cur, yh


class _PureHaarDWT1DInverse(nn.Module):
    """Pure-PyTorch 1D Haar IDWT matching ``pytorch_wavelets.DWT1DInverse``."""

    def __init__(self) -> None:
        super().__init__()
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        self.register_buffer("lo", torch.tensor([inv_sqrt2, inv_sqrt2], dtype=torch.float32))
        self.register_buffer("hi", torch.tensor([-inv_sqrt2, inv_sqrt2], dtype=torch.float32))

    def forward(self, coeffs: tuple[torch.Tensor, list[torch.Tensor]]) -> torch.Tensor:
        yl, yh = coeffs
        cur = yl
        lo = self.lo.to(dtype=yl.dtype, device=yl.device).view(1, 1, 2)
        hi = self.hi.to(dtype=yl.dtype, device=yl.device).view(1, 1, 2)
        for detail in reversed(yh):
            min_len = min(cur.shape[-1], detail.shape[-1])
            c_l = cur[..., :min_len]
            d_l = detail[..., :min_len]
            b, c, _ = c_l.shape
            rec = F.conv_transpose1d(
                c_l.reshape(b * c, 1, min_len), lo, stride=2
            ) + F.conv_transpose1d(d_l.reshape(b * c, 1, min_len), hi, stride=2)
            cur = rec.reshape(b, c, -1)
        return cur


# ---------------------------------------------------------------------------
# 1. TabFlex Linear Attention (Eq. 4 / Theorem 1)
# ---------------------------------------------------------------------------


class TabFlexLinearAttention(nn.Module):
    """TabFlex positive-kernel linear attention:

    ``phi(x) = elu(x) + 1.0 + eps``
    ``S = K_phi^T V``, ``z = sum(K_phi)``, ``out = (Q_phi S) / (Q_phi z)``.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def feature_map(self, x: torch.Tensor) -> torch.Tensor:
        return F.elu(x) + 1.0 + self.eps

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Compute linear attention on ``(..., L, D_k)`` queries/keys and ``(..., L, D_v)`` values."""
        orig_dtype = q.dtype
        # Compute kernel contractions in fp32 to prevent fp16 overflow under AMP
        q_phi = self.feature_map(q.float())
        k_phi = self.feature_map(k.float())
        v_f = v.float()

        kv_state = torch.matmul(k_phi.transpose(-2, -1), v_f)  # (..., D_k, D_v)
        k_sum = k_phi.sum(dim=-2, keepdim=True)  # (..., 1, D_k)
        num = torch.matmul(q_phi, kv_state)  # (..., L, D_v)
        den = torch.matmul(q_phi, k_sum.transpose(-2, -1)).clamp_min(self.eps)  # (..., L, 1)
        out = num / den
        return out.to(dtype=orig_dtype)


class LinearAttentionLayer(nn.Module):
    """Drop-in O(L) linear attention replacement for upstream ``AttentionLayer``."""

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
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.mask_flag = mask_flag
        self.scale = scale
        self.d_keys = d_keys if d_keys is not None else (d_model // n_heads)
        self.d_values = d_values if d_values is not None else (d_model // n_heads)
        self.n_heads = n_heads
        self.d_model = d_model

        self.W_Q = nn.Linear(self.d_model, self.n_heads * self.d_keys)
        self.W_K = nn.Linear(self.d_model, self.n_heads * self.d_keys)
        self.W_V = nn.Linear(self.d_model, self.n_heads * self.d_values)
        self.out_proj = nn.Linear(self.n_heads * self.d_values, self.d_model)
        self.attn = TabFlexLinearAttention(eps=eps)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.W_Q(x).view(bsz, seq_len, self.n_heads, self.d_keys).transpose(1, 2)
        k = self.W_K(x).view(bsz, seq_len, self.n_heads, self.d_keys).transpose(1, 2)
        v = self.W_V(x).view(bsz, seq_len, self.n_heads, self.d_values).transpose(1, 2)

        updated = self.attn(q, k, v)  # (B, H, L, d_values)
        updated = self.dropout(updated)
        out = updated.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.out_proj(out)


class _SoftmaxAttentionAdapter(nn.Module):
    """Standard scaled dot-product attention compatible with upstream MultiHeadAttention."""

    def __init__(self, temperature: float, attn_dropout: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        attn = torch.matmul(q, k.transpose(-2, -1)) / self.temperature
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, v)
        return out, attn


class LinearMultiHeadAttention(nn.Module):
    """Drop-in replacement for upstream ``MultiHeadAttention`` in TFAB."""

    def __init__(
        self,
        n_head: int,
        d_model: int,
        d_k: int,
        d_v: int,
        dropout: float = 0.1,
        attn_mode: str = "linear",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.attn_mode = attn_mode

        self.w_qs = nn.Linear(d_model, n_head * d_k)
        self.w_ks = nn.Linear(d_model, n_head * d_k)
        self.w_vs = nn.Linear(d_model, n_head * d_v)
        nn.init.normal_(self.w_qs.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_ks.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_k)))
        nn.init.normal_(self.w_vs.weight, mean=0.0, std=math.sqrt(2.0 / (d_model + d_v)))

        if attn_mode == "linear":
            self.attention: nn.Module = TabFlexLinearAttention(eps=eps)
        elif attn_mode == "softmax":
            self.attention = _SoftmaxAttentionAdapter(
                temperature=math.sqrt(d_k), attn_dropout=dropout
            )
        else:
            raise ValueError(f"Unsupported attn_mode={attn_mode!r}; expected 'linear' or 'softmax'")

        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(n_head * d_v, d_model)
        nn.init.xavier_normal_(self.fc.weight)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, len_q, _ = q.shape
        len_k = k.shape[1]
        len_v = v.shape[1]
        residual = q

        q_proj = self.w_qs(q).view(bsz, len_q, self.n_head, self.d_k).transpose(1, 2)
        k_proj = self.w_ks(k).view(bsz, len_k, self.n_head, self.d_k).transpose(1, 2)
        v_proj = self.w_vs(v).view(bsz, len_v, self.n_head, self.d_v).transpose(1, 2)

        if self.attn_mode == "linear":
            output = self.attention(q_proj, k_proj, v_proj)
            attn_weights = None
        else:
            output, attn_weights = self.attention(q_proj, k_proj, v_proj)

        output = output.transpose(1, 2).contiguous().view(bsz, len_q, -1)
        output = self.dropout(self.fc(output))
        output = self.layer_norm(output + residual)
        return output, attn_weights


class _PositionwiseFeedForward(nn.Module):
    """Matches upstream ``PositionwiseFeedForward`` parameter names (``w_1, w_2, layer_norm``)."""

    def __init__(self, d_in: int, d_hid: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_1 = nn.Conv1d(d_in, d_hid, 1)
        self.w_2 = nn.Conv1d(d_hid, d_in, 1)
        self.layer_norm = nn.LayerNorm(d_in)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.w_2(F.relu(self.w_1(x.transpose(1, 2)))).transpose(1, 2)
        out = self.dropout(out)
        return self.layer_norm(out + residual)


class _FreqEncoderLayer(nn.Module):
    """Matches upstream ``EncoderLayer_selfattn`` parameter names (``slf_attn, pos_ffn``)."""

    def __init__(
        self,
        d_model: int = 256,
        d_inner: int = 512,
        n_head: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        dropout: float = 0.1,
        attn_mode: str = "linear",
    ) -> None:
        super().__init__()
        self.slf_attn = LinearMultiHeadAttention(
            n_head=n_head,
            d_model=d_model,
            d_k=d_k,
            d_v=d_v,
            dropout=dropout,
            attn_mode=attn_mode,
        )
        self.pos_ffn = _PositionwiseFeedForward(d_model, d_inner, dropout=dropout)

    def forward(self, enc_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        enc_output, enc_slf_attn = self.slf_attn(enc_input, enc_input, enc_input)
        enc_output = self.pos_ffn(enc_output)
        return enc_output, enc_slf_attn


# ---------------------------------------------------------------------------
# 2. Batched Twin-Frequency Attention (eliminates upstream O(C) Python loop)
# ---------------------------------------------------------------------------


class BatchedTwinFrequencyAttention(nn.Module):
    """Vectorized Twin-Frequency Attention Block (TFAB).

    Reshapes ``(B, C, L) -> (B*C, 1, L)`` to eliminate upstream's O(C) Python loop,
    while preserving exact weight compatibility with upstream ``emb_global``,
    ``atten_g``, ``out_linear_g``, ``emb_local``, ``atten_l``, ``out_linear_l``,
    ``f_local_ad``, and ``fuse_linear``.
    """

    def __init__(
        self,
        win_size: int = 96,
        attn_mode: str = "linear",
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.win_size = win_size
        self.attn_mode = attn_mode

        # Global rfft input dim: rfft on x[:, :, :-1] matches upstream 96 -> 48 bins -> 96
        global_len = max(1, win_size - 1)
        global_in_dim = 2 * (global_len // 2 + 1)

        # Local unfold geometry: exact 24 / stride 8 -> 10 patches when win_size >= 24
        if win_size >= 24:
            self.local_kernel = 24
            self.local_stride = 8
        else:
            self.local_kernel = max(4, (win_size // 4) * 2)
            self.local_stride = max(2, self.local_kernel // 3)
        n_patches = (win_size - self.local_kernel) // self.local_stride + 1
        local_in_dim = 2 * (self.local_kernel // 2 + 1)

        self.unfold = nn.Unfold(
            kernel_size=(1, self.local_kernel),
            dilation=1,
            padding=0,
            stride=(1, self.local_stride),
        )

        self.atten_l = nn.ModuleList(
            [_FreqEncoderLayer(256, 512, 8, 64, 64, dropout=dropout, attn_mode=attn_mode)]
        )
        self.atten_g = nn.ModuleList(
            [_FreqEncoderLayer(256, 512, 8, 64, 64, dropout=dropout, attn_mode=attn_mode)]
        )

        self.emb_local = nn.Sequential(nn.Linear(local_in_dim, 256), nn.Tanh())
        self.f_local_ad = nn.Conv1d(in_channels=n_patches, out_channels=1, kernel_size=1)
        self.fuse_linear = nn.Linear(win_size * 2, win_size)
        self.out_linear_l = nn.Sequential(nn.Linear(256, win_size), nn.Tanh())

        self.emb_global = nn.Sequential(nn.Linear(global_in_dim, 256), nn.Tanh())
        self.out_linear_g = nn.Sequential(nn.Linear(256, win_size), nn.Tanh())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on ``x: (B, C, L)`` returning ``(B, C, L)``."""
        bsz, n_ch, seq_len = x.shape
        x_bc = x.reshape(bsz * n_ch, 1, seq_len)
        orig_dtype = x.dtype

        # Run FFT in float32 for AMP compatibility with arbitrary signal lengths
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f32 = x_bc.float()
            x_g_in = x_f32[:, :, :-1] if seq_len > 1 else x_f32
            f_global_c = torch.fft.rfft(x_g_in, dim=-1)
            f_global = torch.cat((f_global_c.real, f_global_c.imag), dim=-1).to(orig_dtype)

            x_l = x_f32.clone()
            x_l[:, :, -1] = 0.0
            unfold_x = self.unfold(x_l.unsqueeze(1)).transpose(1, 2)  # (BC, P, K)
            f_local_c = torch.fft.rfft(unfold_x, dim=-1)
            f_local = torch.cat((f_local_c.real, f_local_c.imag), dim=-1).to(orig_dtype)

        f_global = self.emb_global(f_global)
        for enc_layer in self.atten_g:
            f_global, _ = enc_layer(f_global)
        f_global = self.out_linear_g(f_global)  # (BC, 1, L)

        f_local = self.emb_local(f_local)
        for enc_layer in self.atten_l:
            f_local, _ = enc_layer(f_local)
        f_local = self.out_linear_l(f_local)  # (BC, P, L)
        f_local = self.f_local_ad(f_local)  # (BC, 1, L)

        output = self.fuse_linear(torch.cat((f_local, f_global), dim=-1))  # (BC, 1, L)
        return output.reshape(bsz, n_ch, seq_len)


# ---------------------------------------------------------------------------
# 3. TACO Memory Bank (Residual MLP Compressor + Importance Pruning + Cold/Warm)
# ---------------------------------------------------------------------------


class TACOMemoryBank(nn.Module):
    """TACO-style compressed memory bank with explicit Cold compression and Warm GEMM read.

    Compresses ``M`` source memory prototypes into ``K <= M`` L2-normalized latent
    prototypes via a residual MLP compressor and importance pruning.
    """

    def __init__(
        self,
        n_memory: int,
        n_compressed_memory: int,
        fea_dim: int,
        shrink_thres: float = 0.0,
        phase_type: str | None = None,
        memory_init_embedding: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.n_memory = n_memory
        self.n_compressed_memory = min(max(1, n_compressed_memory), n_memory)
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.phase_type = phase_type

        # Upstream-compatible gated update projections
        self.U = nn.Linear(fea_dim, fea_dim)
        self.W = nn.Linear(fea_dim, fea_dim)

        # Residual MLP compressor & learned importance scorer
        self.compressor_mlp = nn.Sequential(
            nn.Linear(fea_dim, fea_dim),
            nn.GELU(),
            nn.Linear(fea_dim, fea_dim),
        )
        self.importance_scorer = nn.Linear(fea_dim, 1)

        if memory_init_embedding is not None:
            init_mem = F.normalize(memory_init_embedding.detach().float(), dim=-1)
        else:
            init_mem = F.normalize(torch.rand((n_memory, fea_dim), dtype=torch.float32), dim=-1)

        self.register_buffer("mem", init_mem)
        self.register_buffer(
            "cached_mem",
            F.normalize(init_mem[: self.n_compressed_memory].clone(), dim=-1),
        )
        self.register_buffer("_cache_valid", torch.tensor(False, dtype=torch.bool))

    @staticmethod
    def hard_shrink_relu(
        x: torch.Tensor, lambd: float = 0.0025, eps: float = 1e-12
    ) -> torch.Tensor:
        return (F.relu(x - lambd) * x) / (torch.abs(x - lambd) + eps)

    def _get_attn_score(self, query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        attn = torch.matmul(query, key.t())
        attn = F.softmax(attn, dim=-1)
        if self.shrink_thres > 0:
            attn = self.hard_shrink_relu(attn, self.shrink_thres)
            attn = F.normalize(attn, p=1, dim=1, eps=1e-12)
        return attn

    @torch.no_grad()
    def compress_and_cache(
        self,
        source_mem: torch.Tensor | None = None,
        importance_weights: torch.Tensor | None = None,
    ) -> float:
        """Offline/Cold compression: compresses ``M`` items into ``K`` L2-normalized prototypes
        with atomic buffer swap, returning elapsed cold compression time in milliseconds.
        """
        t0 = time.perf_counter()
        if source_mem is not None:
            src = source_mem.detach().to(device=self.mem.device, dtype=self.mem.dtype)
            self.mem.copy_(src)
        else:
            src = self.mem.detach()

        refined = src + self.compressor_mlp(src)
        if importance_weights is not None:
            imp = importance_weights.detach().to(device=src.device, dtype=src.dtype).reshape(-1)
            if imp.numel() != src.shape[0]:
                raise ValueError(
                    f"importance_weights length {imp.numel()} != n_memory {src.shape[0]}"
                )
        else:
            imp = self.importance_scorer(refined).squeeze(-1) + torch.linalg.norm(refined, dim=-1)

        _, top_idx = torch.topk(imp, k=self.n_compressed_memory, dim=0, sorted=True)
        compressed = F.normalize(refined[top_idx], p=2, dim=-1, eps=1e-8)

        # Atomic buffer swap
        new_cache = compressed.contiguous()
        self.cached_mem.copy_(new_cache)
        self._cache_valid.fill_(True)
        return (time.perf_counter() - t0) * 1000.0

    def read_cached(self, query: torch.Tensor) -> dict[str, torch.Tensor]:
        """Fast Warm GEMM read against the compressed ``cached_mem`` prototypes."""
        if not bool(self._cache_valid.item()):
            self.compress_and_cache()

        orig_shape = query.shape
        q_flat = query.contiguous().view(-1, orig_shape[-1])
        key = self.cached_mem.detach().to(dtype=q_flat.dtype, device=q_flat.device)
        attn = self._get_attn_score(q_flat, key)
        add_memory = torch.matmul(attn, key)
        read_query = torch.cat((q_flat, add_memory), dim=-1)

        if len(orig_shape) == 3:
            read_query = read_query.view(orig_shape[0], orig_shape[1], 2 * orig_shape[2])
            attn = attn.view(orig_shape[0], orig_shape[1], self.n_compressed_memory)
        elif len(orig_shape) != 2:
            raise TypeError(f"Expected 2D or 3D query, got shape {orig_shape}")

        return {
            "output": read_query,
            "attn": attn,
            "mem": self.cached_mem,
            "memory_init_embedding": self.cached_mem,
        }

    def update(self, query_flat: torch.Tensor) -> None:
        """Training-mode gated memory update."""
        with torch.no_grad():
            q_det = query_flat.detach().to(dtype=self.mem.dtype, device=self.mem.device)
            attn = self._get_attn_score(self.mem, q_det)
            add_mem = torch.matmul(attn, q_det)
        gate = torch.sigmoid(self.U(self.mem) + self.W(add_mem))
        new_mem = (1.0 - gate) * self.mem + gate * add_mem
        with torch.no_grad():
            self.mem.copy_(new_mem)
            self._cache_valid.fill_(False)

    def forward(self, query: torch.Tensor) -> dict[str, torch.Tensor]:
        orig_shape = query.shape
        q_flat = query.contiguous().view(-1, orig_shape[-1])

        if self.training and self.phase_type != "test":
            self.update(q_flat)
            key = self.mem.detach().to(dtype=q_flat.dtype, device=q_flat.device)
            attn = self._get_attn_score(q_flat, key)
            add_memory = torch.matmul(attn, key)
            read_query = torch.cat((q_flat, add_memory), dim=-1)
            if len(orig_shape) == 3:
                read_query = read_query.view(orig_shape[0], orig_shape[1], 2 * orig_shape[2])
                attn = attn.view(orig_shape[0], orig_shape[1], self.n_memory)
            return {
                "output": read_query,
                "attn": attn,
                "mem": self.mem,
                "memory_init_embedding": self.mem,
            }

        return self.read_cached(query)


# ---------------------------------------------------------------------------
# 4. Energy Early-Exit Gate (Lightweight Haar DWT detail energy + deviation)
# ---------------------------------------------------------------------------


class EnergyEarlyExitGate(nn.Module):
    """Lightweight Haar DWT detail energy + normalized deviation proxy.

    Computes ``e_fast: [B]`` and ``s_fast: [B, L]`` in O(B * L * C) without running
    AMFB/TFAB/Encoder/Memory/Decoder. Safe for constant zero-variance inputs (FM3).
    """

    def __init__(self, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, L, C)
        bsz, seq_len, _ = x.shape
        x_f = x.float()

        win_mean = x_f.mean(dim=1, keepdim=True)
        point_dev = (x_f - win_mean).abs().mean(dim=-1)  # (B, L)

        even_len = (seq_len // 2) * 2
        if even_len >= 2:
            even = x_f[:, 0:even_len:2, :]
            odd = x_f[:, 1:even_len:2, :]
            detail = (odd - even) * 0.7071067811865475  # (B, L//2, C)
            detail_e = detail.pow(2).mean(dim=-1)  # (B, L//2)
            detail_up = detail_e.repeat_interleave(2, dim=1)
            if even_len < seq_len:
                detail_up = torch.cat((detail_up, detail_up[:, -1:]), dim=1)
        else:
            detail_up = torch.zeros((bsz, seq_len), dtype=torch.float32, device=x.device)

        s_fast = 0.5 * detail_up + 0.5 * point_dev
        s_fast = torch.nan_to_num(s_fast, nan=0.0, posinf=1e6, neginf=0.0)
        e_fast = s_fast.mean(dim=-1) + 0.25 * s_fast.max(dim=-1).values
        return e_fast, s_fast


# ---------------------------------------------------------------------------
# 5. Building Blocks & AcceleratedTFCdetector
# ---------------------------------------------------------------------------


class _ConvBlock1d(nn.Module):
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


class _Encoder1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, pool: bool = True) -> None:
        super().__init__()
        self.conv = _ConvBlock1d(in_channels, out_channels)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2) if pool else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.pool is not None and x.shape[-1] >= 2:
            x = self.pool(x)
        return x


class _Decoder1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose1d(in_channels, in_channels, kernel_size=2, stride=2)
        self.conv = _ConvBlock1d(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        return self.conv(x)


class _DeviceSafeUNet1d(nn.Module):
    """Matches upstream ``UNet1d`` parameter structure while handling odd lengths cleanly."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.inc = _ConvBlock1d(in_channels, 16)
        self.enc1 = _Encoder1d(16, 32, pool=True)
        self.enc2 = _Encoder1d(32, 64, pool=True)
        self.center = _ConvBlock1d(64, 64)
        self.dec2 = _Decoder1d(64, 32)
        self.dec1 = _Decoder1d(32, 16)
        self.outc = nn.Conv1d(16, out_channels, kernel_size=1)

    @staticmethod
    def _match_len(x: torch.Tensor, target_len: int) -> torch.Tensor:
        cur_len = x.shape[-1]
        if cur_len == target_len:
            return x
        if cur_len > target_len:
            return x[..., :target_len]
        return F.pad(x, (0, target_len - cur_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.enc1(x1)
        x3 = self.enc2(x2)
        x4 = self.center(x3)
        x5 = self._match_len(self.dec2(x4), x2.shape[-1])
        x6 = self._match_len(self.dec1(x5), x1.shape[-1])
        return self._match_len(self.outc(x6), x.shape[-1])


class _PositionalEmbedding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros((max_len, d_model), dtype=torch.float32)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = 10000.0 ** (torch.arange(0, d_model, step=2, dtype=torch.float32) / d_model)
        pe[:, ::2] = torch.sin(pos / div_term)
        pe[:, 1::2] = torch.cos(pos / div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pe[:, : x.size(1)]


class _TokenEmbedding(nn.Module):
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
        nn.init.kaiming_normal_(self.conv.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.permute(0, 2, 1)).transpose(1, 2)


class _DeviceSafeInputEmbedding(nn.Module):
    def __init__(self, in_dim: int, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.token_embedding = _TokenEmbedding(in_dim=in_dim, d_model=d_model)
        self.pos_embedding = _PositionalEmbedding(d_model=d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tok = self.token_embedding(x)
        pos = self.pos_embedding(x).to(device=x.device, dtype=tok.dtype)
        return self.dropout(tok + pos)


class _EncoderLayer(nn.Module):
    def __init__(
        self,
        attn: nn.Module,
        d_model: int,
        d_ff: int | None = None,
        dropout: float = 0.1,
        activation: str = "gelu",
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


class _Encoder(nn.Module):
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


class _QuadraticAttention(nn.Module):
    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        weights = self.dropout(torch.softmax(scores, dim=-1))
        return torch.matmul(weights, v)


class _SoftmaxAttentionLayer(nn.Module):
    def __init__(self, window_size: int, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_keys = d_model // n_heads
        self.d_values = d_model // n_heads
        self.d_model = d_model
        self.W_Q = nn.Linear(d_model, n_heads * self.d_keys)
        self.W_K = nn.Linear(d_model, n_heads * self.d_keys)
        self.W_V = nn.Linear(d_model, n_heads * self.d_values)
        self.out_proj = nn.Linear(n_heads * self.d_values, d_model)
        self.attn = _QuadraticAttention(dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.W_Q(x).view(bsz, seq_len, self.n_heads, self.d_keys).transpose(1, 2)
        k = self.W_K(x).view(bsz, seq_len, self.n_heads, self.d_keys).transpose(1, 2)
        v = self.W_V(x).view(bsz, seq_len, self.n_heads, self.d_values).transpose(1, 2)
        out = self.attn(q, k, v).transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.out_proj(out)


class _UncompressedMemoryFallback(nn.Module):
    """Fallback full-rank memory module when ``use_taco_memory=False``."""

    def __init__(self, n_memory: int, fea_dim: int, shrink_thres: float = 0.0) -> None:
        super().__init__()
        self.n_memory = n_memory
        self.fea_dim = fea_dim
        self.shrink_thres = shrink_thres
        self.U = nn.Linear(fea_dim, fea_dim)
        self.W = nn.Linear(fea_dim, fea_dim)
        self.register_buffer("mem", F.normalize(torch.rand((n_memory, fea_dim)), dim=-1))

    def compress_and_cache(
        self, source_mem: torch.Tensor | None = None, importance_weights: torch.Tensor | None = None
    ) -> float:
        if source_mem is not None:
            with torch.no_grad():
                self.mem.copy_(source_mem.detach().to(self.mem.device, self.mem.dtype))
        return 0.0

    def forward(self, query: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz, seq_len, dim = query.shape
        q_flat = query.contiguous().view(-1, dim)
        key = self.mem.detach().to(dtype=q_flat.dtype, device=q_flat.device)
        attn = F.softmax(torch.matmul(q_flat, key.t()), dim=-1)
        add_mem = torch.matmul(attn, key)
        out = torch.cat((q_flat, add_mem), dim=-1).view(bsz, seq_len, 2 * dim)
        return {
            "output": out,
            "attn": attn.view(bsz, seq_len, self.n_memory),
            "mem": self.mem,
            "memory_init_embedding": self.mem,
        }


class _AMFBBlock(nn.Module):
    """Adaptive Multi-scale Frequency Block wrapping DWT + 4x UNet1d + IDWT."""

    def __init__(self, enc_in: int) -> None:
        super().__init__()
        self.dwt = _PureHaarDWT1DForward(J=3)
        self.idwt = _PureHaarDWT1DInverse()
        self.unet1d_model = nn.ModuleList([_DeviceSafeUNet1d(enc_in, enc_in) for _ in range(4)])

    def forward(self, tmp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tmp_l, tmp_h = self.dwt(tmp)
        tmp_coefs = [tmp_l] + tmp_h
        new_coefs: list[torch.Tensor] = []
        de_loss = tmp.new_zeros(())
        for i, series in enumerate(tmp_coefs):
            series_unet = self.unet1d_model[i](series)
            new_coefs.append(series_unet)
            de_loss = de_loss + torch.pow(series_unet - series, 2).mean()
        reconstructed = self.idwt((new_coefs[0], new_coefs[1:]))
        if reconstructed.shape[-1] != tmp.shape[-1]:
            if reconstructed.shape[-1] > tmp.shape[-1]:
                reconstructed = reconstructed[..., : tmp.shape[-1]]
            else:
                reconstructed = F.pad(reconstructed, (0, tmp.shape[-1] - reconstructed.shape[-1]))
        return reconstructed, de_loss


class AcceleratedTFCdetector(nn.Module):
    """Accelerated TFCdetector combining TabFlex linear attention, Batched TFAB,
    TACO memory compression, Energy Early-Exit routing, micro-batch chunking, and AMP.
    """

    def __init__(self, config: AcceleratedTFCConfig | None = None) -> None:
        super().__init__()
        self.config = config or AcceleratedTFCConfig()
        self.memory_initial = False

        self.amfb = _AMFBBlock(self.config.enc_in)
        if self.config.use_batched_tfab:
            self.tfab: nn.Module = BatchedTwinFrequencyAttention(
                win_size=self.config.win_size,
                attn_mode=self.config.attn_mode,
                dropout=self.config.dropout,
            )
        else:
            self.tfab = BatchedTwinFrequencyAttention(
                win_size=self.config.win_size,
                attn_mode="softmax",
                dropout=self.config.dropout,
            )

        self.embedding = _DeviceSafeInputEmbedding(
            in_dim=self.config.enc_in,
            d_model=self.config.d_model,
            dropout=self.config.dropout,
        )

        attn_cls = (
            LinearAttentionLayer if self.config.attn_mode == "linear" else _SoftmaxAttentionLayer
        )
        self.encoder = _Encoder(
            [
                _EncoderLayer(
                    attn_cls(
                        self.config.win_size,
                        self.config.d_model,
                        self.config.n_heads,
                        dropout=self.config.dropout,
                    ),
                    self.config.d_model,
                    self.config.d_ff,
                    dropout=self.config.dropout,
                    activation=self.config.activation,
                )
                for _ in range(self.config.e_layers)
            ],
            norm_layer=nn.LayerNorm(self.config.d_model),
        )

        if self.config.use_taco_memory:
            self.mem_module: nn.Module = TACOMemoryBank(
                n_memory=self.config.n_memory,
                n_compressed_memory=self.config.n_compressed_memory,
                fea_dim=self.config.d_model,
                shrink_thres=self.config.shrink_thres,
            )
        else:
            self.mem_module = _UncompressedMemoryFallback(
                n_memory=self.config.n_memory,
                fea_dim=self.config.d_model,
                shrink_thres=self.config.shrink_thres,
            )

        self.weak_decoder = nn.Linear(2 * self.config.d_model, self.config.c_out)
        self.early_exit_gate = EnergyEarlyExitGate()

    @staticmethod
    def _gathering_distance(queries: torch.Tensor, items: torch.Tensor) -> torch.Tensor:
        """Per-timestep nearest-prototype MSE matching upstream ``GatheringLoss(reduce=False)``."""
        bsz, seq_len, d_model = queries.shape
        q_flat = queries.contiguous().view(-1, d_model)
        items_dev = items.to(device=q_flat.device, dtype=q_flat.dtype)
        score = F.softmax(torch.matmul(q_flat, items_dev.t()), dim=-1)
        _, idx = torch.topk(score, 1, dim=-1)
        nearest = items_dev[idx.squeeze(-1)]
        dist = torch.sum((q_flat - nearest).pow(2), dim=-1)
        return dist.view(bsz, seq_len)

    def _compute_backbone_scores(
        self, x: torch.Tensor, out_dict: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        rec_loss = torch.mean(torch.abs(x - out_dict["out"]), dim=-1)
        gather = self._gathering_distance(out_dict["queries"], out_dict["mem"])
        temp = max(float(self.config.temperature), 1e-6)
        latent_score = torch.softmax(gather / temp, dim=-1)
        return latent_score * rec_loss

    def forward_backbone(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Full heavy path: AMFB -> TFAB -> Embedding -> Encoder -> Memory -> WeakDecoder."""
        tmp = x.permute(0, 2, 1)  # (B, C, L)
        new_series_wave, de_loss = self.amfb(tmp)

        if self.config.use_batched_tfab:
            freq_out = self.tfab(new_series_wave)
        else:
            # Explicit per-channel loop fallback for ablation comparison
            channels = torch.unbind(new_series_wave, dim=1)
            freq_out = torch.cat([self.tfab(ch.unsqueeze(1)) for ch in channels], dim=1)

        x_enc = freq_out.permute(0, 2, 1)  # (B, L, C)
        x_emb = self.embedding(x_enc)
        queries = self.encoder(x_emb)

        mem_out = self.mem_module(queries)
        out_feat = mem_out["output"]
        attn = mem_out["attn"]
        mem = mem_out["mem"]
        mem_item_emb = mem_out["memory_init_embedding"]

        if self.memory_initial:
            return {
                "out": out_feat,
                "memory_item_embedding": None,
                "queries": queries,
                "mem": mem,
                "attn": attn,
                "new_series": new_series_wave.permute(0, 2, 1),
                "de_loss": de_loss,
            }

        recon = self.weak_decoder(out_feat)
        return {
            "out": recon,
            "memory_item_embedding": mem_item_emb,
            "queries": queries,
            "mem": mem,
            "attn": attn,
            "new_series": new_series_wave.permute(0, 2, 1),
            "de_loss": de_loss,
        }

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Upstream-compatible forward dictionary plus ``exit_rate``."""
        out_dict = self.forward_backbone(x)
        out_dict["exit_rate"] = x.new_zeros(())
        return out_dict

    def forward_fast(
        self, x: torch.Tensor, energy_thresh: float | None = None
    ) -> tuple[torch.Tensor, float]:
        """Accelerated anomaly scoring with micro-batch chunking, AMP, and early-exit routing."""
        thresh = self.config.energy_thresh if energy_thresh is None else energy_thresh
        bsz = x.shape[0]
        if bsz == 0:
            return x.new_zeros((0, x.shape[1])), 0.0

        chunk_size = max(1, int(self.config.max_chunk_size))
        amp_enabled = bool(self.config.use_amp and x.device.type == "cuda")

        score_chunks: list[torch.Tensor] = []
        total_fast = 0

        for start in range(0, bsz, chunk_size):
            chunk = x[start : start + chunk_size]
            chunk_b = chunk.shape[0]
            with torch.amp.autocast(device_type=chunk.device.type, enabled=amp_enabled):
                if self.config.use_early_exit and thresh is not None:
                    e_fast, s_fast = self.early_exit_gate(chunk)
                    fast_mask = e_fast < float(thresh)
                    n_fast = int(fast_mask.sum().item())
                    total_fast += n_fast

                    if n_fast == chunk_b:
                        chunk_scores = s_fast
                    elif n_fast == 0:
                        out_dict = self.forward_backbone(chunk)
                        chunk_scores = self._compute_backbone_scores(chunk, out_dict)
                    else:
                        chunk_scores = s_fast.to(dtype=torch.float32).clone()
                        heavy_idx = ~fast_mask
                        heavy_out = self.forward_backbone(chunk[heavy_idx])
                        heavy_scores = self._compute_backbone_scores(
                            chunk[heavy_idx], heavy_out
                        ).to(dtype=torch.float32)
                        chunk_scores[heavy_idx] = heavy_scores
                else:
                    out_dict = self.forward_backbone(chunk)
                    chunk_scores = self._compute_backbone_scores(chunk, out_dict)

            score_chunks.append(chunk_scores.float())

        all_scores = torch.cat(score_chunks, dim=0)
        all_scores = torch.nan_to_num(all_scores, nan=0.0, posinf=1e6, neginf=0.0)
        exit_rate = float(total_fast) / float(bsz)
        return all_scores, exit_rate

    @torch.no_grad()
    def calibrate_early_exit_threshold(
        self,
        val_loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
        val_labels: np.ndarray | None = None,
        baseline_scores: np.ndarray | None = None,
        max_f1_drop: float = 0.005,
        orig_len: int | None = None,
        step: int | None = None,
    ) -> dict[str, float]:
        """Calibrate early-exit threshold on validation data (Failure Mode #2).

        Sweeps candidate quantiles of validation fast-energy ``e_fast`` and selects the
        highest threshold keeping ``delta_f1 >= -max_f1_drop``. If no threshold preserves
        F1 within tolerance, sets ``energy_thresh = -inf`` (disables early exit safely).
        """
        was_training = self.training
        self.eval()
        device = next(self.parameters()).device

        e_list: list[torch.Tensor] = []
        s_list: list[torch.Tensor] = []
        heavy_list: list[torch.Tensor] = []

        for batch in val_loader:
            x_b = batch[0] if isinstance(batch, (tuple, list)) else batch
            x_b = x_b.float().to(device)
            e_b, s_b = self.early_exit_gate(x_b)
            e_list.append(e_b.cpu())
            s_list.append(s_b.cpu())
            if baseline_scores is None:
                heavy_b, _ = self.forward_fast(x_b, energy_thresh=float("-inf"))
                heavy_list.append(heavy_b.cpu())

        if not e_list:
            self.config.energy_thresh = float("-inf")
            if was_training:
                self.train()
            return {"energy_thresh": float("-inf"), "delta_f1": 0.0, "exit_rate": 0.0}

        e_all = torch.cat(e_list, dim=0).numpy()
        s_all = torch.cat(s_list, dim=0).numpy()
        heavy_all = (
            baseline_scores if baseline_scores is not None else torch.cat(heavy_list, dim=0).numpy()
        )

        # Unlabeled validation split: choose safe normal-quantile threshold
        if val_labels is None or int(np.sum(val_labels > 0)) == 0:
            thresh = float(np.quantile(e_all, 0.5))
            self.config.energy_thresh = thresh
            exit_rate = float(np.mean(e_all < thresh))
            if was_training:
                self.train()
            return {"energy_thresh": thresh, "delta_f1": 0.0, "exit_rate": exit_rate}

        # Labeled validation split: enforce delta_f1 >= -max_f1_drop
        from src.dataset_adapter import reconstruct_point_scores
        from src.metrics_suite import best_f1_without_pointadjust

        gt = np.asarray(val_labels, dtype=np.int64).reshape(-1)
        win_size = s_all.shape[1]
        eff_step = win_size if step is None else step
        eff_len = len(gt) if orig_len is None else orig_len

        if heavy_all.ndim == 2:
            heavy_pt = reconstruct_point_scores(heavy_all, eff_len, win_size, eff_step)
        else:
            heavy_pt = np.asarray(heavy_all, dtype=np.float64).reshape(-1)[:eff_len]

        base_f1, _, _, _ = best_f1_without_pointadjust(heavy_pt, gt[: len(heavy_pt)])

        best_thresh = float("-inf")
        best_delta = 0.0
        best_exit = 0.0

        for q in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1):
            cand = float(np.quantile(e_all, q)) + 1e-6
            fast_mask = e_all < cand
            if np.all(fast_mask):
                mixed_win = s_all
            elif not np.any(fast_mask):
                mixed_win = heavy_all
            else:
                mixed_win = heavy_all.copy() if heavy_all.ndim == 2 else s_all.copy()
                if heavy_all.ndim == 2:
                    mixed_win[fast_mask] = s_all[fast_mask]

            if mixed_win.ndim == 2:
                mixed_pt = reconstruct_point_scores(mixed_win, eff_len, win_size, eff_step)
            else:
                mixed_pt = np.asarray(mixed_win, dtype=np.float64).reshape(-1)[:eff_len]

            cand_f1, _, _, _ = best_f1_without_pointadjust(mixed_pt, gt[: len(mixed_pt)])
            delta = float(cand_f1 - base_f1)
            if delta >= -max_f1_drop:
                best_thresh = cand
                best_delta = delta
                best_exit = float(np.mean(fast_mask))
                break

        self.config.energy_thresh = best_thresh
        if was_training:
            self.train()
        return {
            "energy_thresh": best_thresh,
            "delta_f1": best_delta,
            "exit_rate": best_exit,
        }

    @classmethod
    def from_baseline(
        cls,
        baseline_model: nn.Module,
        config: AcceleratedTFCConfig | None = None,
    ) -> AcceleratedTFCdetector:
        """Construct an ``AcceleratedTFCdetector`` by transferring all compatible weights
        from an ``UpstreamTFCBaseline`` instance.
        """
        if config is None:
            enc_layers = len(baseline_model.encoder.attn_layers)
            first_attn = baseline_model.encoder.attn_layers[0].attn_layer
            config = AcceleratedTFCConfig(
                win_size=int(baseline_model.fuse_linear.out_features),
                enc_in=int(baseline_model.embedding.token_embedding.conv.in_channels),
                c_out=int(baseline_model.weak_decoder.out_features),
                n_memory=int(baseline_model.mem_module.n_memory),
                n_compressed_memory=min(6, int(baseline_model.mem_module.n_memory)),
                d_model=int(first_attn.d_model),
                n_heads=int(first_attn.n_heads),
                e_layers=enc_layers,
                d_ff=int(baseline_model.encoder.attn_layers[0].conv1.out_channels),
            )

        accel = cls(copy.deepcopy(config))
        base_dev = next(baseline_model.parameters()).device
        accel.to(base_dev)

        with torch.no_grad():
            # 1. AMFB UNet1d modules
            for dst_u, src_u in zip(accel.amfb.unet1d_model, baseline_model.unet1d_model):
                dst_u.load_state_dict(src_u.state_dict(), strict=True)

            # 2. Twin-Frequency Attention Block (TFAB)
            tfab_pairs: list[tuple[nn.Module, nn.Module]] = [
                (accel.tfab.emb_global, baseline_model.emb_global),
                (accel.tfab.out_linear_g, baseline_model.out_linear_g),
                (accel.tfab.emb_local, baseline_model.emb_local),
                (accel.tfab.out_linear_l, baseline_model.out_linear_l),
                (accel.tfab.f_local_ad, baseline_model.f_local_ad),
                (accel.tfab.fuse_linear, baseline_model.fuse_linear),
            ]
            for dst_mod, src_mod in tfab_pairs:
                if dst_mod.state_dict().keys() == src_mod.state_dict().keys():
                    # Check shape match in case win_size differs
                    same_shape = all(
                        dst_mod.state_dict()[k].shape == src_mod.state_dict()[k].shape
                        for k in dst_mod.state_dict()
                    )
                    if same_shape:
                        dst_mod.load_state_dict(src_mod.state_dict(), strict=True)

            for dst_layer, src_layer in zip(accel.tfab.atten_g, baseline_model.atten_g):
                dst_layer.load_state_dict(src_layer.state_dict(), strict=False)
            for dst_layer, src_layer in zip(accel.tfab.atten_l, baseline_model.atten_l):
                dst_layer.load_state_dict(src_layer.state_dict(), strict=False)

            # 3. Embedding
            accel.embedding.token_embedding.load_state_dict(
                baseline_model.embedding.token_embedding.state_dict(), strict=True
            )

            # 4. Encoder layers
            for dst_enc, src_enc in zip(
                accel.encoder.attn_layers, baseline_model.encoder.attn_layers
            ):
                dst_enc.attn_layer.load_state_dict(src_enc.attn_layer.state_dict(), strict=False)
                dst_enc.conv1.load_state_dict(src_enc.conv1.state_dict(), strict=True)
                dst_enc.conv2.load_state_dict(src_enc.conv2.state_dict(), strict=True)
                dst_enc.norm1.load_state_dict(src_enc.norm1.state_dict(), strict=True)
                dst_enc.norm2.load_state_dict(src_enc.norm2.state_dict(), strict=True)
            if accel.encoder.norm is not None and baseline_model.encoder.norm is not None:
                accel.encoder.norm.load_state_dict(
                    baseline_model.encoder.norm.state_dict(), strict=True
                )

            # 5. Memory Module -> TACO Memory Bank
            accel.mem_module.U.load_state_dict(
                baseline_model.mem_module.U.state_dict(), strict=True
            )
            accel.mem_module.W.load_state_dict(
                baseline_model.mem_module.W.state_dict(), strict=True
            )
            accel.mem_module.compress_and_cache(source_mem=baseline_model.mem_module.mem.detach())

            # 6. Weak Decoder
            accel.weak_decoder.load_state_dict(
                baseline_model.weak_decoder.state_dict(), strict=True
            )

        return accel
