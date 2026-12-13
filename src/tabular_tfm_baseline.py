"""Tabular Time-Series Foundation Model (TFM) baselines for TSAD.

Implements deterministic feature extraction (``window_to_tabular``), a unified
Cold/Warm ``BaseTabularTSADScorer`` interface enforcing strict query-row
independence (no silent transductive batch leakage), offline TFM-inspired and
control scorers (TabFlex, TACO, LoCalPFN, TabICL-row, TabM, FastTree), an
optional license-audited ``ExternalTFMAdapter``, and ``run_tabular_tfm_tsad``.
"""

from __future__ import annotations

import importlib.util
import time
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors
from torch import nn

from src.profiler_benchmark import ProfileReport

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax in float64."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_x = np.exp(np.clip(shifted, -60.0, 60.0))
    denom = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / np.maximum(denom, 1e-12)


def _haar_detail_and_approx(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute one level of 1D Haar DWT detail and approximation coefficients."""
    n, length = x.shape
    if length < 2:
        return np.zeros((n, 1), dtype=np.float64), x.copy()
    if length % 2 == 1:
        x_pad = np.concatenate([x, x[:, -1:]], axis=1)
    else:
        x_pad = x
    even = x_pad[:, 0::2]
    odd = x_pad[:, 1::2]
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    detail = (even - odd) * inv_sqrt2
    approx = (even + odd) * inv_sqrt2
    return detail, approx


def _build_orthogonal_matrix(in_dim: int, out_dim: int, rng: np.random.Generator) -> np.ndarray:
    """Create a deterministic well-conditioned projection matrix of shape (in_dim, out_dim)."""
    mat = rng.normal(0.0, 1.0, size=(in_dim, out_dim))
    if in_dim >= out_dim:
        q, _ = np.linalg.qr(mat, mode="reduced")
        return q.astype(np.float64)
    q, _ = np.linalg.qr(mat.T, mode="reduced")
    return q.T.astype(np.float64)


class _SafeFeatureScaler:
    """Zero-leakage feature scaler fitted solely on support rows."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.medians_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _clean(self, X: np.ndarray, medians: np.ndarray | None = None) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (N, D), got shape {arr.shape}")
        if medians is None:
            finite_mask = np.isfinite(arr)
            med = np.zeros(arr.shape[1], dtype=np.float64)
            for j in range(arr.shape[1]):
                col = arr[finite_mask[:, j], j]
                med[j] = float(np.median(col)) if col.size > 0 else 0.0
            medians = med
        bad = ~np.isfinite(arr)
        if np.any(bad):
            arr = arr.copy()
            _, col_idx = np.where(bad)
            arr[bad] = medians[col_idx]
        return arr

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        arr = self._clean(X)
        self.medians_ = np.median(arr, axis=0) if arr.shape[0] > 0 else np.zeros(arr.shape[1])
        self.mean_ = np.mean(arr, axis=0) if arr.shape[0] > 0 else np.zeros(arr.shape[1])
        std = np.std(arr, axis=0) if arr.shape[0] > 0 else np.ones(arr.shape[1])
        self.scale_ = np.where(std > self.eps, std, 1.0)
        return (arr - self.mean_[None, :]) / self.scale_[None, :]

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None or self.medians_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        arr = self._clean(X, medians=self.medians_)
        return (arr - self.mean_[None, :]) / self.scale_[None, :]


# ---------------------------------------------------------------------------
# Window-to-Tabular Feature Extractor
# ---------------------------------------------------------------------------


def window_to_tabular(
    windows: np.ndarray | torch.Tensor,
    eps: float = 1e-6,
) -> tuple[np.ndarray, list[str]]:
    """Convert `(N, L, C)` time-series windows into deterministic 2D tabular features.

    Extracts per-channel time statistics, centered ``rfft`` spectral ratios/entropy/
    dominant magnitude, 2-level Haar wavelet detail energies, and (when ``C > 1``)
    cross-channel correlation and norm summaries. Constant channels safely yield
    ``0.0`` for normalized/ratio/correlation/diff features with zero NaN/Inf.
    """
    if isinstance(windows, torch.Tensor):
        arr = windows.detach().cpu().numpy()
    else:
        arr = np.asarray(windows)

    if arr.ndim != 3:
        raise ValueError(f"Expected 3D windows (N, L, C), got shape {arr.shape}")

    n_samples, win_len, n_channels = arr.shape
    arr = np.nan_to_num(arr.astype(np.float64, copy=False), nan=0.0, posinf=0.0, neginf=0.0)

    per_channel_stats = (
        "mean",
        "std",
        "min",
        "max",
        "median",
        "iqr",
        "rms_energy",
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
    xcorr_names = (
        "xcorr_l2_norm_mean",
        "xcorr_l2_norm_std",
        "xcorr_frob_rms",
        "xcorr_corr_mean",
        "xcorr_corr_abs_mean",
        "xcorr_corr_max",
        "xcorr_corr_min",
    )

    feature_names: list[str] = []
    for c in range(n_channels):
        for stat_name in per_channel_stats:
            feature_names.append(f"ch{c}_{stat_name}")
    if n_channels > 1:
        feature_names.extend(xcorr_names)

    if n_samples == 0:
        return np.empty((0, len(feature_names)), dtype=np.float32), feature_names

    cols: list[np.ndarray] = []

    for c in range(n_channels):
        xc = arr[:, :, c]
        mean = np.mean(xc, axis=1)
        std = np.std(xc, axis=1)
        vmin = np.min(xc, axis=1)
        vmax = np.max(xc, axis=1)
        median = np.median(xc, axis=1)
        iqr = np.percentile(xc, 75, axis=1) - np.percentile(xc, 25, axis=1)
        rms_energy = np.sqrt(np.mean(xc * xc, axis=1))

        if win_len > 1:
            max_abs_diff = np.max(np.abs(np.diff(xc, axis=1)), axis=1)
            x0 = xc[:, :-1] - mean[:, None]
            x1 = xc[:, 1:] - mean[:, None]
            denom_ac = np.sqrt(np.sum(x0 * x0, axis=1) * np.sum(x1 * x1, axis=1))
            lag1_autocorr = np.where(
                denom_ac > eps,
                np.sum(x0 * x1, axis=1) / np.maximum(denom_ac, eps),
                0.0,
            )
            lag1_autocorr = np.clip(lag1_autocorr, -1.0, 1.0)
        else:
            max_abs_diff = np.zeros(n_samples, dtype=np.float64)
            lag1_autocorr = np.zeros(n_samples, dtype=np.float64)

        # Centered rfft spectral features (AC bins when available)
        xc_centered = xc - mean[:, None]
        spec_full = np.abs(np.fft.rfft(xc_centered, axis=1))
        ac_spec = spec_full[:, 1:] if spec_full.shape[1] > 1 else spec_full
        power = ac_spec * ac_spec
        total_power = np.sum(power, axis=1)
        n_bins = power.shape[1]

        b1 = max(1, n_bins // 3)
        b2 = min(n_bins, max(b1 + 1, (2 * n_bins) // 3))
        low_p = np.sum(power[:, :b1], axis=1)
        mid_p = np.sum(power[:, b1:b2], axis=1) if b2 > b1 else np.zeros(n_samples)
        high_p = np.sum(power[:, b2:], axis=1) if n_bins > b2 else np.zeros(n_samples)

        valid_spec = (total_power > eps) & (std > eps)
        safe_total = np.maximum(total_power, eps)
        low_ratio = np.where(valid_spec, low_p / safe_total, 0.0)
        mid_ratio = np.where(valid_spec, mid_p / safe_total, 0.0)
        high_ratio = np.where(valid_spec, high_p / safe_total, 0.0)

        p_dist = power / safe_total[:, None]
        ent_raw = -np.sum(
            np.where(p_dist > eps, p_dist * np.log(np.maximum(p_dist, eps)), 0.0),
            axis=1,
        )
        ent_norm = ent_raw / max(float(np.log(max(n_bins, 2))), eps)
        spectral_entropy = np.where(valid_spec, np.clip(ent_norm, 0.0, 1.0), 0.0)
        dominant_freq_mag = np.where(
            valid_spec,
            np.max(ac_spec, axis=1) / np.sqrt(max(float(win_len), 1.0)),
            0.0,
        )

        # Haar wavelet L1 / L2 detail energies
        d1, a1 = _haar_detail_and_approx(xc)
        haar_l1 = np.mean(d1 * d1, axis=1) if win_len >= 2 else np.zeros(n_samples)
        d2, _ = _haar_detail_and_approx(a1)
        haar_l2 = np.mean(d2 * d2, axis=1) if a1.shape[1] >= 2 else np.zeros(n_samples)

        # Ensure constant channel yields exact 0.0 for variation/spectral features
        non_const = std > eps
        std = np.where(non_const, std, 0.0)
        iqr = np.where(non_const, iqr, 0.0)
        max_abs_diff = np.where(non_const, max_abs_diff, 0.0)
        lag1_autocorr = np.where(non_const, lag1_autocorr, 0.0)
        haar_l1 = np.where(non_const, haar_l1, 0.0)
        haar_l2 = np.where(non_const, haar_l2, 0.0)

        cols.extend(
            [
                mean,
                std,
                vmin,
                vmax,
                median,
                iqr,
                rms_energy,
                max_abs_diff,
                lag1_autocorr,
                low_ratio,
                mid_ratio,
                high_ratio,
                spectral_entropy,
                dominant_freq_mag,
                haar_l1,
                haar_l2,
            ]
        )

    if n_channels > 1:
        l2_t = np.linalg.norm(arr, axis=2)
        cols.append(np.mean(l2_t, axis=1))
        cols.append(np.std(l2_t, axis=1))
        cols.append(np.sqrt(np.mean(arr * arr, axis=(1, 2))))

        centered = arr - np.mean(arr, axis=1, keepdims=True)
        ch_norms = np.sqrt(np.sum(centered * centered, axis=1))
        cov = np.einsum("nlc,nld->ncd", centered, centered)
        denom_mat = ch_norms[:, :, None] * ch_norms[:, None, :]
        corr_mat = np.where(denom_mat > eps, cov / np.maximum(denom_mat, eps), 0.0)
        corr_mat = np.clip(corr_mat, -1.0, 1.0)
        tri_i, tri_j = np.triu_indices(n_channels, k=1)
        pair_corrs = corr_mat[:, tri_i, tri_j]

        cols.append(np.mean(pair_corrs, axis=1))
        cols.append(np.mean(np.abs(pair_corrs), axis=1))
        cols.append(np.max(np.abs(pair_corrs), axis=1))
        cols.append(np.min(pair_corrs, axis=1))

    X_tab = np.column_stack(cols).astype(np.float32)
    X_tab = np.nan_to_num(X_tab, nan=0.0, posinf=0.0, neginf=0.0)
    return X_tab, feature_names


# ---------------------------------------------------------------------------
# Unified Base Class
# ---------------------------------------------------------------------------


class BaseTabularTSADScorer(ABC):
    """Abstract base class for Cold/Warm Tabular TSAD scorers.

    All implementations MUST guarantee strict query-row independence in
    ``score_warm``: scoring row ``X[i:i+1]`` individually must match row ``i``
    in batched ``X[:B]`` within ``1e-5`` (no cross-row batch statistics or
    transductive query-query attention).
    """

    method_name: str = "base"

    def __init__(self, seed: int = 42, eps: float = 1e-6) -> None:
        self.seed = int(seed)
        self.eps = float(eps)
        self.scaler_ = _SafeFeatureScaler(eps=self.eps)
        self.is_fitted_: bool = False
        self.in_dim_: int = 0
        self.last_cold_ms_: float = 0.0

    def fit_cold(self, X_support: np.ndarray, y_support: np.ndarray | None = None) -> float:
        """Fit/compress support table in Cold setup phase; returns setup time in ms."""
        X_arr = np.asarray(X_support, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0:
            raise ValueError(f"X_support must be non-empty 2D array, got {X_arr.shape}")
        y_arr: np.ndarray | None = None
        if y_support is not None:
            y_arr = np.asarray(y_support, dtype=np.float64).reshape(-1)
            if y_arr.shape[0] != X_arr.shape[0]:
                raise ValueError("y_support length must match X_support rows.")

        t0 = time.perf_counter()
        self.in_dim_ = X_arr.shape[1]
        Z_support = self.scaler_.fit_transform(X_arr)
        self._fit_cold_impl(Z_support, y_arr)
        self.is_fitted_ = True
        cold_ms = (time.perf_counter() - t0) * 1000.0
        self.last_cold_ms_ = cold_ms
        return float(cold_ms)

    def score_warm(self, X_query: np.ndarray, batch_size: int = 128) -> tuple[np.ndarray, float]:
        """Score query rows against frozen support state; returns `(scores[Q], warm_ms)`."""
        if not self.is_fitted_:
            raise RuntimeError(
                f"{self.__class__.__name__} must be fitted via fit_cold() before score_warm()."
            )
        X_arr = np.asarray(X_query, dtype=np.float64)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.in_dim_:
            raise ValueError(f"Expected query shape (Q, {self.in_dim_}), got {X_arr.shape}.")
        n_query = X_arr.shape[0]
        if n_query == 0:
            return np.empty((0,), dtype=np.float32), 0.0

        bs = max(1, int(batch_size))
        self._before_warm_scoring()
        t0 = time.perf_counter()
        chunks: list[np.ndarray] = []
        for start in range(0, n_query, bs):
            Z_b = self.scaler_.transform(X_arr[start : start + bs])
            s_b = self._score_chunk_impl(Z_b)
            chunks.append(np.asarray(s_b, dtype=np.float64).reshape(-1))
        warm_ms = (time.perf_counter() - t0) * 1000.0
        scores = np.concatenate(chunks, axis=0).astype(np.float32)
        scores = np.nan_to_num(scores, nan=0.0, posinf=1e6, neginf=-1e6)
        return scores, float(warm_ms)

    def _before_warm_scoring(self) -> None:
        """Hook to reset per-call warm telemetry."""

    @abstractmethod
    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        """Subclass Cold setup on standardized support rows."""

    @abstractmethod
    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        """Subclass strictly row-independent Warm scoring on standardized chunk."""


# ---------------------------------------------------------------------------
# Concrete Scorers
# ---------------------------------------------------------------------------


class TabFlexLinearICLScorer(BaseTabularTSADScorer):
    """TabFlex positive-kernel linear ICL scorer.

    Uses ``phi(x) = elu(x) + 1`` to cache support summary ``(S, z)`` during
    ``fit_cold()`` and score queries in ``O(Q D^2)`` warm time.
    """

    method_name = "tabflex"

    def __init__(self, seed: int = 42, eps: float = 1e-6) -> None:
        super().__init__(seed=seed, eps=eps)
        self.W_q_: np.ndarray | None = None
        self.W_k_: np.ndarray | None = None
        self.S_: np.ndarray | None = None
        self.z_: np.ndarray | None = None
        self.S_y_: np.ndarray | None = None
        self.n_support_: int = 0

    @staticmethod
    def positive_feature_map(x: np.ndarray) -> np.ndarray:
        """Positive kernel map phi(x) = elu(x) + 1 (> 0 everywhere)."""
        x_clipped = np.clip(x, -25.0, 25.0)
        return np.where(x_clipped > 0.0, x_clipped, np.expm1(x_clipped)) + 1.0

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        rng = np.random.default_rng(self.seed)
        dim = Z_support.shape[1]
        # Identity-anchored orthogonal projection preserves feature geometry
        ortho = _build_orthogonal_matrix(dim, dim, rng)
        proj = 0.7 * np.eye(dim, dtype=np.float64) + 0.3 * ortho
        self.W_k_ = proj
        self.W_q_ = proj

        k_phi = self.positive_feature_map(Z_support @ self.W_k_)
        self.S_ = k_phi.T @ Z_support
        self.z_ = np.sum(k_phi, axis=0)
        self.n_support_ = Z_support.shape[0]
        if y_support is not None and np.any(y_support > 0.0):
            self.S_y_ = k_phi.T @ y_support
        else:
            self.S_y_ = None

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self.W_q_ is not None and self.S_ is not None and self.z_ is not None
        q_phi = self.positive_feature_map(Z_chunk @ self.W_q_)
        denom = np.maximum(q_phi @ self.z_, self.eps)
        z_hat = (q_phi @ self.S_) / denom[:, None]
        recon_err = np.sqrt(np.mean((Z_chunk - z_hat) ** 2, axis=1) + self.eps)
        if self.S_y_ is not None:
            recon_err = recon_err + (q_phi @ self.S_y_) / denom
        return recon_err


@dataclass(frozen=True)
class _TACOLatentCache:
    """Immutable snapshot of TACO compressed latent rows for atomic swapping."""

    keys: np.ndarray
    values: np.ndarray
    targets: np.ndarray


class TACOLatentICLScorer(BaseTabularTSADScorer):
    """TACO 2D-compressed latent ICL scorer with atomic cache swapping."""

    method_name = "taco"

    def __init__(
        self,
        n_latent_rows: int = 32,
        d_latent: int = 64,
        seed: int = 42,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(seed=seed, eps=eps)
        self.n_latent_rows = max(1, int(n_latent_rows))
        self.d_latent = max(4, int(d_latent))
        self._W_in: np.ndarray | None = None
        self._latent_cache: _TACOLatentCache | None = None

    @property
    def latent_keys(self) -> np.ndarray | None:
        return None if self._latent_cache is None else self._latent_cache.keys

    @property
    def latent_values(self) -> np.ndarray | None:
        return None if self._latent_cache is None else self._latent_cache.values

    @property
    def latent_targets(self) -> np.ndarray | None:
        return None if self._latent_cache is None else self._latent_cache.targets

    def swap_latent_cache(
        self,
        latent_keys: np.ndarray,
        latent_values: np.ndarray,
        latent_targets: np.ndarray | None = None,
    ) -> None:
        """Atomically swap the cached K latent rows used during Warm scoring."""
        k_arr = np.asarray(latent_keys, dtype=np.float64).copy()
        v_arr = np.asarray(latent_values, dtype=np.float64).copy()
        if k_arr.ndim != 2 or v_arr.ndim != 2 or k_arr.shape[0] != v_arr.shape[0]:
            raise ValueError(
                f"Incompatible latent cache shapes: keys={k_arr.shape}, values={v_arr.shape}"
            )
        if latent_targets is None:
            t_arr = np.zeros((k_arr.shape[0],), dtype=np.float64)
        else:
            t_arr = np.asarray(latent_targets, dtype=np.float64).reshape(-1).copy()
            if t_arr.shape[0] != k_arr.shape[0]:
                raise ValueError("latent_targets length must match latent_keys rows.")
        new_cache = _TACOLatentCache(keys=k_arr, values=v_arr, targets=t_arr)
        self._latent_cache = new_cache

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        rng = np.random.default_rng(self.seed)
        n_sup, dim = Z_support.shape
        d_lat = self.d_latent
        k_rows = self.n_latent_rows

        self._W_in = _build_orthogonal_matrix(dim, d_lat, rng)
        H_sup = Z_support @ self._W_in

        # Build K dummy target-masked rows seeded from support prototypes
        if n_sup >= k_rows:
            chosen = rng.choice(n_sup, size=k_rows, replace=False)
            L_dummy = H_sup[chosen].copy()
        else:
            reps = (k_rows + n_sup - 1) // n_sup
            L_dummy = np.tile(H_sup, (reps, 1))[:k_rows].copy()
            L_dummy += rng.normal(0.0, 0.05, size=L_dummy.shape)

        # 2D compressor: cross-attend dummy target-masked rows over support rows
        logits = (L_dummy @ H_sup.T) / np.sqrt(float(d_lat))
        attn = _softmax(logits, axis=1)
        H_comp = attn @ H_sup

        # Residual MLP refinement on compressed latent rows
        W_mlp1 = _build_orthogonal_matrix(d_lat, d_lat, rng) * 0.5
        W_mlp2 = _build_orthogonal_matrix(d_lat, d_lat, rng) * 0.5
        h_mean = np.mean(H_comp, axis=1, keepdims=True)
        h_std = np.std(H_comp, axis=1, keepdims=True)
        h_norm = (H_comp - h_mean) / np.maximum(h_std, self.eps)
        pre_act = h_norm @ W_mlp1
        # GELU approximation
        gelu = (
            0.5
            * pre_act
            * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (pre_act + 0.044715 * pre_act**3)))
        )
        L_latent = H_comp + (gelu @ W_mlp2)

        L_proto = attn @ Z_support
        if y_support is not None and np.any(y_support > 0.0):
            L_targets = attn @ y_support
        else:
            L_targets = np.zeros((k_rows,), dtype=np.float64)

        self.swap_latent_cache(
            latent_keys=L_latent, latent_values=L_proto, latent_targets=L_targets
        )

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        cache = self._latent_cache
        assert cache is not None and self._W_in is not None
        q_lat = Z_chunk @ self._W_in
        logits = (q_lat @ cache.keys.T) / np.sqrt(float(self.d_latent))
        attn = _softmax(logits, axis=1)
        z_hat = attn @ cache.values
        recon_err = np.sqrt(np.mean((Z_chunk - z_hat) ** 2, axis=1) + self.eps)
        dists = np.linalg.norm(q_lat[:, None, :] - cache.keys[None, :, :], axis=2)
        min_lat_dist = np.min(dists, axis=1) / np.sqrt(float(self.d_latent))
        return recon_err + 0.25 * min_lat_dist + (attn @ cache.targets)


class LoCalPFNRetrievalScorer(BaseTabularTSADScorer):
    """LoCalPFN kNN local-neighborhood retrieval + local ICL anomaly scorer."""

    method_name = "localpfn"

    def __init__(self, n_neighbors: int = 16, seed: int = 42, eps: float = 1e-6) -> None:
        super().__init__(seed=seed, eps=eps)
        self.n_neighbors = max(1, int(n_neighbors))
        self._nn: NearestNeighbors | None = None
        self._Z_support: np.ndarray | None = None
        self._y_support: np.ndarray | None = None
        self._tau: float = 1.0
        self.last_search_ms: float = 0.0
        self.last_score_ms: float = 0.0

    def _before_warm_scoring(self) -> None:
        self.last_search_ms = 0.0
        self.last_score_ms = 0.0

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        self._Z_support = Z_support.copy()
        self._y_support = None if y_support is None else y_support.copy()
        k_eff = min(self.n_neighbors, Z_support.shape[0])
        # Use brute-force Euclidean search for exact single-row vs batch parity
        self._nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean", algorithm="brute")
        self._nn.fit(self._Z_support)
        self._tau = max(np.sqrt(float(Z_support.shape[1])) * 0.5, self.eps)

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self._nn is not None and self._Z_support is not None
        t_search = time.perf_counter()
        dists, indices = self._nn.kneighbors(Z_chunk, return_distance=True)
        self.last_search_ms += (time.perf_counter() - t_search) * 1000.0

        t_score = time.perf_counter()
        neighbors = self._Z_support[indices]
        weights = _softmax(-(dists * dists) / (2.0 * self._tau * self._tau), axis=1)
        z_local = np.einsum("bk,bkd->bd", weights, neighbors)
        local_resid = np.sqrt(np.mean((Z_chunk - z_local) ** 2, axis=1) + self.eps)
        knn_dist = np.mean(dists, axis=1) / np.sqrt(max(float(Z_chunk.shape[1]), 1.0))
        score = local_resid + 0.5 * knn_dist
        if self._y_support is not None and np.any(self._y_support > 0.0):
            score = score + np.sum(weights * self._y_support[indices], axis=1)
        self.last_score_ms += (time.perf_counter() - t_score) * 1000.0
        return score


class TabICLRowEmbeddingScorer(BaseTabularTSADScorer):
    """TabICL-style column-summary -> row `[CLS]` embedding -> Frozen ICL scorer."""

    method_name = "tabicl_row"

    def __init__(
        self,
        d_emb: int = 32,
        max_bank: int = 512,
        seed: int = 42,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(seed=seed, eps=eps)
        self.d_emb = max(8, int(d_emb))
        self.max_bank = max(8, int(max_bank))
        self._col_stats: np.ndarray | None = None
        self._col_pos: np.ndarray | None = None
        self._cls_token: np.ndarray | None = None
        self._W_col: np.ndarray | None = None
        self._W_q: np.ndarray | None = None
        self._W_k: np.ndarray | None = None
        self._W_v: np.ndarray | None = None
        self._E_bank: np.ndarray | None = None
        self._y_bank: np.ndarray | None = None

    def _encode_rows(self, Z_rows: np.ndarray) -> np.ndarray:
        """Encode `(B, D)` into row `[CLS]` embeddings `(B, d_emb)` independently per row."""
        assert (
            self._col_stats is not None
            and self._col_pos is not None
            and self._cls_token is not None
            and self._W_col is not None
            and self._W_q is not None
            and self._W_k is not None
            and self._W_v is not None
        )
        bs, dim = Z_rows.shape
        # Per-row, per-column token features: [z_{b, d}, q25_d, q50_d, q75_d, iqr_d]
        col_ctx = np.broadcast_to(self._col_stats[None, :, :], (bs, dim, 4))
        tok_in = np.concatenate([Z_rows[:, :, None], col_ctx], axis=2)  # (B, D, 5)
        col_tokens = np.tanh(tok_in @ self._W_col) + self._col_pos[None, :, :]
        cls_tokens = np.broadcast_to(self._cls_token[None, :, :], (bs, 1, self.d_emb))
        seq = np.concatenate([cls_tokens, col_tokens], axis=1)  # (B, D+1, d_emb)

        # Self-attention strictly across columns (axis=1) within each row independently
        Q = seq @ self._W_q
        K = seq @ self._W_k
        V = seq @ self._W_v
        logits = np.matmul(Q, K.swapaxes(1, 2)) / np.sqrt(float(self.d_emb))
        attn = _softmax(logits, axis=-1)
        out = np.matmul(attn, V) + seq
        cls_out = out[:, 0, :]
        norms = np.linalg.norm(cls_out, axis=1, keepdims=True)
        return cls_out / np.maximum(norms, self.eps)

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        rng = np.random.default_rng(self.seed)
        n_sup, dim = Z_support.shape

        q25 = np.percentile(Z_support, 25, axis=0)
        q50 = np.percentile(Z_support, 50, axis=0)
        q75 = np.percentile(Z_support, 75, axis=0)
        iqr = q75 - q25
        self._col_stats = np.stack([q25, q50, q75, iqr], axis=1).astype(np.float64)

        self._W_col = _build_orthogonal_matrix(5, self.d_emb, rng)
        self._col_pos = rng.normal(0.0, 0.1, size=(dim, self.d_emb))
        self._cls_token = rng.normal(0.0, 0.2, size=(1, self.d_emb))
        self._W_q = _build_orthogonal_matrix(self.d_emb, self.d_emb, rng)
        self._W_k = _build_orthogonal_matrix(self.d_emb, self.d_emb, rng)
        self._W_v = _build_orthogonal_matrix(self.d_emb, self.d_emb, rng)

        E_all = self._encode_rows(Z_support)
        if n_sup > self.max_bank:
            idx = rng.choice(n_sup, size=self.max_bank, replace=False)
            self._E_bank = E_all[idx]
            self._y_bank = None if y_support is None else y_support[idx]
        else:
            self._E_bank = E_all
            self._y_bank = None if y_support is None else y_support.copy()

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self._E_bank is not None
        E_q = self._encode_rows(Z_chunk)
        sim = E_q @ self._E_bank.T
        weights = _softmax(sim * 10.0, axis=1)
        e_hat = weights @ self._E_bank
        recon_dist = np.linalg.norm(E_q - e_hat, axis=1)
        cos_gap = 1.0 - np.max(sim, axis=1)
        # Also retain standardized feature norm surprise for extreme scale outliers
        feat_norm = np.sqrt(np.mean(Z_chunk * Z_chunk, axis=1) + self.eps)
        score = cos_gap + recon_dist + 0.15 * feat_norm
        if self._y_bank is not None and np.any(self._y_bank > 0.0):
            score = score + (weights @ self._y_bank)
        return score


class ExternalTFMAdapter(BaseTabularTSADScorer):
    """Optional adapter for external ``tabpfn`` / ``tabicl`` packages with license audit."""

    method_name = "external_tfm"
    license_audit_note: str = (
        "AUDIT NOTICE: External TabPFN/TabICL pre-trained checkpoints may carry "
        "non-commercial or attribution license restrictions (e.g. Prior Labs License). "
        "Verify commercial compatibility before production use; offline TabFlex/TACO/"
        "LoCalPFN/TabICL-row scorers require no external weights."
    )

    def __init__(self, backend: str = "tabpfn", seed: int = 42, eps: float = 1e-6) -> None:
        super().__init__(seed=seed, eps=eps)
        backend_norm = backend.strip().lower()
        if backend_norm not in ("tabpfn", "tabicl"):
            raise ValueError(f"Unsupported ExternalTFMAdapter backend: {backend!r}")
        self.backend = backend_norm
        self._estimator: Any = None

    def is_available(self) -> bool:
        """Return True if the configured optional TFM package is importable."""
        return importlib.util.find_spec(self.backend) is not None

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        if not self.is_available():
            raise ImportError(
                f"Optional package '{self.backend}' is not installed. "
                f"Install with `pip install {self.backend}` to enable ExternalTFMAdapter. "
                f"{self.license_audit_note}"
            )
        if y_support is None or len(np.unique(y_support)) < 2:
            raise ValueError(
                f"{self.backend} classifier requires binary y_support with both classes present."
            )
        if self.backend == "tabpfn":
            from tabpfn import TabPFNClassifier

            self._estimator = TabPFNClassifier(device="cpu", random_state=self.seed)
        else:
            from tabicl import TabICLClassifier

            self._estimator = TabICLClassifier(device="cpu", random_state=self.seed)
        self._estimator.fit(Z_support, y_support.astype(int))

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self._estimator is not None
        probs = self._estimator.predict_proba(Z_chunk)
        return np.asarray(probs[:, 1], dtype=np.float64)


class _Rank1BatchEnsembleAE(nn.Module):
    """Lightweight rank-1 BatchEnsemble autoencoder in float64 for exact row parity."""

    def __init__(self, in_dim: int, hidden_dim: int = 48, k_ensemble: int = 6) -> None:
        super().__init__()
        self.k_ensemble = k_ensemble
        self.fc1 = nn.Linear(in_dim, hidden_dim, dtype=torch.float64)
        self.fc2 = nn.Linear(hidden_dim, in_dim, dtype=torch.float64)
        self.r1 = nn.Parameter(torch.ones(k_ensemble, in_dim, dtype=torch.float64))
        self.s1 = nn.Parameter(torch.ones(k_ensemble, hidden_dim, dtype=torch.float64))
        self.r2 = nn.Parameter(torch.ones(k_ensemble, hidden_dim, dtype=torch.float64))
        self.s2 = nn.Parameter(torch.ones(k_ensemble, in_dim, dtype=torch.float64))
        self.act = nn.SiLU()
        with torch.no_grad():
            self.r1.normal_(mean=1.0, std=0.1)
            self.s1.normal_(mean=1.0, std=0.1)
            self.r2.normal_(mean=1.0, std=0.1)
            self.s2.normal_(mean=1.0, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, D) -> out: (B, K, D)
        x_k = x.unsqueeze(1) * self.r1.unsqueeze(0)
        h = self.act(self.fc1(x_k) * self.s1.unsqueeze(0))
        h_k = h * self.r2.unsqueeze(0)
        out = self.fc2(h_k) * self.s2.unsqueeze(0)
        return out


class TabMControlScorer(BaseTabularTSADScorer):
    """TabM-style rank-1 BatchEnsemble MLP control scorer."""

    method_name = "tabm"

    def __init__(
        self,
        hidden_dim: int = 48,
        k_ensemble: int = 6,
        n_steps: int = 12,
        lr: float = 0.03,
        seed: int = 42,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(seed=seed, eps=eps)
        self.hidden_dim = max(8, int(hidden_dim))
        self.k_ensemble = max(2, int(k_ensemble))
        self.n_steps = max(1, int(n_steps))
        self.lr = float(lr)
        self._model: _Rank1BatchEnsembleAE | None = None

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        del y_support
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        torch.manual_seed(self.seed)
        model = _Rank1BatchEnsembleAE(
            in_dim=Z_support.shape[1],
            hidden_dim=self.hidden_dim,
            k_ensemble=self.k_ensemble,
        )
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)

        n_sup = Z_support.shape[0]
        if n_sup > 256:
            idx = torch.randperm(n_sup, generator=gen)[:256].numpy()
            Z_fit = torch.from_numpy(Z_support[idx].copy())
        else:
            Z_fit = torch.from_numpy(Z_support.copy())

        target = Z_fit.unsqueeze(1).expand(-1, self.k_ensemble, -1)
        for _ in range(self.n_steps):
            opt.zero_grad(set_to_none=True)
            pred = model(Z_fit)
            loss = torch.mean((pred - target) ** 2)
            loss.backward()
            opt.step()

        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)
        self._model = model

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self._model is not None
        with torch.no_grad():
            z_t = torch.from_numpy(Z_chunk.copy())
            recon = self._model(z_t)
            mse_k = torch.mean((recon - z_t.unsqueeze(1)) ** 2, dim=2)
            epistemic_var = torch.mean(torch.var(recon, dim=1, unbiased=False), dim=1)
            scores = torch.mean(mse_k, dim=1) + 0.5 * epistemic_var
        return scores.cpu().numpy()


class FastTreeControlScorer(BaseTabularTSADScorer):
    """Fast deterministic IsolationForest tabular control scorer."""

    method_name = "fast_tree"

    def __init__(self, n_estimators: int = 100, seed: int = 42, eps: float = 1e-6) -> None:
        super().__init__(seed=seed, eps=eps)
        self.n_estimators = max(10, int(n_estimators))
        self._forest: IsolationForest | None = None

    def _fit_cold_impl(self, Z_support: np.ndarray, y_support: np.ndarray | None) -> None:
        del y_support
        forest = IsolationForest(
            n_estimators=self.n_estimators,
            random_state=self.seed,
            n_jobs=1,
        )
        forest.fit(Z_support)
        self._forest = forest

    def _score_chunk_impl(self, Z_chunk: np.ndarray) -> np.ndarray:
        assert self._forest is not None
        # decision_function > 0 for inliers, < 0 for outliers -> negate for anomaly score
        return -self._forest.decision_function(Z_chunk)


# ---------------------------------------------------------------------------
# Factory & End-to-End TSAD Runner
# ---------------------------------------------------------------------------


def build_tabular_scorer(method: str, seed: int = 42, **kwargs: Any) -> BaseTabularTSADScorer:
    """Instantiate a concrete ``BaseTabularTSADScorer`` by method name."""
    key = method.strip().lower()
    if key == "tabflex":
        return TabFlexLinearICLScorer(seed=seed, **kwargs)
    if key == "taco":
        return TACOLatentICLScorer(seed=seed, **kwargs)
    if key in ("localpfn", "local_pfn"):
        return LoCalPFNRetrievalScorer(seed=seed, **kwargs)
    if key in ("tabicl_row", "tabicl"):
        return TabICLRowEmbeddingScorer(seed=seed, **kwargs)
    if key == "tabm":
        return TabMControlScorer(seed=seed, **kwargs)
    if key in ("fast_tree", "isoforest", "isolation_forest"):
        return FastTreeControlScorer(seed=seed, **kwargs)
    if key in ("external_tabpfn", "external_tabicl"):
        backend = "tabpfn" if key == "external_tabpfn" else "tabicl"
        return ExternalTFMAdapter(backend=backend, seed=seed, **kwargs)
    raise ValueError(
        f"Unknown tabular TSAD method {method!r}. Expected one of: "
        "tabflex, taco, localpfn, tabicl_row, tabm, fast_tree, external_tabpfn, external_tabicl."
    )


def _extract_windows_from_loader(loader: Any) -> np.ndarray:
    """Collect `(N, L, C)` windows from a DataLoader yielding tensors, tuples, or dicts."""
    batches: list[np.ndarray] = []
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            x = batch[0]
        elif isinstance(batch, dict):
            x = batch.get("x", batch.get("windows", next(iter(batch.values()))))
        else:
            x = batch
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy()
        else:
            arr = np.asarray(x)
        batches.append(arr)
    if not batches:
        return np.empty((0, 0, 0), dtype=np.float32)
    return np.concatenate(batches, axis=0)


def _expand_window_scores(win_scores: np.ndarray, win_size: int) -> np.ndarray:
    """Broadcast `(N,)` window anomaly scores to `(N, win_size)` for point reconstruction."""
    return np.repeat(win_scores[:, None], win_size, axis=1)


def run_tabular_tfm_tsad(
    name: str,
    method: str = "tabflex",
    win_size: int = 96,
    step: int = 96,
    data_root: str | Path = "external/TFCdetector/data",
    repeats: int = 2,
    seed: int = 42,
    **kwargs: Any,
) -> ProfileReport:
    """Run Cold+Warm Tabular TFM TSAD evaluation on a dataset and return ProfileReport."""
    from src.calibration_shift import scores_to_calibrated_probs
    from src.dataset_adapter import load_tsad_splits, reconstruct_point_scores
    from src.metrics_suite import evaluate_anomaly_scores

    batch_size = int(kwargs.pop("batch_size", 128))
    loader_batch_size = int(kwargs.pop("loader_batch_size", 256))
    val_ratio = float(kwargs.pop("val_ratio", 0.2))
    override_ratio = kwargs.pop("anomaly_ratio", None)
    scorer = build_tabular_scorer(method=method, seed=seed, **kwargs)

    bundle = load_tsad_splits(
        name=name,
        win_size=win_size,
        step=step,
        batch_size=loader_batch_size,
        data_root=data_root,
        val_ratio=val_ratio,
        seed=seed,
    )

    w_train = _extract_windows_from_loader(bundle.train_loader)
    w_val = _extract_windows_from_loader(bundle.val_loader)
    w_test = _extract_windows_from_loader(bundle.test_loader)
    X_train_tab, feat_names = window_to_tabular(w_train)
    X_val_tab, _ = window_to_tabular(w_val) if len(w_val) > 0 else (X_train_tab, feat_names)
    X_test_tab, _ = window_to_tabular(w_test)

    cold_ms = scorer.fit_cold(X_train_tab)

    # Warmup slice prior to timed repeats
    if len(X_test_tab) > 0:
        _ = scorer.score_warm(X_test_tab[: min(len(X_test_tab), 16)], batch_size=batch_size)

    repeat_ms: list[float] = []
    win_scores = np.empty((0,), dtype=np.float32)
    tracemalloc.start()
    try:
        for _ in range(max(1, int(repeats))):
            win_scores, warm_ms = scorer.score_warm(X_test_tab, batch_size=batch_size)
            repeat_ms.append(warm_ms)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    n_win = max(len(X_test_tab), 1)
    per_win_ms = np.asarray(repeat_ms, dtype=np.float64) / float(n_win)
    ms_per_win = float(np.median(per_win_ms))
    p50_ms = float(np.percentile(per_win_ms, 50))
    p95_ms = float(np.percentile(per_win_ms, 95))
    p99_ms = float(np.percentile(per_win_ms, 99))
    win_per_sec = float(1000.0 / ms_per_win) if ms_per_win > 0.0 else 0.0
    peak_mem_mb = float(peak_bytes / (1024.0 * 1024.0))

    point_win_scores = _expand_window_scores(win_scores, bundle.win_size)
    point_scores = reconstruct_point_scores(
        point_win_scores,
        orig_len=len(bundle.y_test),
        win_size=bundle.win_size,
        step=bundle.step,
    )

    val_scores, _ = scorer.score_warm(X_val_tab, batch_size=batch_size)
    val_point_scores = _expand_window_scores(val_scores, bundle.win_size).reshape(-1)
    cal_probs = scores_to_calibrated_probs(point_scores, val_point_scores)

    default_ratio = float(bundle.metadata.get("anomaly_ratio", 1.0)) if bundle.metadata else 1.0
    anomaly_ratio = float(override_ratio) if override_ratio is not None else default_ratio
    metrics = evaluate_anomaly_scores(
        scores=point_scores,
        gt=bundle.y_test,
        anomaly_ratio=anomaly_ratio,
        sliding_window=bundle.win_size,
        probs=cal_probs,
    )

    meta: dict[str, Any] = {
        "method": method,
        "n_features": len(feat_names),
        "n_train_windows": len(X_train_tab),
        "n_test_windows": len(X_test_tab),
        "repeats": int(repeats),
        "seed": int(seed),
    }
    if isinstance(scorer, LoCalPFNRetrievalScorer):
        meta["last_search_ms"] = scorer.last_search_ms
        meta["last_score_ms"] = scorer.last_score_ms
    if isinstance(scorer, ExternalTFMAdapter):
        meta["license_audit_note"] = scorer.license_audit_note

    return ProfileReport(
        f1=float(metrics.pa_f1),
        raw_f1=float(metrics.raw_f1),
        aff_f1=float(metrics.aff_f1),
        aff_p=float(metrics.aff_p),
        aff_r=float(metrics.aff_r),
        v_roc=float(metrics.vus_roc),
        v_pr=float(metrics.vus_pr),
        r_auc_roc=float(metrics.r_auc_roc),
        r_auc_pr=float(metrics.r_auc_pr),
        ms_per_win=ms_per_win,
        win_per_sec=win_per_sec,
        peak_vram_mb=peak_mem_mb,
        model_name=f"TabularTFM_{method}",
        dataset=name,
        cold_ms=float(cold_ms),
        p50_ms_per_win=p50_ms,
        p95_ms_per_win=p95_ms,
        p99_ms_per_win=p99_ms,
        train_s_per_epoch=float(cold_ms / 1000.0),
        exit_rate=0.0,
        nll=float(metrics.nll),
        brier=float(metrics.brier),
        ece=float(metrics.ece),
        block_breakdown_pct={"tabular_warm_scoring": 100.0},
        attention_pairs=0,
        estimated_flops_per_win=int(len(feat_names) * len(feat_names)),
        device="cpu",
        metadata=meta,
    )
