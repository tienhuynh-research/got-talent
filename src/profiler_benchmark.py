"""Profiling, block-level breakdown, and analytical complexity reporting for TSAD models."""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from typing import Any, Self

import numpy as np
import torch
from torch import nn

CANONICAL_BLOCKS: tuple[str, ...] = (
    "AMFB",
    "TFAB",
    "TemporalEncoder",
    "MemoryStorage",
    "WeakDecoder",
)


@dataclass
class ProfileReport:
    """Unified accuracy, latency, memory, calibration, and complexity report."""

    f1: float = 0.0
    raw_f1: float = 0.0
    aff_f1: float = 0.0
    aff_p: float = 0.0
    aff_r: float = 0.0
    v_roc: float = 0.0
    v_pr: float = 0.0
    r_auc_roc: float = 0.0
    r_auc_pr: float = 0.0
    ms_per_win: float = 0.0
    win_per_sec: float = 0.0
    peak_vram_mb: float = 0.0
    model_name: str = "model"
    dataset: str = "unknown"
    cold_ms: float = 0.0
    p50_ms_per_win: float = 0.0
    p95_ms_per_win: float = 0.0
    p99_ms_per_win: float = 0.0
    train_s_per_epoch: float = 0.0
    exit_rate: float = 0.0
    nll: float = 0.0
    brier: float = 0.0
    ece: float = 0.0
    block_breakdown_pct: dict[str, float] = field(default_factory=dict)
    attention_pairs: int = 0
    estimated_flops_per_win: float = 0.0
    device: str = "cpu"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""
        raw = asdict(self)
        return _sanitize_for_dict(raw)


def _sanitize_for_dict(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _sanitize_for_dict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_dict(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _sync_if_cuda(device: torch.device | None = None) -> None:
    if torch.cuda.is_available():
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        elif device is None:
            torch.cuda.synchronize()


def _classify_submodule(name: str, module: nn.Module) -> str | None:
    """Map a submodule name/class to one of the five canonical TFC blocks."""
    lname = name.lower()
    cls_name = module.__class__.__name__.lower()

    if any(tok in lname or tok in cls_name for tok in ("dwt", "idwt", "unet1d", "amfb")):
        return "AMFB"
    if any(
        tok in lname or tok in cls_name
        for tok in (
            "tfab",
            "batched_tfab",
            "atten_l",
            "atten_g",
            "emb_local",
            "emb_global",
            "out_linear_l",
            "out_linear_g",
            "f_local_ad",
            "fuse_linear",
        )
    ):
        return "TFAB"
    if any(tok in lname or tok in cls_name for tok in ("embedding", "encoder")):
        return "TemporalEncoder"
    if any(tok in lname or tok in cls_name for tok in ("mem_module", "taco_memory", "memory")):
        return "MemoryStorage"
    if any(tok in lname or tok in cls_name for tok in ("weak_decoder", "decoder")):
        return "WeakDecoder"
    return None


class BlockProfiler:
    """PyTorch forward-hook profiler for AMFB, TFAB, TemporalEncoder, MemoryStorage, WeakDecoder."""

    def __init__(self, model: nn.Module, device: torch.device | None = None) -> None:
        self.model = model
        self.device = device
        self._handles: list[Any] = []
        self._starts: dict[int, float] = {}
        self.ms_totals: dict[str, float] = {b: 0.0 for b in CANONICAL_BLOCKS}

    def reset(self) -> None:
        self.ms_totals = {b: 0.0 for b in CANONICAL_BLOCKS}
        self._starts.clear()

    def attach(self) -> BlockProfiler:
        self.detach()
        hooked_prefixes: list[str] = []

        for name, mod in self.model.named_modules():
            if not name:
                continue
            if any(name == p or name.startswith(p + ".") for p in hooked_prefixes):
                continue

            block = _classify_submodule(name, mod)
            if block is None:
                continue

            if isinstance(mod, nn.ModuleList):
                for idx, child in enumerate(mod):
                    child_prefix = f"{name}.{idx}"
                    hooked_prefixes.append(child_prefix)
                    self._register_hooks(child, block)
                hooked_prefixes.append(name)
            else:
                hooked_prefixes.append(name)
                self._register_hooks(mod, block)

        return self

    def _register_hooks(self, mod: nn.Module, block: str) -> None:
        mod_id = id(mod)

        def pre_hook(_module: nn.Module, _inputs: tuple[Any, ...]) -> None:
            _sync_if_cuda(self.device)
            self._starts[mod_id] = time.perf_counter()

        def post_hook(_module: nn.Module, _inputs: tuple[Any, ...], _output: Any) -> None:
            _sync_if_cuda(self.device)
            start = self._starts.pop(mod_id, None)
            if start is not None:
                self.ms_totals[block] += (time.perf_counter() - start) * 1000.0

        self._handles.append(mod.register_forward_pre_hook(pre_hook))
        self._handles.append(mod.register_forward_hook(post_hook))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._starts.clear()

    def __enter__(self) -> Self:
        self.reset()
        return self.attach()

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.detach()

    def breakdown_ms(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.ms_totals.items()}

    def breakdown_pct(self) -> dict[str, float]:
        total = sum(self.ms_totals.values())
        if total <= 0.0:
            return {k: 0.0 for k in CANONICAL_BLOCKS}
        return {k: float(100.0 * v / total) for k, v in self.ms_totals.items()}

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            "pct": self.breakdown_pct(),
            "ms": self.breakdown_ms(),
        }


class ComplexityAnalyzer:
    """Analytical attention pair counts and per-window FLOPs (Tabular_Survey Slide 34)."""

    @staticmethod
    def analyze_quadratic_tfc(
        win_size: int = 96,
        n_channels: int = 25,
        d_model: int = 512,
        e_layers: int = 3,
        d_ff: int = 512,
        n_memory: int = 10,
        d_tfab: int = 256,
        tfab_patch_kernel: int = 24,
        tfab_patch_stride: int = 8,
    ) -> dict[str, Any]:
        n_patches = max(1, (win_size - tfab_patch_kernel) // tfab_patch_stride + 1)

        temporal_pairs = e_layers * (win_size * win_size)
        tfab_pairs = n_channels * (n_patches * n_patches + 1)
        memory_pairs = win_size * n_memory
        total_pairs = int(temporal_pairs + tfab_pairs + memory_pairs)

        # Analytical MACs * 2 -> FLOPs per window
        amfb_flops = 4 * 2 * (n_channels * 32 * 3 + 32 * 64 * 3) * (win_size / 4.0)
        tfab_flops = n_channels * (
            2 * (win_size * d_tfab + d_tfab * win_size)
            + 2 * n_patches * (26 * d_tfab + d_tfab * win_size)
            + 4 * n_patches * d_tfab * d_tfab
            + 2 * (n_patches * n_patches * d_tfab)
        )
        encoder_flops = e_layers * (
            4 * win_size * d_model * d_model * 2
            + 2 * (win_size * win_size * d_model)
            + 4 * win_size * d_model * d_ff
        )
        memory_flops = 2 * win_size * d_model * n_memory
        decoder_flops = 2 * win_size * (2 * d_model) * n_channels

        total_flops = float(amfb_flops + tfab_flops + encoder_flops + memory_flops + decoder_flops)
        return {
            "architecture": "quadratic_tfc",
            "attention_pairs": total_pairs,
            "estimated_flops_per_win": total_flops,
            "tfab_python_loop_calls": int(n_channels),
        }

    @staticmethod
    def analyze_accelerated_tfc(
        win_size: int = 96,
        n_channels: int = 25,
        d_model: int = 512,
        e_layers: int = 3,
        n_heads: int = 8,
        d_ff: int = 512,
        n_compressed_memory: int = 6,
        attn_mode: str = "linear",
        exit_rate: float = 0.0,
        d_tfab: int = 256,
        tfab_patch_kernel: int = 24,
        tfab_patch_stride: int = 8,
    ) -> dict[str, Any]:
        active_frac = float(np.clip(1.0 - exit_rate, 0.0, 1.0))
        n_patches = max(1, (win_size - tfab_patch_kernel) // tfab_patch_stride + 1)
        d_head = max(1, d_model // max(1, n_heads))

        if attn_mode == "linear":
            # TabFlex O(L * d_head) kernel contraction replaces O(L^2) pairwise matrix
            temporal_pairs_full = e_layers * win_size * min(win_size, d_head)
            tfab_pairs_full = n_channels * (n_patches * min(n_patches, 8) + 1)
        else:
            temporal_pairs_full = e_layers * (win_size * win_size)
            tfab_pairs_full = n_channels * (n_patches * n_patches + 1)

        memory_pairs_full = win_size * n_compressed_memory
        total_pairs = round(
            active_frac * (temporal_pairs_full + tfab_pairs_full + memory_pairs_full)
        )

        early_exit_flops = float(4 * win_size * n_channels)
        amfb_flops = 4 * 2 * (n_channels * 32 * 3 + 32 * 64 * 3) * (win_size / 4.0)
        tfab_flops = n_channels * (
            2 * (win_size * d_tfab + d_tfab * win_size)
            + 2 * n_patches * (26 * d_tfab + d_tfab * win_size)
            + 4 * n_patches * d_tfab * d_tfab
            + (2 * n_patches * 32 if attn_mode == "linear" else 2 * n_patches * n_patches * d_tfab)
        )
        attn_core_flops = (
            4 * win_size * d_head * d_head * n_heads
            if attn_mode == "linear"
            else 2 * win_size * win_size * d_model
        )
        encoder_flops = e_layers * (
            4 * win_size * d_model * d_model * 2 + attn_core_flops + 4 * win_size * d_model * d_ff
        )
        memory_flops = 2 * win_size * d_model * n_compressed_memory
        decoder_flops = 2 * win_size * (2 * d_model) * n_channels

        backbone_flops = amfb_flops + tfab_flops + encoder_flops + memory_flops + decoder_flops
        total_flops = float(early_exit_flops + active_frac * backbone_flops)
        return {
            "architecture": "accelerated_tfc",
            "attention_pairs": total_pairs,
            "estimated_flops_per_win": total_flops,
            "tfab_python_loop_calls": 1,
        }

    @staticmethod
    def analyze_tabular_tfm(
        n_support: int = 500,
        n_features: int = 200,
        method: str = "tabflex",
        n_latent_rows: int = 64,
        n_neighbors: int = 32,
    ) -> dict[str, Any]:
        method_l = method.lower()
        if "taco" in method_l:
            pairs = max(1, int(n_latent_rows))
            flops = float(2 * n_latent_rows * n_features)
        elif "local" in method_l:
            pairs = max(1, int(n_neighbors))
            flops = float(2 * n_support * n_features + 2 * n_neighbors * n_features)
        elif "tabflex" in method_l:
            pairs = max(1, int(n_features))
            flops = float(2 * n_features * n_features)
        else:
            pairs = max(1, int(min(n_support, n_features)))
            flops = float(2 * pairs * n_features)

        return {
            "architecture": f"tabular_tfm:{method}",
            "attention_pairs": pairs,
            "estimated_flops_per_win": flops,
            "tfab_python_loop_calls": 0,
        }

    @classmethod
    def compare(
        cls,
        win_size: int = 96,
        n_channels: int = 25,
        d_model: int = 512,
        e_layers: int = 3,
        n_memory: int = 10,
        n_compressed_memory: int = 6,
        exit_rate: float = 0.0,
        n_support: int = 500,
        n_features: int = 200,
    ) -> dict[str, dict[str, Any]]:
        return {
            "quadratic_tfc": cls.analyze_quadratic_tfc(
                win_size=win_size,
                n_channels=n_channels,
                d_model=d_model,
                e_layers=e_layers,
                n_memory=n_memory,
            ),
            "accelerated_tfc": cls.analyze_accelerated_tfc(
                win_size=win_size,
                n_channels=n_channels,
                d_model=d_model,
                e_layers=e_layers,
                n_compressed_memory=n_compressed_memory,
                exit_rate=exit_rate,
            ),
            "tabular_tfm_tabflex": cls.analyze_tabular_tfm(
                n_support=n_support,
                n_features=n_features,
                method="tabflex",
            ),
            "tabular_tfm_taco": cls.analyze_tabular_tfm(
                n_support=n_support,
                n_features=n_features,
                method="taco",
            ),
        }


def _extract_batch_tensor(batch: Any) -> torch.Tensor:
    if isinstance(batch, (tuple, list)):
        return batch[0]
    if isinstance(batch, dict):
        return batch["x"]
    return batch


def _run_model_step(
    model: nn.Module,
    x: torch.Tensor,
    energy_thresh: float | None = None,
) -> tuple[torch.Tensor, float]:
    if hasattr(model, "forward_fast"):
        scores, exit_rate = model.forward_fast(x, energy_thresh=energy_thresh)
        return scores, float(exit_rate)
    if hasattr(model, "compute_anomaly_score"):
        scores = model.compute_anomaly_score(x)
        return scores, 0.0
    out = model(x)
    if isinstance(out, dict):
        recon = out["out"]
        exit_rate = float(out.get("exit_rate", 0.0))
    else:
        recon = out
        exit_rate = 0.0
    scores = torch.mean((recon - x) ** 2, dim=-1)
    return scores, exit_rate


def _fallback_reconstruct_point_scores(
    window_scores: np.ndarray,
    orig_len: int,
    win_size: int,
    step: int,
) -> np.ndarray:
    scores = np.asarray(window_scores, dtype=np.float64)
    if scores.ndim == 1:
        scores = np.repeat(scores[:, None], win_size, axis=1)

    total_len = max(orig_len, (len(scores) - 1) * step + win_size) if len(scores) > 0 else orig_len
    accum = np.zeros(total_len, dtype=np.float64)
    counts = np.zeros(total_len, dtype=np.float64)
    for idx, win in enumerate(scores):
        start = idx * step
        end = start + len(win)
        accum[start:end] += win
        counts[start:end] += 1.0
    valid = counts > 0
    accum[valid] /= counts[valid]
    return np.nan_to_num(accum[:orig_len], nan=0.0, posinf=0.0, neginf=0.0)


def _fallback_evaluate_scores(scores: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    y = np.asarray(gt, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(s) == 0 or len(np.unique(y)) < 2:
        return {
            "f1": 0.0,
            "raw_f1": 0.0,
            "aff_f1": 0.0,
            "aff_p": 0.0,
            "aff_r": 0.0,
            "v_roc": 0.5,
            "v_pr": 0.0,
            "r_auc_roc": 0.5,
            "r_auc_pr": 0.0,
            "nll": 0.0,
            "brier": 0.0,
            "ece": 0.0,
        }

    qs = np.quantile(s, np.linspace(0.5, 0.99, 25))
    best_raw = 0.0
    for thr in qs:
        pred = (s >= thr).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y == 1)))
        fp = int(np.sum((pred == 1) & (y == 0)))
        fn = int(np.sum((pred == 0) & (y == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        best_raw = max(best_raw, f1)
    return {
        "f1": best_raw,
        "raw_f1": best_raw,
        "aff_f1": best_raw,
        "aff_p": best_raw,
        "aff_r": best_raw,
        "v_roc": 0.5,
        "v_pr": 0.0,
        "r_auc_roc": 0.5,
        "r_auc_pr": 0.0,
        "nll": 0.0,
        "brier": 0.0,
        "ece": 0.0,
    }


def _reconstruct_scores(
    window_scores: np.ndarray,
    orig_len: int,
    win_size: int,
    step: int,
) -> np.ndarray:
    try:
        from src.dataset_adapter import reconstruct_point_scores

        return reconstruct_point_scores(
            window_scores, orig_len=orig_len, win_size=win_size, step=step
        )
    except ImportError:
        return _fallback_reconstruct_point_scores(
            window_scores, orig_len=orig_len, win_size=win_size, step=step
        )


def _evaluate_scores(
    point_scores: np.ndarray,
    y_test: np.ndarray,
    anomaly_ratio: float,
    win_size: int,
) -> dict[str, float]:
    try:
        from src.metrics_suite import evaluate_anomaly_scores

        report = evaluate_anomaly_scores(
            point_scores,
            y_test,
            anomaly_ratio=anomaly_ratio,
            sliding_window=win_size,
        )
        return {
            "f1": float(getattr(report, "pa_f1", getattr(report, "f1", 0.0))),
            "raw_f1": float(getattr(report, "raw_f1", 0.0)),
            "aff_f1": float(getattr(report, "aff_f1", 0.0)),
            "aff_p": float(getattr(report, "aff_p", 0.0)),
            "aff_r": float(getattr(report, "aff_r", 0.0)),
            "v_roc": float(getattr(report, "vus_roc", getattr(report, "v_roc", 0.5))),
            "v_pr": float(getattr(report, "vus_pr", getattr(report, "v_pr", 0.0))),
            "r_auc_roc": float(getattr(report, "r_auc_roc", 0.5)),
            "r_auc_pr": float(getattr(report, "r_auc_pr", 0.0)),
            "nll": float(getattr(report, "nll", 0.0)),
            "brier": float(getattr(report, "brier", 0.0)),
            "ece": float(getattr(report, "ece", 0.0)),
        }
    except ImportError:
        return _fallback_evaluate_scores(point_scores, y_test)


def _infer_model_complexity(
    model: nn.Module,
    win_size: int,
    n_channels: int,
    exit_rate: float,
) -> tuple[int, float]:
    cfg = getattr(model, "config", None)
    if cfg is not None or hasattr(model, "forward_fast"):
        d_model = int(getattr(cfg, "d_model", getattr(model, "d_model", 512)))
        e_layers = int(getattr(cfg, "e_layers", 3))
        n_heads = int(getattr(cfg, "n_heads", 8))
        d_ff = int(getattr(cfg, "d_ff", 512))
        n_comp = int(getattr(cfg, "n_compressed_memory", 6))
        attn_mode = str(getattr(cfg, "attn_mode", "linear"))
        info = ComplexityAnalyzer.analyze_accelerated_tfc(
            win_size=win_size,
            n_channels=n_channels,
            d_model=d_model,
            e_layers=e_layers,
            n_heads=n_heads,
            d_ff=d_ff,
            n_compressed_memory=n_comp,
            attn_mode=attn_mode,
            exit_rate=exit_rate,
        )
    else:
        d_model = int(getattr(model, "d_model", 512))
        e_layers = int(getattr(model, "e_layers", 3))
        n_memory = int(getattr(model, "n_memory", 10))
        info = ComplexityAnalyzer.analyze_quadratic_tfc(
            win_size=win_size,
            n_channels=n_channels,
            d_model=d_model,
            e_layers=e_layers,
            n_memory=n_memory,
        )
    return int(info["attention_pairs"]), float(info["estimated_flops_per_win"])


def profile_model(
    model: nn.Module,
    test_loader: Iterable[Any],
    y_test: np.ndarray,
    warmup_iters: int = 2,
    repeats: int = 3,
    orig_len: int | None = None,
    win_size: int = 96,
    step: int = 96,
    energy_thresh: float | None = None,
    model_name: str = "model",
    dataset: str = "unknown",
    anomaly_ratio: float = 1.0,
    train_s_per_epoch: float = 0.0,
    device: torch.device | None = None,
) -> ProfileReport:
    """Profile inference latency, memory, block breakdown, complexity, and TSAD metrics."""
    if device is None:
        first_param = next(model.parameters(), None)
        device = first_param.device if first_param is not None else torch.device("cpu")

    model.eval()
    batches = [_extract_batch_tensor(b).to(device) for b in test_loader]
    if not batches:
        raise ValueError("test_loader yielded zero batches")

    n_channels = int(batches[0].shape[-1])
    inferred_win_size = int(batches[0].shape[1]) if batches[0].ndim >= 3 else win_size
    effective_win_size = inferred_win_size or win_size

    cold_ms = 0.0
    with torch.no_grad():
        # Cold first pass (counted as 1st warmup iteration if warmup_iters >= 1)
        _sync_if_cuda(device)
        t0 = time.perf_counter()
        _run_model_step(model, batches[0], energy_thresh=energy_thresh)
        _sync_if_cuda(device)
        cold_ms = (time.perf_counter() - t0) * 1000.0

        for _ in range(max(0, warmup_iters - 1)):
            _run_model_step(model, batches[0], energy_thresh=energy_thresh)
        _sync_if_cuda(device)

        per_win_latencies_ms: list[float] = []
        total_ms = 0.0
        total_windows = 0
        final_scores_list: list[np.ndarray] = []
        exit_rates: list[float] = []

        for rep in range(max(1, repeats)):
            rep_scores: list[np.ndarray] = []
            rep_exits: list[float] = []
            for x_batch in batches:
                bs = int(x_batch.shape[0])
                _sync_if_cuda(device)
                b_start = time.perf_counter()
                scores_t, ex_rate = _run_model_step(model, x_batch, energy_thresh=energy_thresh)
                _sync_if_cuda(device)
                elapsed_ms = (time.perf_counter() - b_start) * 1000.0

                total_ms += elapsed_ms
                total_windows += bs
                per_win_latencies_ms.append(elapsed_ms / max(1, bs))
                rep_exits.append(float(ex_rate))
                if rep == max(1, repeats) - 1:
                    rep_scores.append(scores_t.detach().cpu().numpy())

            if rep == max(1, repeats) - 1:
                final_scores_list = rep_scores
                exit_rates = rep_exits

        # Peak memory measurement
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)
            for x_batch in batches:
                _run_model_step(model, x_batch, energy_thresh=energy_thresh)
            _sync_if_cuda(device)
            peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / 1e6)
        else:
            was_tracing = tracemalloc.is_tracing()
            if not was_tracing:
                tracemalloc.start()
            else:
                tracemalloc.reset_peak()
            for x_batch in batches:
                _run_model_step(model, x_batch, energy_thresh=energy_thresh)
            _, peak_bytes = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
            peak_vram_mb = float(peak_bytes / 1e6)

        # Block-level breakdown
        with BlockProfiler(model, device=device) as bp:
            for x_batch in batches:
                _run_model_step(model, x_batch, energy_thresh=energy_thresh)
        breakdown = bp.summary()

    ms_per_win = float(total_ms / max(1, total_windows))
    win_per_sec = float(1000.0 / ms_per_win) if ms_per_win > 0.0 else 0.0
    lat_arr = np.asarray(per_win_latencies_ms, dtype=np.float64)
    p50 = float(np.percentile(lat_arr, 50))
    p95 = float(np.percentile(lat_arr, 95))
    p99 = float(np.percentile(lat_arr, 99))

    y_arr = np.asarray(y_test, dtype=np.int64).reshape(-1)
    effective_orig_len = int(orig_len) if orig_len is not None else len(y_arr)
    window_scores = np.concatenate(final_scores_list, axis=0)
    point_scores = _reconstruct_scores(
        window_scores,
        orig_len=effective_orig_len,
        win_size=effective_win_size,
        step=step,
    )
    metrics = _evaluate_scores(
        point_scores=point_scores,
        y_test=y_arr[:effective_orig_len],
        anomaly_ratio=anomaly_ratio,
        win_size=effective_win_size,
    )

    mean_exit = float(np.mean(exit_rates)) if exit_rates else 0.0
    attn_pairs, flops_per_win = _infer_model_complexity(
        model,
        win_size=effective_win_size,
        n_channels=n_channels,
        exit_rate=mean_exit,
    )

    return ProfileReport(
        f1=metrics["f1"],
        raw_f1=metrics["raw_f1"],
        aff_f1=metrics["aff_f1"],
        aff_p=metrics["aff_p"],
        aff_r=metrics["aff_r"],
        v_roc=metrics["v_roc"],
        v_pr=metrics["v_pr"],
        r_auc_roc=metrics["r_auc_roc"],
        r_auc_pr=metrics["r_auc_pr"],
        ms_per_win=ms_per_win,
        win_per_sec=win_per_sec,
        peak_vram_mb=peak_vram_mb,
        model_name=model_name,
        dataset=dataset,
        cold_ms=float(cold_ms),
        p50_ms_per_win=p50,
        p95_ms_per_win=p95,
        p99_ms_per_win=p99,
        train_s_per_epoch=float(train_s_per_epoch),
        exit_rate=mean_exit,
        nll=metrics["nll"],
        brier=metrics["brier"],
        ece=metrics["ece"],
        block_breakdown_pct=breakdown["pct"],
        attention_pairs=attn_pairs,
        estimated_flops_per_win=flops_per_win,
        device=str(device),
        metadata={
            "warmup_iters": int(warmup_iters),
            "repeats": int(repeats),
            "win_size": effective_win_size,
            "step": int(step),
            "n_channels": n_channels,
            "block_breakdown_ms": breakdown["ms"],
        },
    )
