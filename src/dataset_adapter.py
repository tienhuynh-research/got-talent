"""Safe TSAD dataset adapter preventing leakage, NaNs, and length mismatches."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

DATASET_METADATA: dict[str, dict[str, Any]] = {
    "MSL": {"enc_in": 55, "anormly_ratio": 1.0, "subdir": "MSL"},
    "PSM": {"enc_in": 25, "anormly_ratio": 1.0, "subdir": "PSM"},
    "SMD": {"enc_in": 38, "anormly_ratio": 0.5, "subdir": "SMD"},
    "SMAP": {"enc_in": 25, "anormly_ratio": 1.0, "subdir": "SMAP"},
    "SWaT": {"enc_in": 51, "anormly_ratio": 0.1, "subdir": "SWaT"},
    "NIPS_TS_Swan": {"enc_in": 38, "anormly_ratio": 0.9, "subdir": "NIPS_TS_Swan"},
    "NIPS_TS_Water": {"enc_in": 9, "anormly_ratio": 1.0, "subdir": "NIPS_TS_Water"},
    "NIPS_TS_Creditcard": {"enc_in": 31, "anormly_ratio": 1.0, "subdir": "NIPS_TS_Creditcard"},
    "MIX": {"enc_in": 4, "anormly_ratio": 3.18, "subdir": ""},
    "SYNTHETIC": {"enc_in": 8, "anormly_ratio": 5.0, "subdir": ""},
}


class SafeStandardScaler:
    """Leak-free channel-wise standardizer safe on constant channels and NaN/Inf values."""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.median_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> SafeStandardScaler:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            arr = arr.reshape(-1, arr.shape[-1])
        n_channels = arr.shape[1]

        medians = np.zeros(n_channels, dtype=np.float64)
        cleaned = arr.copy()
        for c in range(n_channels):
            col = arr[:, c]
            finite_mask = np.isfinite(col)
            med = float(np.median(col[finite_mask])) if np.any(finite_mask) else 0.0
            medians[c] = med
            if not np.all(finite_mask):
                cleaned[~finite_mask, c] = med

        mean = np.mean(cleaned, axis=0)
        std = np.std(cleaned, axis=0)
        std = np.where((~np.isfinite(std)) | (std < self.eps), 1.0, std)

        self.median_ = medians
        self.mean_ = mean
        self.std_ = std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.median_ is None:
            raise RuntimeError("SafeStandardScaler must be fitted before transform().")
        arr = np.asarray(X, dtype=np.float64)
        orig_shape = arr.shape
        if arr.ndim != 2:
            arr = arr.reshape(-1, arr.shape[-1])

        cleaned = arr.copy()
        non_finite = ~np.isfinite(cleaned)
        if np.any(non_finite):
            row_idx, col_idx = np.where(non_finite)
            cleaned[row_idx, col_idx] = self.median_[col_idx]

        scaled = (cleaned - self.mean_) / self.std_
        scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
        return scaled.reshape(orig_shape).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class SlidingWindowDataset(Dataset):
    """Sliding window dataset with tail edge-padding when length is not divisible."""

    def __init__(
        self,
        data: np.ndarray,
        labels: np.ndarray | None = None,
        win_size: int = 96,
        step: int = 96,
    ) -> None:
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array (T, C), got shape {arr.shape}")
        if win_size < 1 or step < 1:
            raise ValueError(f"win_size and step must be >= 1, got {win_size}, {step}")

        self.orig_len = int(arr.shape[0])
        self.n_channels = int(arr.shape[1])
        self.win_size = int(win_size)
        self.step = int(step)

        if self.orig_len <= self.win_size:
            self.n_windows = 1
            padded_len = self.win_size
        else:
            self.n_windows = math.ceil((self.orig_len - self.win_size) / self.step) + 1
            padded_len = (self.n_windows - 1) * self.step + self.win_size

        self.pad_len = max(0, padded_len - self.orig_len)
        if self.pad_len > 0:
            tail = np.repeat(arr[-1:, :], self.pad_len, axis=0)
            self.data = np.concatenate([arr, tail], axis=0)
        else:
            self.data = arr

        if labels is not None:
            lbl = np.asarray(labels, dtype=np.float32).reshape(-1)
            if len(lbl) != self.orig_len:
                raise ValueError(
                    f"labels length {len(lbl)} does not match data length {self.orig_len}"
                )
            if self.pad_len > 0:
                lbl_pad = np.zeros(self.pad_len, dtype=np.float32)
                self.labels = np.concatenate([lbl, lbl_pad], axis=0)
            else:
                self.labels = lbl
        else:
            self.labels = np.zeros(len(self.data), dtype=np.float32)

    def __len__(self) -> int:
        return self.n_windows

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.step
        end = start + self.win_size
        return (
            torch.from_numpy(self.data[start:end].copy()),
            torch.from_numpy(self.labels[start:end].copy()),
        )


def reconstruct_point_scores(
    window_scores: np.ndarray | torch.Tensor,
    orig_len: int,
    win_size: int,
    step: int | None = None,
) -> np.ndarray:
    """Reconstruct exact point-level scores `(orig_len,)` from window scores."""
    if step is None:
        step = win_size
    if isinstance(window_scores, torch.Tensor):
        scores = window_scores.detach().cpu().numpy()
    else:
        scores = np.asarray(window_scores)

    if scores.ndim == 1:
        scores = np.repeat(scores[:, None], win_size, axis=1)
    elif scores.ndim != 2:
        scores = scores.reshape(-1, win_size)

    n_win = scores.shape[0]
    w_len = scores.shape[1]
    buf_len = max(orig_len, (n_win - 1) * step + w_len)
    acc = np.zeros(buf_len, dtype=np.float64)
    counts = np.zeros(buf_len, dtype=np.float64)

    for i in range(n_win):
        start = i * step
        end = start + w_len
        acc[start:end] += scores[i]
        counts[start:end] += 1.0

    averaged = acc / np.maximum(counts, 1.0)
    out = averaged[:orig_len].astype(np.float32)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@dataclass
class TSADDatasetBundle:
    """Container for standardized TSAD train/val/test DataLoaders and metadata."""

    name: str
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    y_test: np.ndarray
    n_channels: int
    win_size: int
    step: int
    orig_test_len: int
    scaler: SafeStandardScaler
    metadata: dict[str, Any] = field(default_factory=dict)


def _generate_synthetic_tsad(
    train_len: int = 1500,
    test_len: int = 1003,
    n_channels: int = 8,
    anomaly_ratio: float = 0.05,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic multivariate TSAD data with constant channel & non-divisible test."""
    rng = np.random.default_rng(seed)
    n_channels = max(2, int(n_channels))

    def _make_base(n_pts: int, offset: float) -> np.ndarray:
        t = np.linspace(0.0, 20.0 * np.pi, n_pts, dtype=np.float32) + offset
        cols: list[np.ndarray] = []
        for c in range(n_channels - 1):
            freq = 1.0 + 0.35 * c
            phase = 0.4 * c
            sig = np.sin(freq * t + phase) + 0.3 * np.cos(0.5 * freq * t)
            noise = rng.normal(0.0, 0.05, size=n_pts).astype(np.float32)
            cols.append((sig + noise).astype(np.float32))
        const_col = np.full(n_pts, 3.14, dtype=np.float32)
        cols.append(const_col)
        return np.stack(cols, axis=1)

    x_train = _make_base(train_len, offset=0.0)
    y_train = np.zeros(train_len, dtype=np.float32)

    x_test = _make_base(test_len, offset=2.5)
    y_test = np.zeros(test_len, dtype=np.float32)

    total_anom = max(6, round(test_len * anomaly_ratio))
    seg_len = max(3, total_anom // 3)
    starts = [
        int(test_len * 0.2),
        int(test_len * 0.55),
        min(test_len - seg_len - 1, int(test_len * 0.82)),
    ]
    for s in starts:
        e = min(test_len, s + seg_len)
        x_test[s:e, :-1] += rng.normal(4.5, 0.5, size=(e - s, n_channels - 1)).astype(np.float32)
        y_test[s:e] = 1.0

    return x_train, y_train, x_test, y_test


def _load_mix_raw(
    data_root: Path, win_size: int, max_rows: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mix_path = data_root / "train_test_mix.csv"
    lbl_path = data_root / "labels_mix.csv"
    if not mix_path.exists() or not lbl_path.exists():
        raise FileNotFoundError(
            f"MIX files missing under {data_root}. Run `python scripts/prepare_data.py --check`."
        )
    df_x = pd.read_csv(mix_path)
    feature_cols = [c for c in df_x.columns if not str(c).startswith("Unnamed")]
    df_y = pd.read_csv(lbl_path)
    y_col = [c for c in df_y.columns if not str(c).startswith("Unnamed")][-1]

    if max_rows is not None:
        df_x = df_x.iloc[:max_rows]
        df_y = df_y.iloc[:max_rows]

    x_all = df_x[feature_cols].to_numpy(dtype=np.float32)
    y_all = df_y[y_col].to_numpy(dtype=np.float32)

    split_idx = len(x_all) // 2
    embargo = min(win_size, max(0, len(x_all) - split_idx - 1))
    x_train = x_all[:split_idx]
    y_train = y_all[:split_idx]
    x_test = x_all[split_idx + embargo :]
    y_test = y_all[split_idx + embargo :]
    return x_train, y_train, x_test, y_test


def _load_benchmark_raw(
    name: str, data_root: Path
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    info = DATASET_METADATA[name]
    subdir = data_root / info["subdir"]
    nested = subdir / info["subdir"]
    search_dirs = [subdir, nested]

    def _find(filename: str) -> Path | None:
        for d in search_dirs:
            candidate = d / filename
            if candidate.exists():
                return candidate
        return None

    if name in {"MSL", "SMAP", "SMD"}:
        tr_p = _find(f"{name}_train.npy")
        te_p = _find(f"{name}_test.npy")
        lb_p = _find(f"{name}_test_label.npy")
        if tr_p is None or te_p is None or lb_p is None:
            missing = [
                fn
                for fn, p in [
                    (f"{name}_train.npy", tr_p),
                    (f"{name}_test.npy", te_p),
                    (f"{name}_test_label.npy", lb_p),
                ]
                if p is None
            ]
            raise FileNotFoundError(
                f"Dataset {name} is missing {missing} under {subdir}. "
                f"Run `python scripts/prepare_data.py --check` for dataset setup instructions."
            )
        x_tr = np.load(tr_p).astype(np.float32)
        x_te = np.load(te_p).astype(np.float32)
        y_te = np.load(lb_p).astype(np.float32).reshape(-1)
        return x_tr, np.zeros(len(x_tr), dtype=np.float32), x_te, y_te

    if name == "PSM":
        tr_p = _find("train.csv")
        te_p = _find("test.csv")
        lb_p = _find("test_label.csv")
        if tr_p is None or te_p is None or lb_p is None:
            raise FileNotFoundError(
                f"Dataset PSM requires train.csv, test.csv, and test_label.csv under {subdir}. "
                f"Run `python scripts/prepare_data.py --check` for dataset setup instructions."
            )
        x_tr = pd.read_csv(tr_p).iloc[:, 1:].to_numpy(dtype=np.float32)
        x_te = pd.read_csv(te_p).iloc[:, 1:].to_numpy(dtype=np.float32)
        y_te = pd.read_csv(lb_p).iloc[:, -1].to_numpy(dtype=np.float32).reshape(-1)
        return x_tr, np.zeros(len(x_tr), dtype=np.float32), x_te, y_te

    # SWaT and NIPS_TS_* variants
    npy_tr = _find(f"{name}_train.npy")
    npy_te = _find(f"{name}_test.npy")
    npy_lb = _find(f"{name}_test_label.npy")
    if npy_tr is not None and npy_te is not None and npy_lb is not None:
        x_tr = np.load(npy_tr).astype(np.float32)
        x_te = np.load(npy_te).astype(np.float32)
        y_te = np.load(npy_lb).astype(np.float32).reshape(-1)
        return x_tr, np.zeros(len(x_tr), dtype=np.float32), x_te, y_te

    raise FileNotFoundError(
        f"Dataset {name} files were not found under {subdir}. "
        f"Run `python scripts/prepare_data.py --check` for dataset preparation instructions."
    )


def load_tsad_splits(
    name: str,
    win_size: int = 96,
    step: int = 96,
    batch_size: int = 256,
    data_root: str | Path = "external/TFCdetector/data",
    val_ratio: float = 0.2,
    seed: int = 42,
    **kwargs: Any,
) -> TSADDatasetBundle:
    """Load chronological train/val/test splits with embargo gap and leak-free scaling."""
    ds_name = name
    if ds_name not in DATASET_METADATA:
        raise ValueError(f"Unknown dataset {name!r}. Supported: {sorted(DATASET_METADATA.keys())}")

    root = Path(data_root)
    if ds_name == "SYNTHETIC":
        x_tr_full, y_tr_full, x_te, y_te = _generate_synthetic_tsad(
            train_len=int(kwargs.get("train_len", 1500)),
            test_len=int(kwargs.get("test_len", 1003)),
            n_channels=int(kwargs.get("n_channels", 8)),
            anomaly_ratio=float(kwargs.get("anomaly_ratio", 0.05)),
            seed=seed,
        )
    elif ds_name == "MIX":
        x_tr_full, y_tr_full, x_te, y_te = _load_mix_raw(
            root, win_size=win_size, max_rows=kwargs.get("max_rows", None)
        )
    else:
        x_tr_full, y_tr_full, x_te, y_te = _load_benchmark_raw(ds_name, root)

    # Chronological train / val split with win_size embargo gap
    total_tr = len(x_tr_full)
    split_idx = max(1, int(total_tr * (1.0 - val_ratio)))
    if split_idx + win_size < total_tr:
        embargo = win_size
        x_train_raw = x_tr_full[:split_idx]
        y_train_raw = y_tr_full[:split_idx]
        x_val_raw = x_tr_full[split_idx + embargo :]
        y_val_raw = y_tr_full[split_idx + embargo :]
    else:
        embargo = 0
        x_train_raw = x_tr_full[:split_idx]
        y_train_raw = y_tr_full[:split_idx]
        x_val_raw = x_tr_full[split_idx:]
        y_val_raw = y_tr_full[split_idx:]
        if len(x_val_raw) == 0:
            x_val_raw = x_train_raw[-min(win_size, len(x_train_raw)) :]
            y_val_raw = y_train_raw[-min(win_size, len(y_train_raw)) :]

    zero_var_cols = [
        int(c) for c in range(x_train_raw.shape[1]) if np.nanstd(x_train_raw[:, c]) < 1e-6
    ]

    scaler = SafeStandardScaler()
    x_train = scaler.fit_transform(x_train_raw)
    x_val = scaler.transform(x_val_raw)
    x_test = scaler.transform(x_te)

    train_ds = SlidingWindowDataset(x_train, labels=y_train_raw, win_size=win_size, step=step)
    val_ds = SlidingWindowDataset(x_val, labels=y_val_raw, win_size=win_size, step=step)
    test_ds = SlidingWindowDataset(x_test, labels=y_te, win_size=win_size, step=step)

    gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=gen)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    orig_test_len = len(y_te)
    return TSADDatasetBundle(
        name=ds_name,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        y_test=y_te.astype(np.int64) if set(np.unique(y_te)).issubset({0.0, 1.0}) else y_te,
        n_channels=x_train.shape[1],
        win_size=win_size,
        step=step,
        orig_test_len=orig_test_len,
        scaler=scaler,
        metadata={
            "embargo_gap": embargo,
            "train_len": len(x_train_raw),
            "val_len": len(x_val_raw),
            "orig_test_len": orig_test_len,
            "n_train_windows": len(train_ds),
            "n_val_windows": len(val_ds),
            "n_test_windows": len(test_ds),
            "zero_variance_channels": zero_var_cols,
            "anormly_ratio": DATASET_METADATA[ds_name]["anormly_ratio"],
            "val_labels": y_val_raw,
        },
    )


def load_tsad_dataset(
    name: str, win_size: int = 96, step: int = 96, **kwargs: Any
) -> tuple[DataLoader, DataLoader, np.ndarray]:
    """Convenience wrapper returning `(train_loader, test_loader, y_test)`."""
    bundle = load_tsad_splits(name=name, win_size=win_size, step=step, **kwargs)
    return bundle.train_loader, bundle.test_loader, bundle.y_test
