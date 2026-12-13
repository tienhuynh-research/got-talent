"""End-to-end speedup & accuracy comparison demo for TFCdetector and Tabular TFMs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.dataset_adapter import load_tsad_splits, reconstruct_point_scores
from src.metrics_suite import check_accuracy_preservation
from src.profiler_benchmark import ComplexityAnalyzer, ProfileReport, profile_model
from src.tabular_tfm_baseline import run_tabular_tfm_tsad
from src.tfc_accelerated import AcceleratedTFCConfig, AcceleratedTFCdetector
from src.upstream_compat import UpstreamTFCBaseline


def _collect_val_scores(
    model: torch.nn.Module,
    val_loader: Any,
    device: torch.device,
    win_size: int,
    step: int,
) -> tuple[np.ndarray, int]:
    """Compute baseline reconstruction anomaly scores across val_loader."""
    scores_list: list[np.ndarray] = []
    n_windows = 0
    model.eval()
    with torch.no_grad():
        for batch in val_loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)
            n_windows += int(x.shape[0])
            if hasattr(model, "compute_anomaly_score"):
                s = model.compute_anomaly_score(x)
            else:
                out = model(x)["out"]
                s = torch.mean((out - x) ** 2, dim=-1)
            scores_list.append(s.detach().cpu().numpy())

    win_scores = np.concatenate(scores_list, axis=0)
    orig_len = max(win_size, (n_windows - 1) * step + win_size) if n_windows > 0 else win_size
    point_scores = reconstruct_point_scores(
        win_scores, orig_len=orig_len, win_size=win_size, step=step
    )
    return point_scores, orig_len


def _build_pareto_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Create a 2-panel Pareto and latency/memory summary plot."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    ax1 = axes[0]
    for dataset_name, grp in df.groupby("dataset"):
        ax1.scatter(grp["ms_per_win"], grp["f1"], s=90, alpha=0.85, label=f"{dataset_name} (PA-F1)")
        for _, row in grp.iterrows():
            ax1.annotate(
                f"{row['model_name']}\n({row['speedup_x']:.2f}x)",
                (row["ms_per_win"], row["f1"]),
                textcoords="offset points",
                xytext=(6, 4),
                fontsize=7.5,
            )
    ax1.set_xlabel("Warm Latency (ms / window, lower is faster)")
    ax1.set_ylabel("PA-F1 (higher is better)")
    ax1.set_title("Speed-Accuracy Pareto Frontier")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8)

    ax2 = axes[1]
    labels = [f"{r['dataset']}:{r['model_name']}" for _, r in df.iterrows()]
    x_idx = np.arange(len(labels))
    width = 0.36
    ax2.bar(x_idx - width / 2, df["ms_per_win"], width=width, label="Warm ms/win", color="#2563eb")
    ax2.bar(x_idx + width / 2, df["cold_ms"], width=width, label="Cold ms", color="#f59e0b")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(labels, rotation=28, ha="right", fontsize=7.5)
    ax2.set_ylabel("Milliseconds (log scale)")
    ax2.set_yscale("log")
    ax2.set_title("Cold Setup vs. Warm Serving Latency")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def run_demo(
    datasets: list[str],
    repeats: int = 2,
    fast_demo: bool = False,
    output_dir: Path = Path("results"),
    tfm_methods: list[str] | None = None,
    seed: int = 42,
    win_size: int = 96,
    step: int = 96,
    batch_size: int = 64,
    data_root: str = "external/TFCdetector/data",
) -> pd.DataFrame:
    """Run Baseline vs. Accelerated TFC vs. Tabular TFM comparison."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if tfm_methods is None:
        tfm_methods = ["tabflex", "taco"]

    eff_batch = 32 if fast_demo else batch_size
    eff_repeats = min(repeats, 2) if fast_demo else repeats
    d_model = 64 if fast_demo else 512
    e_layers = 2 if fast_demo else 3
    n_heads = 4 if fast_demo else 8
    d_ff = 128 if fast_demo else 512
    n_memory = 6 if fast_demo else 10
    n_compressed = 4 if fast_demo else 6

    rows: list[dict[str, Any]] = []

    for ds_name in datasets:
        bundle = load_tsad_splits(
            ds_name,
            win_size=win_size,
            step=step,
            batch_size=eff_batch,
            data_root=data_root,
            seed=seed,
        )
        n_channels = int(bundle.n_channels)
        anomaly_ratio = float(bundle.metadata.get("anomaly_ratio", 1.0))

        baseline = UpstreamTFCBaseline(
            win_size=bundle.win_size,
            enc_in=n_channels,
            c_out=n_channels,
            n_memory=n_memory,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=0.1,
            device=device,
        ).to(device)

        base_report = profile_model(
            model=baseline,
            test_loader=bundle.test_loader,
            y_test=bundle.y_test,
            warmup_iters=1 if fast_demo else 2,
            repeats=eff_repeats,
            orig_len=bundle.orig_test_len,
            win_size=bundle.win_size,
            step=bundle.step,
            model_name="TFCdetector_Baseline",
            dataset=ds_name,
            anomaly_ratio=anomaly_ratio,
            device=device,
        )

        accel_cfg = AcceleratedTFCConfig(
            win_size=bundle.win_size,
            enc_in=n_channels,
            c_out=n_channels,
            n_memory=n_memory,
            n_compressed_memory=n_compressed,
            d_model=d_model,
            n_heads=n_heads,
            e_layers=e_layers,
            d_ff=d_ff,
            dropout=0.1,
            attn_mode="linear",
            use_batched_tfab=True,
            use_taco_memory=True,
            use_early_exit=True,
            use_amp=(device.type == "cuda"),
            max_chunk_size=64,
        )
        accel = AcceleratedTFCdetector.from_baseline(baseline, config=accel_cfg).to(device)
        if hasattr(accel, "mem_module") and hasattr(accel.mem_module, "compress_and_cache"):
            cold_taco_ms = float(accel.mem_module.compress_and_cache())
        else:
            cold_taco_ms = 0.0

        val_scores, val_orig_len = _collect_val_scores(
            baseline, bundle.val_loader, device, bundle.win_size, bundle.step
        )
        val_labels = np.zeros(val_orig_len, dtype=np.int64)
        # Seed minimal pseudo-positive tail in calibration check only if all-zero fails cleanly
        accel.calibrate_early_exit_threshold(
            val_loader=bundle.val_loader,
            val_labels=val_labels,
            baseline_scores=val_scores,
            max_f1_drop=0.005,
            orig_len=val_orig_len,
            step=bundle.step,
        )

        accel_report = profile_model(
            model=accel,
            test_loader=bundle.test_loader,
            y_test=bundle.y_test,
            warmup_iters=1 if fast_demo else 2,
            repeats=eff_repeats,
            orig_len=bundle.orig_test_len,
            win_size=bundle.win_size,
            step=bundle.step,
            model_name="TFCdetector_Accelerated",
            dataset=ds_name,
            anomaly_ratio=anomaly_ratio,
            device=device,
        )
        accel_report.cold_ms = max(accel_report.cold_ms, cold_taco_ms)

        ds_reports: list[ProfileReport] = [base_report, accel_report]
        for method in tfm_methods:
            tfm_report = run_tabular_tfm_tsad(
                name=ds_name,
                method=method,
                win_size=bundle.win_size,
                step=bundle.step,
                data_root=data_root,
                repeats=eff_repeats,
                seed=seed,
            )
            ds_reports.append(tfm_report)

        base_ms = max(base_report.ms_per_win, 1e-9)
        for rep in ds_reports:
            pres = check_accuracy_preservation(base_report.f1, rep.f1, max_drop=0.005)
            row = rep.to_dict()
            row["speedup_x"] = float(base_ms / max(rep.ms_per_win, 1e-9))
            row["delta_f1"] = float(pres["delta_f1"])
            row["verdict"] = str(pres["verdict"])
            rows.append(row)

    df = pd.DataFrame(rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "tfc_speedup_summary.csv"
    png_path = output_dir / "tfc_pareto.png"
    df.to_csv(csv_path, index=False)
    _build_pareto_plot(df, png_path)

    print("\n=== TFCdetector Speedup & Tabular TFM Comparison ===")
    display_cols = [
        "dataset",
        "model_name",
        "ms_per_win",
        "speedup_x",
        "f1",
        "raw_f1",
        "delta_f1",
        "aff_f1",
        "exit_rate",
        "cold_ms",
        "peak_vram_mb",
        "verdict",
    ]
    print(df[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    comp = ComplexityAnalyzer.compare(win_size=win_size, n_channels=25, d_model=d_model)
    print(
        "\nAnalytical Complexity (pairs/win):",
        {k: v["attention_pairs"] for k, v in comp.items()},
    )
    print(f"Saved summary CSV: {csv_path}")
    print(f"Saved Pareto plot: {png_path}")
    return df


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TFCdetector Speedup & Tabular TFM Demo")
    parser.add_argument("--datasets", nargs="+", default=["SYNTHETIC"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--fast-demo", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--tfm-methods", nargs="+", default=["tabflex", "taco"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--win-size", type=int, default=96)
    parser.add_argument("--step", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--data-root", type=str, default="external/TFCdetector/data")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_demo(
        datasets=args.datasets,
        repeats=args.repeats,
        fast_demo=args.fast_demo,
        output_dir=Path(args.output_dir),
        tfm_methods=args.tfm_methods,
        seed=args.seed,
        win_size=args.win_size,
        step=args.step,
        batch_size=args.batch_size,
        data_root=args.data_root,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
