"""Config-driven benchmark orchestrator for TFCdetector, ablations, TFMs, and shift audits."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.calibration_shift import (
    DistPFNPosteriorCorrector,
    SelectiveCalibrationGate,
    ShiftDiagnostics,
    scores_to_calibrated_probs,
)
from src.dataset_adapter import load_tsad_splits, reconstruct_point_scores
from src.metrics_suite import check_accuracy_preservation
from src.profiler_benchmark import ProfileReport, profile_model
from src.tabular_tfm_baseline import run_tabular_tfm_tsad, window_to_tabular
from src.tfc_accelerated import AcceleratedTFCConfig, AcceleratedTFCdetector
from src.upstream_compat import UpstreamTFCBaseline

SUPPORTED_ABLATIONS = {
    "no_batched_tfab",
    "no_linear_attn",
    "no_taco",
    "no_early_exit",
    "no_amp",
}


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise TypeError(f"Invalid YAML structure in {path}")
    return data


def _apply_ablations(cfg: AcceleratedTFCConfig, ablations: list[str]) -> AcceleratedTFCConfig:
    for abl in ablations:
        if abl == "no_batched_tfab":
            cfg.use_batched_tfab = False
        elif abl == "no_linear_attn":
            cfg.attn_mode = "softmax"
        elif abl == "no_taco":
            cfg.use_taco_memory = False
            cfg.n_compressed_memory = cfg.n_memory
        elif abl == "no_early_exit":
            cfg.use_early_exit = False
            cfg.energy_thresh = None
        elif abl == "no_amp":
            cfg.use_amp = False
    return cfg


def _collect_loader_windows(loader: Any) -> np.ndarray:
    chunks = []
    for batch in loader:
        x = batch[0] if isinstance(batch, (tuple, list)) else batch
        chunks.append(x.detach().cpu().numpy())
    return np.concatenate(chunks, axis=0)


def _collect_point_scores(
    model: torch.nn.Module,
    loader: Any,
    orig_len: int,
    win_size: int,
    step: int,
    device: torch.device,
) -> np.ndarray:
    scores_list = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch[0] if isinstance(batch, (tuple, list)) else batch
            x = x.to(device)
            if hasattr(model, "forward_fast"):
                s, _ = model.forward_fast(x)
            elif hasattr(model, "compute_anomaly_score"):
                s = model.compute_anomaly_score(x)
            else:
                out = model(x)["out"]
                s = torch.mean((out - x) ** 2, dim=-1)
            scores_list.append(s.detach().cpu().numpy())
    win_scores = np.concatenate(scores_list, axis=0)
    return reconstruct_point_scores(win_scores, orig_len=orig_len, win_size=win_size, step=step)


def _run_shift_calibration_audit(
    val_windows: np.ndarray,
    test_windows: np.ndarray,
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    y_test: np.ndarray,
    anomaly_ratio: float,
    seed: int = 42,
) -> dict[str, Any]:
    """Audit covariate shift, prior shift (DistPFN), and RQ3 SelectiveCalibrationGate."""
    x_val_tab, _ = window_to_tabular(val_windows)
    x_test_tab, _ = window_to_tabular(test_windows)

    pi_s = float(np.clip(anomaly_ratio / 100.0, 1e-3, 0.5))
    probs_test = scores_to_calibrated_probs(test_scores, val_scores)

    diag = ShiftDiagnostics()
    diag_res = diag.diagnose(
        x_source=x_val_tab,
        x_target=x_test_tab,
        source_probs=probs_test,
        pi_s=pi_s,
    )

    corrector = DistPFNPosteriorCorrector(temperature=1.2)
    pi_hat_t = float(corrector.estimate_target_prior(probs_test, pi_s=pi_s))
    corrected_test = corrector.correct_posteriors(probs_test, pi_s=pi_s, pi_t=pi_hat_t)

    # Disjoint held-out calibration fold (split test in half solely for post-hoc audit)
    mid = max(4, len(y_test) // 2)
    cal_probs_raw = probs_test[:mid]
    cal_probs_cand = corrected_test[:mid]
    cal_y = np.asarray(y_test[:mid], dtype=np.int64)

    gate = SelectiveCalibrationGate(max_harm_prob=0.1, n_bootstrap=50, seed=seed)
    decision = gate.evaluate(
        base_probs=cal_probs_raw,
        candidate_probs=cal_probs_cand,
        cal_labels=cal_y,
        pi_s=pi_s,
    )

    return {
        "shift_diagnostics": diag_res.to_dict(),
        "distpfn_pi_hat_t": pi_hat_t,
        "gate_accepted": bool(decision.accepted),
        "gate_reason": str(decision.reason),
        "gate_delta_nll": float(decision.delta_nll),
        "gate_delta_brier": float(decision.delta_brier),
        "gate_harm_rate": float(decision.harm_rate),
    }


def _run_dry_run_checks(
    datasets: list[str],
    profiles: list[str],
    ablations: list[str],
    tfm_methods: list[str],
    datasets_cfg: dict[str, Any],
    profiles_cfg: dict[str, Any],
    shift_audit: bool,
    seed: int,
) -> None:
    ds_map = datasets_cfg.get("datasets", {})
    prof_map = profiles_cfg.get("profiles", {})

    for ds in datasets:
        if ds not in ds_map:
            raise KeyError(f"Unknown dataset '{ds}' in datasets.yaml")
    for prof in profiles:
        if prof not in prof_map:
            raise KeyError(f"Unknown profile '{prof}' in speedup_profiles.yaml")
    for abl in ablations:
        if abl not in SUPPORTED_ABLATIONS:
            raise ValueError(f"Unknown ablation '{abl}'. Supported: {sorted(SUPPORTED_ABLATIONS)}")

    print("DRY RUN: Benchmark configuration validated successfully.")
    print(f"  Datasets : {datasets}")
    print(f"  Profiles : {profiles}")
    print(f"  Ablations: {ablations or ['none']}")
    print(f"  TFM      : {tfm_methods}")

    if shift_audit:
        rng = np.random.default_rng(seed)
        x_s = rng.normal(0.0, 1.0, size=(32, 8)).astype(np.float32)
        x_t = rng.normal(0.1, 1.0, size=(32, 8)).astype(np.float32)
        p_t = np.clip(rng.uniform(0.05, 0.45, size=32), 1e-4, 1.0 - 1e-4)
        y_cal = (rng.uniform(size=32) < 0.15).astype(np.int64)

        diag = ShiftDiagnostics().diagnose(x_s, x_t, source_probs=p_t, pi_s=0.1)
        corr = DistPFNPosteriorCorrector(temperature=1.2)
        pi_est = float(corr.estimate_target_prior(p_t, pi_s=0.1))
        cand = corr.correct_posteriors(p_t, pi_s=0.1, pi_t=pi_est)
        decision = SelectiveCalibrationGate(n_bootstrap=20, seed=seed).evaluate(
            base_probs=p_t,
            candidate_probs=cand,
            cal_labels=y_cal,
            pi_s=0.1,
        )
        print(
            "  Shift & Calibration Audit (dry-run check):",
            {
                "ks_stat_max": round(float(diag.ks_stat_max), 4),
                "pi_hat_t": round(pi_est, 4),
                "gate_accepted": bool(decision.accepted),
                "gate_reason": decision.reason,
            },
        )


def run_benchmark(args: argparse.Namespace) -> int:
    datasets_cfg = load_yaml_config(Path(args.datasets_config))
    profiles_cfg = load_yaml_config(Path(args.profiles_config))

    if args.dry_run:
        _run_dry_run_checks(
            datasets=args.datasets,
            profiles=args.profiles,
            ablations=args.ablations,
            tfm_methods=args.tfm_methods,
            datasets_cfg=datasets_cfg,
            profiles_cfg=profiles_cfg,
            shift_audit=args.shift_audit,
            seed=args.seed,
        )
        return 0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds_defaults = datasets_cfg.get("defaults", {})
    ds_map = datasets_cfg.get("datasets", {})
    prof_map = profiles_cfg.get("profiles", {})

    rows: list[dict[str, Any]] = []
    audit_records: list[dict[str, Any]] = []

    for ds_name in args.datasets:
        if ds_name not in ds_map:
            raise KeyError(f"Unknown dataset '{ds_name}' in {args.datasets_config}")
        ds_entry = {**ds_defaults, **ds_map[ds_name]}
        win_size = int(ds_entry.get("win_size", 96))
        step = int(ds_entry.get("step", win_size))
        batch_size = int(ds_entry.get("batch_size", 256))
        anomaly_ratio = float(ds_entry.get("anormly_ratio", 1.0))

        bundle = load_tsad_splits(
            ds_name,
            win_size=win_size,
            step=step,
            batch_size=batch_size,
            data_root=args.data_root,
            seed=args.seed,
        )
        n_channels = int(bundle.n_channels)

        baseline_model = UpstreamTFCBaseline(
            win_size=bundle.win_size,
            enc_in=n_channels,
            c_out=n_channels,
            n_memory=int(ds_entry.get("n_memory", 10)),
            d_model=int(ds_entry.get("d_model", 512)),
            n_heads=int(ds_entry.get("n_heads", 8)),
            e_layers=int(ds_entry.get("e_layers", 3)),
            d_ff=int(ds_entry.get("d_ff", 512)),
            dropout=float(ds_entry.get("dropout", 0.1)),
            device=device,
        ).to(device)

        base_report: ProfileReport | None = None
        for prof_name in args.profiles:
            if prof_name not in prof_map:
                raise KeyError(f"Unknown profile '{prof_name}' in {args.profiles_config}")
            prof = prof_map[prof_name]
            m_type = prof.get("model_type", "tfc_accelerated")

            if m_type == "upstream_baseline":
                rep = profile_model(
                    model=baseline_model,
                    test_loader=bundle.test_loader,
                    y_test=bundle.y_test,
                    repeats=args.repeats,
                    orig_len=bundle.orig_test_len,
                    win_size=bundle.win_size,
                    step=bundle.step,
                    model_name=f"baseline:{prof_name}",
                    dataset=ds_name,
                    anomaly_ratio=anomaly_ratio,
                    device=device,
                )
                base_report = rep
                rows.append({**rep.to_dict(), "profile": prof_name, "ablation": "none"})
            elif m_type == "tfc_accelerated":
                ablation_runs = [["none"]] if not args.ablations else [[a] for a in args.ablations]
                for abl_list in ablation_runs:
                    cfg = AcceleratedTFCConfig(
                        win_size=bundle.win_size,
                        enc_in=n_channels,
                        c_out=n_channels,
                        n_memory=int(prof.get("n_memory", ds_entry.get("n_memory", 10))),
                        n_compressed_memory=int(prof.get("n_compressed_memory", 6)),
                        d_model=int(ds_entry.get("d_model", 512)),
                        n_heads=int(ds_entry.get("n_heads", 8)),
                        e_layers=int(ds_entry.get("e_layers", 3)),
                        d_ff=int(ds_entry.get("d_ff", 512)),
                        dropout=float(ds_entry.get("dropout", 0.1)),
                        attn_mode=str(prof.get("attn_mode", "linear")),
                        use_batched_tfab=bool(prof.get("use_batched_tfab", True)),
                        use_taco_memory=bool(prof.get("use_taco_memory", True)),
                        use_early_exit=bool(prof.get("use_early_exit", True)),
                        use_amp=bool(prof.get("use_amp", True)) and (device.type == "cuda"),
                        max_chunk_size=int(prof.get("max_chunk_size", 64)),
                        use_torch_compile=bool(prof.get("use_torch_compile", False)),
                    )
                    if abl_list != ["none"]:
                        cfg = _apply_ablations(cfg, abl_list)

                    accel = AcceleratedTFCdetector.from_baseline(baseline_model, config=cfg).to(
                        device
                    )
                    if cfg.use_taco_memory and hasattr(accel.mem_module, "compress_and_cache"):
                        accel.mem_module.compress_and_cache()

                    rep = profile_model(
                        model=accel,
                        test_loader=bundle.test_loader,
                        y_test=bundle.y_test,
                        repeats=args.repeats,
                        orig_len=bundle.orig_test_len,
                        win_size=bundle.win_size,
                        step=bundle.step,
                        model_name=f"accel:{prof_name}",
                        dataset=ds_name,
                        anomaly_ratio=anomaly_ratio,
                        device=device,
                    )
                    row = {**rep.to_dict(), "profile": prof_name, "ablation": ",".join(abl_list)}
                    if base_report is not None:
                        pres = check_accuracy_preservation(base_report.f1, rep.f1)
                        row["speedup_x"] = float(base_report.ms_per_win / max(rep.ms_per_win, 1e-9))
                        row["delta_f1"] = float(pres["delta_f1"])
                        row["verdict"] = str(pres["verdict"])
                    rows.append(row)
            elif m_type == "tabular_tfm":
                methods = args.tfm_methods or prof.get("methods", ["tabflex", "taco"])
                for m in methods:
                    rep = run_tabular_tfm_tsad(
                        name=ds_name,
                        method=m,
                        win_size=bundle.win_size,
                        step=bundle.step,
                        data_root=args.data_root,
                        repeats=args.repeats,
                        seed=args.seed,
                    )
                    rows.append({**rep.to_dict(), "profile": prof_name, "ablation": m})

        if args.shift_audit:
            val_win = _collect_loader_windows(bundle.val_loader)
            test_win = _collect_loader_windows(bundle.test_loader)
            val_orig = max(bundle.win_size, (len(val_win) - 1) * bundle.step + bundle.win_size)
            val_scores = _collect_point_scores(
                baseline_model, bundle.val_loader, val_orig, bundle.win_size, bundle.step, device
            )
            test_scores = _collect_point_scores(
                baseline_model,
                bundle.test_loader,
                bundle.orig_test_len,
                bundle.win_size,
                bundle.step,
                device,
            )
            audit = _run_shift_calibration_audit(
                val_windows=val_win,
                test_windows=test_win,
                val_scores=val_scores,
                test_scores=test_scores,
                y_test=bundle.y_test,
                anomaly_ratio=anomaly_ratio,
                seed=args.seed,
            )
            audit["dataset"] = ds_name
            audit_records.append(audit)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "benchmark_results.csv", index=False)
    if audit_records:
        with (out_dir / "shift_calibration_audit.json").open("w", encoding="utf-8") as fh:
            json.dump(audit_records, fh, indent=2)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Config-driven TSAD Benchmark Orchestrator")
    parser.add_argument("--datasets", nargs="+", default=["SYNTHETIC"])
    parser.add_argument("--profiles", nargs="+", default=["baseline", "balanced"])
    parser.add_argument("--tfm-methods", nargs="+", default=["tabflex", "taco"])
    parser.add_argument("--ablations", nargs="*", default=[])
    parser.add_argument("--shift-audit", action="store_true")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--datasets-config", type=str, default="configs/datasets.yaml")
    parser.add_argument("--profiles-config", type=str, default="configs/speedup_profiles.yaml")
    parser.add_argument("--data-root", type=str, default="external/TFCdetector/data")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    return run_benchmark(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
