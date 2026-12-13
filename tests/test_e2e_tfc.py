"""End-to-end TDD tests for demo_tfc_speedup.py and scripts/run_benchmark.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONPYCACHEPREFIX", r"D:\antigravity\.cache\pycache")
    return env


def test_demo_generates_summary(tmp_path: Path) -> None:
    """Running demo_tfc_speedup.py --fast-demo writes CSV + PNG into tmp_path only."""
    demo_script = REPO_ROOT / "demo_tfc_speedup.py"
    assert demo_script.exists(), "demo_tfc_speedup.py must exist"

    cmd = [
        sys.executable,
        str(demo_script),
        "--datasets",
        "SYNTHETIC",
        "--repeats",
        "1",
        "--fast-demo",
        "--output-dir",
        str(tmp_path),
        "--tfm-methods",
        "tabflex",
        "taco",
        "--seed",
        "42",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    csv_path = tmp_path / "tfc_speedup_summary.csv"
    png_path = tmp_path / "tfc_pareto.png"
    assert csv_path.exists(), "Expected tfc_speedup_summary.csv to be created"
    assert png_path.exists(), "Expected tfc_pareto.png to be created"
    assert png_path.stat().st_size > 1000, "Expected non-empty Pareto PNG plot"

    df = pd.read_csv(csv_path)
    assert len(df) >= 4
    required_cols = {
        "model_name",
        "dataset",
        "ms_per_win",
        "speedup_x",
        "f1",
        "raw_f1",
        "delta_f1",
        "aff_f1",
        "exit_rate",
        "cold_ms",
        "peak_vram_mb",
    }
    assert required_cols.issubset(df.columns)


def test_run_benchmark_dry_run_exits_zero() -> None:
    """scripts/run_benchmark.py --dry-run validates configs and shift/calib wiring."""
    runner_script = REPO_ROOT / "scripts" / "run_benchmark.py"
    assert runner_script.exists(), "scripts/run_benchmark.py must exist"

    cmd = [
        sys.executable,
        str(runner_script),
        "--datasets",
        "SYNTHETIC",
        "--profiles",
        "baseline",
        "balanced",
        "--ablations",
        "no_early_exit",
        "--shift-audit",
        "--dry-run",
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "DRY RUN" in proc.stdout.upper()

    results_dir = REPO_ROOT / "results"
    if results_dir.exists():
        entries = sorted(p.name for p in results_dir.iterdir())
        assert entries == [".gitkeep"], f"results/ must contain only .gitkeep, found {entries}"
