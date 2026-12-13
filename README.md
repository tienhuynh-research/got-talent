# TFCdetector Speedup & Tabular Foundation Model TSAD Benchmark

An engineering and benchmarking framework that accelerates **TFCdetector** (Time-Frequency-Channel Transformer for Multivariate Time Series Anomaly Detection, vendored verbatim in [external/TFCdetector/](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/external/TFCdetector/)) while comparing it side-by-side against **zero-training Tabular Foundation Model (TFM)** and **In-Context Learning (ICL)** baselines under rigorous, leakage-free evaluation protocols.

> **Important Experimental Integrity Notice:** No benchmark runs have been executed or committed in this repository, and **zero fabricated experimental numbers, CSVs, or plots** exist in [`results/`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/results/.gitkeep) (which intentionally contains only `.gitkeep`). All commands below run either unit/smoke verification or launch real training/benchmarking on your target hardware.

---

## Key Bottleneck & Acceleration Pillars

In upstream [`Transformer.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/external/TFCdetector/model/Transformer.py), `TransformerVar.forward()` splits the post-wavelet tensor across channels and executes an **`O(C)` sequential Python loop** (`[self.get_conditon(series.unsqueeze(1)) for series in new_series_out]`) followed by quadratic `O(L^2)` temporal self-attention and uncached memory bank reads. On datasets with 25–55 channels (PSM, SMAP, SMD, SWaT, MSL), this creates severe kernel-launch overhead and quadratic scaling.

This repository addresses that bottleneck via four composable mechanisms in [`src/tfc_accelerated.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tfc_accelerated.py):

1. **Vectorized Batched TFAB (`BatchedTwinFrequencyAttention`)**: Eliminates the `O(C)` Python channel loop by reshaping `(B, C, L) -> (B*C, 1, L)` and running batched `rfft`, `Unfold`, and attention in a single tensorized pass, while remaining weight-compatible with `UpstreamTFCBaseline`.
2. **TabFlex Linear Attention (`TabFlexLinearAttention`)**: Replaces `O(L^2)` softmax dot-product attention with positive-feature-map linear attention (`phi(x) = ELU(x) + 1 + eps`, `S = K_phi^T V`, `z = sum K_phi`) in both temporal encoder (`LinearAttentionLayer`) and TFAB (`LinearMultiHeadAttention`).
3. **TACO Cold-vs-Warm Memory Compression (`TACOMemoryBank`)**: Compresses `M` memory items into `K <= M` L2-normalized latent prototypes offline during a Cold setup pass (`compress_and_cache()`), then serves Warm queries via fast cached GEMM (`read_cached()`).
4. **Calibrated Energy Early-Exit (`EnergyEarlyExitGate`)**: Routes benign, low-detail-energy windows past the heavy backbone when `e_fast < energy_thresh`, with validation threshold calibration enforcing `ΔF1 >= -0.005` (or disabling early exit when unsafe).

In addition, [`src/tabular_tfm_baseline.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tabular_tfm_baseline.py) converts multivariate sliding windows `(N, L, C)` into deterministic tabular features (`window_to_tabular`) and evaluates **TabFlex**, **TACO**, **LoCalPFN**, **TabICL**, **TabM**, and **FastTree (`IsolationForest`)** under strict query-row independence (zero transductive batch leakage).

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| [`external/TFCdetector/`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/external/TFCdetector/) | Verbatim upstream TFCdetector source + `UPSTREAM_MANIFEST.json` |
| [`configs/datasets.yaml`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/configs/datasets.yaml) | Upstream dataset specs (`MSL`, `PSM`, `SMD`, `SMAP`, `SWaT`, `NIPS_TS_*`, `MIX`, `SYNTHETIC`) |
| [`configs/speedup_profiles.yaml`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/configs/speedup_profiles.yaml) | `baseline`, `balanced`, `ultra_fast`, and `tabular_tfm` execution profiles |
| [`src/upstream_compat.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/upstream_compat.py) | Pure-PyTorch Haar DWT/IDWT, missing upstream helpers, device-agnostic `UpstreamTFCBaseline` |
| [`src/dataset_adapter.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/dataset_adapter.py) | Leakage-free `SafeStandardScaler`, `SlidingWindowDataset`, chronological splits, score reconstruction |
| [`src/metrics_suite.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/metrics_suite.py) | Raw F1, Point-Adjusted F1, Affiliation P/R/F1, Range F1, Delay F1, VUS-ROC/PR, NLL/Brier/ECE |
| [`src/calibration_shift.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/calibration_shift.py) | `DistPFNPosteriorCorrector`, `SelectiveCalibrationGate` (RQ3), `ShiftDiagnostics` (CALD bound) |
| [`src/tfc_accelerated.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tfc_accelerated.py) | Batched TFAB, TabFlex Linear Attention, TACO Memory, Early-Exit Gate, Micro-batch AMP |
| [`src/tabular_tfm_baseline.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tabular_tfm_baseline.py) | `window_to_tabular` + 6 row-independent Tabular TFM/ICL/control scorers |
| [`src/profiler_benchmark.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/profiler_benchmark.py) | `ProfileReport`, `BlockProfiler`, `ComplexityAnalyzer`, `profile_model` |
| [`src/trainer.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/trainer.py) | Two-phase TFC training (Phase 1 -> KMeans memory init -> Phase 2 -> TACO + Early-Exit calib) |
| [`demo_tfc_speedup.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/demo_tfc_speedup.py) | Fast CLI comparison outputting summary table, CSV, and Pareto PNG |
| [`scripts/prepare_data.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/scripts/prepare_data.py) | Dataset availability checker & full-benchmark download instructions |
| [`scripts/train_tfc.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/scripts/train_tfc.py) | Training CLI with `--dry-run` smoke mode |
| [`scripts/run_benchmark.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/scripts/run_benchmark.py) | Config-driven benchmark, ablation, and shift/calibration audit orchestrator |
| [`docs/ARCHITECTURE.md`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/docs/ARCHITECTURE.md) | Detailed architectural design, bottleneck analysis, and failure-mode defenses |
| [`docs/EXPERIMENTAL_PROTOCOL.md`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/docs/EXPERIMENTAL_PROTOCOL.md) | RQ1–RQ4 protocol, fairness rules, metrics definitions, and GPU commands |

---

## Installation

Python `>=3.11` is required (see [`pyproject.toml`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/pyproject.toml)).

```powershell
# Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install core package + dev tools
pip install -e ".[dev]"

# Optional: Tabular Foundation Model adapters (TabPFN / TabICL) & external wavelets
pip install -e ".[tfm,wavelets]"
```

---

## Verification & Smoke Checks

All unit, failure-mode, and E2E integration tests run cleanly on CPU without heavy training:

```powershell
# Run full test suite
pytest -v

# Lint and format checks
ruff check .
ruff format --check .

# CLI dry-runs and dataset checks
python scripts/prepare_data.py --check
python scripts/train_tfc.py --dry-run
python scripts/run_benchmark.py --datasets SYNTHETIC --profiles baseline balanced --shift-audit --dry-run
```

To run the fast synthetic end-to-end demo into a temporary directory (keeping [`results/`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/results/.gitkeep) clean):

```powershell
python demo_tfc_speedup.py --datasets SYNTHETIC --fast-demo --output-dir "$env:TEMP\tfc_demo"
```

---

## Running Full GPU Experiments (Not Executed Here)

Once you have downloaded the full benchmark datasets (verified via `python scripts/prepare_data.py --check`) on a CUDA-equipped GPU machine:

```powershell
# 1. Two-phase training + TACO compression + Early-Exit calibration (e.g., PSM)
python scripts/train_tfc.py --dataset PSM --phase1-epochs 100 --phase2-epochs 100 --batch-size 256

# 2. Full benchmark across profiles, ablations, Tabular TFMs, and RQ3 shift audit
python scripts/run_benchmark.py `
  --datasets MSL PSM SMD SMAP SWaT `
  --profiles baseline balanced ultra_fast tabular_tfm `
  --ablations no_batched_tfab no_linear_attn no_taco no_early_exit `
  --shift-audit `
  --repeats 5 `
  --output-dir results/gpu_run
```

See [`docs/ARCHITECTURE.md`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/docs/ARCHITECTURE.md) and [`docs/EXPERIMENTAL_PROTOCOL.md`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/docs/EXPERIMENTAL_PROTOCOL.md) for complete technical details.
