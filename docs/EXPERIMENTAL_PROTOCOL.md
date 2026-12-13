# Experimental Protocol & Research Questions (RQ1–RQ4)

This protocol governs fair benchmarking of **TFCdetector (Baseline vs. Accelerated)** and **Tabular Foundation Model (TFM) / ICL baselines** across Multivariate Time Series Anomaly Detection (TSAD) benchmarks.

> **Verification Status:** Only fast unit tests, failure-mode checks, and `--dry-run` / `--fast-demo` verification into temporary directories have been executed. Full benchmark runs are left to the user on GPU hardware; [`results/`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/results/.gitkeep) contains no pre-populated CSV or PNG outputs.

---

## 1. Research Questions

- **RQ1 (Speed–Accuracy Pareto Frontier):** Does replacing upstream `O(C)` Python TFAB loops and `O(L^2)` attention with Batched TFAB + TabFlex Linear Attention + TACO Memory Compression + Calibrated Early-Exit deliver substantial warm serving speedup (`ms/win`, `win/sec`) while preserving accuracy (`ΔF1 >= -0.005`)?
- **RQ2 (Cold Setup vs. Warm Serving & Tabular TFMs):** How do zero-training Tabular TFMs (**TabFlex**, **TACO**, **LoCalPFN**, **TabICL**) and tabular controls (**TabM**, **FastTree**) compare against deep TFCdetector in **Cold setup latency (`cold_ms`)**, **Warm per-window latency (`ms/win`)**, and **Peak Memory (`peak_vram_mb`)**?
- **RQ3 (Distribution Shift & Selective Calibration Safety):** Under covariate shift ($P_{\text{train}}(X) \ne P_{\text{test}}(X)$) and label prior shift ($\pi_s \ne \pi_t$), when does **DistPFN** posterior prior correction (`DistPFNPosteriorCorrector`) improve proper scoring rules (**NLL, Brier, ECE**), and can a held-out **SelectiveCalibrationGate** reliably reject harmful calibration updates?
- **RQ4 (Component Ablations & Metric Sensitivity):** What is each acceleration pillar's marginal latency/accuracy contribution (`no_batched_tfab`, `no_linear_attn`, `no_taco`, `no_early_exit`), and how do rankings change between inflated **Point-Adjusted F1** vs. **Raw F1**, **Affiliation F1**, and **VUS-ROC/PR**?

---

## 2. Datasets & Leakage-Free Splitting

Dataset specifications in [`configs/datasets.yaml`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/configs/datasets.yaml) mirror upstream `external/TFCdetector/README.md`:

| Dataset | Channels (`enc_in`) | `anormly_ratio` | Default `win_size` | Repo Status |
| :--- | :---: | :---: | :---: | :--- |
| `MSL` | 55 | 1.0 | 96 | Partial sample in repo; full dataset requires external download |
| `PSM` | 25 | 1.0 | 96 | Partial sample in repo; full dataset requires external download |
| `SMD` | 38 | 0.5 | 96 | Partial sample in repo; full dataset requires external download |
| `SMAP` | 25 | 1.0 | 96 | Partial sample in repo; full dataset requires external download |
| `SWaT` | 51 | 0.1 | 96 | External download required |
| `NIPS_TS_Swan` | 38 | 0.9 | 96 | External download required |
| `NIPS_TS_Water` | 9 | 1.0 | 96 | External download required |
| `NIPS_TS_Creditcard` | 31 | 1.0 | 96 | External download required |
| `MIX` | 4 | 3.18 | 96 | Available in repo (`train_test_mix.csv`, `labels_mix.csv`) |
| `SYNTHETIC` | 8 | 5.0 | 96 | Generated offline (includes 1 zero-variance channel + non-divisible length) |

### Splitting & Scaling Rules (`src/dataset_adapter.py`)
1. **Chronological Train/Val Split with Embargo:** Validation split is taken chronologically from the tail of training data with a **`win_size` embargo gap** between train and validation windows to eliminate overlap leakage.
2. **Train-Only Statistics:** `SafeStandardScaler` fits mean, std, and median **strictly on training data** (`std < 1e-6 -> 1.0` for constant channels).
3. **Exact Length Reconstruction:** Tail windows are edge-padded during inference (`SlidingWindowDataset`) and reconstructed to exact `len(scores) == len(y_test)` (`reconstruct_point_scores`).

---

## 3. Fairness & Measurement Rules

### 3.1 Latency & Memory Protocol (`src/profiler_benchmark.py`)
1. **Cold vs. Warm Separation:** First forward pass (and TACO/TabFlex support compression `fit_cold`) is timed separately as `cold_ms`.
2. **Warmup Exclusion:** `warmup_iters` passes run before timed inference (`repeats` full passes over `test_loader`), with `torch.cuda.synchronize()` around each timed region on GPU.
3. **Percentiles & Throughput:** Reports mean `ms_per_win`, `p50_ms_per_win`, `p95_ms_per_win`, `p99_ms_per_win`, and `win_per_sec = 1000 / ms_per_win`.
4. **Peak Memory:** `torch.cuda.max_memory_allocated() / 1e6` on CUDA, or `tracemalloc` peak MB on CPU.

### 3.2 Strict Query-Row Independence (Tabular TFMs)
Every `BaseTabularTSADScorer` must produce identical outputs (within `1e-5`) whether query rows are evaluated one-by-one (`X[i:i+1]`) or in a batch (`X[:B]`). Transductive batch-level normalization or test-batch clustering is prohibited.

### 3.3 Evaluation Metrics (`src/metrics_suite.py`)
Every run reports:
- **Raw/Unadjusted F1** (`raw_f1`) — primary uninflated point-wise metric.
- **Point-Adjusted F1** (`f1` / `pa_f1`) — reported strictly for upstream comparability, never replacing `raw_f1`.
- **Event & Range Metrics**: Affiliation Precision/Recall/F1 (`aff_p`, `aff_r`, `aff_f1`), Exathlon Range F1, Delay F1 (`k=7`).
- **Threshold-Free Volume Under Surface**: `r_auc_roc`, `r_auc_pr`, `v_roc` (`vus_roc`), `v_pr` (`vus_pr`).
- **Proper Scoring Rules**: `nll`, `brier`, `ece`.
- **Accuracy Preservation Verdict**: `improved` (`ΔF1 > +0.005`), `tie_preserved` (`|ΔF1| <= 0.005`), or `regressed` (`ΔF1 < -0.005`).

### 3.4 Shift Diagnostics & RQ3 Selective Calibration (`src/calibration_shift.py`)
- **Covariate Shift ($P(X)$)**: Maximum per-feature KS statistic (`ks_stat_max`), mean PSI (`psi_mean`), and RBF MMD (`mmd_rbf`).
- **Prior Shift ($P(Y)$)**: EM/MLLS target prior estimation $\hat{\pi}_t$ (`DistPFNPosteriorCorrector`) with temperature softening $T \ge 1.0$.
- **Concept Shift Impossibility Guard**: `ShiftDiagnostics` emits an explicit warning citing the **Ben-David / CALD impossibility bound**: unlabeled target features $X_t$ alone cannot detect pure concept shift $P(Y \mid X)$.
- **Selective Calibration Gate**: Evaluates candidate calibration on a **disjoint held-out calibration fold** and accepts only when improvement exceeds the threshold AND bootstrap harm probability is at most `max_harm_prob`.

---

## 4. Reproducing Full GPU Benchmarks

```powershell
# Verify dataset files first
python scripts/prepare_data.py --check

# Train baseline + convert & calibrate accelerated model
python scripts/train_tfc.py --dataset PSM --phase1-epochs 100 --phase2-epochs 100 --batch-size 256 --seed 42

# Run full benchmark matrix across profiles, ablations, TFMs, and shift audit
python scripts/run_benchmark.py `
  --datasets MSL PSM SMD SMAP `
  --profiles baseline balanced ultra_fast tabular_tfm `
  --ablations no_batched_tfab no_linear_attn no_taco no_early_exit `
  --shift-audit `
  --repeats 5 `
  --seed 42 `
  --output-dir results/full_gpu_benchmark
```
