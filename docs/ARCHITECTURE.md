# Architecture & Acceleration Design

This document details the bottlenecks in upstream **TFCdetector** ([`external/TFCdetector/model/Transformer.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/external/TFCdetector/model/Transformer.py)), the four acceleration pillars in [`src/tfc_accelerated.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tfc_accelerated.py), the Tabular Foundation Model baselines in [`src/tabular_tfm_baseline.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/tabular_tfm_baseline.py), and the engineering defenses against all five identified failure modes (**FM1–FM5**).

---

## 1. Upstream TFCdetector Pipeline & Bottleneck Anatomy

Upstream `TransformerVar` processes an input window $X \in \mathbb{R}^{B \times L \times C}$ through five stages:

1. **AMFB (Adaptive Multi-scale Frequency Block)**: Applies `J=3` Haar 1D DWT (`DWT1DForward`) to produce `[cA_3, cD_3, cD_2, cD_1]`, processes each sub-band through a 1D U-Net (`unet1d_model[0..3]`), and reconstructs via `DWT1DInverse`.
2. **TFAB (Twin Frequency Attention Block)**: Calls `get_conditon` per channel, computing:
   - **Global frequency branch**: `rfft(x[:, :, :-1])` -> real/imag concatenation -> `emb_global` -> `atten_g` -> `out_linear_g`.
   - **Local frequency branch**: `Unfold(kernel_size=(1, 24), stride=(1, 8))` -> `rfft` -> `emb_local` -> `atten_l` -> `out_linear_l` -> `f_local_ad` -> `fuse_linear`.
3. **TemporalEncoder**: `InputEmbedding` + 3-layer `Encoder` using quadratic `AttentionLayer` ($O(L^2 d)$).
4. **MemoryStorage (`MemoryModule`)**: Softmax + hard-shrinkage ReLU attention against $M$ memory prototypes (`n_memory=10`), concatenating `[query, mem_read]` into $\mathbb{R}^{B \times L \times 2 d_{\text{model}}}$.
5. **WeakDecoder**: Linear projection from $2 d_{\text{model}} \to C$ channels.

### Critical Upstream Bottlenecks

- **The `O(C)` Python Channel Loop (`Transformer.py:331-333`)**:
  ```python
  new_series_out = torch.unbind(new_series_out_wave, dim=1)
  frequent_series_out = [self.get_conditon(series.unsqueeze(1)) for series in new_series_out]
  new_series_out = torch.stack(frequent_series_out, dim=1).squeeze()
  ```
  For $C = 55$ (MSL) or $C = 51$ (SWaT), every single forward pass launches $55 \times$ separate FFTs, unfolds, embeddings, and Transformer attention layers sequentially in Python. Furthermore, `.squeeze()` without a dimension index breaks when $B=1$ or $C=1$.
- **Quadratic Self-Attention**: `Attention.forward` materializes $\text{einsum}(\text{'nlhd,nshd->nhls'})$ of size $B \times H \times L \times L$.
- **Uncached Runtime Dependencies & Hardcoded `.cuda()`**: Upstream `Transformer.py`, `embedding.py`, and `ours_memory_module.py` contain hardcoded `.cuda()` calls and missing utility modules (`utils.residual_loss`, `utils.clustering`), addressed cleanly in [`src/upstream_compat.py`](file:///d:/1.Cong_Viec/thi/Gotalent/got-talent/src/upstream_compat.py).

---

## 2. Four Acceleration Pillars (`src/tfc_accelerated.py`)

### 2.1 Vectorized Batched TFAB (`BatchedTwinFrequencyAttention`)
- Reshapes `(B, C, L) -> (B * C, 1, L)` so all $B \cdot C$ channel streams execute in **one vectorized pass** of `rfft`, `Unfold`, `emb_global`/`emb_local`, `atten_g`/`atten_l`, and `fuse_linear`, reshaping cleanly back to `(B, C, L)` (safe for $B=1$ and $C=1$).
- Preserves exact parameter names (`emb_global`, `atten_g`, `out_linear_g`, `emb_local`, `atten_l`, `out_linear_l`, `f_local_ad`, `fuse_linear`) for zero-shot weight transfer from `UpstreamTFCBaseline`.

### 2.2 TabFlex Linear Attention (Eq. 4 / Theorem 1)
- `TabFlexLinearAttention` applies the strictly positive kernel feature map:
  $$\phi(x) = \text{ELU}(x) + 1.0 + \epsilon$$
- Associativity rewrites attention from $O(L^2 d)$ to $O(L d^2)$:
  $$S = K_\phi^\top V \in \mathbb{R}^{H \times d_k \times d_v}, \quad z = \sum_{s=1}^L K_\phi[s] \in \mathbb{R}^{H \times d_k}, \quad \text{Out}[q] = \frac{Q_\phi[q] S}{Q_\phi[q] z + \epsilon}$$
- Implemented as drop-in replacements `LinearAttentionLayer` (for `TemporalEncoder`) and `LinearMultiHeadAttention` (for `TFAB`).

### 2.3 TACO Cold-vs-Warm Memory Compression (`TACOMemoryBank`)
- Inspired by Tabular Context Compression (**TACO**), `TACOMemoryBank` decouples:
  - **Cold phase (`compress_and_cache()`)**: Projects $M$ full memory prototypes through a residual MLP compressor + importance pruning into $K \le M$ L2-normalized latent prototypes, swapped atomically into cached buffers, returning `cold_ms`.
  - **Warm phase (`read_cached()`)**: Performs fast cached GEMM + hard-shrinkage ReLU read against the $K$ prototypes with zero compression overhead.

### 2.4 Calibrated Energy Early-Exit (`EnergyEarlyExitGate`)
- Computes lightweight Haar DWT detail energy and normalized per-window deviation:
  $$e_{\text{fast}} \in \mathbb{R}^B, \quad s_{\text{fast}} \in \mathbb{R}^{B \times L}$$
- Windows satisfying $e_{\text{fast}} < \tau_{\text{energy}}$ bypass `AMFB`, `TFAB`, `TemporalEncoder`, `MemoryStorage`, and `WeakDecoder`.
- Handles **0% exit** and **100% exit** batches without empty-tensor crashes.

---

## 3. Tabular Foundation Model & ICL Baselines (`src/tabular_tfm_baseline.py`)

### 3.1 Window-to-Tabular Feature Map (`window_to_tabular`)
Maps windows `(N, L, C)` deterministically to `(N, D)` `float32` tabular rows containing:
- Per-channel time statistics (`mean`, `std`, `min`, `max`, `median`, `iqr`, `rms_energy`, `max_abs_diff`, `lag1_autocorr`).
- Spectral features via `rfft` (low/mid/high band energy ratios, spectral entropy, dominant frequency magnitude).
- Haar wavelet L1/L2 detail energies.
- Cross-channel correlation and norm summaries when $C > 1$.

### 3.2 Offline Scorers & Strict Query-Row Independence
All scorers implement `BaseTabularTSADScorer` (`fit_cold(X_support, y_support) -> cold_ms` and `score_warm(X_query, batch_size) -> (scores, warm_ms)`):
- `TabFlexLinearICLScorer`: Caches linear-attention summary $(S, z)$ in `fit_cold()` and scores queries in $O(Q D^2)$ warm time.
- `TACOLatentICLScorer`: Compresses support rows + $K$ target-masked dummy rows into $K$ latent rows via residual MLP in `fit_cold()` with atomic buffer swap (`swap_latent_cache()`).
- `LoCalPFNRetrievalScorer`: kNN local neighborhood retrieval + local ICL anomaly scoring, tracking `last_search_ms` and `last_score_ms` separately.
- `TabICLRowEmbeddingScorer` (+ optional `ExternalTFMAdapter` for `tabicl`/`tabpfn` with non-commercial license audit note).
- `TabMControlScorer` (rank-1 BatchEnsemble-style MLP control) and `FastTreeControlScorer` (`IsolationForest`).

**Strict Row Independence Invariant:** Scoring a single query row `X[i:i+1]` produces the same score (within `1e-5`) as scoring row `i` inside a batch `X[:B]`, preventing silent transductive batch leakage.

---

## 4. Failure-Mode Defenses (FM1–FM5)

| Failure Mode | Risk | Mitigation Implemented |
| :--- | :--- | :--- |
| **FM1: Non-divisible Series Length** | Truncation or misaligned point scores when `len(y_test) % win_size != 0` | `SlidingWindowDataset` edge-pads the tail window; `reconstruct_point_scores` slices back to exact `orig_len`. |
| **FM2: Harmful Early-Exit Threshold** | Accuracy regression from over-aggressive window skipping | `calibrate_early_exit_threshold` sweeps validation quantiles and enforces `ΔF1 >= -0.005` (sets `-inf` to disable if no threshold is safe). |
| **FM3: Constant / Zero-Variance Sensor** | Division by zero -> `NaN`/`Inf` in scaling, ACF, FFT, TFAB, or tabular features | `SafeStandardScaler` clamps `std < 1e-6 -> 1.0` and imputes with train median; all spectral/wavelet/ACF ops use `eps=1e-6`. |
| **FM4: OOM on Long Sequences / Large Batches** | Peak VRAM spikes in attention/unfold | `forward_fast` chunks batches by `max_chunk_size` with optional `torch.amp.autocast`; `profile_model` tracks CUDA peak MB or CPU `tracemalloc` peak MB. |
| **FM5: Point-Adjustment Metric Inflation** | Point-adjusted F1 hides false alarms and detection delay | `metrics_suite.py` always reports **Raw/Unadjusted F1** alongside **PA-F1**, **Affiliation P/R/F1**, **Range F1**, **Delay F1**, **VUS-ROC/PR**, and **NLL/Brier/ECE**. |

---

## 5. Analytical Complexity & Block Profiling (`src/profiler_benchmark.py`)

`ComplexityAnalyzer` models per-window attention pairs and FLOPs across:
- **Quadratic TFC**: $e_{\text{layers}} \cdot L^2 + C \cdot (P^2 + 1) + L \cdot M$ pairs.
- **Accelerated TFC**: $(1 - r_{\text{exit}}) \cdot [e_{\text{layers}} \cdot L \min(L, d_{\text{head}}) + C \cdot (P \min(P, 8) + 1) + L \cdot K]$ pairs, with `1` vectorized TFAB dispatch instead of $C$ Python loop dispatches.
- **Tabular TFM**: $O(D^2)$ (TabFlex) or $O(K D)$ (TACO) warm inference per window after Cold support compression.

`BlockProfiler` uses PyTorch forward hooks (with `torch.cuda.synchronize()` when CUDA is active) to report wall-clock `ms` and `%` breakdown across `AMFB`, `TFAB`, `TemporalEncoder`, `MemoryStorage`, and `WeakDecoder`.
