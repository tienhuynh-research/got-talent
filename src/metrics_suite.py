"""Time-series anomaly detection metrics suite (Plan_02 Failure Mode #5 + Tabular_Survey).

Provides:
- Disjoint interval event extraction and exact upstream segment point-adjustment
  (strictly isolated to explicitly labeled `pa_*` metrics, never replacing raw metrics).
- Affiliation precision / recall / F1 (Huet et al., KDD 2022).
- Exathlon customizable range F1.
- Delay-constrained F1 (k-step detection delay).
- Raw vs Point-Adjusted best-F1 threshold sweeps.
- Range-AUC and Volume Under Surface (VUS-ROC / VUS-PR) safe on single-class labels.
- Proper scoring rules and calibration metrics (NLL, Brier, ECE, pos/neg Brier).
- Unified `TSADMetricsReport` and `check_accuracy_preservation` gate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def convert_vector_to_events(vec: np.ndarray) -> list[tuple[int, int]]:
    """Convert a 1D binary/indicator vector into disjoint [start, end) intervals."""
    arr = (np.asarray(vec).ravel() != 0).astype(np.int8)
    if arr.size == 0:
        return []
    padded = np.empty(arr.size + 2, dtype=np.int8)
    padded[0] = 0
    padded[1:-1] = arr
    padded[-1] = 0
    diff = np.diff(padded)
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def apply_point_adjustment(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Apply exact segment point-adjustment without mutating `pred`.

    For each contiguous ground-truth anomaly segment [s, e), if any timestamp
    inside [s, e) is predicted positive, the entire segment [s, e) is set to 1.
    ONLY use this for explicitly labeled `pa_*` metrics; never replace raw metrics.
    """
    pred_arr = (np.asarray(pred).ravel() != 0).astype(int).copy()
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs gt {gt_arr.shape}")
    for start, end in convert_vector_to_events(gt_arr):
        if np.any(pred_arr[start:end] == 1):
            pred_arr[start:end] = 1
    return pred_arr


def _binary_prf(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float, float]:
    """Compute (f1, precision, recall) safely without zero-division warnings."""
    pred_b = np.asarray(pred).ravel() != 0
    gt_b = np.asarray(gt).ravel() != 0
    tp = int(np.sum(pred_b & gt_b))
    fp = int(np.sum(pred_b & ~gt_b))
    fn = int(np.sum(~pred_b & gt_b))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return float(f1), float(precision), float(recall)


def _integrate_piecewise(x_start: float, x_end: float, breakpoints: list[float], fn) -> float:
    """Exact trapezoidal integration of a piecewise-linear function over [x_start, x_end]."""
    if x_end <= x_start:
        return 0.0
    pts = [x_start]
    for bp in sorted(breakpoints):
        if x_start < bp < x_end and bp > pts[-1] + 1e-12:
            pts.append(bp)
    pts.append(x_end)
    total = 0.0
    for a, b in pairwise(pts):
        total += (b - a) * 0.5 * (fn(a) + fn(b))
    return float(total)


def _affiliation_precision_single(
    pred_clipped: list[tuple[float, float]], gt_event: tuple[int, int], zone: tuple[float, float]
) -> float | None:
    """Compute affiliation precision probability for one GT event and its zone."""
    if not pred_clipped:
        return None
    s, e = float(gt_event[0]), float(gt_event[1])
    a, b = zone
    zone_len = b - a
    if zone_len <= 0.0:
        return 1.0
    left_margin = s - a
    right_margin = b - e
    gt_len = e - s

    def surv_prec(dist: float) -> float:
        if dist <= 0.0:
            return 1.0
        cov = gt_len + min(dist, left_margin) + min(dist, right_margin)
        return float(np.clip(1.0 - cov / zone_len, 0.0, 1.0))

    total_integral = 0.0
    total_len = 0.0
    for u, v in pred_clipped:
        if v <= u:
            continue
        total_len += v - u
        # Left piece [u, min(v, s)) where d = s - x
        if u < s:
            lu, lv = u, min(v, s)
            d_lo, d_hi = s - lv, s - lu
            total_integral += _integrate_piecewise(
                d_lo, d_hi, [left_margin, right_margin], surv_prec
            )
        # Inside GT [max(u, s), min(v, e)) where d = 0
        iu, iv = max(u, s), min(v, e)
        if iv > iu:
            total_integral += iv - iu
        # Right piece [max(u, e), v) where d = x - e
        if v > e:
            ru, rv = max(u, e), v
            d_lo, d_hi = ru - e, rv - e
            total_integral += _integrate_piecewise(
                d_lo, d_hi, [left_margin, right_margin], surv_prec
            )

    return float(total_integral / total_len) if total_len > 0.0 else None


def _affiliation_recall_single(
    pred_clipped: list[tuple[float, float]], gt_event: tuple[int, int], zone: tuple[float, float]
) -> float:
    """Compute affiliation recall probability for one GT event and its zone."""
    if not pred_clipped:
        return 0.0
    s, e = float(gt_event[0]), float(gt_event[1])
    a, b = zone
    zone_len = b - a
    gt_len = e - s
    if gt_len <= 0.0 or zone_len <= 0.0:
        return 1.0

    # Partition [s, e) at predicted boundaries and inter-prediction midpoints
    cuts = [s, e]
    for u, v in pred_clipped:
        if s < u < e:
            cuts.append(u)
        if s < v < e:
            cuts.append(v)
    for idx in range(len(pred_clipped) - 1):
        mid = 0.5 * (pred_clipped[idx][1] + pred_clipped[idx + 1][0])
        if s < mid < e:
            cuts.append(mid)
    cuts = sorted(set(cuts))

    def _surv_left(y: float, c_val: float) -> float:
        d = c_val - y
        return float(np.clip(1.0 - (min(d, y - a) + min(d, b - y)) / zone_len, 0.0, 1.0))

    def _surv_right(y: float, c_val: float) -> float:
        d = y - c_val
        return float(np.clip(1.0 - (min(d, y - a) + min(d, b - y)) / zone_len, 0.0, 1.0))

    total_integral = 0.0
    for y0, y1 in pairwise(cuts):
        if y1 <= y0:
            continue
        ym = 0.5 * (y0 + y1)
        if any(u <= ym <= v for u, v in pred_clipped):
            total_integral += y1 - y0
            continue
        if ym <= pred_clipped[0][0]:
            c = pred_clipped[0][0]
            bps = [0.5 * (a + c)]
            total_integral += _integrate_piecewise(y0, y1, bps, lambda y, cv=c: _surv_left(y, cv))
        elif ym >= pred_clipped[-1][1]:
            c = pred_clipped[-1][1]
            bps = [0.5 * (b + c)]
            total_integral += _integrate_piecewise(y0, y1, bps, lambda y, cv=c: _surv_right(y, cv))
        else:
            c = pred_clipped[0][1]
            is_left_anchor = True
            for k in range(len(pred_clipped) - 1):
                if pred_clipped[k][1] <= ym <= pred_clipped[k + 1][0]:
                    if ym - pred_clipped[k][1] <= pred_clipped[k + 1][0] - ym:
                        c = pred_clipped[k][1]
                        is_left_anchor = True
                    else:
                        c = pred_clipped[k + 1][0]
                        is_left_anchor = False
                    break
            if is_left_anchor:
                bps = [0.5 * (b + c)]
                total_integral += _integrate_piecewise(
                    y0, y1, bps, lambda y, cv=c: _surv_right(y, cv)
                )
            else:
                bps = [0.5 * (a + c)]
                total_integral += _integrate_piecewise(
                    y0, y1, bps, lambda y, cv=c: _surv_left(y, cv)
                )

    return float(np.clip(total_integral / gt_len, 0.0, 1.0))


def compute_affiliation_metrics(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Compute Affiliation Precision, Recall, and F1 with clean edge-case handling."""
    pred_arr = (np.asarray(pred).ravel() != 0).astype(int)
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs gt {gt_arr.shape}")
    n = len(gt_arr)
    if n == 0:
        return {"aff_p": 0.0, "aff_r": 0.0, "aff_f1": 0.0}

    events_gt = convert_vector_to_events(gt_arr)
    events_pred = convert_vector_to_events(pred_arr)

    if len(events_gt) == 0:
        if len(events_pred) == 0:
            return {"aff_p": 1.0, "aff_r": 1.0, "aff_f1": 1.0}
        return {"aff_p": 0.0, "aff_r": 0.0, "aff_f1": 0.0}
    if len(events_pred) == 0:
        return {"aff_p": 0.0, "aff_r": 0.0, "aff_f1": 0.0}

    zones: list[tuple[float, float]] = []
    for idx in range(len(events_gt)):
        a = 0.0 if idx == 0 else 0.5 * (events_gt[idx - 1][1] + events_gt[idx][0])
        b = (
            float(n)
            if idx == len(events_gt) - 1
            else 0.5 * (events_gt[idx][1] + events_gt[idx + 1][0])
        )
        zones.append((a, b))

    prec_scores: list[float] = []
    rec_scores: list[float] = []
    for gt_ev, zone in zip(events_gt, zones):
        za, zb = zone
        clipped = [
            (max(float(u), za), min(float(v), zb))
            for u, v in events_pred
            if min(float(v), zb) > max(float(u), za)
        ]
        p_val = _affiliation_precision_single(clipped, gt_ev, zone)
        if p_val is not None:
            prec_scores.append(p_val)
        rec_scores.append(_affiliation_recall_single(clipped, gt_ev, zone))

    aff_p = float(sum(prec_scores) / len(prec_scores)) if prec_scores else 0.0
    aff_r = float(sum(rec_scores) / len(rec_scores)) if rec_scores else 0.0
    aff_f1 = (2.0 * aff_p * aff_r / (aff_p + aff_r)) if (aff_p + aff_r) > 0.0 else 0.0
    return {"aff_p": aff_p, "aff_r": aff_r, "aff_f1": float(aff_f1)}


def _range_recall(
    target_events: list[tuple[int, int]],
    pred_events: list[tuple[int, int]],
    pred_prefix: np.ndarray,
    alpha: float,
) -> float:
    """Compute Exathlon range recall for a list of target intervals."""
    if not target_events:
        return 0.0
    total = 0.0
    pred_idx = 0
    n_pred = len(pred_events)
    for s, e in target_events:
        overlap_pts = int(pred_prefix[e] - pred_prefix[s])
        existence = 1.0 if overlap_pts > 0 else 0.0

        while pred_idx < n_pred and pred_events[pred_idx][1] <= s:
            pred_idx += 1
        n_overlapping = 0
        j = pred_idx
        while j < n_pred and pred_events[j][0] < e:
            if pred_events[j][1] > s:
                n_overlapping += 1
            j += 1
        card_factor = (1.0 / n_overlapping) if n_overlapping > 0 else 0.0
        overlap = (overlap_pts / max(e - s, 1)) * card_factor
        total += alpha * existence + (1.0 - alpha) * overlap
    return float(total / len(target_events))


def compute_range_f1(pred: np.ndarray, gt: np.ndarray, alpha: float = 0.0) -> float:
    """Compute Exathlon customizable range-based F1 score."""
    pred_arr = (np.asarray(pred).ravel() != 0).astype(int)
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs gt {gt_arr.shape}")
    gt_events = convert_vector_to_events(gt_arr)
    pred_events = convert_vector_to_events(pred_arr)
    if not gt_events or not pred_events:
        return 0.0

    gt_prefix = np.concatenate(([0], np.cumsum(gt_arr)))
    pred_prefix = np.concatenate(([0], np.cumsum(pred_arr)))
    r_recall = _range_recall(gt_events, pred_events, pred_prefix, alpha)
    r_precision = _range_recall(pred_events, gt_events, gt_prefix, 0.0)
    if r_precision + r_recall <= 0.0:
        return 0.0
    return float(2.0 * r_precision * r_recall / (r_precision + r_recall))


def compute_delay_f1(pred: np.ndarray, gt: np.ndarray, k: int = 7) -> tuple[float, float, float]:
    """Compute k-step delay-constrained F1, precision, and recall."""
    pred_arr = (np.asarray(pred).ravel() != 0).astype(int)
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if pred_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: pred {pred_arr.shape} vs gt {gt_arr.shape}")
    delay_pred = pred_arr.copy()
    for start, end in convert_vector_to_events(gt_arr):
        deadline = min(end, start + max(0, int(k)) + 1)
        if np.any(pred_arr[start:deadline] == 1):
            delay_pred[start:end] = 1
        else:
            delay_pred[start:end] = 0
    return _binary_prf(delay_pred, gt_arr)


def _sweep_best_f1(
    scores: np.ndarray, gt: np.ndarray, n_thresholds: int, use_pa: bool
) -> tuple[float, float, float, float]:
    """Sweep thresholds to find best (f1, precision, recall, threshold)."""
    scores_arr = np.nan_to_num(
        np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6
    )
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if scores_arr.size == 0 or scores_arr.shape != gt_arr.shape:
        return 0.0, 0.0, 0.0, 0.0

    s_min, s_max = float(np.min(scores_arr)), float(np.max(scores_arr))
    if s_min == s_max:
        candidates = np.array([s_min])
    else:
        n_lin = max(2, n_thresholds // 2)
        n_q = max(2, n_thresholds - n_lin)
        candidates = np.unique(
            np.concatenate(
                [
                    np.linspace(s_min, s_max, n_lin),
                    np.quantile(scores_arr, np.linspace(0.0, 1.0, n_q)),
                ]
            )
        )

    best = (-1.0, 0.0, 0.0, float(candidates[0]))
    for thresh in candidates:
        pred = (scores_arr >= thresh).astype(int)
        if use_pa:
            pred = apply_point_adjustment(pred, gt_arr)
        f1, p, r = _binary_prf(pred, gt_arr)
        if (f1 > best[0]) or (f1 == best[0] and r > best[2]):
            best = (f1, p, r, float(thresh))
    return best


def best_f1_without_pointadjust(
    scores: np.ndarray, gt: np.ndarray, n_thresholds: int = 100
) -> tuple[float, float, float, float]:
    """Sweep thresholds and return best raw (unadjusted) (f1, precision, recall, threshold)."""
    return _sweep_best_f1(scores, gt, n_thresholds=n_thresholds, use_pa=False)


def best_f1_with_pointadjust(
    scores: np.ndarray, gt: np.ndarray, n_thresholds: int = 100
) -> tuple[float, float, float, float]:
    """Sweep thresholds and return best point-adjusted (f1, precision, recall, threshold)."""
    return _sweep_best_f1(scores, gt, n_thresholds=n_thresholds, use_pa=True)


def _extend_positive_range(gt: np.ndarray, window: int) -> np.ndarray:
    """TSB-UAD buffer extension around positive anomaly segments."""
    label = gt.astype(float).copy()
    length = len(label)
    if length == 0 or window <= 1:
        return label
    half = window // 2
    for s, e in convert_vector_to_events(gt):
        e_end = min(e + half, length)
        if e_end > e:
            x1 = np.arange(e, e_end)
            label[x1] += np.sqrt(np.maximum(0.0, 1.0 - (x1 - e) / float(window)))
        s_start = max(s - half, 0)
        if s > s_start:
            x2 = np.arange(s_start, s)
            label[x2] += np.sqrt(np.maximum(0.0, 1.0 - (s - x2) / float(window)))
    return np.minimum(1.0, label)


def _range_auc_for_buffer(scores: np.ndarray, gt: np.ndarray, buf_len: int) -> tuple[float, float]:
    """Compute (R_AUC_ROC, R_AUC_PR) for a single buffer window size."""
    ext_label = _extend_positive_range(gt, window=max(2, int(buf_len)))
    events = convert_vector_to_events(ext_label > 0)
    n_events = len(events)
    if n_events == 0:
        return 0.5, 0.0

    p_orig = float(np.sum(gt))
    p_new = (p_orig + float(np.sum(ext_label))) / 2.0
    n_new = max(float(len(gt)) - p_new, 1e-12)

    # Sort scores descending for fast O(N log N) cumulative TP lookup
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    cum_tp = np.cumsum(ext_label[order])

    # Max score inside each extended segment -> segment detected iff seg_max >= thresh
    seg_max = np.array([float(np.max(scores[s:e])) for s, e in events], dtype=float)
    seg_max_sorted = np.sort(seg_max)

    n_grid = min(250, len(scores))
    idx_grid = np.unique(np.linspace(0, len(scores) - 1, n_grid).astype(int))
    thresholds = np.unique(sorted_scores[idx_grid])[::-1]

    # Map threshold -> rightmost index in descending sorted_scores where sorted_scores >= thresh
    asc_scores = sorted_scores[::-1]
    tpr_list = [0.0]
    fpr_list = [0.0]
    prec_list = [1.0]

    for thresh in thresholds:
        pos_asc = int(np.searchsorted(asc_scores, thresh, side="left"))
        n_pred = len(scores) - pos_asc
        if n_pred <= 0:
            continue
        tp = float(cum_tp[n_pred - 1])
        recall = min(tp / max(p_new, 1e-12), 1.0)
        n_exist = n_events - int(np.searchsorted(seg_max_sorted, thresh, side="left"))
        exist_ratio = n_exist / float(n_events)
        tpr = float(np.clip(recall * exist_ratio, 0.0, 1.0))
        fp = max(float(n_pred) - tp, 0.0)
        fpr = float(np.clip(fp / n_new, 0.0, 1.0))
        prec = float(np.clip(tp / float(n_pred), 0.0, 1.0))
        tpr_list.append(tpr)
        fpr_list.append(fpr)
        prec_list.append(prec)

    tpr_roc = np.array(tpr_list + [1.0], dtype=float)
    fpr_roc = np.array(fpr_list + [1.0], dtype=float)
    roc_order = np.argsort(fpr_roc, kind="mergesort")
    r_auc_roc = float(np.clip(np.trapezoid(tpr_roc[roc_order], fpr_roc[roc_order]), 0.0, 1.0))

    tpr_pr = np.array(tpr_list, dtype=float)
    prec_pr = np.array(prec_list, dtype=float)
    pr_order = np.argsort(tpr_pr, kind="mergesort")
    r_auc_pr = float(np.clip(np.trapezoid(prec_pr[pr_order], tpr_pr[pr_order]), 0.0, 1.0))
    return r_auc_roc, r_auc_pr


def compute_vus_metrics(
    scores: np.ndarray,
    gt: np.ndarray,
    sliding_window: int = 96,
    max_buffer: int = 32,
    n_buffers: int = 4,
) -> dict[str, float]:
    """Compute Point ROC/PR AUC, Range-AUC ROC/PR, and VUS-ROC/VUS-PR safely."""
    scores_arr = np.nan_to_num(
        np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6
    )
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if scores_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: scores {scores_arr.shape} vs gt {gt_arr.shape}")
    if gt_arr.size == 0:
        return {
            "point_roc_auc": 0.5,
            "point_pr_auc": 0.0,
            "r_auc_roc": 0.5,
            "r_auc_pr": 0.0,
            "vus_roc": 0.5,
            "vus_pr": 0.0,
        }

    n_pos = int(np.sum(gt_arr))
    if n_pos == 0 or n_pos == gt_arr.size:
        pr_fallback = 1.0 if n_pos == gt_arr.size else 0.0
        return {
            "point_roc_auc": 0.5,
            "point_pr_auc": pr_fallback,
            "r_auc_roc": 0.5,
            "r_auc_pr": pr_fallback,
            "vus_roc": 0.5,
            "vus_pr": pr_fallback,
        }

    point_roc = float(roc_auc_score(gt_arr, scores_arr))
    point_pr = float(average_precision_score(gt_arr, scores_arr))

    upper_buf = max(2, min(int(max_buffer), max(2, int(sliding_window)), gt_arr.size))
    buffers = np.unique(np.linspace(2, upper_buf, max(1, int(n_buffers))).astype(int))

    r_rocs: list[float] = []
    r_prs: list[float] = []
    for buf in buffers:
        rr, rp = _range_auc_for_buffer(scores_arr, gt_arr, int(buf))
        r_rocs.append(rr)
        r_prs.append(rp)

    mid = len(buffers) // 2
    r_auc_roc = float(r_rocs[mid])
    r_auc_pr = float(r_prs[mid])
    if len(buffers) > 1:
        span = float(buffers[-1] - buffers[0])
        vus_roc = float(np.trapezoid(r_rocs, buffers) / span)
        vus_pr = float(np.trapezoid(r_prs, buffers) / span)
    else:
        vus_roc = r_auc_roc
        vus_pr = r_auc_pr

    return {
        "point_roc_auc": point_roc,
        "point_pr_auc": point_pr,
        "r_auc_roc": r_auc_roc,
        "r_auc_pr": r_auc_pr,
        "vus_roc": vus_roc,
        "vus_pr": vus_pr,
    }


def compute_calibration_metrics(
    probs: np.ndarray, gt: np.ndarray, n_bins: int = 10
) -> dict[str, float]:
    """Compute proper scoring rules (NLL, Brier, pos/neg Brier) and ECE."""
    p = np.clip(np.nan_to_num(np.asarray(probs, dtype=float).ravel(), nan=0.5), 1e-6, 1.0 - 1e-6)
    y = (np.asarray(gt).ravel() != 0).astype(float)
    if p.shape != y.shape:
        raise ValueError(f"Shape mismatch: probs {p.shape} vs gt {y.shape}")
    if y.size == 0:
        return {"nll": 0.0, "brier": 0.0, "ece": 0.0, "pos_brier": 0.0, "neg_brier": 0.0}

    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    sq_err = (p - y) ** 2
    brier = float(np.mean(sq_err))
    pos_mask = y == 1.0
    neg_mask = y == 0.0
    pos_brier = float(np.mean(sq_err[pos_mask])) if np.any(pos_mask) else 0.0
    neg_brier = float(np.mean(sq_err[neg_mask])) if np.any(neg_mask) else 0.0

    bins = np.linspace(0.0, 1.0, max(1, int(n_bins)) + 1)
    ece = 0.0
    n = float(y.size)
    for b_idx in range(len(bins) - 1):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == len(bins) - 2:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc = float(np.mean(y[mask]))
            conf = float(np.mean(p[mask]))
            ece += (cnt / n) * abs(acc - conf)

    return {
        "nll": nll,
        "brier": brier,
        "ece": float(ece),
        "pos_brier": pos_brier,
        "neg_brier": neg_brier,
    }


def _scores_to_default_probs(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Convert raw anomaly scores to bounded probabilities centered at threshold."""
    s = np.nan_to_num(np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6)
    mad = float(np.median(np.abs(s - np.median(s))) * 1.4826)
    std = float(np.std(s))
    scale = max(mad if mad > 1e-8 else std, 1e-6)
    logits = np.clip((s - threshold) / scale, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return np.clip(probs, 1e-6, 1.0 - 1e-6)


@dataclass
class TSADMetricsReport:
    """Comprehensive TSAD evaluation report (raw + PA + range + VUS + calibration)."""

    raw_f1: float
    raw_precision: float
    raw_recall: float
    pa_f1: float
    pa_precision: float
    pa_recall: float
    best_raw_f1: float
    best_raw_precision: float
    best_raw_recall: float
    best_raw_thresh: float
    best_pa_f1: float
    best_pa_precision: float
    best_pa_recall: float
    best_pa_thresh: float
    aff_p: float
    aff_r: float
    aff_f1: float
    range_f1: float
    delay_f1: float
    delay_precision: float
    delay_recall: float
    point_roc_auc: float
    point_pr_auc: float
    r_auc_roc: float
    r_auc_pr: float
    vus_roc: float
    vus_pr: float
    nll: float
    brier: float
    ece: float
    pos_brier: float
    neg_brier: float
    threshold: float
    n_samples: int
    n_gt_anomalies: int
    n_gt_events: int
    n_pred_events: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize report fields to a plain dictionary."""
        return asdict(self)


def evaluate_anomaly_scores(
    scores: np.ndarray,
    gt: np.ndarray,
    threshold: float | None = None,
    anomaly_ratio: float = 1.0,
    sliding_window: int = 96,
    probs: np.ndarray | None = None,
) -> TSADMetricsReport:
    """Evaluate anomaly scores across raw, point-adjusted, affiliation, range, VUS, and calibration metrics."""
    scores_arr = np.nan_to_num(
        np.asarray(scores, dtype=float).ravel(), nan=0.0, posinf=1e6, neginf=-1e6
    )
    gt_arr = (np.asarray(gt).ravel() != 0).astype(int)
    if scores_arr.shape != gt_arr.shape:
        raise ValueError(f"Shape mismatch: scores {scores_arr.shape} vs gt {gt_arr.shape}")

    if threshold is None:
        thresh = (
            float(np.percentile(scores_arr, 100.0 - float(anomaly_ratio)))
            if scores_arr.size
            else 0.0
        )
    else:
        thresh = float(threshold)

    pred_raw = (scores_arr >= thresh).astype(int)
    pred_pa = apply_point_adjustment(pred_raw, gt_arr)

    raw_f1, raw_p, raw_r = _binary_prf(pred_raw, gt_arr)
    pa_f1, pa_p, pa_r = _binary_prf(pred_pa, gt_arr)

    best_raw_f1, best_raw_p, best_raw_r, best_raw_th = best_f1_without_pointadjust(
        scores_arr, gt_arr
    )
    best_pa_f1, best_pa_p, best_pa_r, best_pa_th = best_f1_with_pointadjust(scores_arr, gt_arr)

    aff = compute_affiliation_metrics(pred_raw, gt_arr)
    range_f1 = compute_range_f1(pred_raw, gt_arr, alpha=0.0)
    delay_f1, delay_p, delay_r = compute_delay_f1(pred_raw, gt_arr, k=7)
    vus = compute_vus_metrics(scores_arr, gt_arr, sliding_window=sliding_window)

    cal_probs = probs if probs is not None else _scores_to_default_probs(scores_arr, thresh)
    cal = compute_calibration_metrics(cal_probs, gt_arr)

    return TSADMetricsReport(
        raw_f1=raw_f1,
        raw_precision=raw_p,
        raw_recall=raw_r,
        pa_f1=pa_f1,
        pa_precision=pa_p,
        pa_recall=pa_r,
        best_raw_f1=best_raw_f1,
        best_raw_precision=best_raw_p,
        best_raw_recall=best_raw_r,
        best_raw_thresh=best_raw_th,
        best_pa_f1=best_pa_f1,
        best_pa_precision=best_pa_p,
        best_pa_recall=best_pa_r,
        best_pa_thresh=best_pa_th,
        aff_p=aff["aff_p"],
        aff_r=aff["aff_r"],
        aff_f1=aff["aff_f1"],
        range_f1=range_f1,
        delay_f1=delay_f1,
        delay_precision=delay_p,
        delay_recall=delay_r,
        point_roc_auc=vus["point_roc_auc"],
        point_pr_auc=vus["point_pr_auc"],
        r_auc_roc=vus["r_auc_roc"],
        r_auc_pr=vus["r_auc_pr"],
        vus_roc=vus["vus_roc"],
        vus_pr=vus["vus_pr"],
        nll=cal["nll"],
        brier=cal["brier"],
        ece=cal["ece"],
        pos_brier=cal["pos_brier"],
        neg_brier=cal["neg_brier"],
        threshold=thresh,
        n_samples=int(gt_arr.size),
        n_gt_anomalies=int(np.sum(gt_arr)),
        n_gt_events=len(convert_vector_to_events(gt_arr)),
        n_pred_events=len(convert_vector_to_events(pred_raw)),
    )


def check_accuracy_preservation(
    base_f1: float,
    accel_f1: float,
    max_drop: float = 0.005,
    tie_tol: float = 0.005,
) -> dict[str, Any]:
    """Check whether accelerated model preserves accuracy within `max_drop`."""
    delta_f1 = float(accel_f1 - base_f1)
    preserved = bool(delta_f1 >= -float(max_drop))
    if not preserved:
        verdict = "regressed"
    elif delta_f1 > float(tie_tol):
        verdict = "improved"
    else:
        verdict = "tie_preserved"

    return {
        "base_f1": float(base_f1),
        "accel_f1": float(accel_f1),
        "delta_f1": delta_f1,
        "preserved": preserved,
        "verdict": verdict,
    }
