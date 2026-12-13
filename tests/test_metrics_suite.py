import numpy as np
import pytest

from src.metrics_suite import (
    TSADMetricsReport,
    apply_point_adjustment,
    best_f1_with_pointadjust,
    best_f1_without_pointadjust,
    check_accuracy_preservation,
    compute_affiliation_metrics,
    compute_calibration_metrics,
    compute_delay_f1,
    compute_range_f1,
    compute_vus_metrics,
    convert_vector_to_events,
    evaluate_anomaly_scores,
)


def test_convert_vector_to_events_basic_and_edges():
    assert convert_vector_to_events(np.array([], dtype=int)) == []
    assert convert_vector_to_events(np.zeros(10, dtype=int)) == []
    assert convert_vector_to_events(np.ones(5, dtype=int)) == [(0, 5)]
    vec = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    assert convert_vector_to_events(vec) == [(1, 3), (4, 5), (6, 8)]


def test_apply_point_adjustment_exact_segment_and_isolation():
    gt = np.array([0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0])
    pred = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0])
    pred_orig = pred.copy()

    adj = apply_point_adjustment(pred, gt)

    # Does not mutate input pred
    np.testing.assert_array_equal(pred, pred_orig)
    # Segment [2, 6) was hit at idx 3 -> whole segment becomes 1;
    # false positive at idx 7 remains 1; segment [8, 10) missed -> stays 0
    expected = np.array([0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0])
    np.testing.assert_array_equal(adj, expected)

    # Event starting at index 0 is also properly adjusted
    gt0 = np.array([1, 1, 1, 0, 0])
    pred0 = np.array([0, 1, 0, 0, 0])
    np.testing.assert_array_equal(apply_point_adjustment(pred0, gt0), np.array([1, 1, 1, 0, 0]))


def test_affiliation_metrics_perfect_partial_and_edge_cases():
    gt = np.zeros(100, dtype=int)
    gt[20:30] = 1
    gt[60:70] = 1

    # Exact match -> precision=1, recall=1, f1=1
    perfect = compute_affiliation_metrics(gt, gt)
    assert perfect["aff_p"] == pytest.approx(1.0, abs=1e-6)
    assert perfect["aff_r"] == pytest.approx(1.0, abs=1e-6)
    assert perfect["aff_f1"] == pytest.approx(1.0, abs=1e-6)

    # Proximity property: near prediction beats far prediction
    pred_near = np.zeros(100, dtype=int)
    pred_near[31:35] = 1
    pred_near[71:75] = 1

    pred_far = np.zeros(100, dtype=int)
    pred_far[42:46] = 1
    pred_far[85:89] = 1

    m_near = compute_affiliation_metrics(pred_near, gt)
    m_far = compute_affiliation_metrics(pred_far, gt)
    assert 0.0 < m_far["aff_p"] < m_near["aff_p"] < 1.0
    assert 0.0 < m_far["aff_r"] < m_near["aff_r"] < 1.0

    # Edge cases: zero events & all-1 gt
    zeros = np.zeros(50, dtype=int)
    ones = np.ones(50, dtype=int)
    m_zero = compute_affiliation_metrics(zeros, zeros)
    assert all(np.isfinite(v) for v in m_zero.values())
    m_false_alarm = compute_affiliation_metrics(ones, zeros)
    assert m_false_alarm["aff_f1"] == 0.0
    m_all1 = compute_affiliation_metrics(ones, ones)
    assert m_all1["aff_f1"] == pytest.approx(1.0, abs=1e-6)
    m_all1_zero = compute_affiliation_metrics(zeros, ones)
    assert m_all1_zero["aff_f1"] == 0.0


def test_range_f1_and_delay_f1():
    gt = np.zeros(100, dtype=int)
    gt[10:20] = 1
    gt[50:60] = 1

    # Hit first event partially (10:15), second event late (59:60)
    pred_early = np.zeros(100, dtype=int)
    pred_early[10:15] = 1
    pred_early[50:53] = 1

    pred_late = np.zeros(100, dtype=int)
    pred_late[18:20] = 1  # delay = 8 > k=7
    pred_late[58:60] = 1  # delay = 8 > k=7

    rf1_0 = compute_range_f1(pred_early, gt, alpha=0.0)
    rf1_half = compute_range_f1(pred_early, gt, alpha=0.5)
    assert 0.0 < rf1_0 < rf1_half <= 1.0
    assert compute_range_f1(gt, gt, alpha=0.0) == pytest.approx(1.0, abs=1e-6)
    assert compute_range_f1(np.zeros(100, dtype=int), gt, alpha=0.0) == 0.0

    df1_e, _dp_e, _dr_e = compute_delay_f1(pred_early, gt, k=7)
    df1_l, _dp_l, _dr_l = compute_delay_f1(pred_late, gt, k=7)
    assert df1_e == pytest.approx(1.0, abs=1e-6)
    assert df1_l == 0.0


def test_best_f1_raw_vs_pa():
    gt = np.zeros(100, dtype=int)
    gt[40:60] = 1  # 20-point anomaly segment
    scores = np.full(100, 0.1)
    # Only 2 points in the segment have a spike -> PA inflates F1 to 1.0, raw F1 stays low
    scores[45:47] = 0.95

    raw_f1, raw_p, raw_r, raw_th = best_f1_without_pointadjust(scores, gt, n_thresholds=100)
    pa_f1, _pa_p, _pa_r, pa_th = best_f1_with_pointadjust(scores, gt, n_thresholds=100)

    assert raw_f1 < 0.35
    assert pa_f1 == pytest.approx(1.0, abs=1e-6)
    assert pa_f1 > raw_f1
    assert 0.0 <= raw_p <= 1.0 and 0.0 <= raw_r <= 1.0
    assert np.isfinite(raw_th) and np.isfinite(pa_th)


def test_compute_vus_metrics_normal_and_single_class():
    gt = np.zeros(200, dtype=int)
    gt[40:60] = 1
    gt[130:150] = 1

    rng = np.random.default_rng(7)
    scores = rng.uniform(0.0, 0.2, size=200)
    scores[40:60] = rng.uniform(0.7, 1.0, size=20)
    scores[130:150] = rng.uniform(0.7, 1.0, size=20)

    vus = compute_vus_metrics(scores, gt, sliding_window=32, max_buffer=16, n_buffers=4)
    expected_keys = {"point_roc_auc", "point_pr_auc", "r_auc_roc", "r_auc_pr", "vus_roc", "vus_pr"}
    assert set(vus.keys()) == expected_keys
    for k, v in vus.items():
        assert 0.0 <= v <= 1.0, f"{k} out of bounds: {v}"
    assert vus["point_roc_auc"] > 0.95
    assert vus["vus_roc"] > 0.85
    assert vus["vus_pr"] > 0.80

    # Single-class safety (all 0 and all 1)
    vus_all0 = compute_vus_metrics(scores, np.zeros(200, dtype=int))
    vus_all1 = compute_vus_metrics(scores, np.ones(200, dtype=int))
    for d in (vus_all0, vus_all1):
        assert set(d.keys()) == expected_keys
        assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in d.values())


def test_calibration_metrics_proper_scoring():
    gt = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)
    good_probs = np.array([0.05, 0.05, 0.1, 0.1, 0.9, 0.9, 0.95, 0.95])
    bad_probs = np.array([0.8, 0.8, 0.7, 0.7, 0.2, 0.2, 0.1, 0.1])

    m_good = compute_calibration_metrics(good_probs, gt, n_bins=5)
    m_bad = compute_calibration_metrics(bad_probs, gt, n_bins=5)

    assert set(m_good.keys()) == {"nll", "brier", "ece", "pos_brier", "neg_brier"}
    assert m_good["nll"] < m_bad["nll"]
    assert m_good["brier"] < m_bad["brier"]
    assert m_good["ece"] < m_bad["ece"]


def test_evaluate_anomaly_scores_reports_raw_and_pa_side_by_side():
    gt = np.zeros(120, dtype=int)
    gt[50:70] = 1
    scores = np.full(120, 0.1)
    scores[55:57] = 0.9  # 2 out of 20 anomaly points spiked -> huge PA gap!

    report = evaluate_anomaly_scores(scores, gt, threshold=0.5, sliding_window=32)
    assert isinstance(report, TSADMetricsReport)
    # Failure Mode #5: both Raw and PA metrics must be explicitly present and distinct
    assert report.raw_f1 < 0.3
    assert report.pa_f1 == pytest.approx(1.0, abs=1e-6)
    assert report.pa_f1 > report.raw_f1
    assert 0.0 <= report.aff_f1 <= 1.0
    assert 0.0 <= report.range_f1 <= 1.0
    assert 0.0 <= report.delay_f1 <= 1.0
    assert 0.0 <= report.vus_roc <= 1.0
    assert 0.0 <= report.vus_pr <= 1.0
    assert np.isfinite(report.nll) and np.isfinite(report.brier) and np.isfinite(report.ece)


def test_check_accuracy_preservation_verdicts():
    res_imp = check_accuracy_preservation(0.800, 0.820, max_drop=0.005, tie_tol=0.005)
    assert res_imp["preserved"] is True
    assert res_imp["verdict"] == "improved"
    assert res_imp["delta_f1"] == pytest.approx(0.020)

    res_tie = check_accuracy_preservation(0.800, 0.797, max_drop=0.005, tie_tol=0.005)
    assert res_tie["preserved"] is True
    assert res_tie["verdict"] == "tie_preserved"

    res_reg = check_accuracy_preservation(0.800, 0.780, max_drop=0.005, tie_tol=0.005)
    assert res_reg["preserved"] is False
    assert res_reg["verdict"] == "regressed"
