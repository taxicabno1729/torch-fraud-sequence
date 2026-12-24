"""Metric maths and validation-only threshold selection."""
import numpy as np
import pytest

from src.metrics import (
    best_f1_threshold,
    brier_score,
    capacity_threshold,
    confusion_at,
    evaluate_model,
    expected_calibration_error,
    precision_floor_threshold,
    reliability_curve,
    select_thresholds,
)


def test_auc_and_brier_maths():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    from src.metrics import pr_auc, roc_auc, log_loss_score

    assert roc_auc(y, s) == pytest.approx(1.0)
    assert pr_auc(y, s) == pytest.approx(1.0)
    assert brier_score([0, 1], [0.2, 0.8]) == pytest.approx(0.04)
    p = np.array([0.2, 0.8])
    assert log_loss_score([0, 1], p) == pytest.approx(
        -np.mean([np.log(0.8), np.log(0.8)])
    )


def test_confusion_at_threshold():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.2, 0.8, 0.6, 0.9])
    c = confusion_at(y, s, 0.5)
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (2, 1, 0, 1)
    assert c["precision"] == pytest.approx(2 / 3, abs=1e-4)
    assert c["recall"] == pytest.approx(1.0)
    assert c["f1"] == pytest.approx(0.8)
    assert c["alerts"] == 3 and c["alert_rate"] == pytest.approx(0.75)
    # threshold above everything -> predicts nothing
    assert confusion_at(y, s, 1.0)["alerts"] == 0
    assert confusion_at(y, s, 1.0)["precision"] == 0.0
    assert confusion_at(y, s, 1.0)["recall"] == 0.0


def test_best_f1_threshold():
    y = np.array([0, 1, 1, 0])
    s = np.array([0.2, 0.8, 0.6, 0.9])
    t = best_f1_threshold(y, s)
    assert t == pytest.approx(0.6)
    c = confusion_at(y, s, t)
    assert c["f1"] == pytest.approx(0.8)


def test_precision_floor_threshold_and_impossible_floor():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.9, 0.8])
    t = precision_floor_threshold(y, s, 0.95)
    assert t == pytest.approx(0.8)  # full recall with precision 1.0
    assert confusion_at(y, s, t)["precision"] == pytest.approx(1.0)
    assert confusion_at(y, s, t)["recall"] == pytest.approx(1.0)
    # at recall 1.0 both 0.8 (precision 1.0) and lower cuts qualify; tie-break picks the higher cut
    assert precision_floor_threshold(y, s, 0.5) == pytest.approx(0.8)

    y2 = np.array([0, 0, 1])
    s2 = np.array([0.9, 0.8, 0.7])  # top-scoring rows are false positives
    assert precision_floor_threshold(y2, s2, 0.95) is None
    assert precision_floor_threshold(y2, s2, 0.30) == pytest.approx(0.7)


def test_capacity_threshold_quantile():
    scores = np.arange(100, dtype=float)
    t = capacity_threshold(scores, 0.10)
    assert t == pytest.approx(np.quantile(scores, 0.90))
    assert np.mean(scores >= t) == pytest.approx(0.10)


def test_calibration_error_and_reliability():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.1, 0.9, 0.9])
    assert expected_calibration_error(y, p) == pytest.approx(0.1)
    curve = reliability_curve(y, p)
    assert len(curve) == 2
    assert curve[0]["n"] == 2 and curve[0]["observed_rate"] == 0.0
    assert curve[1]["observed_rate"] == 1.0
    assert expected_calibration_error([0, 1], [0.0, 1.0]) == pytest.approx(0.0)


def test_select_and_evaluate_with_null_precision_floor():
    y = np.array([0, 1, 1, 0, 1, 0])
    s = np.array([0.1, 0.9, 0.8, 0.3, 0.7, 0.4])
    th = select_thresholds(y, s, capacity_fraction=0.20, precision_floor=0.95)
    assert set(th) == {"f1", "precision_floor", "capacity"}
    assert th["precision_floor"] is not None
    m = evaluate_model(y, s, th, capacity_fraction=0.20, precision_floor=0.95)
    for k in ("roc_auc", "pr_auc", "brier", "ece", "log_loss", "f1", "precision_floor", "capacity"):
        assert k in m
    assert m["capacity"]["capacity_fraction_val"] == 0.20
    assert m["precision_floor_target"] == 0.95
    assert 0.0 <= m["ece"] <= 1.0
    # null threshold survives serialization and is reported as null
    m2 = evaluate_model(y, s, {"f1": 0.5, "precision_floor": None, "capacity": 0.5})
    assert m2["precision_floor"] is None
