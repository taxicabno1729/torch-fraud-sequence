"""Metrics and validation-only threshold selection for account fraud scores."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


def roc_auc(y: np.ndarray, scores: np.ndarray) -> float:
    return float(roc_auc_score(np.asarray(y, dtype=int), np.asarray(scores, dtype=float)))


def pr_auc(y: np.ndarray, scores: np.ndarray) -> float:
    """Average precision (area under the precision-recall curve)."""
    return float(
        average_precision_score(np.asarray(y, dtype=int), np.asarray(scores, dtype=float))
    )


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(np.asarray(y, dtype=int), np.clip(p, 1e-7, 1 - 1e-7)))


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if not mask.any():
            continue
        out.append(
            {
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "n": int(mask.sum()),
                "mean_p": round(float(p[mask].mean()), 4),
                "observed_rate": round(float(y[mask].mean()), 4),
            }
        )
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return 0.0
    curve = reliability_curve(y, p, n_bins)
    return float(sum(r["n"] / n * abs(r["observed_rate"] - r["mean_p"]) for r in curve))


def confusion_at(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    y = np.asarray(y, dtype=int)
    s = np.asarray(scores, dtype=float)
    pred = s >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    n = len(y)
    return {
        "threshold": round(float(threshold), 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "alerts": int(pred.sum()),
        "alert_rate": round(float(pred.sum() / n), 4) if n else 0.0,
    }


def _candidates(scores: np.ndarray) -> np.ndarray:
    return np.unique(np.round(np.asarray(scores, dtype=float), 6))


def best_f1_threshold(y: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximising F1 on the supplied (validation) scores."""
    best_t, best_f1 = None, -1.0
    for t in _candidates(scores):
        c = confusion_at(y, scores, float(t))
        if c["f1"] > best_f1 or (c["f1"] == best_f1 and t < (best_t or t)):
            best_f1 = c["f1"]
            best_t = float(t)
    return float(best_t if best_t is not None else 1.0)


def precision_floor_threshold(
    y: np.ndarray, scores: np.ndarray, min_precision: float = 0.95
) -> float | None:
    """Highest recall among thresholds with precision >= floor (tie: higher cut).

    Returns None if no threshold reaches the floor on this split.
    """
    best_t, best_recall = None, -1.0
    for t in _candidates(scores):
        c = confusion_at(y, scores, float(t))
        if c["tp"] > 0 and c["precision"] >= min_precision:
            if c["recall"] > best_recall or (c["recall"] == best_recall and t > (best_t or 0)):
                best_recall = c["recall"]
                best_t = float(t)
    return None if best_t is None else float(best_t)


def capacity_threshold(scores: np.ndarray, capacity_fraction: float = 0.10) -> float:
    """Score cut that flags roughly `capacity_fraction` of the validation accounts."""
    return float(np.quantile(np.asarray(scores, dtype=float), 1.0 - capacity_fraction))


def select_thresholds(
    y_val: np.ndarray,
    p_val: np.ndarray,
    capacity_fraction: float = 0.10,
    precision_floor: float = 0.95,
) -> dict:
    return {
        "f1": best_f1_threshold(y_val, p_val),
        "precision_floor": precision_floor_threshold(y_val, p_val, precision_floor),
        "capacity": capacity_threshold(p_val, capacity_fraction),
    }


def evaluate_model(
    y: np.ndarray,
    p: np.ndarray,
    thresholds: dict,
    capacity_fraction: float = 0.10,
    precision_floor: float = 0.95,
) -> dict:
    out = {
        "roc_auc": round(roc_auc(y, p), 4),
        "pr_auc": round(pr_auc(y, p), 4),
        "brier": round(brier_score(y, p), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "log_loss": round(log_loss_score(y, p), 4),
        "thresholds": {k: (None if v is None else round(float(v), 6)) for k, v in thresholds.items()},
    }
    for name, t in thresholds.items():
        out[name] = None if t is None else confusion_at(y, p, float(t))
    # explicit capacity block even if precision floor is unreachable
    if thresholds.get("capacity") is not None:
        cap = confusion_at(y, p, float(thresholds["capacity"]))
        out["capacity"]["capacity_fraction_val"] = capacity_fraction
    out["precision_floor_target"] = precision_floor
    return out
