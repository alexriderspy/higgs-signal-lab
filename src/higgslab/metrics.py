"""Weighted physics yields and approximate median significance (AMS)."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)


def ams(signal: float, background: float, regularizer: float = 10.0) -> float:
    if signal < 0 or background < 0 or regularizer <= 0:
        raise ValueError("Yields must be nonnegative; regularizer must be positive.")
    denominator = background + regularizer
    return float(
        np.sqrt(max(0, 2 * ((signal + denominator) * np.log1p(signal / denominator) - signal)))
    )


def yields(y, scores, weights, threshold):
    y, scores, weights = np.asarray(y), np.asarray(scores), np.asarray(weights)
    selected = scores >= threshold
    return float(weights[selected & (y == 1)].sum()), float(weights[selected & (y == 0)].sum())


def evaluate(y, scores, weights, threshold):
    y, scores, weights = np.asarray(y), np.asarray(scores), np.asarray(weights)
    pred = scores >= threshold
    s, b = yields(y, scores, weights, threshold)
    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "signal_yield": s,
        "background_yield": b,
        "ams": ams(s, b),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    }


def threshold_curve(y, scores, weights):
    return [
        {"threshold": float(t), "signal_yield": s, "background_yield": b, "ams": ams(s, b)}
        for t in np.linspace(0.01, 0.99, 99)
        for s, b in [yields(y, scores, weights, t)]
    ]
