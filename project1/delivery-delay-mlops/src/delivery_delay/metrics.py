"""Metric definitions and selection of a decision threshold on validation only."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_f1_threshold(y_true: np.ndarray, probability: np.ndarray) -> float:
    """Find validation-only threshold; ties resolve deterministically to the lowest."""
    precision, recall, thresholds = precision_recall_curve(y_true, probability)
    if len(thresholds) == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    return float(thresholds[int(np.argmax(f1))])


def compute_metrics(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if np.unique(y_true).size != 2:
        raise ValueError("Evaluation split needs both negative and positive examples")
    predictions = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        # average_precision_score is sklearn AP (step-weighted), not trapezoidal AUPRC.
        "pr_auc": float(average_precision_score(y_true, probability)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "brier": float(brier_score_loss(y_true, probability)),
        "late_prevalence": float(np.mean(y_true)),
        "predicted_positive_share": float(np.mean(predictions)),
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def baseline_score(features) -> np.ndarray:
    """Fixed checkout-time heuristic; intentionally has no fitted parameters."""
    distance = features["distance_km_mean"].fill_nan(800.0).to_numpy()
    mismatch = features["different_state_share"].fill_nan(0.5).to_numpy()
    window = features["promised_days"].fill_nan(14.0).to_numpy()
    logit = -2.6 + 0.00035 * distance + 0.9 * mismatch - 0.06 * window
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -30, 30)))
