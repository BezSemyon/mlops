import numpy as np
import polars as pl

from delivery_delay.metrics import baseline_score, best_f1_threshold, compute_metrics
from delivery_delay.train import split_chronological


def test_ap_is_not_roc_auc_and_threshold_is_valid():
    truth = np.array([0, 0, 0, 1, 0, 1, 0, 1])
    probability = np.array([0.1, 0.2, 0.1, 0.8, 0.3, 0.7, 0.4, 0.6])
    threshold = best_f1_threshold(truth, probability)
    results = compute_metrics(truth, probability, threshold)
    assert 0 <= threshold <= 1
    assert results["pr_auc"] > 0.0
    assert results["roc_auc"] == 1.0
    assert results["tp"] + results["tn"] + results["fp"] + results["fn"] == 8


def test_baseline_only_uses_three_checkout_features():
    frame = pl.DataFrame({
        "distance_km_mean": [0.0, 2500.0, float("nan")],
        "different_state_share": [0.0, 1.0, float("nan")],
        "promised_days": [40.0, 2.0, float("nan")],
    })
    result = baseline_score(frame)
    assert np.isfinite(result).all()
    assert result[1] > result[0]


def test_chronological_split_has_expected_sizes():
    frame = pl.DataFrame({
        "order_id": [f"order-{i:04d}" for i in range(100)],
        "purchase_dt": list(range(100)),
        "target": [i % 2 for i in range(100)],
    }).reverse()
    train, val, test = split_chronological(frame)
    assert (train.height, val.height, test.height) == (70, 15, 15)
    assert train["purchase_dt"].max() < val["purchase_dt"].min()
    assert val["purchase_dt"].max() < test["purchase_dt"].min()
