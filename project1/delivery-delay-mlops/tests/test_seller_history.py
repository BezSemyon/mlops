"""Check that seller outcomes become observable only after actual delivery."""

import polars as pl

from delivery_delay.seller_history import (
    build_seller_history_features,
    create_seller_history,
)


def test_seller_history_uses_only_already_delivered_orders():
    events = pl.DataFrame({
        "order_id": ["old", "second"],
        "delivered_dt": ["2018-01-08 12:00:00", "2018-01-10 12:00:00"],
        "target": [1, 0],
    }).with_columns(pl.col("delivered_dt").str.to_datetime()).lazy()
    event_items = pl.DataFrame({
        "order_id": ["old", "old", "second"],
        "seller_id": ["seller-a", "seller-a", "seller-a"],
    }).lazy()
    history = create_seller_history(events, event_items)
    requests = pl.DataFrame({
        "order_id": ["before", "exact", "after", "later"],
        "purchase_dt": [
            "2018-01-07 12:00:00", "2018-01-08 12:00:00",
            "2018-01-09 12:00:00", "2018-02-15 12:00:00",
        ],
    }).with_columns(pl.col("purchase_dt").str.to_datetime()).lazy()
    request_items = pl.DataFrame({
        "order_id": ["before", "exact", "after", "later"],
        "seller_id": ["seller-a"] * 4,
    }).lazy()
    result = {r["order_id"]: r for r in
              build_seller_history_features(requests, request_items, history).collect().to_dicts()}
    assert result["before"]["seller_completed_90d_mean"] == 0
    assert result["exact"]["seller_completed_90d_mean"] == 0
    assert result["before"]["seller_late_rate_all_max"] == 0.05
    assert result["after"]["seller_completed_90d_mean"] == 1
    assert abs(result["after"]["seller_late_rate_90d_max"] - 2 / 21) < 1e-12
    assert result["later"]["seller_completed_90d_mean"] == 2
    assert result["later"]["seller_completed_30d_mean"] == 0
