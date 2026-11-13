"""Tests for feature aggregation, unavailable geolocations and leakage prevention."""

import math

import polars as pl

from delivery_delay.features import CAT_FEATURES, FEATURES, build_features


def _tables():
    orders = pl.DataFrame([
        {"order_id": "a", "purchase_at": "2018-02-01 10:00:00",
         "estimated_delivery_date": "2018-02-11", "customer_state": "SP",
         "customer_zip_prefix": 13010},
        {"order_id": "b", "purchase_at": "2018-02-02 12:00:00",
         "estimated_delivery_date": "2018-02-20", "customer_state": "RJ",
         "customer_zip_prefix": 99999},
    ]).lazy()
    items = pl.DataFrame([
        {"order_id": "a", "seller_id": "s1", "seller_state": "SP",
         "seller_zip_prefix": 13010, "price": 100.0, "freight_value": 10.0,
         "product_weight_g": 500., "product_length_cm": 10.,
         "product_height_cm": 5., "product_width_cm": 10.,
         "product_category_name": "A"},
        {"order_id": "a", "seller_id": "s2", "seller_state": "RJ",
         "seller_zip_prefix": 20040, "price": 50.0, "freight_value": 5.0,
         "product_weight_g": None, "product_length_cm": None,
         "product_height_cm": None, "product_width_cm": None,
         "product_category_name": None},
        {"order_id": "b", "seller_id": "s2", "seller_state": "RJ",
         "seller_zip_prefix": 20040, "price": 25.0, "freight_value": 3.0,
         "product_weight_g": 100., "product_length_cm": 1.,
         "product_height_cm": 1., "product_width_cm": 1.,
         "product_category_name": "B"},
    ]).lazy()
    payments = pl.DataFrame([
        {"order_id": "a", "payment_type": "credit_card", "payment_value": 150.0,
         "payment_installments": 2},
        {"order_id": "a", "payment_type": "voucher", "payment_value": 15.0,
         "payment_installments": 1},
    ]).lazy()
    geo = pl.DataFrame([
        {"zip_prefix": 13010, "lat": -23.0, "lon": -46.0},
        {"zip_prefix": 20040, "lat": -22.9, "lon": -43.2},
    ]).lazy()
    return orders, items, payments, geo


def test_aggregates_orders_without_multiplying_rows():
    frame = build_features(*_tables()).collect().sort("order_id")
    assert frame.height == 2
    assert frame.columns == ["order_id", "purchase_dt", *FEATURES]
    assert all(frame.schema[c] == pl.String for c in CAT_FEATURES)
    a, b = frame.to_dicts()
    assert a["n_items"] == 2
    assert a["n_sellers"] == 2
    assert a["item_price_total"] == 150.0
    assert a["freight_total"] == 15.0
    assert a["missing_weight_share"] == 0.5
    assert a["different_state_share"] == 0.5
    assert a["promised_days"] == 10
    assert a["payment_count"] == 2
    assert a["payment_total"] == 165.0
    assert a["distance_km_mean"] > 50.0
    assert math.isnan(b["distance_km_mean"])
    assert b["missing_distance_share"] == 1.0
    assert b["payment_count"] == 0
    assert b["primary_payment_type"] == "unknown"
    assert not any("delivered" in col or "status" in col for col in frame.columns)
