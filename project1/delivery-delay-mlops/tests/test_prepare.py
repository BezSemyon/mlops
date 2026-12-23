"""End-to-end Olist-style CSV preparation and same-calendar-day labeling."""

import csv

import polars as pl

from delivery_delay.prepare import prepare


def _write_csv(root, filename, rows):
    with (root / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_same_day_delivery_is_on_time_and_canceled_is_excluded(tmp_path):
    raw = tmp_path / "raw"
    out = tmp_path / "processed"
    raw.mkdir()
    _write_csv(raw, "olist_orders_dataset.csv", [
        {"order_id": "a", "customer_id": "c", "order_status": "delivered",
         "order_purchase_timestamp": "2018-01-01 10:00:00",
         "order_delivered_customer_date": "2018-01-05 21:34:00",
         "order_estimated_delivery_date": "2018-01-05 00:00:00"},
        {"order_id": "b", "customer_id": "c", "order_status": "delivered",
         "order_purchase_timestamp": "2018-01-02 11:00:00",
         "order_delivered_customer_date": "2018-01-06 01:00:00",
         "order_estimated_delivery_date": "2018-01-05 00:00:00"},
        {"order_id": "c", "customer_id": "c", "order_status": "canceled",
         "order_purchase_timestamp": "2018-01-03 11:00:00",
         "order_delivered_customer_date": "",
         "order_estimated_delivery_date": "2018-01-05 00:00:00"},
    ])
    _write_csv(raw, "olist_customers_dataset.csv", [
        {"customer_id": "c", "customer_zip_code_prefix": "13010", "customer_state": "SP"}
    ])
    _write_csv(raw, "olist_products_dataset.csv", [
        {"product_id": "p", "product_category_name": "books", "product_weight_g": "200",
         "product_length_cm": "20", "product_height_cm": "5", "product_width_cm": "10"}
    ])
    _write_csv(raw, "olist_sellers_dataset.csv", [
        {"seller_id": "s", "seller_state": "SP", "seller_zip_code_prefix": "13010"}
    ])
    _write_csv(raw, "olist_order_items_dataset.csv", [
        {"order_id": oid, "product_id": "p", "seller_id": "s", "price": "90",
         "freight_value": "10"} for oid in ["a", "b", "c"]
    ])
    _write_csv(raw, "olist_order_payments_dataset.csv", [
        {"order_id": oid, "payment_type": "credit_card", "payment_installments": "2",
         "payment_value": "100"} for oid in ["a", "b", "c"]
    ])
    _write_csv(raw, "olist_geolocation_dataset.csv", [
        {"geolocation_zip_code_prefix": "13010", "geolocation_lat": "-23.0",
         "geolocation_lng": "-46.0"},
        {"geolocation_zip_code_prefix": "13010", "geolocation_lat": "-23.1",
         "geolocation_lng": "-46.1"},
    ])
    prepare(raw, out)
    result = pl.read_parquet(out / "orders_features.parquet")
    assert result.height == 2
    assert dict(zip(result["order_id"], result["target"], strict=True)) == {"a": 0, "b": 1}
    assert pl.read_parquet(out / "geo_lookup.parquet").height == 1
    assert pl.read_parquet(out / "seller_history.parquet").height == 2
    assert "seller_late_rate_90d_max" in result.columns
