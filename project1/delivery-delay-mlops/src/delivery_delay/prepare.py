"""Create leakage-free order-level features and geographical reference data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from delivery_delay.features import FEATURES, build_features
from delivery_delay.seller_history import create_seller_history

REQUIRED = [
    "olist_orders_dataset.csv", "olist_customers_dataset.csv",
    "olist_order_items_dataset.csv", "olist_products_dataset.csv",
    "olist_sellers_dataset.csv", "olist_order_payments_dataset.csv",
    "olist_geolocation_dataset.csv",
]


def scan(path: Path, columns: list[str] | None = None) -> pl.LazyFrame:
    lazy = pl.scan_csv(path, infer_schema_length=0, null_values=[""])
    return lazy.select(columns) if columns else lazy


def create_geo(raw: Path) -> pl.LazyFrame:
    # Zip-prefix centroids: the source contains many geolocation rows per prefix.
    # Median rather than mean reduces sensitivity to noisy individual coordinates.
    return (
        scan(raw / "olist_geolocation_dataset.csv")
        .select(
            pl.col("geolocation_zip_code_prefix").cast(pl.Int64, strict=False).alias("zip_prefix"),
            pl.col("geolocation_lat").cast(pl.Float64, strict=False).alias("lat"),
            pl.col("geolocation_lng").cast(pl.Float64, strict=False).alias("lon"),
        )
        .filter(pl.col("lat").is_between(-34, 6) & pl.col("lon").is_between(-74, -30))
        .group_by("zip_prefix")
        .agg(pl.col("lat").median(), pl.col("lon").median())
    )


def prepare(raw_dir: Path, output_dir: Path) -> None:
    missing = [name for name in REQUIRED if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Olist CSV files in {raw_dir}: {missing}")
    output_dir.mkdir(parents=True, exist_ok=True)

    geo_path = output_dir / "geo_lookup.parquet"
    create_geo(raw_dir).sink_parquet(geo_path, compression="zstd")
    geo = pl.scan_parquet(geo_path)

    orders = scan(raw_dir / "olist_orders_dataset.csv", [
        "order_id", "customer_id", "order_status", "order_purchase_timestamp",
        "order_delivered_customer_date", "order_estimated_delivery_date",
    ])
    customers = scan(raw_dir / "olist_customers_dataset.csv", [
        "customer_id", "customer_zip_code_prefix", "customer_state",
    ]).select(
        "customer_id", "customer_state",
        pl.col("customer_zip_code_prefix").cast(pl.Int64, strict=False).alias("customer_zip_prefix"),
    )
    # Ground truth is only defined for observed deliveries; canceled, shipped and
    # missing-outcome orders are NOT treated as negatives.
    eligible = (
        orders.filter(
            (pl.col("order_status") == "delivered")
            & pl.col("order_delivered_customer_date").is_not_null()
            & pl.col("order_estimated_delivery_date").is_not_null()
            & pl.col("order_purchase_timestamp").is_not_null()
        )
        .join(customers, on="customer_id", how="inner")
        .with_columns(
            pl.col("order_delivered_customer_date")
            .str.to_datetime(strict=False).alias("delivered_dt"),
            pl.col("order_delivered_customer_date")
            .str.to_datetime(strict=False).dt.date().alias("actual_date"),
            pl.col("order_estimated_delivery_date")
            .str.slice(0, 10).str.to_date(strict=False).alias("expected_date"),
            pl.col("order_purchase_timestamp")
            .alias("purchase_at"),
            pl.col("order_estimated_delivery_date").str.slice(0, 10)
            .alias("estimated_delivery_date"),
        )
        .filter(pl.col("actual_date").is_not_null() & pl.col("expected_date").is_not_null())
        .with_columns((pl.col("actual_date") > pl.col("expected_date")).cast(pl.Int8).alias("target"))
    )

    products = scan(raw_dir / "olist_products_dataset.csv", [
        "product_id", "product_category_name", "product_weight_g", "product_length_cm",
        "product_height_cm", "product_width_cm",
    ]).select(
        "product_id", "product_category_name",
        *[pl.col(c).cast(pl.Float64, strict=False) for c in [
            "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm",
        ]],
    )
    sellers = scan(raw_dir / "olist_sellers_dataset.csv", [
        "seller_id", "seller_state", "seller_zip_code_prefix",
    ]).select(
        "seller_id", "seller_state",
        pl.col("seller_zip_code_prefix").cast(pl.Int64, strict=False).alias("seller_zip_prefix"),
    )
    items = (
        scan(raw_dir / "olist_order_items_dataset.csv", [
            "order_id", "product_id", "seller_id", "price", "freight_value",
        ])
        .with_columns(pl.col("price", "freight_value").cast(pl.Float64, strict=False))
        .join(products, on="product_id", how="left")
        .join(sellers, on="seller_id", how="left")
    )
    payments = scan(raw_dir / "olist_order_payments_dataset.csv", [
        "order_id", "payment_type", "payment_installments", "payment_value",
    ]).with_columns(
        pl.col("payment_installments").cast(pl.Int64, strict=False),
        pl.col("payment_value").cast(pl.Float64, strict=False),
    )

    normalized_orders = eligible.select(
        "order_id", "customer_state", "customer_zip_prefix", "purchase_at", "estimated_delivery_date",
    )
    history_path = output_dir / "seller_history.parquet"
    create_seller_history(
        eligible.select("order_id", "delivered_dt", "target"), items
    ).collect().write_parquet(history_path, compression="zstd")
    feature_table = build_features(
        normalized_orders, items, payments, geo, pl.scan_parquet(history_path)
    )
    final_table = (
        feature_table.join(eligible.select("order_id", "target"), on="order_id", how="inner")
        .filter(pl.col("purchase_dt").is_not_null())
        .select("order_id", "purchase_dt", "target", *FEATURES)
        .sort("purchase_dt", "order_id")
    )
    output_file = output_dir / "orders_features.parquet"
    final_table.collect().write_parquet(output_file, compression="zstd")

    # Tiny, non-personal summary. No raw user identifiers in experiment metadata.
    summary = (
        pl.scan_parquet(output_file)
        .select(pl.len().alias("orders"), pl.col("target").mean().alias("late_fraction"))
        .collect().to_dicts()[0]
    )
    (output_dir / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Prepared {summary['orders']} delivered orders. Late fraction: {summary['late_fraction']:.3%}")
    print(f"Artifacts: {output_file}, {geo_path}, {history_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    prepare(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
