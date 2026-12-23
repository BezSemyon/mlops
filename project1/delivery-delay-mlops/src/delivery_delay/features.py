"""One shared, lazy Polars feature pipeline for offline training and online inference.

The normalized input schema is documented in README.md. No post-checkout fields
are accepted here. We deliberately omit IDs, status and delivery timestamps.
"""

from __future__ import annotations

import math

import polars as pl

from delivery_delay.seller_history import (
    HISTORY_FEATURES,
    build_seller_history_features,
    empty_seller_history,
)

CAT_FEATURES = ["customer_state", "primary_seller_state", "primary_product_category", "primary_payment_type"]
NUM_FEATURES = [
    "purchase_month", "purchase_weekday", "purchase_hour", "promised_days",
    "n_items", "n_sellers", "n_seller_states", "n_categories",
    "item_price_total", "item_price_mean", "item_price_max", "freight_total",
    "freight_to_price", "weight_total_g", "weight_mean_g", "volume_mean_cm3",
    "missing_weight_share", "different_state_share", "distance_km_mean",
    "distance_km_max", "missing_distance_share", "payment_count", "payment_total",
    "max_installments", "payment_types_count",
    *HISTORY_FEATURES,
]
FEATURES = CAT_FEATURES + NUM_FEATURES


def haversine_expr(customer_lat: str, customer_lon: str, seller_lat: str, seller_lon: str) -> pl.Expr:
    """Great-circle distance (km), returning null if coordinates are missing."""
    lat1 = pl.col(customer_lat) * (math.pi / 180.0)
    lat2 = pl.col(seller_lat) * (math.pi / 180.0)
    dlat = lat2 - lat1
    dlon = (pl.col(seller_lon) - pl.col(customer_lon)) * (math.pi / 180.0)
    a = (dlat / 2).sin().pow(2) + lat1.cos() * lat2.cos() * (dlon / 2).sin().pow(2)
    return 2 * 6371.0088 * a.clip(0.0, 1.0).sqrt().arcsin()


def build_features(
    orders: pl.LazyFrame,
    items: pl.LazyFrame,
    payments: pl.LazyFrame,
    geo: pl.LazyFrame,
    seller_history: pl.LazyFrame | None = None,
) -> pl.LazyFrame:
    """Convert normalized tables to one row per order with a stable feature schema.

    orders: order_id, purchase_at (str), estimated_delivery_date (YYYY-MM-DD),
            customer_state, customer_zip_prefix (Int64).
    items: order_id, seller_id, seller_state, seller_zip_prefix, price,
           freight_value, product_weight_g, product_length_cm,
           product_height_cm, product_width_cm, product_category_name.
    payments: order_id, payment_type, payment_installments, payment_value.
    geo: zip_prefix (Int64), lat (Float64), lon (Float64), unique by prefix.
    """
    customer_geo = geo.rename({
        "zip_prefix": "customer_zip_prefix", "lat": "customer_lat", "lon": "customer_lon",
    })
    seller_geo = geo.rename({
        "zip_prefix": "seller_zip_prefix", "lat": "seller_lat", "lon": "seller_lon",
    })
    order_base = (
        orders
        .with_columns(
            pl.col("purchase_at").str.to_datetime(strict=False).alias("purchase_dt"),
            pl.col("estimated_delivery_date").str.to_date(strict=False).alias("estimated_date"),
        )
        .join(customer_geo, on="customer_zip_prefix", how="left")
    )
    detailed_items = (
        items.join(
            order_base.select("order_id", "customer_state", "customer_lat", "customer_lon"),
            on="order_id", how="inner",
        )
        .join(seller_geo, on="seller_zip_prefix", how="left")
        .with_columns(
            haversine_expr("customer_lat", "customer_lon", "seller_lat", "seller_lon")
            .alias("item_distance_km"),
            (pl.col("product_length_cm") * pl.col("product_height_cm")
             * pl.col("product_width_cm")).alias("item_volume_cm3"),
            (pl.col("seller_state") != pl.col("customer_state"))
            .cast(pl.Float64).alias("different_state"),
        )
    )
    item_agg = detailed_items.group_by("order_id").agg(
        pl.len().alias("n_items"),
        pl.col("seller_id").n_unique().alias("n_sellers"),
        pl.col("seller_state").drop_nulls().n_unique().alias("n_seller_states"),
        pl.col("product_category_name").drop_nulls().n_unique().alias("n_categories"),
        pl.col("price").sum().alias("item_price_total"),
        pl.col("price").mean().alias("item_price_mean"),
        pl.col("price").max().alias("item_price_max"),
        pl.col("freight_value").sum().alias("freight_total"),
        pl.col("product_weight_g").sum().alias("weight_total_g"),
        pl.col("product_weight_g").mean().alias("weight_mean_g"),
        pl.col("item_volume_cm3").mean().alias("volume_mean_cm3"),
        pl.col("product_weight_g").is_null().cast(pl.Float64).mean()
        .alias("missing_weight_share"),
        pl.col("different_state").mean().alias("different_state_share"),
        pl.col("item_distance_km").mean().alias("distance_km_mean"),
        pl.col("item_distance_km").max().alias("distance_km_max"),
        pl.col("item_distance_km").is_null().cast(pl.Float64).mean()
        .alias("missing_distance_share"),
        pl.col("seller_state").drop_nulls().sort().first().alias("primary_seller_state"),
        pl.col("product_category_name").drop_nulls().sort().first()
        .alias("primary_product_category"),
    )
    seller_history = seller_history if seller_history is not None else empty_seller_history()
    history_agg = build_seller_history_features(
        order_base.select("order_id", "purchase_dt"), items, seller_history
    )
    payment_agg = payments.group_by("order_id").agg(
        pl.len().alias("payment_count"),
        pl.col("payment_value").sum().alias("payment_total"),
        pl.col("payment_installments").max().alias("max_installments"),
        pl.col("payment_type").drop_nulls().n_unique().alias("payment_types_count"),
        pl.col("payment_type").drop_nulls().sort().first().alias("primary_payment_type"),
    )
    result = (
        order_base.join(item_agg, on="order_id", how="inner")
        .join(payment_agg, on="order_id", how="left")
        .join(history_agg, on="order_id", how="left")
        .with_columns(
            pl.col("purchase_dt").dt.month().alias("purchase_month"),
            pl.col("purchase_dt").dt.weekday().alias("purchase_weekday"),
            pl.col("purchase_dt").dt.hour().alias("purchase_hour"),
            (pl.col("estimated_date") - pl.col("purchase_dt").dt.date())
            .dt.total_days().alias("promised_days"),
            (pl.col("freight_total") / pl.when(pl.col("item_price_total") > 0)
             .then(pl.col("item_price_total")).otherwise(None)).alias("freight_to_price"),
        )
        .with_columns(
            pl.col("customer_state", "primary_seller_state", "primary_product_category",
                   "primary_payment_type").fill_null("unknown"),
            pl.col("payment_count", "payment_total", "max_installments", "payment_types_count")
            .fill_null(0),
        )
        .select("order_id", "purchase_dt", *FEATURES)
        .with_columns(
            [pl.col(c).cast(pl.String) for c in CAT_FEATURES]
            + [pl.col(c).cast(pl.Float64).fill_null(float("nan")) for c in NUM_FEATURES]
        )
    )
    return result
