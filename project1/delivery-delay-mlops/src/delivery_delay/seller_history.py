"""Past-only seller outcomes, shared between Polars offline and online pipelines.

All as-of joins are STRICTLY earlier than purchase time. Prior completed orders
may belong to any temporal split, exactly as in an online replay where outcomes
are added to the history only after their actual delivery event.
"""

from __future__ import annotations

import polars as pl

HISTORY_FEATURES = [
    "seller_completed_90d_mean",
    "seller_late_rate_90d_max",
    "seller_late_rate_90d_mean",
    "seller_completed_30d_mean",
    "seller_late_rate_30d_max",
    "seller_late_rate_all_max",
    "seller_unknown_share",
]


def create_seller_history(
    delivered_orders: pl.LazyFrame, items: pl.LazyFrame
) -> pl.LazyFrame:
    """Create cumulative event table from one outcome per (order, seller).

    delivered_orders must have order_id, delivered_dt, target. Never use
    estimated delivery dates or purchase timestamps as event timestamps.
    """
    events = (
        items.select("order_id", "seller_id").unique()
        .filter(pl.col("seller_id").is_not_null())
        .join(delivered_orders.select("order_id", "delivered_dt", "target"), on="order_id")
        .filter(pl.col("delivered_dt").is_not_null())
        .group_by("seller_id", "delivered_dt")
        .agg(
            pl.len().alias("n_at_event"),
            pl.col("target").cast(pl.Int64).sum().alias("late_at_event"),
        )
        .sort("seller_id", "delivered_dt")
        .with_columns(
            pl.col("n_at_event").cum_sum().over("seller_id").alias("completed_total"),
            pl.col("late_at_event").cum_sum().over("seller_id").alias("late_total"),
        )
        .select("seller_id", "delivered_dt", "completed_total", "late_total")
    )
    return events


def empty_seller_history() -> pl.LazyFrame:
    return pl.DataFrame(schema={
        "seller_id": pl.String,
        "delivered_dt": pl.Datetime("us"),
        "completed_total": pl.UInt32,
        "late_total": pl.Int64,
    }).lazy()


def _asof_counts(
    queries: pl.LazyFrame, history: pl.LazyFrame, days_ago: int, suffix: str
) -> pl.LazyFrame:
    """Cumulative counts from completions strictly before t-days_ago."""
    cut = pl.col("purchase_dt") - pl.duration(days=days_ago)
    lookup = queries.with_columns(cut.alias("lookup_dt")).sort("lookup_dt")
    result = lookup.join_asof(
        history.sort("delivered_dt"),
        left_on="lookup_dt",
        right_on="delivered_dt",
        by="seller_id",
        strategy="backward",
        allow_exact_matches=False,
    )
    return result.select(
        "order_id", "seller_id",
        pl.col("completed_total").fill_null(0).alias(f"completed_{suffix}"),
        pl.col("late_total").fill_null(0).alias(f"late_{suffix}"),
    )


def build_seller_history_features(
    orders: pl.LazyFrame, items: pl.LazyFrame, history: pl.LazyFrame,
) -> pl.LazyFrame:
    """Order-level past-only features; each distinct seller counted once/order."""
    queries = (
        items.select("order_id", "seller_id").unique()
        .filter(pl.col("seller_id").is_not_null())
        .join(orders.select("order_id", "purchase_dt"), on="order_id", how="inner")
    )
    now = _asof_counts(queries, history, 0, "now")
    before30 = _asof_counts(queries, history, 30, "before30")
    before90 = _asof_counts(queries, history, 90, "before90")
    # Beta(1, 19) is a fixed, non-learned smoothing prior (mean 5%),
    # so there is no global prevalence leakage from the validation/test split.
    seller_features = (
        now.join(before30, on=["order_id", "seller_id"], how="inner")
        .join(before90, on=["order_id", "seller_id"], how="inner")
        .with_columns(
            (pl.col("completed_now") - pl.col("completed_before30")).alias("n30"),
            (pl.col("late_now") - pl.col("late_before30")).alias("late30"),
            (pl.col("completed_now") - pl.col("completed_before90")).alias("n90"),
            (pl.col("late_now") - pl.col("late_before90")).alias("late90"),
        )
        .with_columns(
            ((pl.col("late30") + 1.0) / (pl.col("n30") + 20.0)).alias("rate30"),
            ((pl.col("late90") + 1.0) / (pl.col("n90") + 20.0)).alias("rate90"),
            ((pl.col("late_now") + 1.0) / (pl.col("completed_now") + 20.0))
            .alias("rate_all"),
        )
        .group_by("order_id")
        .agg(
            pl.col("n90").mean().alias("seller_completed_90d_mean"),
            pl.col("rate90").max().alias("seller_late_rate_90d_max"),
            pl.col("rate90").mean().alias("seller_late_rate_90d_mean"),
            pl.col("n30").mean().alias("seller_completed_30d_mean"),
            pl.col("rate30").max().alias("seller_late_rate_30d_max"),
            pl.col("rate_all").max().alias("seller_late_rate_all_max"),
            (pl.col("completed_now") == 0).cast(pl.Float64).mean().alias("seller_unknown_share"),
        )
    )
    return seller_features
