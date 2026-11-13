"""FastAPI inference server with fail-fast model loading and shared feature logic."""

from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import polars as pl
from catboost import CatBoostClassifier, Pool
from fastapi import FastAPI, Request
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from delivery_delay import __version__
from delivery_delay.features import CAT_FEATURES, FEATURES, build_features

State = Annotated[str, StringConstraints(pattern=r"^[A-Z]{2}$")]
ZipPrefix = Annotated[int, Field(ge=0, le=99999)]
NonnegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seller_id: str = Field(min_length=1)
    seller_state: State
    seller_zip_prefix: ZipPrefix
    price: NonnegativeFloat
    freight_value: NonnegativeFloat
    product_category_name: str | None = None
    product_weight_g: NonnegativeFloat | None = None
    product_length_cm: NonnegativeFloat | None = None
    product_height_cm: NonnegativeFloat | None = None
    product_width_cm: NonnegativeFloat | None = None


class Payment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payment_type: str = Field(min_length=1)
    payment_installments: int = Field(ge=0, le=100)
    payment_value: NonnegativeFloat


class OrderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    purchase_at: datetime
    estimated_delivery_date: date
    customer_state: State
    customer_zip_prefix: ZipPrefix
    items: list[Item] = Field(min_length=1, max_length=200)
    payments: list[Payment] = Field(default_factory=list, max_length=50)

    @model_validator(mode="after")
    def validate_dates(self):
        # Olist purchase timestamps have no UTC offset. Refuse ambiguous conversions.
        if self.purchase_at.tzinfo is not None:
            raise ValueError("purchase_at must be a naive local timestamp (Olist time convention)")
        if self.estimated_delivery_date < self.purchase_at.date():
            raise ValueError("Estimated delivery date must not precede purchase date")
        return self


class Prediction(BaseModel):
    late_delivery_probability: float
    high_risk: bool
    risk_threshold: float
    model_version: str


class ModelBundle:
    def __init__(self, path: Path):
        metadata_file = path / "metadata.json"
        model_file = path / "model.cbm"
        geo_file = path / "geo_lookup.parquet"
        history_file = path / "seller_history.parquet"
        for file in [metadata_file, model_file, geo_file, history_file]:
            if not file.is_file():
                raise FileNotFoundError(f"Model bundle is incomplete: {file}")
        self.metadata = json.loads(metadata_file.read_text())
        if self.metadata.get("schema_version") != 2:
            raise ValueError("Unsupported model schema version")
        if self.metadata.get("pipeline_version") != __version__:
            raise ValueError("Model and server pipeline versions are incompatible")
        if self.metadata.get("feature_names") != FEATURES or self.metadata.get("categorical_features") != CAT_FEATURES:
            raise ValueError("Model features differ from current application feature schema")
        self.threshold = float(self.metadata["threshold"])
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Invalid decision threshold")
        self.model = CatBoostClassifier()
        self.model.load_model(str(model_file))
        if self.model.feature_names_ != FEATURES:
            raise ValueError("CatBoost feature order mismatch")
        if "geo_sha256" in self.metadata:
            sha = hashlib.sha256(geo_file.read_bytes()).hexdigest()
            if sha != self.metadata["geo_sha256"]:
                raise ValueError("Geo reference checksum mismatch")
        if "seller_history_sha256" in self.metadata:
            sha = hashlib.sha256(history_file.read_bytes()).hexdigest()
            if sha != self.metadata["seller_history_sha256"]:
                raise ValueError("Seller-history checksum mismatch")
        self.geo = pl.scan_parquet(geo_file)
        self.seller_history = pl.scan_parquet(history_file)
        self.version = self.metadata["pipeline_version"] + "-" + self.metadata["dataset_sha256"][:8]

    def predict(self, payload: OrderRequest) -> Prediction:
        id_ = "inference"
        orders = pl.DataFrame([{
            "order_id": id_, "purchase_at": payload.purchase_at.isoformat(sep=" "),
            "estimated_delivery_date": payload.estimated_delivery_date.isoformat(),
            "customer_state": payload.customer_state,
            "customer_zip_prefix": payload.customer_zip_prefix,
        }]).lazy()
        items = pl.from_dicts(
            [{"order_id": id_, **item.model_dump()} for item in payload.items],
            schema_overrides={
                "seller_zip_prefix": pl.Int64, "price": pl.Float64, "freight_value": pl.Float64,
                "product_weight_g": pl.Float64, "product_length_cm": pl.Float64,
                "product_height_cm": pl.Float64, "product_width_cm": pl.Float64,
            },
        ).lazy()
        if payload.payments:
            payments = pl.from_dicts(
                [{"order_id": id_, **payment.model_dump()} for payment in payload.payments]
            ).lazy()
        else:
            payments = pl.DataFrame(schema={
                "order_id": pl.String, "payment_type": pl.String,
                "payment_installments": pl.Int64, "payment_value": pl.Float64,
            }).lazy()
        frame = build_features(orders, items, payments, self.geo, self.seller_history).collect()
        if frame.height != 1:
            raise RuntimeError("Feature preparation did not produce exactly one order")
        probability = float(self.model.predict_proba(Pool(frame.select(FEATURES), cat_features=CAT_FEATURES))[0, 1])
        return Prediction(
            late_delivery_probability=probability,
            high_risk=probability >= self.threshold,
            risk_threshold=self.threshold,
            model_version=self.version,
        )


@lru_cache(maxsize=1)
def load_bundle() -> ModelBundle:
    return ModelBundle(Path(os.getenv("MODEL_DIR", "artifacts/model")))


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()  # Startup fails if the model is absent or incompatible.
    yield


app = FastAPI(title="Olist Delivery Delay Risk API", version="1.0.0", lifespan=lifespan)
PREDICTIONS = Counter(
    "delivery_predictions_total", "Successful scored orders", ["high_risk"]
)
PREDICTION_LATENCY = Histogram(
    "delivery_prediction_seconds", "Time to compute one order's prediction"
)


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "model_version": request.app.state.bundle.version}


@app.get("/live")
def live():
    return {"status": "alive"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=Prediction)
def predict(order: OrderRequest, request: Request):
    start = time.perf_counter()
    try:
        result = request.app.state.bundle.predict(order)
        PREDICTIONS.labels(high_risk=str(result.high_risk).lower()).inc()
        return result
    finally:
        PREDICTION_LATENCY.observe(time.perf_counter() - start)
