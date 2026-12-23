"""Real CatBoost model + saved bundle + FastAPI HTTP tests (no mocks)."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from fastapi.testclient import TestClient

from delivery_delay import __version__
from delivery_delay.api import app, load_bundle
from delivery_delay.features import CAT_FEATURES, FEATURES, NUM_FEATURES
from delivery_delay.seller_history import empty_seller_history


def test_api_loads_saved_catboost_and_validates_requests(tmp_path, monkeypatch):
    # Small but real fitted model with the same feature names and types.
    rows = []
    for i in range(24):
        row = {name: float(i + 1) for name in NUM_FEATURES}
        row.update({name: "SP" for name in CAT_FEATURES})
        rows.append(row)
    train = pl.DataFrame(rows).select(FEATURES)
    model = CatBoostClassifier(
        iterations=10, depth=2, loss_function="Logloss", allow_writing_files=False, verbose=False
    )
    model.fit(Pool(train, label=np.array([i % 2 for i in range(24)]), cat_features=CAT_FEATURES))
    model.save_model(str(tmp_path / "model.cbm"))
    pl.DataFrame([
        {"zip_prefix": 13010, "lat": -23.0, "lon": -46.0},
        {"zip_prefix": 20040, "lat": -22.9, "lon": -43.2},
    ]).write_parquet(tmp_path / "geo_lookup.parquet")
    empty_seller_history().collect().write_parquet(tmp_path / "seller_history.parquet")
    (tmp_path / "metadata.json").write_text(json.dumps({
        "schema_version": 2, "pipeline_version": __version__,
        "dataset_sha256": "f" * 64, "threshold": 0.5,
        "feature_names": FEATURES, "categorical_features": CAT_FEATURES,
    }))
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    load_bundle.cache_clear()
    payload = json.loads((Path(__file__).parents[1] / "examples/request.json").read_text())
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, response.text
        body = response.json()
        assert 0.0 <= body["late_delivery_probability"] <= 1.0
        assert isinstance(body["high_risk"], bool)
        invalid = dict(payload)
        invalid["order_delivered_customer_date"] = "2018-04-20"  # future-event leakage
        assert client.post("/predict", json=invalid).status_code == 422
        bad_date = dict(payload)
        bad_date["estimated_delivery_date"] = "2018-03-01"
        assert client.post("/predict", json=bad_date).status_code == 422
    load_bundle.cache_clear()
