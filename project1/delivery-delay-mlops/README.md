# Delivery delay prediction — end-to-end MLOps project

**Author:** Semyon Bezieiazychnyy  
**Problem:** predict at checkout whether a delivered Olist order arrives *after* the promised calendar date.  
**Dataset:** [Brazilian E-Commerce Public Dataset by Olist (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce).

This is a runnable Python package, not a notebook. It implements reproducible ingestion, offline/online feature parity, a fixed heuristic baseline, CatBoost + Optuna, MLflow experiments, a one-time chronological test evaluation, a saved deployment bundle, FastAPI + Pydantic, Docker, Prometheus, and automated tests.

## 1. Architecture

```text
Olist CSVs (not committed)
     |
     v
Polars lazy scans --> cleaned zipcode-centroid geo lookup (Parquet)
     |
     +--> orders + customers (purchase time, promise; future delivery date LABEL ONLY)
     +--> items + products + sellers (order-level aggregation)
     +--> checkout payments (order-level aggregation)
     |
     v
Polars shared build_features() --> one row/order, Parquet dataset
     |
     v
chronological train 70% | validation 15% | test 15%
     |                     |                |
fixed heuristic     Optuna/CatBoost      final evaluation (once)
     |                     |
     +-------- MLflow tracking/logs ------+
                           |
                     model.cbm + metadata.json + geo_lookup.parquet
                           |
                    FastAPI /predict (same Polars build_features)
                           |
                  Docker /health /live /metrics --> Prometheus
```

**Only one observation per order** is used for training. Item and payment tables are grouped by `order_id` independently, avoiding multiplicative join errors. Geolocation is reduced from ~1 million rows to unique zip-prefix medians before joining.

## 2. Set up locally

Requirements: Python **3.11 or 3.12**, pip, and optionally Docker and Kaggle CLI. Commands below run from the repository root. Linux/macOS are shown; on Windows use PowerShell equivalents and activate `.venv\\Scripts\\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

Download the source CSVs, using *one* of:

```bash
python -m pip install kaggle
# Authenticate through the Kaggle CLI, e.g. ~/.kaggle/kaggle.json
make download
```

or download from [Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), unzip, and place **all nine** CSVs directly into `data/raw/`. The code reads only the seven tables it needs: orders, customers, order_items, products, sellers, order_payments and geolocation. Reviews and translation tables are intentionally not used. **No data or credentials are distributed in this repository.**

### Prepare the dataset

```bash
make prepare
# equivalent:
# delivery-prepare --raw-dir data/raw --output-dir data/processed
```

Produces:

- `data/processed/orders_features.parquet` — one row per labeled order, feature columns and `target`.
- `data/processed/geo_lookup.parquet` — deterministic, globally available zip-prefix median centroids.
- `data/processed/data_summary.json` — row count and positive-class prevalence.

The inputs are scanned **lazily** with Polars. The feature table is materialized once to Parquet; training can then read Parquet without repeating joins. Missing numeric feature values are passed as `NaN`, categorical missing values become `"unknown"`.

### Start MLflow and train

In terminal A (optional, for the web UI):

```bash
make tracking
# UI: http://127.0.0.1:5000
```

In terminal B:

```bash
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
make train
# or fewer trials for a smoke run:
# delivery-train --n-trials 2 --seed 42 --threads 4
```

Without the MLflow server or `MLFLOW_TRACKING_URI`, MLflow records runs locally under `./mlruns/`; you can inspect them with `mlflow ui --backend-store-uri ./mlruns` (or start the tracking server with a persistent backend). MLflow includes trial parameters and metrics, the rule-based baseline, best model, per-feature importance, source code commit (when a Git checkout is available), exact dataset SHA-256, split sizes and deployment files.

Optuna uses `artifacts/optuna.db`, an SQLite study named using the dataset SHA-256 and seed. Studies can resume with `--n-trials N` *additional* trials; change/delete the DB to start a fresh search with new search-space definitions. Both the best trial and final model are trained on training data, with validation-only early stopping and threshold selection. The test partition is never used for model selection.

**Outputs in `artifacts/model/`:**

| Artifact | Purpose |
|---|---|
| `model.cbm` | CatBoost binary classifier |
| `metadata.json` | Model/version metadata, selected threshold, feature order, parameters, metrics, temporal ranges, dataset fingerprint |
| `geo_lookup.parquet` | Same zip-prefix lookup used in training |
| `feature_importance.csv` | CatBoost feature importances |

### Serve the model

```bash
make serve
# or: uvicorn delivery_delay.api:app --host 127.0.0.1 --port 8000
```

Useful endpoints: [Swagger documentation](http://127.0.0.1:8000/docs), [health](http://127.0.0.1:8000/health), [liveness](http://127.0.0.1:8000/live), and [Prometheus metrics](http://127.0.0.1:8000/metrics).

```bash
curl -X POST http://127.0.0.1:8000/predict \
     -H 'Content-Type: application/json' \
     --data-binary @examples/request.json
```

Response shape (actual numbers are determined by your trained model):

```json
{
  "late_delivery_probability": 0.38,
  "high_risk": false,
  "risk_threshold": 0.47,
  "model_version": "0.1.0-aaaaaaaa"
}
```

`high_risk` is `probability >= validation_selected_threshold`; it does **not** always use 0.5. Requests with unknown coordinates still work: distance features are missing, and CatBoost handles them. Unknown categories also work. Requests without any item, with a negative price, malformed state, invalid date, or unexpected future-event fields receive HTTP 422. Missing/incompatible bundle causes startup to fail immediately rather than serving random guesses.

### Docker

Train once on your host before starting the API, then:

```bash
docker compose up --build -d api
curl http://127.0.0.1:8000/health
```

The container runs as an unprivileged user. It uses a **read-only bind mount** of `artifacts/model/`; the raw CSVs and training tools are not part of the inference image. To run the optional monitoring stack:

```bash
docker compose --profile monitoring up --build -d
# Prometheus: http://127.0.0.1:9090
```

The optional containerized MLflow server can be started using `docker compose --profile tracking up -d mlflow`. On your training host set `MLFLOW_TRACKING_URI=http://127.0.0.1:5000`. The REST and monitoring ports are bound to loopback for local development only. Real deployment requires authentication, TLS, rate limits and network access controls at an ingress or gateway.

### Tests / CI

```bash
make lint
make test
```

GitHub Actions (`.github/workflows/ci.yml`) runs lint, syntax compilation and pytest on Python 3.12. Tests cover one-row-per-order aggregation, missing coordinates/payments, naive baseline, chronological fractions, target-date equality, exclusion of canceled orders, loading a real saved CatBoost model, and HTTP validation. The CI does **not** require Kaggle credentials or download the real dataset.

## 3. Label, timestamp policy, and leakage

### Target definition

For delivered orders with known actual and estimated delivery timestamps:

```
late = 1 if date(order_delivered_customer_date) > date(order_estimated_delivery_date) else 0
```

We compare **calendar dates**, not raw timestamps: delivery at 18:00 on the promised day is on time even when the Olist estimated timestamp was stored as `00:00:00`.

### Available at prediction time

The service runs at **checkout** after the payment method/value and purchased items are selected and the estimated delivery date is shown. Inputs: purchase timestamp, promise date, customer state/ZIP prefix, per-item seller state/ZIP prefix, purchase price, freight, static product attributes/category and checkout payment method/value/installments. Geographical coordinates are computed from a static ZIP-prefix reference, not from post-order events. Multiple payments and multiple sellers are aggregated.

**Important assumption:** Olist payment records are treated as a proxy for payment facts *already known at checkout*. The CSV has no individual payment-event timestamp, so this assumption cannot be audited from the data. In a production system, fetch payment features from the checkout event; if payment details are only available after placing an order, remove those features and retrain. Similarly product catalog attributes and seller location must be point-in-time accurate in real production, whereas the historical Olist catalog is only a snapshot.

### Explicitly excluded

- `order_approved_at` and all carrier/customer delivery-event timestamps (post-checkout).
- `order_status` as a predictor (known only after state transitions).
- Review contents, review dates and review scores (post-delivery).
- Order/customer/seller/product IDs as direct model features (IDs may be used **only** to join/count entities).
- Aggregated seller historical delivery performance that could accidentally include future outcomes.

`order_delivered_customer_date` and `order_status` are read **only** to define eligibility/ground truth, never forwarded to `build_features()`.

### Observability and selection bias

Orders without an observed delivery are **not negatives** and are excluded. Reported metrics therefore characterize **orders that were ultimately delivered**, not all checkout orders. Late but still in-transit, canceled, or never-delivered orders are not modeled; an online system should eventually use censoring-aware or multi-outcome labels. Historical eligibility can also introduce label-maturity bias near the end of data; a fully simulated production backtest needs explicit per-split as-of cutoffs and delayed-label waiting periods. These limitations are *not solved* by selecting `order_status == 'delivered'`.

The experiment intentionally avoids fitting any target-derived feature encoders, preventing validation/test statistics leaking into training. No stratification or shuffling is used; random seeds control the learner and Optuna, **not** the chronological split.

## 4. Features and models

Model features are defined in `src/delivery_delay/features.py`:

- **Time and promise:** purchase month/weekday/hour; number of calendar days promised.
- **Order and products:** item and seller/category counts, price totals/mean/max, freight and freight/price, package weight and volume with missingness indicator.
- **Geography:** customer state, deterministic representative seller state, inter-state fraction, mean/max great-circle seller–customer distance and missing-coordinate fraction.
- **Payments:** payment count/total, max installments, unique types and representative type.

The **baseline** is a fixed, rule-based sigmoid of distance, inter-state fraction and promised window. It learns no parameters; its **decision threshold is selected using validation data**. The main model is CatBoost with `Logloss`, early stopping using `PRAUC:type=Classic`, and hyperparameter selection by `sklearn.metrics.average_precision_score` on validation. CatBoost's internal PRAUC and scikit-learn's *average precision* are not mathematically identical, so the *official primary project metric* is scikit-learn AP, consistently reported as `pr_auc`.

Metrics: PR-AUC (AP), ROC-AUC, precision, recall, F1, Brier score, prevalence and confusion counts. Precision, recall, F1 are computed with a validation-optimized threshold, fixed for test. Alongside the requested goals (test AP ≥ **0.20**, test ROC-AUC ≥ **0.75**), the training script prints `goals_met`; **these are targets, not guaranteed performance**. The actual values require running on the data.

The training / validation / test boundaries are chronological by `order_purchase_timestamp`: **70% / 15% / 15%**. The test is scored once in the *final* evaluation. As with any single holdout, results can vary with market seasonality, delays and the late-delivery base rate; multi-window rolling backtests are the natural extension.

## 5. Production improvements beyond course scope

This repository is suitable for a reproducible course project, not yet a production-ready logistics risk service. Before production: build truly point-in-time feature tables; add a label-maturity/backtest embargo; manage retraining and model approval in CI/CD; monitor data drift (state/distance/promise/payment distributions) and delayed-label PR-AUC/calibration; define SLAs and rollback; add request/response sampling without customer PII; apply ingress auth, TLS, input size limits, and read-only runtime credentials. The Prometheus endpoint currently exports **operational** metrics (successful predictions and latency) but not delayed-label quality or drift.

## 6. Code map

| Path | Responsibility |
|---|---|
| `src/delivery_delay/prepare.py` | Lazy Olist ingest, point labels, median zip centroids, Parquet |
| `src/delivery_delay/features.py` | Shared train/inference feature expressions |
| `src/delivery_delay/metrics.py` | AP/ROC/threshold/baseline and diagnostics |
| `src/delivery_delay/train.py` | Chronological split, Optuna + MLflow, export bundle |
| `src/delivery_delay/api.py` | Pydantic API, bundle validation, health and metrics |
| `tests/` | Unit / small end-to-end tests without Olist data |
| `Dockerfile`, `compose.yaml` | Non-root serving and optional tracking/monitoring |
| `.github/workflows/ci.yml` | Automated lint and test pipeline |

### Primary documentation

- [Polars lazy API and Parquet output](https://docs.pola.rs/api/python/stable/reference/lazyframe/)
- [CatBoost training and early stopping](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_fit)
- [CatBoost PR-AUC definitions](https://catboost.ai/docs/en/concepts/loss-functions-classification)
- [Optuna studies and SQLite persistence](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.create_study.html)
- [MLflow tracking server](https://mlflow.org/docs/latest/tracking/server/)
- [FastAPI request-body validation](https://fastapi.tiangolo.com/tutorial/body/)
- [scikit-learn average precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

## E1: seller-history feature experiment (v0.2.0)

New features are computed from **previously completed deliveries** for each
seller, at the exact timestamp the new order is purchased. They include mean
completed order count (30/90 days), smoothed late-delivery rates (30/90 days
and lifetime), and cold-start seller share. A fixed Beta(1,19) prior smooths
rates without learning a base rate from future labels. An order containing two
items from the same seller contributes only one historical outcome.

**No hindsight:** all as-of joins use `delivered_dt < purchase_dt`; a delivery
at exactly the order timestamp is *not* yet known. Historical outcomes of
orders in validation/test periods can be used for *later* orders after those
outcomes occur, reflecting an online replay. This assumes a live pipeline
updates the seller-history store when an order is delivered. Static serving
without updates uses the historical Olist snapshot, so metrics for future
periods can drift; there is no automatic production history ingestion.

The API request schema stays unchanged (`items[].seller_id` was already
required). Training builds `data/processed/seller_history.parquet`, and the
trained bundle now contains that file. The schema version is bumped to **2**;
an older `model.cbm` must not be served by the new API without retraining.

```bash
# From repository root; activate Linux .venv first
make test
make prepare
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
make train
cat artifacts/model/metadata.json
# Stop/recreate the service, reloading the new bundle
# Use the same host port as your locally edited compose.yaml (8000 or 8001)
docker compose up --build -d --force-recreate api
docker compose ps
```

Keep the old MLflow run for the E0 comparison; new E1 runs appear in the same
`olist-delivery-delay` experiment. The Optuna study name changes automatically
when the prepared features dataset hash changes. Compare *validation* metrics
for selection; test metrics are only for the final evaluation.
