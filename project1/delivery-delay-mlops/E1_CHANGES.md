# E1 — Past-only seller performance features

This patch is intended for the **existing** `delivery-delay-mlops` directory.
It contains only application source, package metadata, tests, and docs.
It does **not** contain any Olist CSVs, model weights, `.venv`, Docker port
configuration, MLflow DB, or results. Existing files are overwritten for the
listed source paths only; keep a backup if you have additional local edits.

## Code changes

1. `src/delivery_delay/seller_history.py` (new): one outcome per order/seller,
   cumulative seller completions, strictly past as-of joins for 0/30/90 days,
   fixed Beta(1,19) smoothed late rates, aggregation across all sellers.
2. `src/delivery_delay/features.py`: 7 new numeric features and an optional
   seller-history table. Same function is used offline and by the API.
3. `src/delivery_delay/prepare.py`: creates `seller_history.parquet` and new
   `orders_features.parquet` from the raw Olist files.
4. `src/delivery_delay/train.py`: copies the history store into the model
   bundle, records its SHA-256, bumps schema to 2. Local MLflow SQLite is the
   default (previously documented manual fix).
5. `src/delivery_delay/api.py`: checks new schema and history SHA, loads the
   same history to compute seller features at inference.
6. `tests/test_seller_history.py` (new): checks exact-time exclusion, no future
   outcomes, and 30/90-day windows. Existing API/prepare tests are adjusted.
7. `pyproject.toml` and `src/delivery_delay/__init__.py`: bump version to 0.2.0.
8. `README.md`: describes E1 deployment assumptions and usage.

## Apply and run from Ubuntu WSL

Open project root (contains `Makefile`) and activate its Linux environment.
To avoid overwriting an existing E0 model with training results, make a backup.

```bash
cd /mnt/d/msai/mlops/delivery-delay-mlops/delivery-delay-mlops
source .venv/bin/activate
cp -a artifacts/model artifacts/model_e0
```

Copy the downloaded `delivery-delay-E1-patch.zip` to the project folder,
then (while in the project root) run:

```bash
unzip -o delivery-delay-E1-patch.zip -d .
uv pip install -e '.[dev]'
python -m compileall -q src tests
pytest -q
make prepare
```

If tests pass, **train while MLflow is running** in another terminal, or use
its local SQLite database directly:

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db
# First run: use 15 trials as a smoke test or 50 for an expanded experiment
delivery-train --n-trials 15 --seed 42
cat artifacts/model/metadata.json
```

Keep the local `compose.yaml` port mapping you already changed (e.g.
`127.0.0.1:8001:8000`). After successful training:

```bash
docker compose up --build -d --force-recreate api
docker compose ps
curl -f http://localhost:8001/health   # use 8000 if compose has 8000:8000
```

For a prediction, open `http://localhost:8001/docs` and POST `/predict`.
For quality comparison, start `make tracking` from the same project folder
and inspect **Model training -> olist-delivery-delay -> Runs**.

## Important evaluation note

This uses a rolling *as-of* backtest. Earlier delivery outcomes from any
split are available only once delivery has actually finished. No future
outcomes or the current order's label are ever features. A production service
needs a separate process to append newly completed deliveries to the history
store; this patch provides a static historical snapshot for the 2016–2018
Olist demo. PR-AUC improvements are **not guaranteed**.

## Verification

Static Python compilation succeeded. Full tests could not be executed here:
Polars is absent and package downloads are blocked. Run `pytest -q` in WSL
before training, and send the traceback if any test fails.
