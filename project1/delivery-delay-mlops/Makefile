PYTHON ?= python

.PHONY: install download prepare train serve test lint tracking docker
install:
	$(PYTHON) -m pip install -e '.[dev]'

download:
	bash scripts/download_data.sh

prepare:
	delivery-prepare --raw-dir data/raw --output-dir data/processed

train:
	delivery-train --n-trials 15 --seed 42

serve:
	uvicorn delivery_delay.api:app --host 127.0.0.1 --port 8000

test:
	pytest -q

lint:
	ruff check .

tracking:
	mlflow server --backend-store-uri sqlite:///mlflow.db --artifacts-destination ./mlartifacts --host 127.0.0.1 --port 5000

docker:
	docker compose up --build api
