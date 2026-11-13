#!/usr/bin/env bash
set -euo pipefail
if ! command -v kaggle >/dev/null 2>&1; then
  echo 'Install the Kaggle CLI: python -m pip install kaggle' >&2
  exit 1
fi
mkdir -p data/raw
# Authentication via ~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY.
# Never check credentials into version control.
kaggle datasets download -d olistbr/brazilian-ecommerce -p data/raw --unzip
