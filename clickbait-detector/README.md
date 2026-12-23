# Clickbait Detector

[Запуск на Windows в VS Code и публикация на GitHub](WINDOWS.md)

A small transformer, trained from scratch, that tells clickbait headlines
("_You Won't Believe What This Dog Did Next_") from regular news headlines
("_Senate passes bill to extend unemployment benefits_"). The project covers the
whole path from raw text to a GPU inference server: DVC-versioned data, Hydra
configs, PyTorch Lightning training with mixed precision, MLflow tracking, ONNX and
TensorRT export, and a Triton Inference Server ensemble that accepts raw strings.

---

## Part 1. Project description

### Problem

Clickbait headlines withhold information on purpose to make people click
("_17 Things Only 90s Kids Will Understand_"). For a news aggregator, a feed ranker
or a browser extension, a fast clickbait filter is useful in several ways: it can
down-rank low-quality content, flag it for moderation, or simply label it for the
reader.

**Task:** binary text classification. Input: one headline (a raw string). Output:
probabilities of the classes `not_clickbait` and `clickbait`.

The model has to be **cheap**: it runs on every headline in a feed, so latency and
cost matter more than squeezing out the last 0.5% of accuracy. That is why this
project uses a tiny model trained from scratch instead of fine-tuning a large
pre-trained transformer.

### Data

[Stop Clickbait dataset](https://github.com/bhargaviparanjape/clickbait) by
Chakraborty et al. (ASONAM 2016):

| class           | file                    | headlines |
| --------------- | ----------------------- | --------- |
| `clickbait`     | `clickbait_data.gz`     | 15,999    |
| `not_clickbait` | `non_clickbait_data.gz` | 16,001    |

- Clickbait headlines come from viral-content sites and regular ones from news
  outlets (see the paper for the exact list).
- Unstructured data: free-form English text, a few words to a few dozen per headline.
- The classes are balanced, so accuracy is meaningful, but macro F1 is reported too.
- The data is downloaded from the public GitHub source on first use and then
  versioned with DVC (see [Data management](#data-management-dvc)).
- Split: a deterministic shuffle with `seed=42` into 80% train, 10% validation and
  10% test (25,600 / 3,200 / 3,200). Because the split is deterministic, `train`
  and `infer` always use the same test set.

Possible pitfall: the two classes come from different publishers, so the model can
partly learn publisher _style_ (capitalization, punctuation) rather than
"clickbaitness" itself. Lowercasing during tokenization removes the most obvious
shortcut: the Title Case that viral sites use for every headline.

### Approach

**Preprocessing.** A word-level tokenizer: lowercase, split with the regex
`[a-z0-9']+`, keep words that appear at least twice in the training split (about
11.6k words), prepend a `<cls>` token, then pad or truncate to 32 tokens. The
vocabulary is built on the training split only, which prevents leakage.

**Model.** A tiny transformer encoder with about 1.75M parameters, 85% of them in the
embedding table:

```
token ids ─► token embedding + learned position embedding
          ─► 2 × [pre-norm self-attention (4 heads) + GELU feed-forward]
          ─► LayerNorm ─► masked mean pooling ─► linear ─► 2 logits
```

- Attention uses `torch.nn.functional.scaled_dot_product_attention`. On a CUDA GPU,
  PyTorch dispatches it to fused kernels (FlashAttention or memory-efficient
  attention), without any extra dependency.
- Training: AdamW with a one-cycle LR schedule (10% warm-up), gradient clipping,
  and automatic mixed precision (`bf16-mixed` / `16-mixed`) when a GPU is present.

**Why not vLLM or a large pre-trained model?** vLLM serves autoregressive LLMs. A
32-token classifier makes a single forward pass per request, which is exactly what
Triton plus TensorRT is built for.

### Metrics

- **Macro F1** (main metric, used to pick the best checkpoint), accuracy, ROC-AUC.
- Cross-entropy loss on train and validation.

### Results

5 epochs, default config, CPU (about 2.5 minutes):

| split | accuracy | macro F1 | ROC-AUC |
| ----- | -------- | -------- | ------- |
| test  | 0.965    | 0.965    | 0.993   |

|              Loss               |              F1               |
| :-----------------------------: | :---------------------------: |
|     ![loss](plots/loss.png)     |   ![f1](plots/f1_score.png)   |
|          **Accuracy**           |          **ROC-AUC**          |
| ![accuracy](plots/accuracy.png) | ![roc auc](plots/roc_auc.png) |

The ONNX model matches the PyTorch one to within 1e-9, and running ONNX inference
on the test split gives the same 0.965 accuracy.

### Production setup

```
              ┌──────────────────── Triton ensemble "clickbait" ────────────────────┐
"headline" ──►│ tokenizer (Python backend, CPU) ─► classifier (ONNX Runtime | TensorRT) │──► probabilities
              └──────────────────────────────────────────────────────────────────────┘
```

The client sends plain strings. Tokenization runs inside Triton and reads the same
`vocab.json` as training, so preprocessing cannot drift between training and
serving.

---

## Part 2. Technical guide

### Repository structure

```
clickbait-detector/
├── clickbait_detector/         # the Python package
│   ├── commands.py             # single CLI entry point (fire + Hydra compose API)
│   ├── data_download.py        # download_data() + DVC pull/push of the raw data
│   ├── dvc_storage.py          # DVC Python API wrappers
│   ├── tokenizer.py            # word-level tokenizer
│   ├── dataset.py              # reading, splitting, LightningDataModule
│   ├── model.py                # transformer + LightningModule (loss, metrics, optimizer)
│   ├── train.py                # training pipeline
│   ├── experiment_tracking.py  # MLflow/CSV loggers, git commit, hyperparameters
│   ├── plotting.py             # plots/*.png from the training log
│   ├── export.py               # ONNX export + check against torch + copy to Triton
│   ├── model_files.py          # locating / pulling / pushing trained artifacts
│   ├── infer.py                # ONNX Runtime inference
│   └── triton_client.py        # Triton HTTP client
├── configs/                    # Hydra configs, one group per stage
├── triton_server/model_repository/  # Triton models: tokenizer, classifier(_trt), ensembles
├── scripts/convert_to_tensorrt.sh
├── data/raw.dvc                # DVC pointer to the raw data (data itself is not in git)
├── plots/                      # training curves of the last run
├── Dockerfile, docker-compose.yml
├── pyproject.toml, uv.lock     # dependencies (uv)
└── .pre-commit-config.yaml
```

### Setup

**Requirements:** Linux or macOS, `git`, Python 3.11–3.13, and
[uv](https://docs.astral.sh/uv/getting-started/installation/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`).
For GPU training, TensorRT and Triton you also need an NVIDIA GPU, Docker and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

```bash
git clone https://github.com/<your-username>/clickbait-detector.git
cd clickbait-detector

uv sync                      # creates .venv with all runtime + dev dependencies from uv.lock
source .venv/bin/activate    # optional; otherwise prefix commands with `uv run`

pre-commit install           # git hooks: ruff (lint + format), prettier, basic checks
pre-commit run -a            # should be all green
```

All dependencies are pinned in `uv.lock`. Add new ones with `uv add <package>`
(or `uv add --dev <package>` for tooling).

**MLflow server.** Training logs to `http://127.0.0.1:8080` (`configs/logging/mlflow.yaml`).
Start the server in a separate terminal:

```bash
uv run mlflow server --host 127.0.0.1 --port 8080
# or, in Docker: docker compose up -d mlflow
```

If the server is not reachable, training does not fail. It logs to a local
`sqlite:///mlflow.db` instead and prints a warning.

**GPU note.** The PyPI PyTorch wheels pinned in `uv.lock` are built for CUDA 13 and
need a recent NVIDIA driver. With an older driver, PyTorch reports no GPU and
training simply runs on CPU.

### Train

Every command goes through one entry point and accepts Hydra overrides:

```bash
uv run clickbait <command> [group.key=value ...]
# same thing: uv run python -m clickbait_detector.commands <command> [...]
```

The configs live in `configs/`. `config.yaml` is the entry point, and its defaults
pull in one file per stage: `data/`, `preprocessing/`, `model/`, `training/`,
`logging/`, `export/`, `infer/` and `serving/`.

#### 1. Data

```bash
uv run clickbait download
```

The order is: use the local copy in `data/raw/` if it exists, otherwise
`dvc pull` from the `data-storage` remote, otherwise `download_data()` from the
public GitHub source, after which the data is `dvc add`-ed and pushed to the
remote for next time. `train` and `infer` run the same step automatically, so this
command is optional.

#### 2. Training

```bash
uv run clickbait train
```

What happens:

1. Data is fetched as described above, split, and the tokenizer is fitted on the
   training split and saved to `models/vocab.json`.
2. The Lightning `Trainer` trains for `training.max_epochs` epochs. Precision is
   chosen automatically (`training.precision=auto`): mixed precision on GPU, fp32
   on CPU.
3. Metrics (train/val loss, accuracy, F1, val ROC-AUC, learning rate), all
   hyperparameters and the git commit id go to MLflow, experiment
   `clickbait-detector`.
4. The best checkpoint by `val_f1` is saved to `models/checkpoints/best.ckpt` and
   evaluated on the test split.
5. Plots are written to `plots/` and attached to the MLflow run.
6. The model is exported to ONNX (`training.export_after_training=true`, see below).

Override anything from the command line:

```bash
uv run clickbait train training.max_epochs=10 training.batch_size=256
uv run clickbait train model.num_layers=4 model.embedding_dim=256 model.num_heads=8
uv run clickbait train training.precision=16-mixed training.accelerator=gpu
uv run clickbait train logging.run_name=bigger-model
```

**Training in Docker (GPU):**

```bash
docker compose up -d mlflow
docker compose run --rm train                          # = clickbait train
docker compose run --rm train train training.max_epochs=10
```

#### Data management (DVC)

`.dvc/config` defines two local remotes:

| remote                   | path                                         | contents                    |
| ------------------------ | -------------------------------------------- | --------------------------- |
| `data-storage` (default) | `/tmp/dvc-storage/clickbait-detector/data`   | `data/raw` (`data/raw.dvc`) |
| `models-storage`         | `/tmp/dvc-storage/clickbait-detector/models` | `models/` (`models.dvc`)    |

Version the trained models and push them to the models remote:

```bash
uv run clickbait push_models    # dvc add models + dvc push -r models-storage
git add models.dvc && git commit -m "Track model v1"
```

`export`, `infer` and `predict` run `dvc pull` from `models-storage` on their own
when the model files are missing. Plain DVC commands work too:
`dvc pull -r data-storage`, `dvc pull -r models-storage`.

### Production preparation

#### ONNX

```bash
uv run clickbait export
```

This loads `models/checkpoints/best.ckpt`, wraps the network with a softmax, and
exports `models/clickbait_classifier.onnx` (opset 18, dynamic batch and sequence
axes). It then checks the ONNX Runtime output against PyTorch and copies
`model.onnx` and `vocab.json` into `triton_server/model_repository/`. `train` already
does this at the end, so you only need it after changing export settings.

#### TensorRT

Requires an NVIDIA GPU. The script uses a local `trtexec`, or the
`nvcr.io/nvidia/tensorrt` container when there is none:

```bash
bash scripts/convert_to_tensorrt.sh                    # FP16 engine
PRECISION_FLAG="" bash scripts/convert_to_tensorrt.sh  # FP32 engine
```

Output: `triton_server/model_repository/classifier_trt/1/model.plan`, with an optimization
profile for batch sizes 1–64 at sequence length 32. Build it with the same NGC
release as Triton (`NGC_TAG`, default `24.10`), because TensorRT engines only run
on the TensorRT version that built them.

### Infer

#### Local inference (ONNX Runtime)

```bash
# held-out test split -> metrics + outputs/test_predictions.csv
uv run clickbait infer

# one headline
uv run clickbait predict "You Won't Believe What These 17 Cats Did"
# {"text": "...", "label": "clickbait", "probabilities": {"not_clickbait": 0.0001, "clickbait": 0.9999}}
```

#### Triton Inference Server

Models in `triton_server/model_repository/`:

| model            | backend      | input → output                                      |
| ---------------- | ------------ | --------------------------------------------------- |
| `tokenizer`      | Python (CPU) | `TEXT` (string) → `INPUT_IDS` (int64)               |
| `classifier`     | ONNX Runtime | `input_ids` → `probabilities` (fp32, 2)             |
| `classifier_trt` | TensorRT     | `input_ids` → `probabilities` (fp32, 2)             |
| `clickbait`      | ensemble     | `TEXT` → `PROBABILITIES` via tokenizer + classifier |
| `clickbait_trt`  | ensemble     | `TEXT` → `PROBABILITIES` via tokenizer + TensorRT   |

1. Train or export first, so that `model.onnx` and `vocab.json` are in the
   repository (`uv run clickbait export`).
2. Start Triton (GPU, ONNX Runtime backend):

   ```bash
   docker compose up -d triton
   curl -s localhost:8000/v2/health/ready && echo ready
   ```

   With the TensorRT engine instead (after `scripts/convert_to_tensorrt.sh`):

   ```bash
   CLASSIFIER_MODEL=classifier_trt ENSEMBLE_MODEL=clickbait_trt docker compose up -d triton
   ```

   Without a GPU (ONNX Runtime on CPU):

   ```bash
   docker run --rm -p 8000:8000 -v "$(pwd)/triton_server/model_repository:/models" \
     nvcr.io/nvidia/tritonserver:24.10-py3 tritonserver --model-repository=/models \
     --model-control-mode=explicit --load-model=tokenizer --load-model=classifier \
     --load-model=clickbait
   ```

3. Send requests:

   ```bash
   uv run clickbait triton_predict "Scientists Discover New Species Of Frog In Peru"
   uv run clickbait triton_predict "This Frog Will Make You Smile" serving.model_name=clickbait_trt
   ```

   or plain HTTP (KServe v2 protocol):

   ```bash
   curl -s localhost:8000/v2/models/clickbait/infer -d '{
     "inputs": [{"name": "TEXT", "shape": [2, 1], "datatype": "BYTES",
                 "data": ["21 Dogs Who Are Having A Worse Day Than You", "Oil prices fall"]}]
   }'
   ```

**Versions.** NGC images `24.10` need an NVIDIA driver ≥ 560. For RTX 50xx
(Blackwell) GPUs use a newer release, e.g. `NGC_TAG=25.01`, both for Triton and
for `scripts/convert_to_tensorrt.sh`.

### Code quality

- `ruff` (lint + format, replaces black/isort/flake8), configured in `pyproject.toml`.
- `prettier` for YAML/Markdown/JSON, configured in `.prettierrc.yaml`.
- `pre-commit-hooks` basics (YAML/TOML checks, whitespace, large files, private keys).

```bash
pre-commit run -a
```
