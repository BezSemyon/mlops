"""Global constants that are not expected to change between experiments."""

from pathlib import Path

PACKAGE_NAME = "clickbait_detector"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "configs"
CONFIG_NAME = "config"
HYDRA_VERSION_BASE = "1.3"

# File names that Triton expects inside a model version directory
TRITON_VERSION_DIR = "1"
TRITON_ONNX_FILE_NAME = "model.onnx"
TRITON_VOCAB_FILE_NAME = "vocab.json"

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
