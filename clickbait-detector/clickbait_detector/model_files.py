"""Locating trained artifacts, pulling them from the DVC models remote if needed."""

from pathlib import Path

from omegaconf import DictConfig

from clickbait_detector.constants import PROJECT_ROOT
from clickbait_detector.dvc_storage import pull_from_dvc, push_to_dvc


def checkpoint_path(cfg: DictConfig) -> Path:
    training = cfg.training
    return PROJECT_ROOT / training.checkpoint_dir / f"{training.checkpoint_name}.ckpt"


def ensure_model_files(cfg: DictConfig, need_onnx: bool = True) -> tuple[Path, Path]:
    """Return (onnx_path, vocab_path); try `dvc pull` from the models remote if missing."""
    onnx_path = PROJECT_ROOT / cfg.export.onnx_path
    vocab_path = PROJECT_ROOT / cfg.preprocessing.vocab_path
    required = [vocab_path, onnx_path if need_onnx else checkpoint_path(cfg)]
    if not all(path.exists() for path in required):
        pull_from_dvc(PROJECT_ROOT / cfg.export.models_dir, cfg.export.dvc_remote)
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            f"Missing model files {missing}. Run `clickbait train` (and `clickbait export`) "
            "first, or `dvc pull -r models-storage` if they were pushed before."
        )
    return onnx_path, vocab_path


def push_models(cfg: DictConfig) -> None:
    push_to_dvc(PROJECT_ROOT / cfg.export.models_dir, cfg.export.dvc_remote)
