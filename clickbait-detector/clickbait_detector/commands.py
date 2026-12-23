"""Single CLI entry point: `clickbait <command> [hydra.overrides ...]`.

Examples:
    clickbait train training.max_epochs=3 model.num_layers=4
    clickbait predict "You won't believe what happened next"
"""

import logging

import fire
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from clickbait_detector.constants import (
    CONFIG_DIR,
    CONFIG_NAME,
    HYDRA_VERSION_BASE,
    LOG_FORMAT,
    PACKAGE_NAME,
)
from clickbait_detector.data_download import ensure_data
from clickbait_detector.export import export_to_onnx
from clickbait_detector.infer import predict_texts, run_test_inference
from clickbait_detector.model_files import push_models
from clickbait_detector.train import train as train_model
from clickbait_detector.triton_client import predict_with_triton


def load_config(overrides: tuple[str, ...]) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONFIG_DIR), version_base=HYDRA_VERSION_BASE):
        return compose(config_name=CONFIG_NAME, overrides=[str(item) for item in overrides])


def download(*overrides: str) -> None:
    """Get the raw data: DVC remote first, public source as a fallback."""
    ensure_data(load_config(overrides).data)


def train(*overrides: str) -> None:
    """Train the model (pulls data via DVC), log to MLflow, save plots, export ONNX."""
    cfg = load_config(overrides)
    train_model(cfg)
    if cfg.training.export_after_training:
        export_to_onnx(cfg)


def export(*overrides: str) -> None:
    """Export the best checkpoint to ONNX and copy it into the Triton repository."""
    export_to_onnx(load_config(overrides))


def infer(*overrides: str) -> dict[str, float]:
    """Run the ONNX model on the held-out test split and save predictions."""
    return run_test_inference(load_config(overrides))


def predict(text: str, *overrides: str) -> list[dict]:
    """Classify one headline locally with ONNX Runtime."""
    return predict_texts(load_config(overrides), [str(text)])


def triton_predict(text: str, *overrides: str) -> list[dict]:
    """Classify one headline with the running Triton server."""
    return predict_with_triton(load_config(overrides), [str(text)])


def push(*overrides: str) -> None:
    """Version the models/ folder with DVC and push it to the models remote."""
    push_models(load_config(overrides))


def setup_logging() -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    package_logger = logging.getLogger(PACKAGE_NAME)
    package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)


def main() -> None:
    setup_logging()
    fire.Fire(
        {
            "download": download,
            "train": train,
            "export": export,
            "infer": infer,
            "predict": predict,
            "triton_predict": triton_predict,
            "push_models": push,
        }
    )


if __name__ == "__main__":
    main()
