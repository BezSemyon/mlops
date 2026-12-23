"""MLflow + CSV loggers, git commit and hyperparameter logging."""

import logging
import subprocess
from pathlib import Path

import requests
from lightning.pytorch.loggers import CSVLogger, MLFlowLogger
from omegaconf import DictConfig, OmegaConf

from clickbait_detector.constants import PROJECT_ROOT

logger = logging.getLogger(__name__)


def get_git_commit() -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"
    return result.stdout.strip()


def resolve_tracking_uri(logging_cfg: DictConfig) -> str:
    """Use the configured MLflow server, or a local store if it is not running."""
    tracking_uri = logging_cfg.tracking_uri
    if not tracking_uri.startswith("http"):
        return tracking_uri
    try:
        response = requests.get(
            f"{tracking_uri}/health", timeout=logging_cfg.server_check_timeout_seconds
        )
        response.raise_for_status()
    except requests.RequestException:
        logger.warning(
            "MLflow server %s is not reachable, logging to %s instead",
            tracking_uri,
            logging_cfg.fallback_tracking_uri,
        )
        return logging_cfg.fallback_tracking_uri
    return tracking_uri


def create_loggers(cfg: DictConfig) -> tuple[MLFlowLogger, CSVLogger]:
    git_commit = get_git_commit()
    mlflow_logger = MLFlowLogger(
        experiment_name=cfg.logging.experiment_name,
        run_name=cfg.logging.run_name,
        tracking_uri=resolve_tracking_uri(cfg.logging),
        tags={"mlflow.source.git.commit": git_commit, "git_commit": git_commit},
    )
    csv_logger = CSVLogger(save_dir=PROJECT_ROOT / cfg.logging.csv_dir, name="")
    hyperparameters = OmegaConf.to_container(cfg, resolve=True)
    hyperparameters["git_commit"] = git_commit
    mlflow_logger.log_hyperparams(hyperparameters)
    csv_logger.log_hyperparams(hyperparameters)
    return mlflow_logger, csv_logger


def log_artifacts(mlflow_logger: MLFlowLogger, paths: list[Path], folder: str) -> None:
    for path in paths:
        mlflow_logger.experiment.log_artifact(mlflow_logger.run_id, str(path), artifact_path=folder)
