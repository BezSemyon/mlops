"""Training pipeline: data -> model -> Lightning Trainer -> plots."""

import logging
from pathlib import Path

import torch
from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from omegaconf import DictConfig, OmegaConf

from clickbait_detector.constants import PROJECT_ROOT
from clickbait_detector.dataset import ClickbaitDataModule
from clickbait_detector.experiment_tracking import create_loggers, log_artifacts
from clickbait_detector.model import ClickbaitClassifier
from clickbait_detector.plotting import save_training_plots

logger = logging.getLogger(__name__)


def resolve_precision(precision: str) -> str:
    """'auto' -> mixed precision (AMP) on a CUDA GPU, full precision elsewhere."""
    if precision != "auto":
        return precision
    if not torch.cuda.is_available():
        return "32-true"
    return "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"


def build_model(cfg: DictConfig, datamodule: ClickbaitDataModule) -> ClickbaitClassifier:
    tokenizer = datamodule.tokenizer
    return ClickbaitClassifier(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        max_length=tokenizer.max_length,
        class_names=list(cfg.data.class_names),
        model_config=OmegaConf.to_container(cfg.model, resolve=True),
        optimizer_config={
            "learning_rate": cfg.training.learning_rate,
            "weight_decay": cfg.training.weight_decay,
            "warmup_fraction": cfg.training.warmup_fraction,
        },
    )


def build_trainer(cfg: DictConfig, loggers: list) -> tuple[Trainer, ModelCheckpoint]:
    training = cfg.training
    checkpoint = ModelCheckpoint(
        dirpath=PROJECT_ROOT / training.checkpoint_dir,
        filename=training.checkpoint_name,
        monitor=training.monitor_metric,
        mode=training.monitor_mode,
        save_top_k=1,
        enable_version_counter=False,
    )
    precision = resolve_precision(training.precision)
    logger.info("Training with precision=%s", precision)
    trainer = Trainer(
        max_epochs=training.max_epochs,
        accelerator=training.accelerator,
        devices=training.devices,
        precision=precision,
        logger=loggers,
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="step")],
        log_every_n_steps=training.log_every_n_steps,
        gradient_clip_val=training.gradient_clip_val,
    )
    return trainer, checkpoint


def train(cfg: DictConfig) -> Path:
    """Train the model and return the path of the best checkpoint."""
    seed_everything(cfg.seed, workers=True)
    torch.set_float32_matmul_precision(cfg.training.matmul_precision)

    datamodule = ClickbaitDataModule(cfg)
    datamodule.prepare_data()
    datamodule.setup("fit")
    model = build_model(cfg, datamodule)

    mlflow_logger, csv_logger = create_loggers(cfg)
    trainer, checkpoint = build_trainer(cfg, [mlflow_logger, csv_logger])
    trainer.fit(model, datamodule=datamodule)
    trainer.test(model, datamodule=datamodule, ckpt_path="best")

    plot_paths = save_training_plots(
        Path(csv_logger.log_dir) / "metrics.csv",
        PROJECT_ROOT / cfg.logging.plots_dir,
        cfg.logging.plots,
    )
    log_artifacts(mlflow_logger, plot_paths, folder="plots")
    log_artifacts(mlflow_logger, [PROJECT_ROOT / cfg.preprocessing.vocab_path], "tokenizer")
    logger.info("Best checkpoint: %s", checkpoint.best_model_path)
    return Path(checkpoint.best_model_path)
