"""Local inference with ONNX Runtime: on the held-out test split or on given texts."""

import csv
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from omegaconf import DictConfig
from torchmetrics.functional.classification import multiclass_f1_score

from clickbait_detector.constants import PROJECT_ROOT
from clickbait_detector.dataset import load_splits
from clickbait_detector.model_files import ensure_model_files
from clickbait_detector.tokenizer import WordTokenizer

logger = logging.getLogger(__name__)

PREFERRED_PROVIDERS = ("CUDAExecutionProvider", "CPUExecutionProvider")


class OnnxPredictor:
    def __init__(self, cfg: DictConfig) -> None:
        onnx_path, vocab_path = ensure_model_files(cfg)
        available = onnxruntime.get_available_providers()
        providers = [name for name in PREFERRED_PROVIDERS if name in available]
        self.session = onnxruntime.InferenceSession(str(onnx_path), providers=providers)
        self.tokenizer = WordTokenizer.load(vocab_path)
        self.input_name = cfg.export.input_name
        self.output_name = cfg.export.output_name
        self.batch_size = cfg.infer.batch_size

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            input_ids = np.array(self.tokenizer.encode_batch(chunk), dtype=np.int64)
            outputs = self.session.run([self.output_name], {self.input_name: input_ids})
            batches.append(outputs[0])
        return np.concatenate(batches)


def format_predictions(
    texts: Sequence[str], probabilities: np.ndarray, class_names: Sequence[str]
) -> list[dict]:
    return [
        {
            "text": text,
            "label": class_names[int(row.argmax())],
            "probabilities": {
                name: round(float(value), 4) for name, value in zip(class_names, row, strict=True)
            },
        }
        for text, row in zip(texts, probabilities, strict=True)
    ]


def predict_texts(cfg: DictConfig, texts: Sequence[str]) -> list[dict]:
    probabilities = OnnxPredictor(cfg).predict_proba(texts)
    return format_predictions(texts, probabilities, list(cfg.data.class_names))


def save_predictions(
    path: Path, texts: Sequence[str], labels: Sequence[int], probabilities: np.ndarray
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["text", "label", "prediction", "probability"])
        for text, label, row in zip(texts, labels, probabilities, strict=True):
            prediction = int(row.argmax())
            writer.writerow([text, label, prediction, f"{row[prediction]:.4f}"])


def run_test_inference(cfg: DictConfig) -> dict[str, float]:
    """Predict the test split (data pulled via DVC) and report quality metrics."""
    texts, labels = load_splits(cfg)["test"]
    probabilities = OnnxPredictor(cfg).predict_proba(texts)
    predictions = probabilities.argmax(axis=1)
    label_array = np.array(labels)
    metrics = {
        "test_accuracy": float((predictions == label_array).mean()),
        "test_f1": float(
            multiclass_f1_score(
                torch.from_numpy(predictions),
                torch.from_numpy(label_array),
                num_classes=len(cfg.data.class_names),
                average="macro",
            )
        ),
        "num_samples": len(labels),
    }
    predictions_path = PROJECT_ROOT / cfg.infer.predictions_path
    save_predictions(predictions_path, texts, labels, probabilities)
    logger.info("Saved predictions to %s", predictions_path)
    return metrics
