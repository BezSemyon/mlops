"""Export the trained model to ONNX and copy the artifacts into the Triton repository."""

import logging
import shutil
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from omegaconf import DictConfig

from clickbait_detector.constants import (
    PROJECT_ROOT,
    TRITON_ONNX_FILE_NAME,
    TRITON_VERSION_DIR,
    TRITON_VOCAB_FILE_NAME,
)
from clickbait_detector.model import ClickbaitClassifier
from clickbait_detector.model_files import checkpoint_path, ensure_model_files
from clickbait_detector.tokenizer import WordTokenizer

logger = logging.getLogger(__name__)

EXAMPLE_HEADLINES = (
    "You Won't Believe What This Dog Did Next",
    "Central bank raises interest rates by a quarter point",
)


class ProbabilityModel(torch.nn.Module):
    """Classifier + softmax: what we actually serve."""

    def __init__(self, classifier: torch.nn.Module) -> None:
        super().__init__()
        self.classifier = classifier

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.classifier(input_ids).softmax(dim=-1)


def load_serving_model(cfg: DictConfig) -> ProbabilityModel:
    module = ClickbaitClassifier.load_from_checkpoint(checkpoint_path(cfg), map_location="cpu")
    return ProbabilityModel(module.model).eval()


def check_onnx_matches_torch(
    onnx_path: Path,
    serving_model: ProbabilityModel,
    example: torch.Tensor,
    cfg: DictConfig,
) -> None:
    session = onnxruntime.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_output = session.run([cfg.export.output_name], {cfg.export.input_name: example.numpy()})
    with torch.no_grad():
        torch_output = serving_model(example).numpy()
    max_difference = float(np.abs(onnx_output[0] - torch_output).max())
    logger.info("Max |torch - onnxruntime| = %.2e", max_difference)
    if max_difference > cfg.export.tolerance:
        raise RuntimeError(f"ONNX output differs from torch by {max_difference}")


def copy_to_triton(cfg: DictConfig, onnx_path: Path, vocab_path: Path) -> None:
    repository = PROJECT_ROOT / cfg.export.triton_repository
    classifier_dir = repository / cfg.export.triton_classifier_model / TRITON_VERSION_DIR
    tokenizer_dir = repository / cfg.export.triton_tokenizer_model / TRITON_VERSION_DIR
    classifier_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, classifier_dir / TRITON_ONNX_FILE_NAME)
    shutil.copy2(vocab_path, tokenizer_dir / TRITON_VOCAB_FILE_NAME)
    logger.info("Copied model.onnx and vocab.json into %s", repository)


def export_to_onnx(cfg: DictConfig) -> Path:
    _, vocab_path = ensure_model_files(cfg, need_onnx=False)
    tokenizer = WordTokenizer.load(vocab_path)
    serving_model = load_serving_model(cfg)
    example = torch.tensor(tokenizer.encode_batch(EXAMPLE_HEADLINES), dtype=torch.long)

    onnx_path = PROJECT_ROOT / cfg.export.onnx_path
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    batch = torch.export.Dim("batch", min=1, max=cfg.export.dynamic_batch_size)
    sequence = torch.export.Dim("sequence", min=1, max=tokenizer.max_length)
    torch.onnx.export(
        serving_model,
        (example,),
        str(onnx_path),
        input_names=[cfg.export.input_name],
        output_names=[cfg.export.output_name],
        opset_version=cfg.export.opset_version,
        dynamo=True,
        external_data=False,
        dynamic_shapes={"input_ids": {0: batch, 1: sequence}},
    )
    check_onnx_matches_torch(onnx_path, serving_model, example, cfg)
    copy_to_triton(cfg, onnx_path, vocab_path)
    logger.info("Exported ONNX model to %s", onnx_path)
    return onnx_path
