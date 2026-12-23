"""Reading, splitting and batching the headlines."""

import random
from pathlib import Path

import torch
from lightning.pytorch import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from clickbait_detector.constants import PROJECT_ROOT
from clickbait_detector.data_download import ensure_data, raw_file_path
from clickbait_detector.tokenizer import WordTokenizer

Split = tuple[list[str], list[int]]


class HeadlineDataset(Dataset):
    def __init__(self, input_ids: torch.Tensor, labels: torch.Tensor) -> None:
        self.input_ids = input_ids
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[index], self.labels[index]


def read_headlines(raw_dir: Path, class_names: list[str]) -> Split:
    texts: list[str] = []
    labels: list[int] = []
    for label, class_name in enumerate(class_names):
        lines = raw_file_path(raw_dir, class_name).read_text(encoding="utf-8").splitlines()
        headlines = [line for line in lines if line]
        texts.extend(headlines)
        labels.extend([label] * len(headlines))
    return texts, labels


def split_dataset(
    texts: list[str],
    labels: list[int],
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, Split]:
    """Deterministic shuffle + split, so train and infer see the same test set."""
    order = list(range(len(texts)))
    random.Random(seed).shuffle(order)
    num_test = int(len(order) * test_fraction)
    num_val = int(len(order) * val_fraction)
    split_indices = {
        "test": order[:num_test],
        "val": order[num_test : num_test + num_val],
        "train": order[num_test + num_val :],
    }
    return {
        name: ([texts[index] for index in indices], [labels[index] for index in indices])
        for name, indices in split_indices.items()
    }


def load_splits(cfg: DictConfig) -> dict[str, Split]:
    raw_dir = ensure_data(cfg.data)
    texts, labels = read_headlines(raw_dir, list(cfg.data.class_names))
    return split_dataset(
        texts, labels, cfg.data.split.val_fraction, cfg.data.split.test_fraction, cfg.seed
    )


class ClickbaitDataModule(LightningDataModule):
    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tokenizer: WordTokenizer | None = None
        self.datasets: dict[str, HeadlineDataset] = {}

    def prepare_data(self) -> None:
        ensure_data(self.cfg.data)

    def setup(self, stage: str | None = None) -> None:
        if self.datasets:
            return
        splits = load_splits(self.cfg)
        preprocessing = self.cfg.preprocessing
        train_texts, _ = splits["train"]
        self.tokenizer = WordTokenizer.fit(
            train_texts,
            token_pattern=preprocessing.token_pattern,
            max_length=preprocessing.max_length,
            min_frequency=preprocessing.min_frequency,
            max_vocab_size=preprocessing.max_vocab_size,
        )
        self.tokenizer.save(PROJECT_ROOT / preprocessing.vocab_path)
        self.datasets = {
            name: self.encode(texts, labels) for name, (texts, labels) in splits.items()
        }

    def encode(self, texts: list[str], labels: list[int]) -> HeadlineDataset:
        input_ids = torch.tensor(self.tokenizer.encode_batch(texts), dtype=torch.long)
        return HeadlineDataset(input_ids, torch.tensor(labels, dtype=torch.long))

    def make_loader(self, split_name: str, shuffle: bool) -> DataLoader:
        num_workers = self.cfg.training.num_workers
        return DataLoader(
            self.datasets[split_name],
            batch_size=self.cfg.training.batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            pin_memory=torch.cuda.is_available(),
        )

    def train_dataloader(self) -> DataLoader:
        return self.make_loader("train", shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self.make_loader("val", shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self.make_loader("test", shuffle=False)
