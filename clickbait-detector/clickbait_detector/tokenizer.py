"""A word-level tokenizer with a fixed vocabulary and a fixed output length."""

import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Self

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
CLS_TOKEN = "<cls>"
SPECIAL_TOKENS = (PAD_TOKEN, UNK_TOKEN, CLS_TOKEN)


class WordTokenizer:
    """Lowercases text, splits it with a regex and maps words to ids.

    Every encoded headline starts with <cls> and is padded/truncated to
    `max_length`, so batches always have the same shape.
    """

    def __init__(self, tokens: list[str], token_pattern: str, max_length: int) -> None:
        self.tokens = tokens
        self.token_pattern = token_pattern
        self.max_length = max_length
        self.token_to_id = {token: index for index, token in enumerate(tokens)}
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]
        self.cls_id = self.token_to_id[CLS_TOKEN]
        self.regex = re.compile(token_pattern)

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        token_pattern: str,
        max_length: int,
        min_frequency: int,
        max_vocab_size: int,
    ) -> Self:
        regex = re.compile(token_pattern)
        counts = Counter(word for text in texts for word in regex.findall(text.lower()))
        most_common = counts.most_common(max_vocab_size - len(SPECIAL_TOKENS))
        words = [word for word, count in most_common if count >= min_frequency]
        return cls([*SPECIAL_TOKENS, *words], token_pattern, max_length)

    def encode(self, text: str) -> list[int]:
        words = self.regex.findall(text.lower())
        token_ids = [self.cls_id] + [self.token_to_id.get(word, self.unk_id) for word in words]
        token_ids = token_ids[: self.max_length]
        return token_ids + [self.pad_id] * (self.max_length - len(token_ids))

    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        return [self.encode(text) for text in texts]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "token_pattern": self.token_pattern,
            "max_length": self.max_length,
            "pad_token": PAD_TOKEN,
            "unk_token": UNK_TOKEN,
            "cls_token": CLS_TOKEN,
            "tokens": self.tokens,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(payload["tokens"], payload["token_pattern"], payload["max_length"])
