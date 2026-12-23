"""Triton Python backend: raw headline strings -> padded token ids.

Mirrors clickbait_detector.tokenizer.WordTokenizer.encode. It reads the same
vocab.json, which `clickbait export` copies next to this file, so the token
pattern, special tokens and max length always match training.
"""

import json
import re
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

VOCAB_FILE_NAME = "vocab.json"
INPUT_NAME = "TEXT"
OUTPUT_NAME = "INPUT_IDS"


class TritonPythonModel:
    def initialize(self, args: dict) -> None:
        model_dir = Path(args["model_repository"]) / args["model_version"]
        vocab = json.loads((model_dir / VOCAB_FILE_NAME).read_text(encoding="utf-8"))
        self.token_to_id = {token: index for index, token in enumerate(vocab["tokens"])}
        self.regex = re.compile(vocab["token_pattern"])
        self.max_length = vocab["max_length"]
        self.pad_id = self.token_to_id[vocab["pad_token"]]
        self.unk_id = self.token_to_id[vocab["unk_token"]]
        self.cls_id = self.token_to_id[vocab["cls_token"]]

    def encode(self, text: str) -> list[int]:
        words = self.regex.findall(text.lower())
        token_ids = [self.cls_id] + [self.token_to_id.get(word, self.unk_id) for word in words]
        token_ids = token_ids[: self.max_length]
        return token_ids + [self.pad_id] * (self.max_length - len(token_ids))

    def execute(self, requests: list) -> list:
        responses = []
        for request in requests:
            texts = pb_utils.get_input_tensor_by_name(request, INPUT_NAME).as_numpy()
            token_ids = np.array(
                [self.encode(item[0].decode("utf-8")) for item in texts], dtype=np.int64
            )
            output = pb_utils.Tensor(OUTPUT_NAME, token_ids)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses
