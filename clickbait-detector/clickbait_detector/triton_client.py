"""Client for the Triton ensemble: raw strings in, class probabilities out."""

from collections.abc import Sequence

import numpy as np
from omegaconf import DictConfig
from tritonclient import http as triton_http

from clickbait_detector.infer import format_predictions


def predict_with_triton(cfg: DictConfig, texts: Sequence[str]) -> list[dict]:
    serving = cfg.serving
    client = triton_http.InferenceServerClient(
        url=serving.url, network_timeout=serving.timeout_seconds
    )
    batch = np.array([[text.encode("utf-8")] for text in texts], dtype=np.object_)
    text_input = triton_http.InferInput(serving.input_name, list(batch.shape), "BYTES")
    text_input.set_data_from_numpy(batch)
    requested_output = triton_http.InferRequestedOutput(serving.output_name)
    response = client.infer(serving.model_name, inputs=[text_input], outputs=[requested_output])
    probabilities = response.as_numpy(serving.output_name)
    return format_predictions(texts, probabilities, list(cfg.data.class_names))
