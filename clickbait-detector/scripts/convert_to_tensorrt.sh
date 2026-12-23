#!/usr/bin/env bash
# Build a TensorRT engine from the exported ONNX model and put it into the
# Triton repository as classifier_trt/1/model.plan.
#
# Uses a local `trtexec` if it is on PATH, otherwise the NVIDIA TensorRT
# container. The container tag must match the Triton tag (same TensorRT version).
#
# Usage: bash scripts/convert_to_tensorrt.sh
#        PRECISION_FLAG="" bash scripts/convert_to_tensorrt.sh   # keep FP32
set -euo pipefail

NGC_TAG="${NGC_TAG:-24.10}"
ONNX_PATH="${ONNX_PATH:-models/clickbait_classifier.onnx}"
PLAN_PATH="${PLAN_PATH:-triton_server/model_repository/classifier_trt/1/model.plan}"
INPUT_NAME="${INPUT_NAME:-input_ids}"
MAX_LENGTH="${MAX_LENGTH:-32}"          # = preprocessing.max_length
MIN_BATCH="${MIN_BATCH:-1}"
OPT_BATCH="${OPT_BATCH:-16}"
MAX_BATCH="${MAX_BATCH:-64}"            # = max_batch_size in config.pbtxt
PRECISION_FLAG="${PRECISION_FLAG---fp16}"

if [[ ! -f "${ONNX_PATH}" ]]; then
  echo "ONNX model ${ONNX_PATH} not found. Run: uv run clickbait export" >&2
  exit 1
fi
mkdir -p "$(dirname "${PLAN_PATH}")"

TRTEXEC_ARGS=(
  --onnx="${ONNX_PATH}"
  --saveEngine="${PLAN_PATH}"
  --minShapes="${INPUT_NAME}:${MIN_BATCH}x${MAX_LENGTH}"
  --optShapes="${INPUT_NAME}:${OPT_BATCH}x${MAX_LENGTH}"
  --maxShapes="${INPUT_NAME}:${MAX_BATCH}x${MAX_LENGTH}"
)
if [[ -n "${PRECISION_FLAG}" ]]; then
  TRTEXEC_ARGS+=("${PRECISION_FLAG}")
fi

if command -v trtexec >/dev/null 2>&1; then
  trtexec "${TRTEXEC_ARGS[@]}"
else
  docker run --rm --gpus all \
    --user "$(id -u):$(id -g)" \
    -v "$(pwd)":/workspace -w /workspace \
    "nvcr.io/nvidia/tensorrt:${NGC_TAG}-py3" \
    trtexec "${TRTEXEC_ARGS[@]}"
fi

echo "TensorRT engine saved to ${PLAN_PATH}"
