# Training / CLI image. The PyPI torch wheels already bundle CUDA, so the host
# only needs an NVIDIA driver + NVIDIA Container Toolkit for GPU training.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.32 /uv /usr/local/bin/uv

ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PATH="/opt/venv/bin:${PATH}" \
    PYTHONPATH=/app

# git: DVC and the MLflow commit tag need it; the repo is mounted at /app
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory /app

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

ENTRYPOINT ["python", "-m", "clickbait_detector.commands"]
CMD ["train"]
