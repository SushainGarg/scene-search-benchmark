FROM ghcr.io/astral-sh/uv:python3.13-bookworm-slim

ARG TRANSFORMERS=""
ARG ST=">=5.4"
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 gcc libc6-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --all-extras
COPY . .
RUN uv sync --frozen --all-extras
RUN if [ -n "$TRANSFORMERS" ]; then uv pip install "transformers$TRANSFORMERS" "sentence-transformers$ST"; fi
ENV PATH=/app/.venv/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
