# Backend image: FastAPI + the three small ONNX models, baked in so the server never
# downloads them at startup. Works on Hugging Face Spaces (port 7860, user 1000) and on
# hosts that set $PORT (Render, Fly, ...).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    MODEL_CACHE_DIR=/app/models \
    PRELOAD_MODELS=true

# Hugging Face Spaces runs containers as uid 1000; use the same user everywhere.
RUN useradd --create-home --uid 1000 user
WORKDIR /app
RUN chown user:user /app
USER user

# 1. Dependencies only (cached until uv.lock changes)
COPY --chown=user:user pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2. App code, then download the models into the image
COPY --chown=user:user app ./app
RUN python -c "from app import deps; deps.preload()"

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=4)"
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860} --proxy-headers"]
