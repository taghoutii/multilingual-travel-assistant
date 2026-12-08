# One image for the app (FastAPI + Gradio, model A on CPU). No models, data or secrets inside:
# models are downloaded on first start into /app/models (a volume), secrets come from the env.
FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.11.26 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    TRAVEL_AGENT_ROOT=/app \
    HF_HOME=/app/models/hf

WORKDIR /app

# Dependencies first (cached layer): default + ml groups from uv.lock, CPU-only torch on Linux.
# triton (1 GB, GPU kernels pulled in by xgrammar) is left out: nothing on CPU uses it. uv's
# download cache stays in a build cache mount, outside the image.
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv     uv sync --frozen --no-dev --group ml --no-install-project --no-install-package triton

# The project and its runtime files (configs, prompts, policies, mocks, lookups).
COPY src ./src
COPY configs ./configs
COPY prompts ./prompts
COPY data ./data
RUN --mount=type=cache,target=/root/.cache/uv     uv sync --frozen --no-dev --group ml --no-install-package triton

RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/models /app/logs /app/outputs \
    && chown -R app:app /app/models /app/logs /app/outputs
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15m --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "travel_agent.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
