# Multi-service Python 3.12 runtime image for FastAPI & Streamlit (CPU-only)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_SYSTEM_PYTHON=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.5.11 /uv /usr/local/bin/uv

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY app ./app
COPY scripts ./scripts
COPY supabase ./supabase
COPY data ./data
COPY artifacts ./artifacts
COPY reports ./reports
COPY experiments ./experiments

RUN uv sync --locked --no-dev

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uv", "run", "uvicorn", "mobility_demand.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
