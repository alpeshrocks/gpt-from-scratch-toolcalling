# Reproducible runtime image: CPU-only PyTorch, dependencies pinned by uv.lock.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    OMP_NUM_THREADS=4 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependencies first, so that source edits do not invalidate this layer.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
RUN uv sync --frozen --no-dev

RUN useradd --create-home scratch && mkdir -p /app/runs && chown -R scratch /app
USER scratch

EXPOSE 8000
# With no checkpoint mounted at /app/runs, the demo trains a small model first.
CMD ["scratchgpt", "demo"]
