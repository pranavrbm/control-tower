# Build stage: install dependencies and compile bytecode
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy

WORKDIR /app

# Copy dependency files for layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies (without the project itself)
ENV UV_HTTP_TIMEOUT=300
ENV UV_CONCURRENT_DOWNLOADS=4
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-install-project --no-dev

# Copy application source code
COPY src/control_tower/ ./control_tower/
COPY src/control_tower/prompts ./prompts/

# Install the project
RUN uv sync --locked --no-dev

# Runtime stage: minimal image with virtual environment
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

# Install curl for healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv ./.venv

# Copy application source code
COPY --from=builder /app/control_tower ./control_tower
COPY --from=builder /app/prompts ./prompts

# Create data, models, and reports directories for volume mounts
RUN mkdir -p /app/data /app/models /app/reports

# Expose API and Dashboard ports
EXPOSE 8000 8501

# Default command runs the FastAPI server
CMD ["uvicorn", "control_tower.api.main:main", "--host", "0.0.0.0", "--port", "8000"]