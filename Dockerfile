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
COPY core/ ./core/
COPY schemas/ ./schemas/
COPY ml/ ./ml/
COPY rag/ ./rag/
COPY optimizer/ ./optimizer/
COPY mcp_servers/ ./mcp_servers/
COPY agents/ ./agents/
COPY events/ ./events/
COPY sim/ ./sim/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY eval/ ./eval/
RUN mkdir -p ./reports
COPY prompts/ ./prompts/

# Install the project
RUN uv sync --locked --no-dev

# Runtime stage: minimal image with virtual environment
FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim

ENV UV_COMPILE_BYTECODE=1
ENV UV_LINK_MODE=copy
ENV PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Copy virtual environment from builder
COPY --from=builder /app/.venv ./.venv

# Copy application source code
COPY --from=builder /app/core ./core
COPY --from=builder /app/schemas ./schemas
COPY --from=builder /app/ml ./ml
COPY --from=builder /app/rag ./rag
COPY --from=builder /app/optimizer ./optimizer
COPY --from=builder /app/mcp_servers ./mcp_servers
COPY --from=builder /app/agents ./agents
COPY --from=builder /app/events ./events
COPY --from=builder /app/sim ./sim
COPY --from=builder /app/api ./api
COPY --from=builder /app/dashboard ./dashboard
COPY --from=builder /app/eval ./eval
COPY --from=builder /app/reports ./reports
COPY --from=builder /app/prompts ./prompts

# Create data, models, and reports directories for volume mounts
RUN mkdir -p /app/data /app/models /app/reports

# Expose API and Dashboard ports
EXPOSE 8000 8501

# Default command runs the FastAPI server
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]