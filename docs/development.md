# Development Guide

> Comprehensive development guide for the Control Tower.

---

## Quick Start

```bash
# Clone & enter
git clone <repo-url> && cd control-tower

# Install dependencies
uv sync --dev

# Install pre-commit hooks
uv run pre-commit install

# Configure environment
cp .env.example .env
# Edit .env with your keys

# Run tests
uv run pytest tests/ -v

# Start API server
uv run uvicorn control_tower.api.main:app --host 0.0.0.0 --port 8000 --reload

# Start Streamlit dashboard
uv run streamlit run src/control_tower/dashboard/app.py --server.port 8501 --server.address 0.0.0.0
```

---

## Development Environment

### Prerequisites
- Python 3.11+
- `uv` (recommended) or `pip`
- PostgreSQL 15+ (or Docker)
- RabbitMQ 3.12+ (or Docker)

### Recommended Tools
- **IDE**: VS Code with Python extension
- **Formatter**: Ruff (via pre-commit)
- **Type Checker**: MyPy
- **Debugger**: VS Code debugpy

### VS Code Settings (`.vscode/settings.json`)
```json
{
  "python.defaultInterpreterPath": "./.venv/bin/python",
  "python.linting.enabled": true,
  "python.linting.ruffEnabled": true,
  "python.formatting.provider": "ruff",
  "editor.formatOnSave": true,
  "editor.codeActionsOnSave": {
    "source.organizeImports": "explicit"
  },
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests/"]
}
```

---

## Project Structure

```
control-tower/
├── src/control_tower/       # Main package
│   ├── core/               # Config, logging, LLM, cache
│   ├── schemas/            # Pydantic models
│   ├── ml/                 # ML pipeline
│   ├── rag/                # RAG system
│   ├── mcp_servers/        # MCP tools
│   ├── optimizer/          # OR-Tools CP-SAT
│   ├── agents/             # LangGraph agents
│   ├── sim/                # Simulator
│   ├── events/             # Event bus
│   ├── api/                # FastAPI routes
│   ├── dashboard/          # Streamlit dashboard
│   ├── eval/               # Benchmarking
│   └── prompts/            # Markdown prompts
├── tests/                   # Tests
├── data/                    # Raw/processed data (gitignored)
├── models/                  # Models (gitignored)
├── reports/                 # Reports (gitignored)
├── docs/                    # Documentation
├── mlruns/                  # MLflow (gitignored)
├── .github/workflows/       # CI/CD
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── Makefile
├── .env.example
└── README.md
```

---

## Development Workflow

### Daily Workflow
```bash
# 1. Pull latest
git pull origin main

# 2. Sync dependencies
uv sync --dev

# 3. Run tests
uv run pytest tests/ -v

# 3. Make changes
# ... edit code ...

# 4. Run checks
make lint      # ruff + mypy
make format    # auto-fix formatting

# 4. Run tests
make test

# 5. Commit
git add -A
git commit -m "feat: your message"
```

### Pre-commit Hooks
```bash
# Install
uv run pre-commit install

# Run manually
uv run pre-commit run --all-files
```

### Pre-commit Hooks (`.pre-commit-config.yaml`)
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.5.0
    hooks:
      - id: ruff
        args: [--fix, --exit-non-zero-on-fix]
      - id: ruff-format
```

---

## Testing

### Running Tests
```bash
# Full test suite
make test

# Fast CI subset
uv run pytest tests/test_scaffold.py tests/test_llm_and_schemas.py tests/test_optimizer.py tests/test_agents.py tests/test_api.py tests/test_sim_events_eval.py -v

# Specific module
uv run pytest tests/test_ml.py -v
uv run pytest tests/test_api.py -v

# With coverage
make test-cov
```

### Test Structure
```
tests/
├── test_agents.py          # LangGraph agents
├── test_api.py             # FastAPI endpoints
├── test_dashboard.py       # Dashboard helpers
├── test_data.py            # Data pipeline
├── test_llm_and_schemas.py # LLM & schemas
├── test_mcp_servers.py     # MCP tools
├── test_ml.py              # ML pipeline
├── test_optimizer.py       # OR-Tools optimizer
├── test_optimizer_bruteforce.py
├── test_rag.py             # RAG system
├── test_sim_events_eval.py # Simulator + eval
├── test_agents.py          # Agent tests
├── test_scaffold.py        # Import checks
├── test_data.py            # Data pipeline
└── conftest.py             # Fixtures
```

### Test Patterns

#### Unit Tests
```python
def test_predict_risk_output_shape():
    result = predict_risk(0)
    assert isinstance(result.probability, float)
    assert 0.0 <= result.probability <= 1.0
```

#### Integration Tests
```python
@pytest.mark.asyncio
async def test_run_workflow_low_risk_complete():
    with patch("control_tower.api.main.run_workflow", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = {"status": "completed", ...}
        response = client.post("/workflows/run", json={...})
        assert response.status_code == 200
```

#### Async Tests
```python
@pytest.mark.asyncio
async def test_run_workflow_low_risk_complete():
    async with TestClient(app) as client:
        response = await client.post("/workflows/run", json={...})
        assert response.status_code == 200
```

### Fixtures (`conftest.py`)
```python
@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture
def sample_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    np.random.seed(42)
    # Create synthetic data
    return train_df, val_df, test_df
```

---

## Code Style

### Imports
```python
# Standard library
import json
from pathlib import Path
from typing import Any, Literal

# Third-party
import numpy as np
import pandas as pd
import pytest

# Local
from control_tower.core.config import get_risk_threshold
from control_tower.schemas import RiskResult
```

### Type Hints
```python
def predict_risk(order_id: int | str) -> RiskResult: ...


def predict_batch(order_ids: list[int | str]) -> list[RiskResult]: ...
```

### Docstrings
```python
def predict_risk(order_id: int | str) -> RiskResult:
    """Predict late delivery risk for a given order.

    Args:
        order_id: Order identifier (int or string).

    Returns:
        RiskResult with probability, anomaly_score, and SHAP drivers.

    Raises:
        ValueError: If order_id not found in data.
    """
```

---

## Debugging

### VS Code Debugging
```json
// .vscode/launch.json
{
  "configurations": [
    {
      "name": "Debug API",
      "type": "python",
      "request": "launch",
      "module": "uvicorn",
      "args": ["control_tower.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--reload"],
      "cwd": "${workspaceFolder}"
    },
    {
      "name": "Debug Tests",
      "type": "python",
      "request": "launch",
      "module": "pytest",
      "args": ["tests/test_ml.py", "-v"],
      "cwd": "${workspaceFolder}"
    }
  ]
}
```

### Logging
```python
import structlog

log = structlog.get_logger(__name__)

log.info("Processing order", order_id=order_id, risk=probability)
log.warning("SHAP unavailable", error=str(e))
log.error("Workflow failed", error=str(e), thread_id=thread_id)
```

### Debug Commands
```bash
# Run with debug logging
LOG_LEVEL=DEBUG uv run uvicorn control_tower.api.main:app --reload

# Debug specific test
uv run pytest tests/test_ml.py::TestPredictRisk::test_predict_risk_output_shape -v -s

# Debug with ipdb
uv run pytest tests/test_ml.py -v -s --pdb
```

---

## Common Tasks

### Adding a New Model Field
1. Add field to Pydantic model in `schemas/__init__.py`
2. Update database migration (if persisted)
3. Update API schemas in `api/schemas.py`
4. Update database migration: `make db-revision msg="add new field"`

### Adding a New API Endpoint
1. Define request/response models in `api/schemas.py`
2. Add route in `api/main.py`
3. Add tests in `tests/test_api.py`
4. Update OpenAPI docs (auto-generated)

### Adding a New Agent Node
1. Create node function in `agents/nodes.py`
2. Add to graph in `agents/graph.py`
3. Update state in `agents/state.py` if needed
4. Add tests in `tests/test_agents.py`

### Adding a New MCP Tool
1. Add function in `mcp_servers/supply_chain_server.py`
2. Decorate with `@mcp.tool()`
3. Add schema in `schemas/__init__.py`
4. Register in `mcp_servers/supply_chain_server.py`

---

## CI/CD Pipeline

### GitHub Actions (`.github/workflows/ci.yml`)

| Job | Steps |
|-----|-------|
| `lint-and-typecheck` | `ruff check`, `ruff format --check`, `mypy` |
| `test` | Fast subset → Full suite with coverage |
| `docker-build` | Build Docker image, test health check |

### Local CI Simulation
```bash
# Run all CI checks locally
make lint          # ruff + mypy
make test          # Full test suite
make format        # Auto-format
```

### Pre-commit
```bash
uv run pre-commit install
uv run pre-commit run --all-files
```

---

## Adding Dependencies

```bash
# Add runtime dependency
uv add package-name

# Add dev dependency
uv add --dev package-name

# Update lockfile
uv lock --upgrade
```

### Dependency Rules
- **Runtime**: `uv add package`
- **Dev only**: `uv add --dev package`
- **Pin versions**: Use `uv lock` to update `uv.lock`

---

## Database Migrations

### Create Migration
```bash
make db-revision msg="add user table"
# Creates alembic revision file
```

### Apply Migrations
```bash
make db-upgrade
# Or directly:
uv run alembic upgrade head
```

### Create New Migration
```bash
make db-revision msg="add user table"
```

### Rollback
```bash
uv run alembic downgrade -1
```

---

## Docker Development

### Build Image
```bash
docker compose build
# Or:
docker build -t control-tower .
```

### Run Services
```bash
docker compose up -d
docker compose logs -f api
docker compose logs -f dashboard
```

### Debug Container
```bash
docker exec -it control-tower-api bash
docker exec -it control-tower-dashboard bash
```

---

## Common Issues

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError: control_tower` | Run `uv sync` or `pip install -e .` |
| `ImportError: cannot import name '...'` | Check `__init__.py` exports |
| `mypy: Module not found` | Run `uv sync --dev` |
| `pytest: Module not found` | Run `uv sync --dev` |
| `Docker: src not found` | Check Dockerfile COPY paths |
| `pytest: ImportError: agents` | Use `control_tower.agents` import |
| `docker compose: .env not found` | Copy `.env.example` to `.env` |

---

## Performance Profiling

```bash
# Profile API
uv run python -m cProfile -o profile.stats -m uvicorn control_tower.api.main:app

# Analyze
uv run snakeviz profile.stats

# Memory
uv run python -m memory_profiler -m control_tower.api.main
```

---

## Useful Commands

```bash
# Full clean rebuild
make clean && make install && make test

# Quick test
uv run pytest tests/test_api.py -v -k "health"

# Watch tests
uv run pytest-watch tests/

# Profile memory
uv run python -m memory_profiler -m control_tower.ml.train

# Check imports
uv run python -c "import control_tower; print('OK')"

# Check types
uv run mypy src/control_tower --strict
```

---

## Related Documentation

- [Architecture](architecture.md) - System overview
- [API Reference](api.md) - API endpoints
- [ML Pipeline](ml-pipeline.md) - Training pipeline
- [RAG System](rag.md) - Hybrid retrieval
- [Optimizer](optimizer.md) - Cost optimization
- [Agents](agents.md) - Agent workflow
- [Configuration](config.md) - Environment setup
- [Data Sources](data-sources.md) - Data sources