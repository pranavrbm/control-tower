.PHONY: install lint test run-api run-ui format check clean help pre-commit db-upgrade db-revision mlflow-ui data-check prepare train index up down demo

# Default target
help:
	@echo "Available targets:"
	@echo "  install       - Install dependencies with uv"
	@echo "  lint          - Run ruff and mypy checks"
	@echo "  test          - Run pytest with coverage"
	@echo "  run-api       - Start FastAPI server"
	@echo "  run-ui        - Start Streamlit dashboard"
	@echo "  format        - Format code with ruff"
	@echo "  check         - Run all checks (lint + test)"
	@echo "  clean         - Clean cache and build artifacts"
	@echo "  pre-commit    - Install and run pre-commit hooks"
	@echo "  db-upgrade    - Apply database migrations"
	@echo "  db-revision   - Create new migration (usage: make db-revision msg='message')"
	@echo "  mlflow-ui     - Start MLflow UI"
	@echo "  data-check    - Verify raw data file exists (fails with Kaggle link if missing)"
	@echo "  prepare       - Run data preprocessing pipeline (ml.data)"
	@echo "  train         - Run ML training pipeline (ml.train)"
	@echo "  index         - Run RAG ingestion and build supplier index (rag.ingest)"
	@echo "  up            - Start docker compose services (build + up -d)"
	@echo "  down          - Stop docker compose services"
	@echo "  demo          - Full pipeline: data-check, prepare, train, index, up"

# Install dependencies
install:
	uv sync --dev

# Linting and type checking
lint:
	uv run ruff check .
	uv run mypy .

# Formatting
format:
	uv run ruff format .
	uv run ruff check --fix .

# Testing
test:
	uv run pytest --cov=core --cov=schemas --cov=ml --cov=rag --cov=optimizer --cov=agents --cov=sim --cov=events --cov=api --cov=dashboard --cov=eval -v

# Run API server
run-api:
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Run Streamlit dashboard
run-ui:
	uv run streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0

# Run all checks
check: lint test

# Clean up
clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache .ruff_cache .coverage htmlcov coverage.xml
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true

# Pre-commit hooks
pre-commit:
	uv run pre-commit install
	uv run pre-commit run --all-files

# Database migrations
db-upgrade:
	uv run alembic upgrade head

db-revision:
	uv run alembic revision --autogenerate -m "$(msg)"

# MLflow
mlflow-ui:
	uv run mlflow ui --host 0.0.0.0 --port 5000

# Data validation
DATA_RAW_PATH := data/raw/DataCoSupplyChainDataset.csv
KAGGLE_URL := https://www.kaggle.com/datasets/shashwatwork/dataco-smart-supply-chain-for-big-data-analysis

data-check:
	@if [ ! -f "$(DATA_RAW_PATH)" ]; then \
		echo "ERROR: Raw data file not found at $(DATA_RAW_PATH)"; \
		echo "Please download the DataCo Supply Chain dataset from Kaggle:"; \
		echo "  $(KAGGLE_URL)"; \
		echo "Place the file 'DataCoSupplyChainDataset.csv' in the data/raw/ directory."; \
		exit 1; \
	fi
	@echo "✓ Raw data file found at $(DATA_RAW_PATH)"

# ML Pipeline targets
prepare: data-check
	@echo "Running data preprocessing pipeline..."
	uv run python -m ml.data

train:
	@echo "Running ML training pipeline..."
	uv run python -m ml.train

index:
	@echo "Running RAG ingestion pipeline..."
	uv run python -m rag.ingest

# Docker Compose targets
up:
	docker compose up --build -d

down:
	docker compose down

# Full demo pipeline
demo: data-check prepare train index up
	@echo ""
	@echo "========================================="
	@echo "Control Tower demo pipeline completed!"
	@echo "========================================="
	@echo ""
	@echo "Services:"
	@echo "  API:       http://localhost:8000"
	@echo "  Dashboard: http://localhost:8501"
	@echo "  Health:    http://localhost:8000/health"
	@echo ""
	@echo "To run a test workflow:"
	@echo "  curl -X POST http://localhost:8000/workflows/run \\"
	@echo "    -H 'Content-Type: application/json' \\"
	@echo "    -d '{\"order_id\": 0, \"use_fake_llm\": true}'"
	@echo ""
	@echo "To stop:"
	@echo "  make down"