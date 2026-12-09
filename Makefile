.PHONY: install lint test run-api run-ui format check clean help

# Default target
help:
	@echo "Available targets:"
	@echo "  install    - Install dependencies with uv"
	@echo "  lint       - Run ruff and mypy checks"
	@echo "  test       - Run pytest with coverage"
	@echo "  run-api    - Start FastAPI server"
	@echo "  run-ui     - Start Streamlit dashboard"
	@echo "  format     - Format code with ruff"
	@echo "  check      - Run all checks (lint + test)"
	@echo "  clean      - Clean cache and build artifacts"
	@echo "  pre-commit - Install pre-commit hooks"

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