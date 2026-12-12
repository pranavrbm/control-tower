#!/usr/bin/env python3
"""Control Tower - Entry points.

This module prints the available entry points for the Control Tower application.
Run with: `python -m control_tower` or `uv run python main.py`
"""

from __future__ import annotations

import sys


def print_entry_points() -> None:
    """Print all available entry points."""
    print("=" * 70)
    print("CONTROL TOWER - ENTRY POINTS")
    print("=" * 70)
    print()
    print("API Server:")
    print("  uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload")
    print("  make run-api")
    print()
    print("Streamlit Dashboard:")
    print("  uv run streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0")
    print("  make run-ui")
    print()
    print("Disruption Simulator:")
    print("  uv run python -m sim.simulator [--count N] [--trigger-workflows] [--seed N]")
    print()
    print("Offline Evaluation Benchmark:")
    print("  uv run python -m eval.benchmark")
    print()
    print("Full Agent Graph Demo (mocked LLM):")
    print("  uv run python -m agents.graph")
    print()
    print("RAG News Ingestion:")
    print("  uv run python -m rag.ingest [--force-rebuild]")
    print()
    print("ML Training:")
    print("  uv run python -m ml.train")
    print()
    print("MCP Server (Supplier Build):")
    print("  uv run python -m mcp_servers.supply_chain_server --build-suppliers")
    print()
    print("Docker Compose (Production-Style):")
    print("  docker compose up --build")
    print()
    print("Testing:")
    print("  make test          # Full test suite with coverage")
    print("  make lint          # ruff check + mypy")
    print("  make format        # ruff format + ruff check --fix")
    print()
    print("=" * 70)


def main() -> int:
    """Main entry point - prints available commands."""
    print_entry_points()
    return 0


if __name__ == "__main__":
    sys.exit(main())
