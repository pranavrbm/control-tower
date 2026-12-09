"""Scaffold tests to verify test infrastructure works."""

import tomllib
from pathlib import Path

import agents
import api
import core
import dashboard
import eval
import events
import ml
import optimizer
import prompts
import rag
import schemas
import sim


def test_scaffold_imports() -> None:
    """Test that the package structure is importable."""
    # All packages should be importable
    assert core is not None
    assert schemas is not None
    assert ml is not None
    assert rag is not None
    assert optimizer is not None
    assert agents is not None
    assert sim is not None
    assert events is not None
    assert api is not None
    assert dashboard is not None
    assert eval is not None
    assert prompts is not None


def test_env_example_exists() -> None:
    """Test that .env.example exists and has required keys."""
    env_example = Path(__file__).parent.parent / ".env.example"
    assert env_example.exists()

    content = env_example.read_text()
    required_keys = [
        "LLM_PROVIDER",
        "GEMINI_API_KEY",
        "GROQ_API_KEY",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "DATABASE_URL",
        "RABBITMQ_URL",
    ]
    for key in required_keys:
        assert key in content, f"Missing required key: {key}"


def test_gitignore_exists() -> None:
    """Test that .gitignore exists and ignores required paths."""
    gitignore = Path(__file__).parent.parent / ".gitignore"
    assert gitignore.exists()

    content = gitignore.read_text()
    required_ignores = [
        "data/raw/",
        "data/processed/",
        ".env",
        ".venv/",
        "mlruns/",
        "__pycache__/",
        "reports/*.png",
    ]
    for ignore in required_ignores:
        assert ignore in content, f"Missing required ignore: {ignore}"


def test_pyproject_toml_valid() -> None:
    """Test that pyproject.toml is valid and has required sections."""
    pyproject = Path(__file__).parent.parent / "pyproject.toml"
    assert pyproject.exists()

    with pyproject.open("rb") as f:
        data = tomllib.load(f)

    assert "project" in data
    assert data["project"]["name"] == "control-tower"
    assert data["project"]["requires-python"] == ">=3.11"
    assert "tool" in data
    assert "ruff" in data["tool"]
    assert "mypy" in data["tool"]
    assert "pytest" in data["tool"]
