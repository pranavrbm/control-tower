"""Configuration management using pydantic-settings."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

log = logging.getLogger(__name__)

# Default fallback threshold when models/metrics.json is missing or invalid
# Matches the optimal_threshold from models/metrics.json (0.8444)
DEFAULT_RISK_THRESHOLD: float = 0.8444

# Project root directory (src/control_tower/.. for installed package, or repo root for development)
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]

# Model and data paths (relative to PROJECT_ROOT)
METRICS_JSON_PATH: Path = PROJECT_ROOT / "models" / "metrics.json"
DATA_PROCESSED_DIR: Path = PROJECT_ROOT / "data" / "processed"
DATA_RAW_DIR: Path = PROJECT_ROOT / "data" / "raw"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
PROMPTS_DIR: Path = PROJECT_ROOT / "prompts"


def get_risk_threshold() -> float:
    """Load the calibrated risk threshold from models/metrics.json.

    The training pipeline writes ``optimal_threshold``, derived as the higher of
    the cost break-even threshold and the planner review-capacity quantile.
    This is the single fallback used when the file is missing or invalid.

    Returns:
        Probability threshold for high-risk classification.
    """
    if METRICS_JSON_PATH.exists():
        try:
            with METRICS_JSON_PATH.open() as f:
                metrics = json.load(f)
            threshold = metrics.get("optimal_threshold")
            if threshold is not None:
                log.info("Loaded optimal risk threshold %.3f from %s", threshold, METRICS_JSON_PATH)
                return float(threshold)
        except (json.JSONDecodeError, OSError, KeyError, ValueError) as e:
            log.warning("Failed to load risk threshold from %s: %s", METRICS_JSON_PATH, e)

    log.info("Using fallback risk threshold %.2f", DEFAULT_RISK_THRESHOLD)
    return DEFAULT_RISK_THRESHOLD


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM Provider Configuration
    llm_provider: str = Field(
        default="gemini",
        description="LLM provider to use: 'gemini' or 'groq'",
        validation_alias="LLM_PROVIDER",
    )
    gemini_api_key: str | None = Field(
        default=None,
        description="Google Gemini API key",
        validation_alias="GEMINI_API_KEY",
    )
    groq_api_key: str | None = Field(
        default=None,
        description="Groq API key",
        validation_alias="GROQ_API_KEY",
    )

    # Langfuse Observability
    langfuse_public_key: str | None = Field(
        default=None,
        description="Langfuse public key",
        validation_alias="LANGFUSE_PUBLIC_KEY",
    )
    langfuse_secret_key: str | None = Field(
        default=None,
        description="Langfuse secret key",
        validation_alias="LANGFUSE_SECRET_KEY",
    )
    langfuse_host: str = Field(
        default="https://cloud.langfuse.com",
        description="Langfuse host URL",
        validation_alias="LANGFUSE_HOST",
    )

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://user:pass@localhost:5432/control_tower",
        description="PostgreSQL database URL",
        validation_alias="DATABASE_URL",
    )

    # Messaging
    rabbitmq_url: str = Field(
        default="amqp://guest:guest@localhost:5672/",
        description="RabbitMQ connection URL",
        validation_alias="RABBITMQ_URL",
    )

    # LLM Cache and Retry Configuration
    llm_cache_dir: Path = Field(
        default=Path(".llm_cache"),
        description="Directory for LLM response caching",
        validation_alias="LLM_CACHE_DIR",
    )
    llm_timeout_seconds: int = Field(
        default=30,
        description="Timeout for LLM API calls in seconds",
        validation_alias="LLM_TIMEOUT_SECONDS",
    )
    llm_max_retries: int = Field(
        default=3,
        description="Maximum number of retries for LLM API calls",
        validation_alias="LLM_MAX_RETRIES",
    )

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # Ensure cache directory exists
        self.llm_cache_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()


__all__ = [
    "Settings",
    "settings",
    "get_risk_threshold",
    "DEFAULT_RISK_THRESHOLD",
    "PROJECT_ROOT",
    "METRICS_JSON_PATH",
    "DATA_PROCESSED_DIR",
    "DATA_RAW_DIR",
    "MODELS_DIR",
    "REPORTS_DIR",
    "PROMPTS_DIR",
]
