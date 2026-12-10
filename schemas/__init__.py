"""Pydantic schemas for the control tower."""

from __future__ import annotations

from pydantic import BaseModel, Field


class RiskResult(BaseModel):
    """Result of late delivery risk prediction."""

    order_id: int | str = Field(..., description="Order identifier")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probability of late delivery")
    anomaly_score: float = Field(..., description="Anomaly score from IsolationForest (lower = more anomalous)")
    top_3_shap_reasons: list[str] = Field(
        ..., min_length=1, max_length=3, description="Top 3 SHAP feature contributions as human-readable strings"
    )

    class Config:
        frozen = True