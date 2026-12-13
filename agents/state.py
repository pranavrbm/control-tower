"""State definition for the Control Tower LangGraph workflow."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from core.config import get_risk_threshold
from optimizer.mitigation_solver import OptimizationResult
from schemas import (
    AgentTrace,
    ApprovalDecision,
    MitigationOption,
    NewsEvent,
    Plan,
    RiskResult,
)


def _merge_traces(
    existing: list[AgentTrace],
    new: list[AgentTrace],
) -> list[AgentTrace]:
    """Append only unseen traces so full-state returns do not duplicate history."""
    seen = {t.model_dump_json() for t in existing}
    merged = list(existing)
    for trace in new:
        key = trace.model_dump_json()
        if key not in seen:
            seen.add(key)
            merged.append(trace)
    return merged


class ControlTowerState(TypedDict, total=False):
    """State for the multi-agent Control Tower workflow.

    Attributes:
        order_id: Unique order identifier (int or string).
        risk_threshold: Probability threshold above which an order is considered high-risk.
        max_budget_usd: Maximum budget for mitigation actions in USD.
        revision_count: Number of times the plan has been revised.
        max_revisions: Maximum allowed revisions before forcing a decision.
        order_details: Order attributes retrieved from data sources.
        risk_result: ML risk prediction result with probability and SHAP reasons.
        news_events: Retrieved disruption news events relevant to the order.
        root_cause_summary: LLM-generated summary linking risk to external disruptions.
        alternate_suppliers: List of qualified alternate suppliers from supplier table.
        candidate_options: List of mitigation options with cost/impact estimates.
        optimization_result: Result of the OR-Tools constrained optimization.
        plan: Complete mitigation plan with status and recommended option.
        approval_decision: Human approval decision for the plan.
        execution_summary: Summary of plan execution (simulated dispatch).
        traces: Accumulated agent traces for observability (using operator.add for merging).
        use_fake_llm: Whether to use FakeLLM for testing (no API calls).
        risk_model_unavailable: True if the ML risk model failed to load, causing short-circuit.
    """

    order_id: int | str
    risk_threshold: float
    max_budget_usd: float
    revision_count: int
    max_revisions: int
    order_details: dict[str, Any]
    risk_result: RiskResult
    news_events: list[NewsEvent]
    root_cause_summary: str
    alternate_suppliers: list[dict[str, Any]]
    candidate_options: list[MitigationOption]
    optimization_result: OptimizationResult
    plan: Plan
    approval_decision: ApprovalDecision
    execution_summary: str
    traces: Annotated[list[AgentTrace], _merge_traces]
    use_fake_llm: bool
    risk_model_unavailable: bool


def get_initial_state(
    order_id: int | str,
    *,
    risk_threshold: float | None = None,
    max_budget_usd: float = 15000.0,
    max_revisions: int = 2,
    use_fake_llm: bool = False,
) -> ControlTowerState:
    """Create initial state for a new workflow run.

    Args:
        order_id: Order identifier to process.
        risk_threshold: Probability threshold for high-risk classification.
            If None, loads from models/metrics.json via core.config.get_risk_threshold().
        max_budget_usd: Maximum mitigation budget in USD.
        max_revisions: Maximum plan revisions allowed.
        use_fake_llm: Whether to use FakeLLM for testing (no API calls).

    Returns:
        Initial ControlTowerState with defaults populated.
    """
    threshold = risk_threshold if risk_threshold is not None else get_risk_threshold()
    return ControlTowerState(
        order_id=order_id,
        risk_threshold=threshold,
        max_budget_usd=max_budget_usd,
        revision_count=0,
        max_revisions=max_revisions,
        order_details={},
        traces=[],
        use_fake_llm=use_fake_llm,
    )


__all__ = [
    "ControlTowerState",
    "get_initial_state",
]
