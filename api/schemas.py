"""Pydantic schemas for the Control Tower FastAPI backend."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Health check response."""

    model_config = ConfigDict(frozen=True)

    status: str = Field(..., description="Service status (healthy/degraded)")
    active_workflows: int = Field(..., description="Number of active workflows")
    pending_approvals: int = Field(..., description="Number of workflows awaiting approval")
    langfuse_enabled: bool = Field(..., description="Whether Langfuse tracing is enabled")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Response timestamp"
    )


class WorkflowRunRequest(BaseModel):
    """Request to start a workflow."""

    model_config = ConfigDict(frozen=True)

    order_id: int | str = Field(..., description="Order identifier to process")
    thread_id: str | None = Field(default=None, description="Optional thread ID for checkpointing")
    risk_threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Risk threshold for high-risk classification (default: loaded via core.config.get_risk_threshold())",
    )
    max_budget_usd: float = Field(
        default=15000.0, ge=0.0, description="Maximum mitigation budget in USD"
    )
    use_fake_llm: bool = Field(default=False, description="Use FakeLLM for testing (no API calls)")


class WorkflowRunResponse(BaseModel):
    """Response from workflow run."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(..., description="Thread ID for the workflow")
    status: Literal["completed", "awaiting_approval", "rejected", "error"] = Field(
        ..., description="Workflow status"
    )
    risk_result: dict[str, Any] | None = Field(default=None, description="Risk prediction result")
    plan: dict[str, Any] | None = Field(default=None, description="Mitigation plan (if high-risk)")
    root_cause_summary: str | None = Field(
        default=None, description="Root cause summary from investigator"
    )
    execution_summary: str | None = Field(
        default=None, description="Execution summary (if completed)"
    )
    traces: list[dict[str, Any]] = Field(default_factory=list, description="Agent execution traces")
    interrupt_payload: dict[str, Any] | None = Field(
        default=None, description="Interrupt payload if paused"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Workflow creation timestamp"
    )


class WorkflowSummary(BaseModel):
    """Summary of a workflow for listing."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(..., description="Thread ID")
    order_id: str = Field(..., description="Order ID")
    status: Literal["completed", "awaiting_approval", "rejected", "error", "executing"] = Field(
        ..., description="Workflow status"
    )
    risk_probability: float | None = Field(
        default=None, description="Risk probability if available"
    )
    total_cost_usd: float | None = Field(
        default=None, description="Total mitigation cost if available"
    )
    created_at: datetime = Field(..., description="Workflow creation timestamp")
    updated_at: datetime | None = Field(default=None, description="Last update timestamp")


class WorkflowDetailResponse(BaseModel):
    """Full workflow detail response."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(..., description="Thread ID")
    order_id: str = Field(..., description="Order ID")
    status: Literal["completed", "awaiting_approval", "rejected", "error", "executing"] = Field(
        ..., description="Workflow status"
    )
    risk_result: dict[str, Any] | None = Field(default=None, description="Risk prediction result")
    plan: dict[str, Any] | None = Field(default=None, description="Mitigation plan")
    root_cause_summary: str | None = Field(default=None, description="Root cause summary")
    execution_summary: str | None = Field(default=None, description="Execution summary")
    traces: list[dict[str, Any]] = Field(default_factory=list, description="Agent traces")
    created_at: datetime = Field(..., description="Creation timestamp")
    updated_at: datetime | None = Field(default=None, description="Last update timestamp")


class ApprovalRequest(BaseModel):
    """Request to approve/reject a workflow."""

    model_config = ConfigDict(frozen=True)

    decision: Literal["approve", "reject", "request_changes"] = Field(
        ..., description="Approval decision"
    )
    decided_by: str = Field(
        default="Control Tower Operator",
        min_length=1,
        description="Person/role making the decision",
    )
    comments: str | None = Field(default=None, description="Optional comments on the decision")


class ApprovalResponse(BaseModel):
    """Response from approval action."""

    model_config = ConfigDict(frozen=True)

    thread_id: str = Field(..., description="Thread ID")
    status: Literal["completed", "awaiting_approval", "rejected"] = Field(
        ..., description="Updated workflow status"
    )
    plan: dict[str, Any] | None = Field(default=None, description="Updated plan")
    execution_summary: str | None = Field(
        default=None, description="Execution summary if completed"
    )
    traces: list[dict[str, Any]] = Field(default_factory=list, description="Updated agent traces")
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Update timestamp"
    )


class SimTriggerRequest(BaseModel):
    """Request to trigger disruption simulation."""

    model_config = ConfigDict(frozen=True)

    count: int = Field(default=3, ge=1, le=50, description="Number of events to generate")
    trigger_workflows: bool = Field(
        default=False, description="Whether to trigger workflows for disrupted orders"
    )
    use_fake_llm: bool = Field(default=True, description="Use FakeLLM for triggered workflows")


class SimTriggerResponse(BaseModel):
    """Response from simulation trigger."""

    model_config = ConfigDict(frozen=True)

    events_generated: int = Field(..., description="Number of events generated")
    workflows_triggered: int = Field(..., description="Number of workflows triggered")
    results: list[dict[str, Any]] = Field(
        default_factory=list, description="Detailed results for each event"
    )


class EventResponse(BaseModel):
    """Response for event query."""

    model_config = ConfigDict(frozen=True)

    events: list[dict[str, Any]] = Field(default_factory=list, description="List of recent events")
    total: int = Field(..., description="Total events in history")


class ErrorResponse(BaseModel):
    """Standard error response."""

    model_config = ConfigDict(frozen=True)

    error: str = Field(..., description="Error code")
    message: str = Field(..., description="Human-readable error message")
    details: dict[str, Any] | None = Field(default=None, description="Additional error details")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Error timestamp"
    )


__all__ = [
    "HealthResponse",
    "WorkflowRunRequest",
    "WorkflowRunResponse",
    "WorkflowSummary",
    "WorkflowDetailResponse",
    "ApprovalRequest",
    "ApprovalResponse",
    "SimTriggerRequest",
    "SimTriggerResponse",
    "EventResponse",
    "ErrorResponse",
]
