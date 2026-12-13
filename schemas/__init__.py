"""Pydantic schemas for the control tower."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, field_validator


class Order(BaseModel):
    """Order representation for supply chain tracking."""

    order_id: str = Field(..., description="Unique order identifier")
    customer_id: str = Field(..., description="Customer identifier")
    product_id: str = Field(..., description="Product identifier")
    quantity: int = Field(..., gt=0, description="Ordered quantity")
    scheduled_ship_date: datetime = Field(..., description="Scheduled shipping date")
    promised_delivery_date: datetime = Field(..., description="Promised delivery date to customer")
    shipping_mode: str = Field(..., description="Shipping mode (Standard, Express, Overnight)")
    origin_country: str = Field(..., description="Country of origin")
    destination_country: str = Field(..., description="Destination country")
    order_value_usd: float = Field(..., ge=0.0, description="Order value in USD")
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Order creation timestamp"
    )

    class Config:
        frozen = True


class ShapDriver(BaseModel):
    """A single SHAP driver with feature name, value, and direction."""

    feature_name: str = Field(
        ..., description="Short feature name (e.g., 'shipping mode second class')"
    )
    shap_value: float = Field(
        ..., description="SHAP value (positive = increases risk, negative = decreases risk)"
    )
    direction: Literal["increases", "decreases"] = Field(
        ..., description="Whether this feature increases or decreases late delivery risk"
    )

    class Config:
        frozen = True


class RiskResult(BaseModel):
    """Result of late delivery risk prediction."""

    order_id: int | str = Field(..., description="Order identifier")
    probability: float = Field(..., ge=0.0, le=1.0, description="Probability of late delivery")
    anomaly_score: float = Field(
        ..., description="Anomaly score from IsolationForest (lower = more anomalous)"
    )
    top_3_shap_reasons: list[str] = Field(
        ...,
        min_length=1,
        max_length=3,
        description="Top 3 SHAP feature contributions as human-readable strings",
    )
    # Structured SHAP drivers for programmatic access
    shap_drivers: list[ShapDriver] = Field(
        default_factory=list,
        description="Top 3 SHAP drivers with structured data (feature name, value, direction)",
    )

    class Config:
        frozen = True


class NewsEventType(StrEnum):
    """Types of supply chain news events."""

    WEATHER = "weather"
    PORT_CONGESTION = "port_congestion"
    GEOPOLITICAL = "geopolitical"
    SUPPLIER_ISSUE = "supplier_issue"
    TRANSPORTATION = "transportation"
    REGULATORY = "regulatory"
    DEMAND_SPIKE = "demand_spike"
    OTHER = "other"


class NewsEventSeverity(StrEnum):
    """Severity levels for news events."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class NewsEvent(BaseModel):
    """External news event affecting supply chain."""

    event_id: UUID = Field(default_factory=uuid4, description="Unique event identifier")
    title: str = Field(..., min_length=1, max_length=500, description="Event title/headline")
    summary: str = Field(..., min_length=1, description="Event summary/description")
    event_type: NewsEventType = Field(..., description="Type of supply chain disruption")
    severity: NewsEventSeverity = Field(..., description="Severity of the event")
    affected_countries: list[str] = Field(
        default_factory=list, description="Countries affected by the event"
    )
    affected_regions: list[str] = Field(
        default_factory=list, description="Regions affected by the event"
    )
    affected_ports: list[str] = Field(
        default_factory=list, description="Ports affected by the event"
    )
    published_at: datetime = Field(..., description="Publication timestamp")
    source_url: str | None = Field(default=None, description="Source URL for the news article")
    source_name: str | None = Field(default=None, description="Name of the news source")
    relevance_score: float = Field(
        default=0.0, ge=0.0, le=1.0, description="Relevance score to supply chain"
    )
    extracted_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="When the event was extracted"
    )

    class Config:
        frozen = True


class MitigationActionType(StrEnum):
    """Types of mitigation actions."""

    EXPEDITE_SHIPPING = "expedite_shipping"
    ALTERNATE_SUPPLIER = "alternate_supplier"
    ALTERNATE_ROUTE = "alternate_route"
    INVENTORY_REALLOCATION = "inventory_reallocation"
    DEMAND_SHAPING = "demand_shaping"
    SAFETY_STOCK_INCREASE = "safety_stock_increase"
    PRODUCTION_RESCHEDULE = "production_reschedule"


class MitigationOption(BaseModel):
    """A single mitigation option with cost and impact estimates."""

    action_id: UUID = Field(default_factory=uuid4, description="Unique action identifier")
    action_type: MitigationActionType = Field(..., description="Type of mitigation action")
    description: str = Field(
        ..., min_length=1, description="Human-readable description of the action"
    )
    estimated_cost_usd: float = Field(..., ge=0.0, description="Estimated cost in USD")
    estimated_delay_reduction_days: float = Field(
        ..., ge=0.0, description="Estimated reduction in delay (days)"
    )
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence in the estimates (0-1)")
    affected_orders: list[str] = Field(
        default_factory=list, description="Order IDs affected by this action"
    )
    required_approvals: list[str] = Field(
        default_factory=list, description="Roles/people who must approve"
    )
    implementation_lead_time_days: float = Field(
        default=0.0, ge=0.0, description="Time to implement (days)"
    )
    valid_until: datetime | None = Field(default=None, description="Action expiration timestamp")

    class Config:
        frozen = True


class PlanStatus(StrEnum):
    """Status of a mitigation plan."""

    DRAFT = "draft"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTING = "executing"
    EXECUTED = "executed"
    COMPLETED = "completed"
    FAILED = "failed"


class Plan(BaseModel):
    """Complete mitigation plan with multiple options."""

    plan_id: UUID = Field(default_factory=uuid4, description="Unique plan identifier")
    order_ids: list[str] = Field(..., min_length=1, description="Order IDs this plan addresses")
    risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Overall risk score for these orders"
    )
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Plan creation timestamp"
    )
    updated_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Last update timestamp"
    )
    status: PlanStatus = Field(default=PlanStatus.DRAFT, description="Current plan status")
    options: list[MitigationOption] = Field(
        ..., min_length=1, description="Available mitigation options"
    )
    recommended_option_id: UUID | None = Field(
        default=None, description="ID of recommended mitigation option"
    )
    total_estimated_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Total cost of recommended option"
    )
    total_estimated_delay_reduction_days: float = Field(
        default=0.0, ge=0.0, description="Total delay reduction"
    )
    notes: str | None = Field(default=None, description="Additional notes from planner")
    approved_by: str | None = Field(default=None, description="Who approved the plan")
    approved_at: datetime | None = Field(default=None, description="Approval timestamp")

    @field_validator("updated_at", mode="before")
    @classmethod
    def update_timestamp(cls, v: Any) -> datetime:
        if v is None:
            return datetime.now(UTC)
        return cast(datetime, v)

    class Config:
        frozen = True


class ApprovalDecision(BaseModel):
    """Human approval decision for a mitigation plan."""

    decision_id: UUID = Field(default_factory=uuid4, description="Unique decision identifier")
    plan_id: UUID = Field(..., description="Plan being decided on")
    decision: Literal["approve", "reject", "request_changes"] = Field(
        ..., description="Approval decision"
    )
    decided_by: str = Field(..., min_length=1, description="Person/role making the decision")
    decided_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Decision timestamp"
    )
    comments: str | None = Field(default=None, description="Comments on the decision")
    selected_option_id: UUID | None = Field(default=None, description="Selected option if approved")

    class Config:
        frozen = True


class AgentTrace(BaseModel):
    """Trace record for agent execution (for observability/debugging)."""

    trace_id: UUID = Field(default_factory=uuid4, description="Unique trace identifier")
    agent_name: str = Field(..., min_length=1, description="Name of the agent")
    run_id: UUID = Field(default_factory=uuid4, description="Run/correlation ID")
    parent_trace_id: UUID | None = Field(default=None, description="Parent trace for nested calls")
    input_data: dict[str, Any] = Field(default_factory=dict, description="Input to the agent")
    output_data: dict[str, Any] = Field(default_factory=dict, description="Output from the agent")
    tools_used: list[str] = Field(
        default_factory=list, description="Tools invoked during execution"
    )
    llm_calls: int = Field(default=0, description="Number of LLM calls made")
    tokens_used: int = Field(default=0, description="Total tokens consumed")
    duration_ms: float = Field(
        default=0.0, ge=0.0, description="Execution duration in milliseconds"
    )
    status: Literal["success", "error", "partial"] = Field(
        default="success", description="Execution status"
    )
    error_message: str | None = Field(default=None, description="Error message if failed")
    started_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Start timestamp"
    )
    completed_at: datetime | None = Field(default=None, description="Completion timestamp")

    class Config:
        frozen = True


__all__ = [
    "Order",
    "RiskResult",
    "ShapDriver",
    "NewsEvent",
    "NewsEventType",
    "NewsEventSeverity",
    "MitigationOption",
    "MitigationActionType",
    "Plan",
    "PlanStatus",
    "ApprovalDecision",
    "AgentTrace",
]
