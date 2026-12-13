"""FastAPI Backend for the Control Tower.

Provides REST API for workflow execution, human-in-the-loop approval,
disruption simulation, and event streaming.
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, Literal, cast

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from langgraph.checkpoint.memory import MemorySaver

from agents.graph import build_control_tower_graph, resume_workflow, run_workflow
from api.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ErrorResponse,
    EventResponse,
    HealthResponse,
    OrderRiskComparison,
    ScenarioRunRequest,
    ScenarioRunResponse,
    ScenarioSummary,
    SimTriggerRequest,
    SimTriggerResponse,
    WorkflowDetailResponse,
    WorkflowRunRequest,
    WorkflowRunResponse,
    WorkflowSummary,
)
from core.config import get_risk_threshold, settings
from events.bus import ControlTowerEvent, InMemoryEventBus, get_event_bus
from schemas import ApprovalDecision
from sim.scenarios import list_scenarios as list_scenarios_fn
from sim.scenarios import run_scenario
from sim.simulator import RunSimulationParams, run_simulation

log = logging.getLogger(__name__)

# Global application state (initialized at module load)
log.info("Initializing Control Tower API...")

# Initialize compiled graph with MemorySaver checkpointer
_checkpointer = MemorySaver()
_graph = build_control_tower_graph(checkpointer=_checkpointer)

# In-memory workflow store
_workflows: dict[str, dict[str, Any]] = {}

# Event bus
_event_bus = get_event_bus()

_app_state: dict[str, Any] = {
    "graph": _graph,
    "workflows": _workflows,
    "event_bus": _event_bus,
}

log.info("Control Tower API initialized successfully")


# Type-safe getters for app state
def _get_graph() -> Any:
    """Get the compiled graph from app state."""
    return _app_state["graph"]


def _get_workflows() -> dict[str, dict[str, Any]]:
    """Get the workflow store from app state."""
    return cast(dict[str, dict[str, Any]], _app_state["workflows"])


def _get_event_bus() -> InMemoryEventBus:
    """Get the event bus from app state."""
    return cast(InMemoryEventBus, _app_state["event_bus"])


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Application lifespan handler."""
    log.info("Control Tower API lifespan started")
    yield
    log.info("Shutting down Control Tower API...")
    _app_state.clear()


app = FastAPI(
    title="Supply Chain Control Tower API",
    description="Multi-agent, human-in-the-loop control tower for electronic component distribution",
    version="0.1.0",
    lifespan=lifespan,
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _create_workflow_id() -> str:
    """Generate a unique workflow/thread ID."""
    return f"wf-{uuid.uuid4().hex[:12]}"


def _serialize_risk_result(risk_result: Any) -> dict[str, Any] | None:
    """Serialize risk result to dict."""
    if risk_result is None:
        return None
    if hasattr(risk_result, "model_dump"):
        return cast(dict[str, Any], risk_result.model_dump(mode="json"))
    return dict(risk_result) if isinstance(risk_result, dict) else None


def _serialize_plan(plan: Any) -> dict[str, Any] | None:
    """Serialize plan to dict."""
    if plan is None:
        return None
    if hasattr(plan, "model_dump"):
        return cast(dict[str, Any], plan.model_dump(mode="json"))
    return dict(plan) if isinstance(plan, dict) else None


def _serialize_traces(traces: list[Any]) -> list[dict[str, Any]]:
    """Serialize traces to list of dicts."""
    result = []
    for trace in traces:
        if hasattr(trace, "model_dump"):
            result.append(trace.model_dump(mode="json"))
        elif isinstance(trace, dict):
            result.append(trace)
    return result


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint.

    Returns service status, active workflow count, pending approvals, and Langfuse status.
    """
    workflows = _get_workflows()
    active_workflows = sum(
        1 for w in workflows.values() if w.get("status") in ("awaiting_approval", "executing")
    )
    pending_approvals = sum(1 for w in workflows.values() if w.get("status") == "awaiting_approval")

    langfuse_enabled = bool(settings.langfuse_public_key and settings.langfuse_secret_key)

    return HealthResponse(
        status="healthy",
        active_workflows=active_workflows,
        pending_approvals=pending_approvals,
        langfuse_enabled=langfuse_enabled,
    )


@app.post("/workflows/run", response_model=WorkflowRunResponse)
async def run_workflow_endpoint(request: WorkflowRunRequest) -> WorkflowRunResponse:
    """Run a new workflow for an order.

    Accepts order_id and optional parameters, executes the Control Tower workflow,
    and returns the result including any interrupt payload if paused for approval.
    """
    thread_id = request.thread_id or _create_workflow_id()
    graph = _get_graph()
    event_bus = _get_event_bus()
    workflows = _get_workflows()

    created_at = datetime.now(UTC)

    # Load optimal threshold if not provided
    risk_threshold = (
        request.risk_threshold if request.risk_threshold is not None else get_risk_threshold()
    )

    # Publish workflow.started event
    started_event = ControlTowerEvent(
        event_id=str(uuid.uuid4()),
        event_type="workflow.started",
        order_id=str(request.order_id),
        payload={
            "thread_id": thread_id,
            "risk_threshold": risk_threshold,
            "max_budget_usd": request.max_budget_usd,
            "use_fake_llm": request.use_fake_llm,
        },
        timestamp=created_at,
    )
    await event_bus.publish(started_event)

    try:
        result = await run_workflow(
            order_id=request.order_id,
            thread_id=thread_id,
            use_fake_llm=request.use_fake_llm,
            max_budget_usd=request.max_budget_usd,
            risk_threshold=risk_threshold,
            graph=graph,
        )
    except Exception as e:
        log.exception("Workflow execution failed for order %s", request.order_id)

        error_event = ControlTowerEvent(
            event_id=str(uuid.uuid4()),
            event_type="workflow.error",
            order_id=str(request.order_id),
            payload={"thread_id": thread_id, "error": str(e)},
            timestamp=datetime.now(UTC),
        )
        await event_bus.publish(error_event)

        raise HTTPException(status_code=500, detail=f"Workflow execution failed: {e}") from e

    # Determine workflow status
    is_interrupted = "__interrupt__" in result
    status: Literal["completed", "awaiting_approval", "rejected"] = (
        "awaiting_approval" if is_interrupted else "completed"
    )

    # Extract interrupt payload if present
    interrupt_payload = None
    if is_interrupted:
        interrupt_data = result["__interrupt__"][0].value
        interrupt_payload = interrupt_data

    # Store workflow record
    workflow_record = {
        "thread_id": thread_id,
        "order_id": str(request.order_id),
        "status": status,
        "risk_result": result.get("risk_result"),
        "plan": result.get("plan"),
        "root_cause_summary": result.get("root_cause_summary"),
        "execution_summary": result.get("execution_summary"),
        "traces": result.get("traces", []),
        "created_at": created_at,
        "updated_at": datetime.now(UTC),
    }
    workflows[thread_id] = workflow_record

    # Publish completion/pause event
    event_type = "workflow.paused" if is_interrupted else "workflow.completed"
    completed_event = ControlTowerEvent(
        event_id=str(uuid.uuid4()),
        event_type=event_type,
        order_id=str(request.order_id),
        payload={
            "thread_id": thread_id,
            "status": status,
            "risk_probability": (_serialize_risk_result(result.get("risk_result")) or {}).get(
                "probability", 0.0
            )
            if _serialize_risk_result(result.get("risk_result"))
            else 0.0,
        },
        timestamp=datetime.now(UTC),
    )
    await event_bus.publish(completed_event)

    return WorkflowRunResponse(
        thread_id=thread_id,
        status=status,
        risk_result=_serialize_risk_result(result.get("risk_result")),
        plan=_serialize_plan(result.get("plan")),
        root_cause_summary=result.get("root_cause_summary"),
        execution_summary=result.get("execution_summary"),
        traces=_serialize_traces(result.get("traces", [])),
        interrupt_payload=interrupt_payload,
        created_at=created_at,
    )


@app.get("/workflows", response_model=list[WorkflowSummary])
async def list_workflows(
    status: str | None = Query(default=None, description="Filter by status"),
) -> list[WorkflowSummary]:
    """List all workflows, optionally filtered by status."""
    workflows = _get_workflows()
    summaries = []

    for wf in workflows.values():
        if status and wf.get("status") != status:
            continue

        risk_prob = None
        if wf.get("risk_result"):
            rr = _serialize_risk_result(wf["risk_result"])
            if rr:
                risk_prob = rr.get("probability")

        total_cost = None
        if wf.get("plan"):
            plan_dict = _serialize_plan(wf["plan"])
            if plan_dict:
                total_cost = plan_dict.get("total_estimated_cost_usd")

        summaries.append(
            WorkflowSummary(
                thread_id=wf["thread_id"],
                order_id=wf["order_id"],
                status=wf["status"],
                risk_probability=risk_prob,
                total_cost_usd=total_cost,
                created_at=wf["created_at"],
                updated_at=wf.get("updated_at"),
            )
        )

    # Sort by created_at descending (newest first)
    summaries.sort(key=lambda x: x.created_at, reverse=True)
    return summaries


@app.get("/workflows/{thread_id}", response_model=WorkflowDetailResponse)
async def get_workflow(thread_id: str) -> WorkflowDetailResponse:
    """Get full workflow details by thread ID."""
    workflows = _get_workflows()

    if thread_id not in workflows:
        raise HTTPException(status_code=404, detail=f"Workflow {thread_id} not found")

    wf = workflows[thread_id]

    return WorkflowDetailResponse(
        thread_id=wf["thread_id"],
        order_id=wf["order_id"],
        status=wf["status"],
        risk_result=_serialize_risk_result(wf.get("risk_result")),
        plan=_serialize_plan(wf.get("plan")),
        root_cause_summary=wf.get("root_cause_summary"),
        execution_summary=wf.get("execution_summary"),
        traces=_serialize_traces(wf.get("traces", [])),
        created_at=wf["created_at"],
        updated_at=wf.get("updated_at"),
    )


@app.post("/workflows/{thread_id}/approve", response_model=ApprovalResponse)
async def approve_workflow(thread_id: str, request: ApprovalRequest) -> ApprovalResponse:
    """Approve, reject, or request changes for a paused workflow."""
    workflows = _get_workflows()
    graph = _get_graph()
    event_bus = _get_event_bus()

    if thread_id not in workflows:
        raise HTTPException(status_code=404, detail=f"Workflow {thread_id} not found")

    wf = workflows[thread_id]

    if wf["status"] != "awaiting_approval":
        raise HTTPException(
            status_code=400,
            detail=f"Workflow {thread_id} is not awaiting approval (status: {wf['status']})",
        )

    plan = wf.get("plan")
    if not plan:
        raise HTTPException(status_code=400, detail=f"Workflow {thread_id} has no plan to approve")

    plan_id = plan.plan_id if hasattr(plan, "plan_id") else plan.get("plan_id")
    if not plan_id:
        raise HTTPException(status_code=400, detail="Plan missing plan_id")

    # Create approval decision
    decision = ApprovalDecision(
        plan_id=plan_id,
        decision=request.decision,
        decided_by=request.decided_by,
        decided_at=datetime.now(UTC),
        comments=request.comments,
    )

    # Resume workflow
    try:
        result = await resume_workflow(
            thread_id=thread_id,
            decision=decision,
            graph=graph,
        )
    except Exception as e:
        log.exception("Workflow resume failed for thread %s", thread_id)
        raise HTTPException(status_code=500, detail=f"Workflow resume failed: {e}") from e

    # Determine new status
    is_interrupted = "__interrupt__" in result
    if is_interrupted:
        new_status: Literal["completed", "awaiting_approval", "rejected"] = "awaiting_approval"
    else:
        plan_result = result.get("plan")
        if plan_result:
            plan_status = (
                plan_result.status if hasattr(plan_result, "status") else plan_result.get("status")
            )
            new_status = "rejected" if plan_status == "rejected" else "completed"
        else:
            new_status = "completed"

    # Update workflow record
    wf["status"] = new_status
    wf["plan"] = result.get("plan")
    wf["execution_summary"] = result.get("execution_summary")
    wf["traces"] = result.get("traces", [])
    wf["updated_at"] = datetime.now(UTC)

    # Publish approval event
    approval_event = ControlTowerEvent(
        event_id=str(uuid.uuid4()),
        event_type=f"workflow.{new_status}",
        order_id=wf["order_id"],
        payload={
            "thread_id": thread_id,
            "decision": request.decision,
            "decided_by": request.decided_by,
            "status": new_status,
        },
        timestamp=datetime.now(UTC),
    )
    await event_bus.publish(approval_event)

    return ApprovalResponse(
        thread_id=thread_id,
        status=new_status,
        plan=_serialize_plan(result.get("plan")),
        execution_summary=result.get("execution_summary"),
        traces=_serialize_traces(result.get("traces", [])),
        updated_at=datetime.now(UTC),
    )


@app.post("/sim/trigger", response_model=SimTriggerResponse)
async def trigger_simulation(request: SimTriggerRequest) -> SimTriggerResponse:
    """Trigger disruption simulation and optionally run workflows."""
    event_bus = _get_event_bus()

    params = RunSimulationParams(
        count=request.count,
        trigger_workflows=request.trigger_workflows,
        use_fake_llm=request.use_fake_llm,
        bus=event_bus,
    )
    results = await run_simulation(params)

    workflows_triggered = sum(1 for r in results if r.get("workflow_triggered"))

    return SimTriggerResponse(
        events_generated=len(results),
        workflows_triggered=workflows_triggered,
        results=results,
    )


@app.get("/events", response_model=EventResponse)
async def get_events(limit: int = Query(default=50, ge=1, le=200)) -> EventResponse:
    """Get recent events from the event bus."""
    event_bus = _get_event_bus()
    events = event_bus.get_recent(limit=limit)

    serialized = [event.model_dump(mode="json") for event in events]

    return EventResponse(
        events=serialized,
        total=event_bus.history_size,
    )


# Scenario endpoints
@app.get("/scenarios", response_model=list[ScenarioSummary])
async def list_scenarios() -> list[ScenarioSummary]:
    """List all available disruption scenarios."""
    scenarios = list_scenarios_fn()
    return [
        ScenarioSummary(
            name=s["name"],
            display_name=s["display_name"],
            description=s["description"],
            affected_regions=s["affected_regions"],
            affected_countries=s["affected_countries"],
            duration_days=s["duration_days"],
            severity=s["severity"],
        )
        for s in scenarios
    ]


@app.post("/scenarios/run", response_model=ScenarioRunResponse)
async def run_scenario_endpoint(request: ScenarioRunRequest) -> ScenarioRunResponse:
    """Run a disruption scenario simulation.

    Scores all test-split orders before and after the scenario shock,
    flags orders crossing the risk threshold, runs the optimizer under
    the weekly budget, and returns the comparison.
    """
    result = await run_scenario(
        scenario_name=request.scenario_name,
        weekly_budget_usd=request.weekly_budget_usd,
        risk_threshold=request.risk_threshold,
        inject_events=request.inject_events,
    )

    # Convert orders to response format
    orders_before = [
        OrderRiskComparison(
            order_id=o["order_id"],
            region=o["region"],
            country=o["country"],
            category=o["category"],
            probability_before=o["probability"],
            probability_after=o["probability"],  # Will be overridden below
            delay_days_before=o["delay_days"],
            delay_days_after=o["delay_days"],  # Will be overridden below
            flagged_before=o["flagged"],
            flagged_after=o["flagged"],  # Will be overridden below
            affected=o.get("affected", False),
            sales=o["sales"],
        )
        for o in result.orders_before
    ]

    orders_after = [
        OrderRiskComparison(
            order_id=o["order_id"],
            region=o["region"],
            country=o["country"],
            category=o["category"],
            probability_before=0.0,  # Not used in after
            probability_after=o["probability"],
            delay_days_before=0.0,  # Not used in after
            delay_days_after=o["delay_days"],
            flagged_before=False,  # Not used in after
            flagged_after=o["flagged"],
            affected=o.get("affected", False),
            sales=o["sales"],
        )
        for o in result.orders_after
    ]

    return ScenarioRunResponse(
        scenario_name=result.scenario_name,
        scenario_display_name=result.scenario_display_name,
        affected_order_ids=result.affected_order_ids,
        newly_flagged_order_ids=result.newly_flagged_order_ids,
        value_at_risk_before_usd=result.value_at_risk_before_usd,
        value_at_risk_after_usd=result.value_at_risk_after_usd,
        plan_cost_usd=result.plan_cost_usd,
        delay_days_avoided=result.delay_days_avoided,
        orders_before=orders_before,
        orders_after=orders_after,
        optimization_explanation=result.optimization_explanation,
        simulated_events_injected=result.simulated_events_injected,
        run_timestamp=result.run_timestamp,
    )


# Error handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Any, exc: HTTPException) -> Any:
    """Standard error response format."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error="http_error",
            message=exc.detail,
            details={"status_code": exc.status_code},
        ).model_dump(mode="json"),
    )


@app.exception_handler(Exception)
async def generic_exception_handler(_request: Any, exc: Exception) -> Any:
    """Catch-all exception handler."""
    log.exception("Unhandled exception: %s", exc)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="internal_error",
            message="An internal server error occurred",
            details={"type": type(exc).__name__},
        ).model_dump(mode="json"),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)

