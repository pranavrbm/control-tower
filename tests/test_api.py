"""Tests for the FastAPI backend."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from control_tower.agents.graph import build_control_tower_graph
from control_tower.api.main import _app_state, app
from control_tower.events.bus import ControlTowerEvent, InMemoryEventBus
from control_tower.schemas import (
    MitigationActionType,
    MitigationOption,
    Plan,
    PlanStatus,
    RiskResult,
)

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def client() -> TestClient:
    """Create a test client with lifespan."""
    return TestClient(app)


@pytest.fixture
def mock_graph() -> Any:
    """Build a test graph with MemorySaver checkpointer."""
    return build_control_tower_graph()


@pytest.fixture
def sample_risk_result() -> RiskResult:
    """Sample risk result for testing."""
    return RiskResult(
        order_id=0,
        probability=0.85,
        anomaly_score=-1.2,
        top_3_shap_reasons=[
            "shipping_mode_Standard increases late delivery risk (SHAP: 0.150)",
            "origin_country_China increases late delivery risk (SHAP: 0.120)",
            "quantity decreases late delivery risk (SHAP: -0.080)",
        ],
    )


@pytest.fixture
def sample_plan() -> Plan:
    """Sample plan for testing."""
    option = MitigationOption(
        action_type=MitigationActionType.ALTERNATE_SUPPLIER,
        description="Switch to Taiwan supplier",
        estimated_cost_usd=5000.0,
        estimated_delay_reduction_days=4.0,
        confidence=0.8,
        affected_orders=["0"],
    )
    return Plan(
        order_ids=["0"],
        risk_score=0.85,
        status=PlanStatus.PENDING_APPROVAL,
        options=[option],
        recommended_option_id=option.action_id,
        total_estimated_cost_usd=5000.0,
        total_estimated_delay_reduction_days=4.0,
    )


# ============================================================================
# Test Helpers
# ============================================================================


class MockInterrupt:
    """Mock interrupt for testing."""

    def __init__(self, value: dict[str, Any]) -> None:
        self.value = value


def _create_mock_workflow_result(  # noqa: PLR0913
    status: str = "awaiting_approval",
    *,
    risk_result: RiskResult | None = None,
    plan: Plan | None = None,
    root_cause: str = "Test root cause",
    execution_summary: str | None = None,
    traces: list | None = None,
    interrupt: bool = True,
) -> dict[str, Any]:
    """Create a mock workflow result."""
    result: dict[str, Any] = {
        "risk_result": risk_result,
        "plan": plan,
        "root_cause_summary": root_cause,
        "execution_summary": execution_summary,
        "traces": traces or [],
    }

    if interrupt and status == "awaiting_approval":
        result["__interrupt__"] = [
            MockInterrupt(
                {
                    "message": "Plan requires approval",
                    "plan": {
                        "plan_id": str(plan.plan_id) if plan else str(uuid4()),
                        "order_ids": ["0"],
                        "risk_score": 0.85,
                        "total_estimated_cost_usd": 5000.0,
                        "total_estimated_delay_reduction_days": 4.0,
                        "root_cause_summary": root_cause,
                        "options": [],
                        "recommended_option_id": str(plan.recommended_option_id) if plan else None,
                    },
                }
            )
        ]

    return result


# ============================================================================
# Health Endpoint Tests
# ============================================================================


def test_health_endpoint(client: TestClient) -> None:
    """Test /health endpoint returns correct structure."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()
    assert "status" in data
    assert "active_workflows" in data
    assert "pending_approvals" in data
    assert "langfuse_enabled" in data
    assert "timestamp" in data
    assert data["status"] == "healthy"
    assert isinstance(data["langfuse_enabled"], bool)


# ============================================================================
# Workflow Run Tests
# ============================================================================


def test_run_workflow_low_risk_complete(client: TestClient) -> None:
    """Test low-risk order completes without interrupt."""
    with patch("control_tower.api.main.run_workflow", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = _create_mock_workflow_result(
            status="completed",
            risk_result=RiskResult(
                order_id=1,
                probability=0.15,
                anomaly_score=-0.3,
                top_3_shap_reasons=["low risk"],
            ),
            plan=None,
            root_cause="Low risk order",
            interrupt=False,
        )

        response = client.post(
            "/workflows/run",
            json={
                "order_id": 1,
                "risk_threshold": 0.35,
                "max_budget_usd": 15000.0,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["thread_id"] is not None
        assert data["risk_result"] is not None
        assert data["risk_result"]["probability"] == 0.15
        assert data["plan"] is None
        assert data["interrupt_payload"] is None


def test_run_workflow_high_risk_hitl_pause(
    client: TestClient, sample_risk_result: RiskResult, sample_plan: Plan
) -> None:
    """Test high-risk order pauses at approval gate."""
    with patch("control_tower.api.main.run_workflow", new_callable=AsyncMock) as mock_run:
        mock_run.return_value = _create_mock_workflow_result(
            status="awaiting_approval",
            risk_result=sample_risk_result,
            plan=sample_plan,
            root_cause="Port congestion in Shanghai",
        )

        response = client.post(
            "/workflows/run",
            json={
                "order_id": 0,
                "risk_threshold": 0.35,
                "max_budget_usd": 15000.0,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "awaiting_approval"
        assert data["thread_id"] is not None
        assert data["risk_result"] is not None
        assert data["risk_result"]["probability"] == 0.85
        assert data["plan"] is not None
        assert data["interrupt_payload"] is not None
        assert "plan" in data["interrupt_payload"]


def test_run_workflow_invalid_order(client: TestClient) -> None:
    """Test workflow run with error."""
    with patch("control_tower.api.main.run_workflow", new_callable=AsyncMock) as mock_run:
        mock_run.side_effect = ValueError("Order not found")

        response = client.post(
            "/workflows/run",
            json={
                "order_id": 99999,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 500
        data = response.json()
        assert data["error"] == "http_error"


# ============================================================================
# Workflow List Tests
# ============================================================================


def test_list_workflows_empty(client: TestClient) -> None:
    """Test listing workflows when empty."""
    # Need to clear workflows from previous tests
    _app_state["workflows"].clear()

    response = client.get("/workflows")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 0


def test_list_workflows_with_data(
    client: TestClient, sample_risk_result: RiskResult, sample_plan: Plan
) -> None:
    """Test listing workflows with data."""
    # Clear and add test workflow
    _app_state["workflows"].clear()
    thread_id = "test-thread-123"
    _app_state["workflows"][thread_id] = {
        "thread_id": thread_id,
        "order_id": "0",
        "status": "awaiting_approval",
        "risk_result": sample_risk_result,
        "plan": sample_plan,
        "root_cause_summary": "Test cause",
        "execution_summary": None,
        "traces": [],
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    response = client.get("/workflows")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["thread_id"] == thread_id
    assert data[0]["status"] == "awaiting_approval"
    assert data[0]["order_id"] == "0"
    assert data[0]["risk_probability"] == 0.85


def test_list_workflows_filter_by_status(client: TestClient) -> None:
    """Test filtering workflows by status."""
    _app_state["workflows"].clear()
    for i, status in enumerate(["awaiting_approval", "completed", "rejected"]):
        tid = f"test-thread-{i}"
        _app_state["workflows"][tid] = {
            "thread_id": tid,
            "order_id": str(i),
            "status": status,
            "risk_result": None,
            "plan": None,
            "root_cause_summary": None,
            "execution_summary": None,
            "traces": [],
            "created_at": datetime.now(UTC),
            "updated_at": datetime.now(UTC),
        }

    response = client.get("/workflows?status=awaiting_approval")
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 1
    assert data[0]["status"] == "awaiting_approval"


# ============================================================================
# Workflow Detail Tests
# ============================================================================


def test_get_workflow_found(
    client: TestClient, sample_risk_result: RiskResult, sample_plan: Plan
) -> None:
    """Test getting a workflow that exists."""
    _app_state["workflows"].clear()
    thread_id = "test-thread-detail"
    _app_state["workflows"][thread_id] = {
        "thread_id": thread_id,
        "order_id": "0",
        "status": "awaiting_approval",
        "risk_result": sample_risk_result,
        "plan": sample_plan,
        "root_cause_summary": "Test cause",
        "execution_summary": None,
        "traces": [],
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    response = client.get(f"/workflows/{thread_id}")
    assert response.status_code == 200
    data = response.json()
    assert data["thread_id"] == thread_id
    assert data["order_id"] == "0"
    assert data["status"] == "awaiting_approval"
    assert data["risk_result"] is not None
    assert data["plan"] is not None


def test_get_workflow_not_found(client: TestClient) -> None:
    """Test getting a workflow that doesn't exist."""
    response = client.get("/workflows/nonexistent-thread")
    assert response.status_code == 404
    data = response.json()
    assert data["error"] == "http_error"
    assert "not found" in data["message"].lower()


# ============================================================================
# Workflow Approve Tests
# ============================================================================


def test_approve_workflow_approve(
    client: TestClient, sample_risk_result: RiskResult, sample_plan: Plan
) -> None:
    """Test approving a workflow."""
    _app_state["workflows"].clear()
    thread_id = "test-approve-1"
    _app_state["workflows"][thread_id] = {
        "thread_id": thread_id,
        "order_id": "0",
        "status": "awaiting_approval",
        "risk_result": sample_risk_result,
        "plan": sample_plan,
        "root_cause_summary": "Test cause",
        "execution_summary": None,
        "traces": [],
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    # Mock resume_workflow to return completed result
    completed_plan = sample_plan.model_copy(update={"status": PlanStatus.EXECUTED})
    with patch("control_tower.api.main.resume_workflow", new_callable=AsyncMock) as mock_resume:
        mock_resume.return_value = {
            "plan": completed_plan,
            "execution_summary": "Executed successfully",
            "traces": [],
        }

        response = client.post(
            f"/workflows/{thread_id}/approve",
            json={
                "decision": "approve",
                "decided_by": "Test Operator",
                "comments": "Looks good",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert data["plan"] is not None
        assert data["plan"]["status"] == "executed"
        assert data["execution_summary"] == "Executed successfully"


def test_approve_workflow_reject(
    client: TestClient, sample_risk_result: RiskResult, sample_plan: Plan
) -> None:
    """Test rejecting a workflow."""
    _app_state["workflows"].clear()
    thread_id = "test-reject-1"
    _app_state["workflows"][thread_id] = {
        "thread_id": thread_id,
        "order_id": "0",
        "status": "awaiting_approval",
        "risk_result": sample_risk_result,
        "plan": sample_plan,
        "root_cause_summary": "Test cause",
        "execution_summary": None,
        "traces": [],
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    rejected_plan = sample_plan.model_copy(update={"status": PlanStatus.REJECTED})
    with patch("control_tower.api.main.resume_workflow", new_callable=AsyncMock) as mock_resume:
        mock_resume.return_value = {
            "plan": rejected_plan,
            "execution_summary": None,
            "traces": [],
        }

        response = client.post(
            f"/workflows/{thread_id}/approve",
            json={
                "decision": "reject",
                "decided_by": "Test Operator",
                "comments": "Too expensive",
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "rejected"
        assert data["plan"] is not None
        assert data["plan"]["status"] == "rejected"


def test_approve_workflow_not_awaiting(client: TestClient, sample_plan: Plan) -> None:
    """Test approving a workflow that's not awaiting approval."""
    _app_state["workflows"].clear()
    thread_id = "test-not-awaiting"
    _app_state["workflows"][thread_id] = {
        "thread_id": thread_id,
        "order_id": "0",
        "status": "completed",
        "risk_result": None,
        "plan": sample_plan,
        "root_cause_summary": "Test cause",
        "execution_summary": "Done",
        "traces": [],
        "created_at": datetime.now(UTC),
        "updated_at": datetime.now(UTC),
    }

    response = client.post(
        f"/workflows/{thread_id}/approve",
        json={
            "decision": "approve",
            "decided_by": "Test Operator",
        },
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "http_error"
    assert "not awaiting approval" in data["message"].lower()


def test_approve_workflow_not_found(client: TestClient) -> None:
    """Test approving a non-existent workflow."""
    response = client.post(
        "/workflows/nonexistent/approve",
        json={
            "decision": "approve",
            "decided_by": "Test Operator",
        },
    )
    assert response.status_code == 404


# ============================================================================
# Sim Trigger Tests
# ============================================================================


def test_sim_trigger(client: TestClient) -> None:
    """Test triggering simulation."""
    with patch("control_tower.api.main.run_simulation", new_callable=AsyncMock) as mock_sim:
        mock_sim.return_value = [
            {
                "event": {
                    "event_id": str(uuid4()),
                    "event_type": "order.disrupted",
                    "order_id": "0",
                    "payload": {"scenario": "port_congestion", "title": "Port congestion"},
                    "timestamp": datetime.now(UTC).isoformat(),
                },
                "workflow_triggered": False,
                "thread_id": None,
                "workflow_status": None,
            }
        ]

        response = client.post(
            "/sim/trigger",
            json={
                "count": 3,
                "trigger_workflows": False,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["events_generated"] == 1
        assert data["workflows_triggered"] == 0
        assert len(data["results"]) == 1


def test_sim_trigger_with_workflows(client: TestClient) -> None:
    """Test triggering simulation with workflows."""
    with patch("control_tower.api.main.run_simulation", new_callable=AsyncMock) as mock_sim:
        mock_sim.return_value = [
            {
                "event": {
                    "event_id": str(uuid4()),
                    "event_type": "order.disrupted",
                    "order_id": "0",
                    "payload": {"scenario": "port_congestion", "title": "Port congestion"},
                    "timestamp": datetime.now(UTC).isoformat(),
                },
                "workflow_triggered": True,
                "thread_id": "sim-thread-1",
                "workflow_status": "awaiting_approval",
            }
        ]

        response = client.post(
            "/sim/trigger",
            json={
                "count": 1,
                "trigger_workflows": True,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert data["events_generated"] == 1
        assert data["workflows_triggered"] == 1


# ============================================================================
# Events Endpoint Tests
# ============================================================================


def test_get_events(client: TestClient) -> None:
    """Test getting recent events."""
    event_bus = InMemoryEventBus(max_history=10)

    # Add some events
    for i in range(3):
        event = ControlTowerEvent(
            event_id=str(uuid4()),
            event_type="order.disrupted",
            order_id=str(i),
            payload={"scenario": "port_congestion", "index": i},
            timestamp=datetime.now(UTC),
        )
        # Manually add to history (sync for test)
        event_bus._history.append(event)

    _app_state["event_bus"] = event_bus

    response = client.get("/events?limit=50")
    assert response.status_code == 200
    data = response.json()
    assert "events" in data
    assert "total" in data
    assert data["total"] == 3
    assert len(data["events"]) == 3


# ============================================================================
# Error Handling Tests
# ============================================================================


def test_error_response_format(client: TestClient) -> None:
    """Test that error responses follow standard format."""
    with patch("control_tower.api.main.run_workflow", new_callable=AsyncMock) as mock_run:
        mock_run.side_effect = Exception("Internal error")

        response = client.post(
            "/workflows/run",
            json={
                "order_id": 0,
                "use_fake_llm": True,
            },
        )

        assert response.status_code == 500
        data = response.json()
        assert data["error"] == "http_error"
        assert "message" in data
        assert "details" in data
        assert "timestamp" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
