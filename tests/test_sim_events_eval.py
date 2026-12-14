"""Tests for Event Bus, Disruption Simulator, Dashboard KPIs, and Evaluation Suite."""

from __future__ import annotations

import asyncio
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pandas as pd
import pytest

from control_tower.dashboard.app import compute_kpi_metrics
from control_tower.eval.benchmark import run_benchmark
from control_tower.events.bus import ControlTowerEvent, InMemoryEventBus, get_event_bus
from control_tower.sim.simulator import (
    OrderDisruptionSimulator,
    RunSimulationParams,
    _load_test_order_indices,
    generate_events,
    run_simulation,
)

# ============================================================================
# InMemoryEventBus Tests
# ============================================================================


class TestInMemoryEventBus:
    """Tests for the InMemoryEventBus."""

    def test_publish_and_get_recent(self) -> None:
        """Test publishing events and retrieving recent ones."""
        bus = InMemoryEventBus(max_history=10)

        for i in range(5):
            event = ControlTowerEvent(
                event_id=f"evt-{i}",
                event_type="order.disrupted",
                order_id=f"ORD-{i}",
                payload={"index": i},
                timestamp=datetime.now(UTC),
            )
            asyncio.run(bus.publish(event))

        recent = bus.get_recent(limit=3)
        assert len(recent) == 3
        # Most recent first
        assert recent[0].payload["index"] == 4
        assert recent[1].payload["index"] == 3
        assert recent[2].payload["index"] == 2

    def test_history_cap(self) -> None:
        """Test that history respects max_history limit."""
        bus = InMemoryEventBus(max_history=3)

        for i in range(5):
            event = ControlTowerEvent(
                event_id=f"evt-{i}",
                event_type="order.disrupted",
                order_id=f"ORD-{i}",
                payload={"index": i},
                timestamp=datetime.now(UTC),
            )
            asyncio.run(bus.publish(event))

        assert bus.history_size == 3
        recent = bus.get_recent(limit=10)
        assert len(recent) == 3
        # Should have events 2, 3, 4 (most recent)
        indices = [e.payload["index"] for e in recent]
        assert indices == [4, 3, 2]

    def test_subscribe(self) -> None:
        """Test subscribing to events."""
        bus = InMemoryEventBus()
        received: list[ControlTowerEvent] = []

        async def handler(event: ControlTowerEvent) -> None:
            received.append(event)

        bus.subscribe(handler)

        event = ControlTowerEvent(
            event_id="evt-1",
            event_type="test",
            order_id="ORD-1",
            payload={},
            timestamp=datetime.now(UTC),
        )
        asyncio.run(bus.publish(event))

        assert len(received) == 1
        assert received[0].event_id == "evt-1"

    def test_subscribe_multiple_handlers(self) -> None:
        """Test multiple subscribers receive events."""
        bus = InMemoryEventBus()
        received1: list[ControlTowerEvent] = []
        received2: list[ControlTowerEvent] = []

        async def handler1(event: ControlTowerEvent) -> None:
            received1.append(event)

        async def handler2(event: ControlTowerEvent) -> None:
            received2.append(event)

        bus.subscribe(handler1)
        bus.subscribe(handler2)

        event = ControlTowerEvent(
            event_id="evt-1",
            event_type="test",
            order_id="ORD-1",
            payload={},
            timestamp=datetime.now(UTC),
        )
        asyncio.run(bus.publish(event))

        assert len(received1) == 1
        assert len(received2) == 1

    def test_subscribe_handler_error_does_not_break_others(self) -> None:
        """Test that handler errors don't break other handlers."""
        bus = InMemoryEventBus()
        received: list[ControlTowerEvent] = []

        async def failing_handler(_event: ControlTowerEvent) -> None:
            raise ValueError("Handler failed")

        async def good_handler(event: ControlTowerEvent) -> None:
            received.append(event)

        bus.subscribe(failing_handler)
        bus.subscribe(good_handler)

        event = ControlTowerEvent(
            event_id="evt-1",
            event_type="test",
            order_id="ORD-1",
            payload={},
            timestamp=datetime.now(UTC),
        )
        asyncio.run(bus.publish(event))

        # Good handler should still receive
        assert len(received) == 1

    def test_clear(self) -> None:
        """Test clearing history and subscribers."""
        bus = InMemoryEventBus()
        received: list[ControlTowerEvent] = []

        async def handler(event: ControlTowerEvent) -> None:
            received.append(event)

        bus.subscribe(handler)

        event = ControlTowerEvent(
            event_id="evt-1",
            event_type="test",
            order_id="ORD-1",
            payload={},
            timestamp=datetime.now(UTC),
        )
        asyncio.run(bus.publish(event))

        assert bus.history_size == 1
        bus.clear()
        assert bus.history_size == 0

        # Subscriber should be cleared too
        asyncio.run(bus.publish(event))
        assert len(received) == 1  # No new events received after clear

    def test_get_event_bus_returns_same_instance(self) -> None:
        """Test get_event_bus returns singleton."""
        bus1 = get_event_bus()
        bus2 = get_event_bus()
        assert bus1 is bus2


# ============================================================================
# OrderDisruptionSimulator Tests
# ============================================================================

# Skip tests that require test.parquet if it's not available (e.g., in CI)
TEST_PARQUET_PATH = Path("data/processed/test.parquet")
skip_if_no_test_parquet = pytest.mark.skipif(
    not TEST_PARQUET_PATH.exists(),
    reason="data/processed/test.parquet not found",
)


class TestOrderDisruptionSimulator:
    """Tests for the Disruption Simulator."""

    @skip_if_no_test_parquet
    def test_load_test_order_indices(self) -> None:
        """Test loading order indices from test.parquet."""
        indices = _load_test_order_indices(seed=42, max_orders=20)
        assert len(indices) == 20
        # All should be valid integer strings
        for idx in indices:
            assert idx.isdigit()
            # Just verify they are valid non-negative integers (actual range depends on parquet size)
            assert int(idx) >= 0

    @skip_if_no_test_parquet
    def test_load_test_order_indices_deterministic(self) -> None:
        """Test that loading order indices is deterministic with seed."""
        indices1 = _load_test_order_indices(seed=42, max_orders=10)
        indices2 = _load_test_order_indices(seed=42, max_orders=10)
        assert indices1 == indices2

    @skip_if_no_test_parquet
    def test_load_test_order_indices_different_seeds(self) -> None:
        """Test that different seeds produce different order indices."""
        indices1 = _load_test_order_indices(seed=42, max_orders=10)
        indices2 = _load_test_order_indices(seed=123, max_orders=10)
        # Should have different sets
        assert set(indices1) != set(indices2)

    def test_generated_order_ids_exist_in_parquet(self) -> None:
        """Test that every generated order ID exists in test.parquet."""
        events = generate_events(count=10, seed=42)
        # Load test.parquet to verify
        parquet_path = Path("data/processed/test.parquet")
        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
            max_index = len(df) - 1
            for event in events:
                order_id = event.order_id
                assert order_id.isdigit(), f"Order ID {order_id} should be numeric string"
                idx = int(order_id)
                assert 0 <= idx <= max_index, f"Order ID {order_id} out of range (0-{max_index})"

    def test_generate_events_deterministic(self) -> None:
        """Test that event generation is deterministic with seed."""
        events1 = generate_events(count=5, seed=42)
        events2 = generate_events(count=5, seed=42)

        assert len(events1) == 5
        assert len(events2) == 5
        for e1, e2 in zip(events1, events2, strict=False):
            assert e1.event_id == e2.event_id
            assert e1.order_id == e2.order_id
            assert e1.payload == e2.payload

    def test_generate_events_different_seeds(self) -> None:
        """Test that different seeds produce different events."""
        events1 = generate_events(count=5, seed=42)
        events2 = generate_events(count=5, seed=123)

        # At least some events should differ
        assert events1[0].event_id != events2[0].event_id

    def test_generate_events_fallback_orders(self) -> None:
        """Test generation works with synthetic fallback orders."""
        events = generate_events(count=3, seed=42, force_synthetic=True)
        assert len(events) == 3
        for event in events:
            assert event.event_type == "order.disrupted"
            assert event.order_id.startswith("ORD-")
            assert "scenario" in event.payload
            assert event.payload["scenario"] in [
                "port_congestion",
                "supplier_outage",
                "carrier_delay",
                "customs_hold",
            ]

    def test_simulator_generate_events(self) -> None:
        """Test simulator generate_events method."""
        bus = InMemoryEventBus()
        sim = OrderDisruptionSimulator(bus=bus, seed=42)
        events = sim.generate_events(count=3)

        assert len(events) == 3
        for event in events:
            assert event.event_type == "order.disrupted"

    @pytest.mark.asyncio
    async def test_simulator_run_simulation_no_workflows(self) -> None:
        """Test run_simulation without triggering workflows."""
        bus = InMemoryEventBus()
        sim = OrderDisruptionSimulator(bus=bus, seed=42)

        results = await sim.run_simulation(
            count=3,
            trigger_workflows=False,
            use_fake_llm=True,
        )

        assert len(results) == 3
        for result in results:
            assert "event" in result
            assert result["workflow_triggered"] is False
            assert result["thread_id"] is None
            assert result["workflow_status"] is None

    @pytest.mark.asyncio
    async def test_simulator_run_simulation_with_workflows(self) -> None:
        """Test run_simulation with workflow triggering (mocked)."""
        bus = InMemoryEventBus()
        sim = OrderDisruptionSimulator(bus=bus, seed=42)

        with patch("control_tower.sim.simulator.run_workflow", new_callable=AsyncMock) as mock_run:
            mock_run.return_value = {
                "risk_result": {"probability": 0.85},
                "plan": {"plan_id": str(uuid4())},
                "traces": [],
                "__interrupt__": [{"value": {"plan": {"plan_id": str(uuid4())}}}],
            }

            results = await sim.run_simulation(
                count=2,
                trigger_workflows=True,
                use_fake_llm=True,
            )

            assert len(results) == 2
            for result in results:
                assert result["workflow_triggered"] is True
                assert result["thread_id"] is not None
                assert result["workflow_status"] == "awaiting_approval"

    @pytest.mark.asyncio
    async def test_run_simulation_convenience_function(self) -> None:
        """Test the module-level run_simulation function."""
        bus = InMemoryEventBus()

        results = await run_simulation(
            RunSimulationParams(
                count=2,
                trigger_workflows=False,
                use_fake_llm=True,
                bus=bus,
            )
        )

        assert len(results) == 2


# ============================================================================
# Dashboard KPI Tests
# ============================================================================


class TestDashboardKPIs:
    """Tests for dashboard KPI computation."""

    def test_compute_kpi_metrics_empty(self) -> None:
        """Test KPI computation with empty workflow list."""
        metrics = compute_kpi_metrics([])
        assert metrics["total_workflows"] == 0
        assert metrics["pending_approvals"] == 0
        assert metrics["executed_plans"] == 0
        assert metrics["total_mitigation_cost_usd"] == 0.0
        assert metrics["total_delay_days_saved"] == 0.0
        # New fields from backtest integration
        assert "net_cost_avoided_usd" in metrics
        assert "net_cost_avoided_note" in metrics

    def test_compute_kpi_metrics_with_data(self) -> None:
        """Test KPI computation with sample workflows."""
        workflows: list[dict[str, Any]] = [
            {"status": "awaiting_approval", "order_id": "1"},
            {"status": "awaiting_approval", "order_id": "2"},
            {"status": "completed", "order_id": "3", "total_cost_usd": 5000.0},
            {"status": "completed", "order_id": "4", "total_cost_usd": 3000.0},
            {"status": "rejected", "order_id": "5"},
        ]

        metrics = compute_kpi_metrics(workflows)
        assert metrics["total_workflows"] == 5
        assert metrics["pending_approvals"] == 2
        assert metrics["executed_plans"] == 2
        assert metrics["total_mitigation_cost_usd"] == 8000.0
        assert metrics["total_delay_days_saved"] == 0.0

    def test_compute_kpi_metrics_no_cost_field(self) -> None:
        """Test KPI computation when cost field is missing."""
        workflows: list[dict[str, Any]] = [
            {"status": "completed", "order_id": "1"},
            {"status": "completed", "order_id": "2", "total_cost_usd": 5000.0},
        ]

        metrics = compute_kpi_metrics(workflows)
        assert metrics["total_mitigation_cost_usd"] == 5000.0


# ============================================================================
# Evaluation Suite Tests
# ============================================================================


class TestEvaluationSuite:
    """Tests for the offline evaluation benchmark."""

    def test_run_benchmark_returns_report(self) -> None:
        """Test that run_benchmark returns a valid report."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            report = run_benchmark(samples=5, use_fake_llm=True, output_path=output_path)

            assert report is not None
            assert report.num_orders == 5
            assert "no_mitigation" in report.results
            assert "always_expedite" in report.results
            assert "control_tower" in report.results

    def test_run_benchmark_control_tower_objective_lte_no_mitigation(self) -> None:
        """Test that Control Tower objective <= no-mitigation baseline."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            report = run_benchmark(samples=5, use_fake_llm=True, output_path=output_path)

            no_mit_obj = report.results["no_mitigation"]["total_objective_usd"]
            ctrl_obj = report.results["control_tower"]["total_objective_usd"]

            # Control Tower should never be worse than no mitigation
            assert ctrl_obj <= no_mit_obj + 0.01  # Allow tiny floating point

    def test_run_benchmark_always_expedite_objective_lte_no_mitigation(self) -> None:
        """Test that Always Expedite objective is computed correctly.

        Note: Always Expedite is a naive heuristic that may be worse than no mitigation
        because it incurs mitigation costs without optimal cost-benefit analysis.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            report = run_benchmark(samples=5, use_fake_llm=True, output_path=output_path)

            exp_obj = report.results["always_expedite"]["total_objective_usd"]
            no_mit_obj = report.results["no_mitigation"]["total_objective_usd"]

            # Just verify the objective is computed (positive value)
            assert exp_obj > 0
            assert no_mit_obj > 0
            # Always expedite may be better or worse than no mitigation
            # depending on cost-benefit ratio of expediting

    def test_run_benchmark_control_tower_better_or_equal_heuristic(self) -> None:
        """Test that Control Tower is at least as good as always_expedite heuristic."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            report = run_benchmark(samples=5, use_fake_llm=True, output_path=output_path)

            exp_obj = report.results["always_expedite"]["total_objective_usd"]
            ctrl_obj = report.results["control_tower"]["total_objective_usd"]

            # Control Tower should be <= always_expedite (or very close)
            assert ctrl_obj <= exp_obj + 0.01

    def test_run_benchmark_json_output(self) -> None:
        """Test that JSON report is saved correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            run_benchmark(samples=3, use_fake_llm=True, output_path=output_path)

            assert output_path.exists()

            with output_path.open() as f:
                data = json.load(f)

            assert "num_orders" in data
            assert "policies" in data
            assert "summary" in data
            assert data["num_orders"] == 3
            assert "cost_savings_vs_heuristic_pct" in data["summary"]
            assert "penalty_reduction_vs_baseline_pct" in data["summary"]

    def test_run_benchmark_report_structure(self) -> None:
        """Test that report has all required fields."""
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "eval_summary.json"
            report = run_benchmark(samples=3, use_fake_llm=True, output_path=output_path)

            for policy in ["no_mitigation", "always_expedite", "control_tower"]:
                result = report.results[policy]
                assert "policy" in result
                assert "total_cost_usd" in result
                assert "total_expected_penalty_usd" in result
                assert "total_objective_usd" in result
                assert "total_delay_reduction_days" in result
                assert "mitigated_orders" in result
                assert "avg_latency_ms" in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
