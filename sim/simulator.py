"""Disruption Simulator for the Control Tower.

Generates synthetic disruption events for testing and demonstration.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pandas as pd

__all__ = [
    "DisruptionScenario",
    "OrderDisruptionSimulator",
    "RunSimulationParams",
    "generate_events",
    "run_simulation",
    "_load_test_order_indices",
    "_load_orders_from_parquet",
    "_get_orders",
    "_generate_disruption_event",
    "SYNTHETIC_ORDERS",
]

from agents.graph import run_workflow
from core.config import get_risk_threshold
from events.bus import ControlTowerEvent, InMemoryEventBus, get_event_bus

log = logging.getLogger(__name__)

# Disruption scenario types
DisruptionScenario = Literal[
    "port_congestion",
    "supplier_outage",
    "carrier_delay",
    "customs_hold",
]

# Default synthetic orders (fallback when parquet not available)
SYNTHETIC_ORDERS: list[dict[str, Any]] = [
    {
        "order_id": "ORD-1001",
        "region": "East Asia",
        "country": "China",
        "category": "Semiconductors",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 14,
        "quantity": 5000,
        "sales": 50000.0,
        "promised_delivery_date": datetime(2024, 2, 15, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1002",
        "region": "Southeast Asia",
        "country": "Vietnam",
        "category": "Passive Components",
        "shipping_mode": "Express",
        "scheduled_shipping_days": 7,
        "quantity": 20000,
        "sales": 25000.0,
        "promised_delivery_date": datetime(2024, 2, 10, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1003",
        "region": "East Asia",
        "country": "Taiwan",
        "category": "Connectors",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 21,
        "quantity": 10000,
        "sales": 15000.0,
        "promised_delivery_date": datetime(2024, 2, 20, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1004",
        "region": "Europe",
        "country": "Germany",
        "category": "Sensors",
        "shipping_mode": "Overnight",
        "scheduled_shipping_days": 3,
        "quantity": 2000,
        "sales": 30000.0,
        "promised_delivery_date": datetime(2024, 2, 8, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1005",
        "region": "North America",
        "country": "USA",
        "category": "Memory",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 5,
        "quantity": 8000,
        "sales": 40000.0,
        "promised_delivery_date": datetime(2024, 2, 12, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1006",
        "region": "South Asia",
        "country": "India",
        "category": "PCB & Assembly",
        "shipping_mode": "Express",
        "scheduled_shipping_days": 10,
        "quantity": 3000,
        "sales": 12000.0,
        "promised_delivery_date": datetime(2024, 2, 18, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1007",
        "region": "East Asia",
        "country": "South Korea",
        "category": "Semiconductors",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 14,
        "quantity": 6000,
        "sales": 60000.0,
        "promised_delivery_date": datetime(2024, 2, 22, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1008",
        "region": "Southeast Asia",
        "country": "Malaysia",
        "category": "Electromechanical",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 14,
        "quantity": 4000,
        "sales": 18000.0,
        "promised_delivery_date": datetime(2024, 2, 16, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1009",
        "region": "Europe",
        "country": "Netherlands",
        "category": "Optoelectronics",
        "shipping_mode": "Express",
        "scheduled_shipping_days": 7,
        "quantity": 1500,
        "sales": 22000.0,
        "promised_delivery_date": datetime(2024, 2, 14, tzinfo=UTC),
    },
    {
        "order_id": "ORD-1010",
        "region": "North America",
        "country": "Mexico",
        "category": "Power Management",
        "shipping_mode": "Standard",
        "scheduled_shipping_days": 7,
        "quantity": 7000,
        "sales": 35000.0,
        "promised_delivery_date": datetime(2024, 2, 11, tzinfo=UTC),
    },
]


def _load_test_order_indices(seed: int = 42, max_orders: int = 100) -> list[str]:
    """Load available order indices from test.parquet as strings.

    Args:
        seed: Random seed for reproducible sampling.
        max_orders: Maximum number of order indices to return.

    Returns:
        List of order indices as strings, deterministically sampled.
    """
    parquet_path = Path("data/processed/test.parquet")
    if not parquet_path.exists():
        return []

    try:
        df = pd.read_parquet(parquet_path)
        # Use row indices as order IDs (as strings)
        all_indices = [str(i) for i in range(len(df))]
        # Deterministic sampling using seed
        rng = random.Random(seed)
        sampled_count = min(max_orders, len(all_indices))
        sampled_indices = rng.sample(all_indices, k=sampled_count)
    except Exception as e:
        log.warning("Failed to load order indices from parquet: %s", e)
        return []
    else:
        return sampled_indices


def _load_orders_from_parquet(seed: int = 42, max_orders: int = 20) -> list[dict[str, Any]] | None:
    """Load orders from processed test parquet file.

    Args:
        seed: Random seed for reproducible sampling.
        max_orders: Maximum number of orders to load.

    Returns:
        List of order dictionaries or None if file not found.
    """
    parquet_path = Path("data/processed/test.parquet")
    if not parquet_path.exists():
        return None

    try:
        df = pd.read_parquet(parquet_path)
        # Deterministic sampling of row indices
        rng = random.Random(seed)
        max_rows = min(max_orders, len(df))
        sampled_indices = rng.sample(range(len(df)), k=max_rows)

        orders = []
        for idx in sampled_indices:
            row = df.iloc[idx]
            orders.append(
                {
                    "order_id": str(idx),
                    "region": row.get("order_region", "Unknown"),
                    "country": row.get("order_country", "Unknown"),
                    "category": row.get("category", "Unknown"),
                    "shipping_mode": row.get("shipping_mode", "Standard"),
                    "scheduled_shipping_days": int(row.get("scheduled_shipping_days", 7)),
                    "quantity": int(row.get("quantity", 100)),
                    "sales": float(row.get("sales", 1000.0)),
                    "promised_delivery_date": datetime.now(UTC) + timedelta(days=14),
                }
            )
        return orders  # noqa: TRY300
    except Exception as e:
        log.warning("Failed to load orders from parquet: %s", e)
        return None


def _get_orders(force_synthetic: bool = False, seed: int = 42) -> list[dict[str, Any]]:
    """Get orders from parquet (sampled) or fallback to synthetic."""
    if force_synthetic:
        return SYNTHETIC_ORDERS
    orders = _load_orders_from_parquet(seed=seed)
    if orders is not None:
        return orders
    return SYNTHETIC_ORDERS


def _generate_disruption_event(
    order: dict[str, Any],
    scenario: DisruptionScenario,
    seed: int | None = None,
) -> ControlTowerEvent:
    """Generate a disruption event for an order.

    Args:
        order: Order dictionary.
        scenario: Type of disruption scenario.
        seed: Optional seed for deterministic generation.

    Returns:
        ControlTowerEvent representing the disruption.
    """
    rng = random.Random(seed) if seed is not None else random

    # Deterministic event_id based on seed
    event_id = f"evt-{seed:08x}-{rng.getrandbits(32):08x}" if seed is not None else str(uuid4())
    order_id = order["order_id"]

    scenario_details: dict[DisruptionScenario, dict[str, Any]] = {
        "port_congestion": {
            "title": f"Port congestion at {order['country']} port",
            "summary": f"Severe congestion at major {order['country']} port delaying all outbound shipments by 5-10 days. "
            f"Affecting {order['category']} shipments from {order['region']}.",
            "delay_days": rng.uniform(5, 10),
            "severity": "high",
        },
        "supplier_outage": {
            "title": f"Supplier outage in {order['country']}",
            "summary": f"Primary supplier for {order['category']} in {order['country']} experienced unplanned outage. "
            f"Production halted for 7-14 days. No alternate source immediately available.",
            "delay_days": rng.uniform(7, 14),
            "severity": "critical",
        },
        "carrier_delay": {
            "title": f"Carrier delay on {order['region']} route",
            "summary": f"Major carrier announced service disruption on {order['region']} trade lane. "
            f"Vessel schedule reliability dropped below 40%. Expected recovery in 3-7 days.",
            "delay_days": rng.uniform(3, 7),
            "severity": "medium",
        },
        "customs_hold": {
            "title": f"Customs hold at {order['country']} border",
            "summary": f"Enhanced customs inspection at {order['country']} border causing 4-8 day clearance delays. "
            f"Documentation requirements changed for {order['category']} category.",
            "delay_days": rng.uniform(4, 8),
            "severity": "medium",
        },
    }

    detail = scenario_details[scenario]

    payload = {
        "scenario": scenario,
        "title": detail["title"],
        "summary": detail["summary"],
        "estimated_delay_days": round(detail["delay_days"], 1),
        "severity": detail["severity"],
        "affected_region": order["region"],
        "affected_country": order["country"],
        "affected_category": order["category"],
        "order_value_usd": order["sales"],
        "quantity": order["quantity"],
    }

    return ControlTowerEvent(
        event_id=event_id,
        event_type="order.disrupted",
        order_id=order_id,
        payload=payload,
        timestamp=datetime.now(UTC),
    )


def generate_events(
    count: int = 5, seed: int = 42, force_synthetic: bool = False
) -> list[ControlTowerEvent]:
    """Generate a list of disruption events.

    Args:
        count: Number of events to generate.
        seed: Random seed for deterministic generation.
        force_synthetic: If True, use synthetic orders for deterministic testing.

    Returns:
        List of ControlTowerEvent objects.
    """
    orders = _get_orders(force_synthetic=force_synthetic, seed=seed)
    scenarios: list[DisruptionScenario] = [
        "port_congestion",
        "supplier_outage",
        "carrier_delay",
        "customs_hold",
    ]

    rng = random.Random(seed)
    events = []

    for i in range(count):
        order = rng.choice(orders)
        scenario = rng.choice(scenarios)
        # Use a deterministic seed per event
        event_seed = seed + i * 1000
        event = _generate_disruption_event(order, scenario, seed=event_seed)
        events.append(event)

    return events


class OrderDisruptionSimulator:
    """Simulator for generating and publishing disruption events."""

    def __init__(
        self, bus: InMemoryEventBus | None = None, seed: int = 42, force_synthetic: bool = False
    ) -> None:
        """Initialize the simulator.

        Args:
            bus: Optional event bus to publish to (uses default if not provided).
            seed: Random seed for deterministic generation.
            force_synthetic: If True, use synthetic orders for deterministic testing.
        """
        self._bus = bus or get_event_bus()
        self._seed = seed
        self._force_synthetic = force_synthetic
        self._orders = _get_orders(force_synthetic=force_synthetic, seed=seed)

    def generate_events(self, count: int = 5) -> list[ControlTowerEvent]:
        """Generate disruption events without publishing.

        Args:
            count: Number of events to generate.

        Returns:
            List of generated events.
        """
        return generate_events(count=count, seed=self._seed, force_synthetic=self._force_synthetic)

    async def run_simulation(
        self,
        count: int = 5,
        trigger_workflows: bool = False,
        use_fake_llm: bool = True,
        bus: InMemoryEventBus | None = None,
    ) -> list[dict[str, Any]]:
        """Run a simulation generating events and optionally triggering workflows.

        Args:
            count: Number of events to generate.
            trigger_workflows: If True, run workflow for each disrupted order.
            use_fake_llm: Whether to use FakeLLM for workflows.
            bus: Optional event bus override.

        Returns:
            List of result dictionaries with event and workflow info.
        """
        target_bus = bus or self._bus
        events = self.generate_events(count=count)
        results = []

        for event in events:
            # Publish the disruption event
            await target_bus.publish(event)

            result = {
                "event": event.model_dump(mode="json"),
                "workflow_triggered": False,
                "thread_id": None,
                "workflow_status": None,
            }

            if trigger_workflows:
                order_id = event.order_id
                thread_id = f"sim-{order_id}-{event.event_id[:8]}"

                try:
                    workflow_result = await run_workflow(
                        order_id=order_id,
                        thread_id=thread_id,
                        use_fake_llm=use_fake_llm,
                        max_budget_usd=15000.0,
                        risk_threshold=get_risk_threshold(),
                    )

                    # Check if workflow paused at interrupt
                    status = (
                        "awaiting_approval" if "__interrupt__" in workflow_result else "completed"
                    )

                    # Publish workflow event
                    workflow_event = ControlTowerEvent(
                        event_id=str(uuid4()),
                        event_type=f"workflow.{status}",
                        order_id=order_id,
                        payload={
                            "thread_id": thread_id,
                            "status": status,
                            "risk_probability": workflow_result.get("risk_result", {}).get(
                                "probability", 0.0
                            )
                            if workflow_result.get("risk_result")
                            else 0.0,
                        },
                        timestamp=datetime.now(UTC),
                    )
                    await target_bus.publish(workflow_event)

                    result["workflow_triggered"] = True
                    result["thread_id"] = thread_id
                    result["workflow_status"] = status

                except Exception as e:
                    log.exception("Workflow failed for order %s", order_id)
                    result["workflow_status"] = "error"
                    result["error"] = str(e)

            results.append(result)

        return results


@dataclass(frozen=True)
class RunSimulationParams:
    """Parameters for run_simulation convenience function."""

    count: int = 5
    trigger_workflows: bool = False
    use_fake_llm: bool = True
    bus: InMemoryEventBus | None = None
    force_synthetic: bool = False
    seed: int = 42


async def run_simulation(
    params: RunSimulationParams | None = None,
    *,
    count: int = 5,
    trigger_workflows: bool = False,
    use_fake_llm: bool = True,
    bus: InMemoryEventBus | None = None,
    force_synthetic: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Convenience function to run simulation with default simulator.

    Args:
        params: Simulation parameters (RunSimulationParams object).
        count: Number of events to generate.
        trigger_workflows: If True, run workflow for each disrupted order.
        use_fake_llm: Whether to use FakeLLM for workflows.
        bus: Optional event bus override.
        force_synthetic: If True, use synthetic orders for deterministic testing.
        seed: Random seed for deterministic generation.

    Returns:
        List of result dictionaries.
    """
    # Support both RunSimulationParams object and keyword arguments
    if params is not None:
        # Extract from RunSimulationParams object
        count = params.count
        trigger_workflows = params.trigger_workflows
        use_fake_llm = params.use_fake_llm
        bus = params.bus
        force_synthetic = params.force_synthetic
        seed = params.seed

    simulator = OrderDisruptionSimulator(
        bus=bus, force_synthetic=force_synthetic, seed=seed
    )
    return await simulator.run_simulation(
        count=count,
        trigger_workflows=trigger_workflows,
        use_fake_llm=use_fake_llm,
        bus=bus,
    )


def main() -> int:
    """CLI entrypoint for the simulator."""
    parser = argparse.ArgumentParser(description="Control Tower Disruption Simulator")
    parser.add_argument(
        "--count",
        type=int,
        default=5,
        help="Number of disruption events to generate (default: 5)",
    )
    parser.add_argument(
        "--trigger-workflows",
        action="store_true",
        help="Trigger workflows for each disrupted order",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        default=True,
        help="Use FakeLLM for workflows (default: True)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic generation (default: 42)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    print("=" * 70)
    print("CONTROL TOWER - DISRUPTION SIMULATOR")
    print("=" * 70)
    print()

    async def _run() -> int:
        simulator = OrderDisruptionSimulator(seed=args.seed)
        results = await simulator.run_simulation(
            count=args.count,
            trigger_workflows=args.trigger_workflows,
            use_fake_llm=args.fake_llm,
        )

        print(f"Generated {len(results)} disruption events:")
        print()

        for i, result in enumerate(results, 1):
            event = result["event"]
            payload = event["payload"]
            print(f"  [{i}] {payload['title']}")
            print(f"      Event ID: {event['event_id']}")
            print(f"      Order ID: {event['order_id']}")
            print(f"      Scenario: {payload['scenario']}")
            print(f"      Severity: {payload['severity']}")
            print(f"      Est. Delay: {payload['estimated_delay_days']:.1f} days")
            print(f"      Region: {payload['affected_region']} ({payload['affected_country']})")
            print(f"      Category: {payload['affected_category']}")
            print(f"      Order Value: ${payload['order_value_usd']:,.2f}")

            if result["workflow_triggered"]:
                print(
                    f"      Workflow: TRIGGERED (thread_id={result['thread_id']}, status={result['workflow_status']})"
                )
            print()

        print("Simulation completed successfully!")
        return 0

    try:
        return asyncio.run(_run())
    except Exception:
        log.exception("Simulation failed")
        return 1


if __name__ == "__main__":
    import sys

    sys.exit(main())
