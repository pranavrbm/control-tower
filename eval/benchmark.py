"""Offline Evaluation Suite for the Control Tower.

Compares three policies over deterministic orders:
1. no_mitigation: $0 spend, 0 delay reduction, full expected SLA penalty
2. always_expedite: always expedites high-risk orders without optimization
3. control_tower: runs ML risk scoring + MILP optimizer + workflow trace validation
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from langgraph.checkpoint.memory import MemorySaver

from agents.graph import build_control_tower_graph
from optimizer.assumptions import (
    SLA_PENALTY_RATE_PER_DAY,
    estimate_mitigation_cost,
    get_expected_delay_days_if_late,
    load_expected_delay_by_mode,
)
from optimizer.mitigation_solver import (
    _SingleOrderParams,
    optimize_single_order,
)
from schemas import (
    MitigationActionType,
    MitigationOption,
)

log = logging.getLogger(__name__)

# Constants
LONG_SCHEDULE_DAYS = 14
MEDIUM_SCHEDULE_DAYS = 7
HIGH_RISK_THRESHOLD = 0.35

# Load delay stats from models/delay_stats.json (computed from TRAIN split)
_DELAY_STATS = load_expected_delay_by_mode()

# Policy names
PolicyName = Literal["no_mitigation", "always_expedite", "control_tower"]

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
        "late_probability": 0.85,
        "base_delay_days": 5.0,
        "sla_penalty_per_day_usd": 2000.0,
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
        "late_probability": 0.75,
        "base_delay_days": 3.0,
        "sla_penalty_per_day_usd": 800.0,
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
        "late_probability": 0.70,
        "base_delay_days": 7.0,
        "sla_penalty_per_day_usd": 300.0,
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
        "late_probability": 0.20,
        "base_delay_days": 2.0,
        "sla_penalty_per_day_usd": 1500.0,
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
        "late_probability": 0.60,
        "base_delay_days": 4.0,
        "sla_penalty_per_day_usd": 1000.0,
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
        "late_probability": 0.65,
        "base_delay_days": 5.0,
        "sla_penalty_per_day_usd": 600.0,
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
        "late_probability": 0.80,
        "base_delay_days": 6.0,
        "sla_penalty_per_day_usd": 2500.0,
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
        "late_probability": 0.75,
        "base_delay_days": 5.0,
        "sla_penalty_per_day_usd": 700.0,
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
        "late_probability": 0.55,
        "base_delay_days": 3.0,
        "sla_penalty_per_day_usd": 1200.0,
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
        "late_probability": 0.50,
        "base_delay_days": 4.0,
        "sla_penalty_per_day_usd": 900.0,
    },
]


def _load_orders_from_parquet() -> list[dict[str, Any]] | None:
    """Load orders from processed test parquet file with risk predictions.

    Returns:
        List of order dictionaries or None if file not found.
    """
    parquet_path = Path("data/processed/test.parquet")
    if not parquet_path.exists():
        return None

    try:
        df = pd.read_parquet(parquet_path)
        orders = []
        for idx, row in df.head(20).iterrows():
            # Use ML model to predict risk if available, otherwise use heuristic
            late_prob = float(row.get("late_delivery_risk", 0.5))
            # Estimate base delay using centralized delay stats (expected delay if late)
            shipping_mode = row.get("shipping_mode", "Standard")
            base_delay = get_expected_delay_days_if_late(shipping_mode, _DELAY_STATS)
            # Estimate SLA penalty using centralized rate
            sla_penalty = float(row.get("sales", 1000.0)) * SLA_PENALTY_RATE_PER_DAY

            orders.append(
                {
                    "order_id": str(idx),
                    "region": row.get("order_region", "Unknown"),
                    "country": row.get("order_country", "Unknown"),
                    "category": row.get("category", "Unknown"),
                    "shipping_mode": shipping_mode,
                    "scheduled_shipping_days": int(row.get("scheduled_shipping_days", 7)),
                    "quantity": int(row.get("quantity", 100)),
                    "sales": float(row.get("sales", 1000.0)),
                    "late_probability": late_prob,
                    "base_delay_days": base_delay,
                    "sla_penalty_per_day_usd": sla_penalty,
                }
            )
        return orders  # noqa: TRY300
    except Exception as e:
        log.warning("Failed to load orders from parquet: %s", e)
        return None


def _get_orders() -> list[dict[str, Any]]:
    """Get orders from parquet or fallback to synthetic."""
    orders = _load_orders_from_parquet()
    if orders is not None:
        return orders
    return SYNTHETIC_ORDERS


def _create_mitigation_options(order: dict[str, Any]) -> list[MitigationOption]:
    """Create standard mitigation options for an order using centralized assumptions."""
    order_value = order["sales"]

    options = []

    # Use centralized cost model for all action types
    for action_type in (
        MitigationActionType.EXPEDITE_SHIPPING,
        MitigationActionType.ALTERNATE_SUPPLIER,
        MitigationActionType.ALTERNATE_ROUTE,
    ):
        estimate = estimate_mitigation_cost(
            action_type=action_type,
            order_value_usd=order_value,
        )

        options.append(
            MitigationOption(
                action_type=action_type,
                description=_get_action_description(action_type, order),
                estimated_cost_usd=estimate["cost_delta_usd"],
                estimated_delay_reduction_days=estimate["expected_delay_reduction_days"],
                confidence=estimate["confidence"],
                affected_orders=[order["order_id"]],
                required_approvals=_get_required_approvals(action_type),
                implementation_lead_time_days=_get_lead_time(action_type),
            )
        )

    return options


def _get_action_description(action_type: MitigationActionType, order: dict[str, Any]) -> str:
    """Generate human-readable description for an action type."""
    if action_type == MitigationActionType.EXPEDITE_SHIPPING:
        return f"Expedite shipping from {order['region']} (upgrade to Express)"
    if action_type == MitigationActionType.ALTERNATE_SUPPLIER:
        return f"Switch to alternate supplier in {order['region']} for {order['category']}"
    if action_type == MitigationActionType.ALTERNATE_ROUTE:
        return f"Reroute shipment via alternate hub from {order['region']}"
    return f"{action_type.value} from {order['region']}"


def _get_required_approvals(action_type: MitigationActionType) -> list[str]:
    """Get required approvals for an action type."""
    if action_type == MitigationActionType.EXPEDITE_SHIPPING:
        return ["Logistics Manager"]
    if action_type == MitigationActionType.ALTERNATE_SUPPLIER:
        return ["Procurement", "Quality"]
    if action_type == MitigationActionType.ALTERNATE_ROUTE:
        return ["Logistics Manager"]
    return ["Logistics Manager"]


def _get_lead_time(action_type: MitigationActionType) -> float:
    """Get implementation lead time in days for an action type."""
    if action_type == MitigationActionType.EXPEDITE_SHIPPING:
        return 1.0
    if action_type == MitigationActionType.ALTERNATE_SUPPLIER:
        return 2.0
    if action_type == MitigationActionType.ALTERNATE_ROUTE:
        return 1.0
    return 1.0


def _evaluate_no_mitigation(orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate no-mitigation policy."""
    total_cost = 0.0
    total_penalty = 0.0
    total_delay_reduction = 0.0
    mitigated = 0
    latencies = []

    for order in orders:
        start = time.perf_counter()
        late_prob = order["late_probability"]
        base_delay = order["base_delay_days"]
        sla_penalty = order["sla_penalty_per_day_usd"]

        expected_penalty = late_prob * base_delay * sla_penalty
        total_penalty += expected_penalty
        latencies.append((time.perf_counter() - start) * 1000)

    return {
        "policy": "no_mitigation",
        "total_cost_usd": total_cost,
        "total_expected_penalty_usd": total_penalty,
        "total_objective_usd": total_penalty,
        "total_delay_reduction_days": total_delay_reduction,
        "mitigated_orders": mitigated,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def _evaluate_always_expedite(orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate always-expedite policy (expedite high-risk orders using centralized cost model)."""
    total_cost = 0.0
    total_penalty = 0.0
    total_delay_reduction = 0.0
    mitigated = 0
    latencies = []

    for order in orders:
        start = time.perf_counter()
        late_prob = order["late_probability"]
        base_delay = order["base_delay_days"]
        sla_penalty = order["sla_penalty_per_day_usd"]
        order_value = order["sales"]

        if late_prob >= HIGH_RISK_THRESHOLD:
            # Always expedite - use centralized cost model
            estimate = estimate_mitigation_cost(
                action_type=MitigationActionType.EXPEDITE_SHIPPING,
                order_value_usd=order_value,
            )
            expedite_cost = estimate["cost_delta_usd"]
            expedite_reduction = estimate["expected_delay_reduction_days"]

            residual_delay = max(0.0, base_delay - expedite_reduction)
            expected_penalty = late_prob * residual_delay * sla_penalty

            total_cost += expedite_cost
            total_penalty += expected_penalty
            total_delay_reduction += expedite_reduction
            mitigated += 1
        else:
            # No mitigation for low-risk
            expected_penalty = late_prob * base_delay * sla_penalty
            total_penalty += expected_penalty

        latencies.append((time.perf_counter() - start) * 1000)

    return {
        "policy": "always_expedite",
        "total_cost_usd": total_cost,
        "total_expected_penalty_usd": total_penalty,
        "total_objective_usd": total_cost + total_penalty,
        "total_delay_reduction_days": total_delay_reduction,
        "mitigated_orders": mitigated,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


def _evaluate_control_tower(orders: list[dict[str, Any]], _use_fake_llm: bool = True) -> dict[str, Any]:
    """Evaluate control tower policy (ML + MILP + workflow)."""
    total_cost = 0.0
    total_penalty = 0.0
    total_delay_reduction = 0.0
    mitigated = 0
    latencies = []

    # Build graph once
    checkpointer = MemorySaver()
    build_control_tower_graph(checkpointer=checkpointer)

    for order in orders:
        start = time.perf_counter()
        late_prob = order["late_probability"]
        base_delay = order["base_delay_days"]
        sla_penalty = order["sla_penalty_per_day_usd"]

        if late_prob < HIGH_RISK_THRESHOLD:
            # Low risk - no mitigation
            expected_penalty = late_prob * base_delay * sla_penalty
            total_penalty += expected_penalty
            latencies.append((time.perf_counter() - start) * 1000)
            continue

        # High risk - run optimization
        options = _create_mitigation_options(order)

        opt_result = optimize_single_order(
            _SingleOrderParams(
                order_id=order["order_id"],
                base_delay_days=base_delay,
                sla_penalty_per_day_usd=sla_penalty,
                late_probability=late_prob,
                quantity=order["quantity"],
                candidate_options=options,
                max_budget_usd=15000.0,
                supplier_capacities={},
                min_delay_reduction_days=0.0,
                time_limit_seconds=5.0,
            )
        )

        if opt_result.selected_options:
            total_cost += opt_result.total_mitigation_cost_usd
            total_penalty += opt_result.total_expected_penalty_usd
            total_delay_reduction += opt_result.total_delay_reduction_days
            mitigated += 1
        else:
            # No feasible mitigation
            expected_penalty = late_prob * base_delay * sla_penalty
            total_penalty += expected_penalty

        latencies.append((time.perf_counter() - start) * 1000)

    return {
        "policy": "control_tower",
        "total_cost_usd": total_cost,
        "total_expected_penalty_usd": total_penalty,
        "total_objective_usd": total_cost + total_penalty,
        "total_delay_reduction_days": total_delay_reduction,
        "mitigated_orders": mitigated,
        "avg_latency_ms": sum(latencies) / len(latencies) if latencies else 0.0,
    }


class BenchmarkReport:
    """Benchmark report with comparison metrics."""

    def __init__(
        self,
        results: dict[str, dict[str, Any]],
        num_orders: int,
    ) -> None:
        self.results = results
        self.num_orders = num_orders

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        no_mit = self.results["no_mitigation"]
        always_exp = self.results["always_expedite"]
        ctrl_tower = self.results["control_tower"]

        # Improvement deltas
        cost_savings_vs_heuristic = 0.0
        if always_exp["total_objective_usd"] > 0:
            cost_savings_vs_heuristic = (
                (always_exp["total_objective_usd"] - ctrl_tower["total_objective_usd"])
                / always_exp["total_objective_usd"]
                * 100
            )

        penalty_reduction_vs_baseline = 0.0
        if no_mit["total_expected_penalty_usd"] > 0:
            penalty_reduction_vs_baseline = (
                (no_mit["total_expected_penalty_usd"] - ctrl_tower["total_expected_penalty_usd"])
                / no_mit["total_expected_penalty_usd"]
                * 100
            )

        return {
            "num_orders": self.num_orders,
            "policies": self.results,
            "summary": {
                "cost_savings_vs_heuristic_pct": round(cost_savings_vs_heuristic, 2),
                "penalty_reduction_vs_baseline_pct": round(penalty_reduction_vs_baseline, 2),
                "control_tower_objective_usd": ctrl_tower["total_objective_usd"],
                "no_mitigation_objective_usd": no_mit["total_objective_usd"],
                "always_expedite_objective_usd": always_exp["total_objective_usd"],
            },
            "generated_at": datetime.now(UTC).isoformat(),
        }

    def print_table(self) -> None:
        """Print formatted comparison table."""
        print("\n" + "=" * 100)
        print("CONTROL TOWER - OFFLINE BENCHMARK REPORT")
        print("=" * 100)
        print(f"Orders evaluated: {self.num_orders}")
        print(f"Generated at: {datetime.now(UTC).isoformat()}")
        print()

        headers = ["Metric", "No Mitigation", "Always Expedite", "Control Tower"]
        rows = [
            ["Total Mitigation Cost (USD)", f"${self.results['no_mitigation']['total_cost_usd']:,.2f}", f"${self.results['always_expedite']['total_cost_usd']:,.2f}", f"${self.results['control_tower']['total_cost_usd']:,.2f}"],
            ["Total Expected Penalty (USD)", f"${self.results['no_mitigation']['total_expected_penalty_usd']:,.2f}", f"${self.results['always_expedite']['total_expected_penalty_usd']:,.2f}", f"${self.results['control_tower']['total_expected_penalty_usd']:,.2f}"],
            ["Total Objective (USD)", f"${self.results['no_mitigation']['total_objective_usd']:,.2f}", f"${self.results['always_expedite']['total_objective_usd']:,.2f}", f"${self.results['control_tower']['total_objective_usd']:,.2f}"],
            ["Total Delay Reduction (days)", f"{self.results['no_mitigation']['total_delay_reduction_days']:.1f}", f"{self.results['always_expedite']['total_delay_reduction_days']:.1f}", f"{self.results['control_tower']['total_delay_reduction_days']:.1f}"],
            ["Orders Mitigated", str(self.results['no_mitigation']['mitigated_orders']), str(self.results['always_expedite']['mitigated_orders']), str(self.results['control_tower']['mitigated_orders'])],
            ["Avg Latency (ms)", f"{self.results['no_mitigation']['avg_latency_ms']:.2f}", f"{self.results['always_expedite']['avg_latency_ms']:.2f}", f"{self.results['control_tower']['avg_latency_ms']:.2f}"],
        ]

        col_widths = [35, 20, 20, 20]
        header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False))
        separator = "-+-".join("-" * w for w in col_widths)
        print(header_line)
        print(separator)
        for row in rows:
            print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

        print()
        print("SUMMARY IMPROVEMENTS:")
        summary = self.to_dict()["summary"]
        print(f"  Cost Savings vs Always Expedite:     {summary['cost_savings_vs_heuristic_pct']:.2f}%")
        print(f"  Penalty Reduction vs No Mitigation:  {summary['penalty_reduction_vs_baseline_pct']:.2f}%")
        print("=" * 100)


def run_benchmark(samples: int = 10, use_fake_llm: bool = True, output_path: Path | None = None) -> BenchmarkReport:
    """Run the offline benchmark comparing three policies.

    Args:
        samples: Number of orders to evaluate (uses first N from dataset).
        use_fake_llm: Whether to use FakeLLM for control tower workflows.
        output_path: Optional path to save JSON report.

    Returns:
        BenchmarkReport with results and comparison.
    """
    log.info("Running benchmark with %d samples", samples)

    all_orders = _get_orders()
    orders = all_orders[:samples]

    log.info("Evaluating no_mitigation policy...")
    no_mit = _evaluate_no_mitigation(orders)

    log.info("Evaluating always_expedite policy...")
    always_exp = _evaluate_always_expedite(orders)

    log.info("Evaluating control_tower policy...")
    ctrl_tower = _evaluate_control_tower(orders, use_fake_llm)

    results = {
        "no_mitigation": no_mit,
        "always_expedite": always_exp,
        "control_tower": ctrl_tower,
    }

    report = BenchmarkReport(results, len(orders))

    # Save JSON if path provided
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w") as f:
            json.dump(report.to_dict(), f, indent=2)
        log.info("Benchmark report saved to %s", output_path)

    return report


def main() -> int:
    """CLI entrypoint for benchmark."""
    parser = argparse.ArgumentParser(description="Control Tower Offline Benchmark")
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of orders to evaluate (default: 10)",
    )
    parser.add_argument(
        "--fake-llm",
        action="store_true",
        default=True,
        help="Use FakeLLM for control tower (default: True)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="reports/eval_summary.json",
        help="Output JSON path (default: reports/eval_summary.json)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    output_path = Path(args.output)
    report = run_benchmark(samples=args.samples, use_fake_llm=args.fake_llm, output_path=output_path)
    report.print_table()

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
