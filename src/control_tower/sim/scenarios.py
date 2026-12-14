"""Scenario simulation for supply chain disruption what-if analysis.

This module defines named disruption scenarios with bounded risk-uplift rules
and provides functionality to run scenario simulations against test-split orders.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, Literal
from uuid import uuid4

import pandas as pd

from control_tower.core.config import DATA_PROCESSED_DIR, get_risk_threshold
from control_tower.ml.data import DELAY_DAYS_COL, run_pipeline
from control_tower.ml.predict import predict_risk
from control_tower.optimizer.mitigation_solver import (
    OptimizationConstraints,
    OrderMitigationProblem,
    solve_mitigation_plan,
)
from control_tower.optimizer.options import (
    OrderContext,
)
from control_tower.optimizer.options import (
    build_mitigation_options as get_mitigation_options,
)
from control_tower.rag.ingest import (
    CHROMA_DB_PATH,
    NEWS_CSV_PATH,
    ingest_news,
    load_news_from_csv,
    save_news_to_csv,
)
from control_tower.schemas import NewsEvent, NewsEventSeverity, NewsEventType

log = logging.getLogger(__name__)

# Maximum probability cap for risk uplift
MAX_PROBABILITY_CAP: Final[float] = 0.99

# High-risk probability threshold for mitigation consideration
HIGH_RISK_PROBABILITY_THRESHOLD: Final[float] = 0.5

# Scenario severity levels
ScenarioSeverity = Literal["low", "medium", "high", "critical"]


@dataclass(frozen=True, slots=True)
class Scenario:
    """A named disruption scenario with bounded risk-uplift parameters.

    Each scenario defines:
    - Affected regions/countries
    - Duration in days
    - Severity level
    - Risk uplift rule: adds expected delay days and raises calibrated probability
      by a bounded function, capped at MAX_PROBABILITY_CAP (0.99)

    The risk uplift function is: new_prob = min(prob + uplift_factor * (1 - prob), MAX_PROBABILITY_CAP)
    where uplift_factor depends on severity and distance from the epicenter.
    """

    name: str
    display_name: str
    description: str
    affected_regions: list[str]
    affected_countries: list[str]
    duration_days: int
    severity: ScenarioSeverity
    # Uplift parameters (documented assumptions)
    base_delay_increase_days: float  # Base additional delay days for affected orders
    probability_uplift_factor: float  # Multiplier for (1 - prob) to add to probability
    # Example: probability_uplift_factor=0.3 means prob increases by 30% of remaining headroom
    # If prob=0.5, new_prob = min(0.5 + 0.3 * 0.5, 0.99) = min(0.65, 0.99) = 0.65
    # If prob=0.9, new_prob = min(0.9 + 0.3 * 0.1, 0.99) = min(0.93, 0.99) = 0.93

    # Additional metadata
    event_templates: list[dict[str, Any]] = field(default_factory=list)
    # Each template defines a simulated news event to inject


# Predefined scenarios with documented, bounded risk-uplift rules
SCENARIOS: Final[dict[str, Scenario]] = {
    "shanghai_port_closure": Scenario(
        name="shanghai_port_closure",
        display_name="Shanghai Port Closure (10 days)",
        description=(
            "Complete closure of Shanghai and Yangshan ports for 10 days due to lockdown/natural disaster. "
            "All outbound shipments from East China halted. Based on 2022 COVID lockdown precedent."
        ),
        affected_regions=["East Asia", "Shanghai", "Yangshan", "Ningbo"],
        affected_countries=["China"],
        duration_days=10,
        severity="critical",
        base_delay_increase_days=10.0,  # Full duration added to scheduled shipping
        probability_uplift_factor=0.50,  # Strong uplift: prob += 0.5 * (1 - prob)
        event_templates=[
            {
                "title": "Shanghai Port Closure Halts All Outbound Shipments",
                "summary": (
                    "Shanghai and Yangshan ports suspended operations for 10 days due to emergency measures. "
                    "All container terminals closed. Vessel backlog exceeds 200 ships. "
                    "Electronic component exports from East China completely halted. "
                    "Estimated recovery: 10-14 days after reopening for backlog clearance."
                ),
                "event_type": NewsEventType.PORT_CONGESTION,
                "severity": NewsEventSeverity.CRITICAL,
                "affected_countries": ["China"],
                "affected_regions": ["East Asia", "Shanghai", "Yangshan", "Ningbo"],
                "affected_ports": ["Shanghai", "Yangshan", "Ningbo"],
            },
            {
                "title": "Yangshan Deep-Water Port Also Closed - No Alternate Gateway",
                "summary": (
                    "Yangshan deep-water port, typically used as alternate during Shanghai closures, "
                    "also shut down due to shared infrastructure dependencies. "
                    "No viable alternate port within 500km for large container vessels. "
                    "Ningbo-Zhoushan port at 95% capacity, cannot absorb displaced volume."
                ),
                "event_type": NewsEventType.PORT_CONGESTION,
                "severity": NewsEventSeverity.HIGH,
                "affected_countries": ["China"],
                "affected_regions": ["East Asia", "Shanghai", "Zhoushan"],
                "affected_ports": ["Yangshan", "Ningbo"],
            },
            {
                "title": "Semiconductor Wafer Shipments from Shanghai Foundries Stranded",
                "summary": (
                    "SMIC, Hua Hong, and other Shanghai-based foundries report completed wafers "
                    "unable to ship to OSAT providers in Taiwan, Malaysia, and China inland. "
                    "Estimated 50,000+ wafers stuck in fab warehouses. "
                    "Air freight capacity insufficient for volume; ocean-only route blocked."
                ),
                "event_type": NewsEventType.SUPPLIER_ISSUE,
                "severity": NewsEventSeverity.HIGH,
                "affected_countries": ["China"],
                "affected_regions": ["East Asia", "Shanghai", "Zhangjiang", "Pudong"],
                "affected_ports": ["Shanghai", "Pudong"],
            },
        ],
    ),
    "southeast_asia_typhoon": Scenario(
        name="southeast_asia_typhoon",
        display_name="Southeast Asia Super Typhoon",
        description=(
            "Category 5 super typhoon makes landfall across Vietnam and Thailand, "
            "flooding major industrial parks in Bac Ninh, Chonburi, and Penang. "
            "Based on historical Typhoon Haikui (2023) and Yagi (2024) precedents."
        ),
        affected_regions=[
            "Southeast Asia",
            "Bac Ninh",
            "Chonburi",
            "Penang",
            "Hai Duong",
            "Bac Giang",
        ],
        affected_countries=["Vietnam", "Thailand", "Malaysia"],
        duration_days=14,
        severity="high",
        base_delay_increase_days=14.0,  # Production recovery + logistics clearance
        probability_uplift_factor=0.40,  # Strong uplift
        event_templates=[
            {
                "title": "Super Typhoon Batters Vietnam/Thailand Manufacturing Hubs",
                "summary": (
                    "Category 5 typhoon made landfall across northern Vietnam and central Thailand. "
                    "Bac Ninh and Hai Duong industrial parks (Foxconn, Luxshare, Samsung) flooded. "
                    "Chonburi/Eastern Seaboard (Western Digital, Seagate, Dell EMS) without power. "
                    "Estimated 3-4 weeks for full production recovery. Logistics infrastructure severely damaged."
                ),
                "event_type": NewsEventType.WEATHER,
                "severity": NewsEventSeverity.CRITICAL,
                "affected_countries": ["Vietnam", "Thailand"],
                "affected_regions": [
                    "Southeast Asia",
                    "Bac Ninh",
                    "Hai Duong",
                    "Chonburi",
                    "Rayong",
                ],
                "affected_ports": ["Hai Phong", "Cai Mep", "Laem Chabang", "Bangkok"],
            },
            {
                "title": "Penang Floods Disrupt OSAT and Semiconductor Assembly",
                "summary": (
                    "Typhoon outer bands caused severe flooding in Penang, Malaysia. "
                    "ASE, Unisem, and other OSAT providers report facility damage. "
                    "Packaging/test operations for power management ICs, RF components offline. "
                    "Port Klang operations reduced 40% due to yard flooding."
                ),
                "event_type": NewsEventType.WEATHER,
                "severity": NewsEventSeverity.HIGH,
                "affected_countries": ["Malaysia"],
                "affected_regions": ["Southeast Asia", "Penang", "Kulim", "Kedah"],
                "affected_ports": ["Penang", "Port Klang"],
            },
        ],
    ),
    "taiwan_export_restriction": Scenario(
        name="taiwan_export_restriction",
        display_name="Taiwan Advanced Chip Export Restriction",
        description=(
            "Taiwan Ministry of Economic Affairs imposes new export controls on advanced "
            "semiconductor technologies (3nm, 5nm, advanced packaging), requiring licenses "
            "for shipments to specified countries. Based on 2023-2024 precedent."
        ),
        affected_regions=["East Asia", "Hsinchu", "Taichung", "Tainan", "Miaoli"],
        affected_countries=["Taiwan"],
        duration_days=90,  # Regulatory changes persist longer
        severity="high",
        base_delay_increase_days=21.0,  # License processing + compliance
        probability_uplift_factor=0.35,  # Moderate-high uplift
        event_templates=[
            {
                "title": "Taiwan Restricts Export of 3nm/5nm Chips and CoWoS Packaging",
                "summary": (
                    "MOEA announced new export licensing requirements for 3nm and 5nm process nodes "
                    "and advanced packaging (CoWoS, InFO, SoIC). Licenses required for shipments to "
                    "China, Russia, and other restricted entities. TSMC, UMC, Vanguard affected. "
                    "License review estimated at 30-60 days. Retroactive to pending orders."
                ),
                "event_type": NewsEventType.GEOPOLITICAL,
                "severity": NewsEventSeverity.HIGH,
                "affected_countries": ["Taiwan"],
                "affected_regions": ["East Asia", "Hsinchu", "Taichung", "Tainan", "Miaoli"],
                "affected_ports": ["Taichung", "Kaohsiung", "Taipei"],
            },
            {
                "title": "AI Accelerator Chip Shipments Held at Taiwan Customs",
                "summary": (
                    "Customs at Taichung and Kaohsiung ports holding H100/H200, MI300, "
                    "and Blackwell GPU shipments pending license verification. "
                    "NVIDIA, AMD, and cloud providers (AWS, Azure, GCP) shipments affected. "
                    "Estimated 10,000+ advanced chips in customs clearance backlog."
                ),
                "event_type": NewsEventType.REGULATORY,
                "severity": NewsEventSeverity.HIGH,
                "affected_countries": ["Taiwan"],
                "affected_regions": ["East Asia", "Hsinchu", "Taichung"],
                "affected_ports": ["Taichung", "Kaohsiung"],
            },
            {
                "title": "Advanced Packaging Capacity (CoWoS) Now Subject to Export License",
                "summary": (
                    "New rules extend to CoWoS/InFO advanced packaging services. "
                    "TSMC CoWoS capacity for non-Taiwan customers requires individual licenses. "
                    "Small fabless customers (<$10M annual) may qualify for blanket license. "
                    "Packaging queue times increase from 2 weeks to 8-12 weeks."
                ),
                "event_type": NewsEventType.REGULATORY,
                "severity": NewsEventSeverity.MEDIUM,
                "affected_countries": ["Taiwan"],
                "affected_regions": ["East Asia", "Hsinchu", "Taichung", "Miaoli"],
                "affected_ports": ["Taichung", "Kaohsiung"],
            },
        ],
    ),
}


@dataclass(frozen=True, slots=True)
class ScenarioResult:
    """Result of running a scenario simulation."""

    scenario_name: str
    scenario_display_name: str
    affected_order_ids: list[str]
    newly_flagged_order_ids: list[str]
    value_at_risk_before_usd: float
    value_at_risk_after_usd: float
    plan_cost_usd: float
    delay_days_avoided: float
    orders_before: list[dict[str, Any]]
    orders_after: list[dict[str, Any]]
    optimization_explanation: str
    simulated_events_injected: int
    run_timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


def get_scenario(name: str) -> Scenario:
    """Get a scenario by name.

    Args:
        name: Scenario identifier.

    Returns:
        Scenario object.

    Raises:
        KeyError: If scenario not found.
    """
    if name not in SCENARIOS:
        raise KeyError(f"Unknown scenario: {name}. Available: {list(SCENARIOS.keys())}")
    return SCENARIOS[name]


def list_scenarios() -> list[dict[str, Any]]:
    """List all available scenarios with summary info."""
    return [
        {
            "name": s.name,
            "display_name": s.display_name,
            "description": s.description,
            "affected_regions": s.affected_regions,
            "affected_countries": s.affected_countries,
            "duration_days": s.duration_days,
            "severity": s.severity,
        }
        for s in SCENARIOS.values()
    ]


def _load_test_orders() -> pd.DataFrame:
    """Load test split orders from processed parquet.

    Returns:
        DataFrame with test orders and engineered features.
    """
    parquet_path = DATA_PROCESSED_DIR / "test.parquet"
    if not parquet_path.exists():
        # Fallback: run pipeline to generate
        log.info("Test parquet not found, running data pipeline...")
        run_pipeline()

    df = pd.read_parquet(parquet_path)
    log.info("Loaded %d test orders from %s", len(df), parquet_path)
    return df


def _is_order_affected(order_row: pd.Series, scenario: Scenario) -> bool:
    """Check if an order is affected by the scenario.

    Args:
        order_row: Order data row.
        scenario: Scenario definition.

    Returns:
        True if order's region or country matches affected list.
    """
    order_region = str(order_row.get("order_region", "")).strip()
    order_country = str(order_row.get("order_country", "")).strip()

    # Check region match
    for region in scenario.affected_regions:
        if region.lower() in order_region.lower() or order_region.lower() in region.lower():
            return True

    # Check country match
    return any(country.lower() == order_country.lower() for country in scenario.affected_countries)


def _score_order(order_row: pd.Series) -> tuple[float, float]:
    """Get baseline risk prediction for an order.

    Args:
        order_row: Order data row.

    Returns:
        Tuple of (base_probability, base_delay_days).
    """
    order_id = str(order_row.name)
    try:
        risk_result = predict_risk(order_id)
        base_prob = risk_result.probability
        base_delay = float(order_row.get(DELAY_DAYS_COL, 0.0))
        if base_delay <= 0:
            base_delay = float(order_row.get("scheduled_shipping_days", 7.0)) * 0.3
    except Exception as e:
        log.warning("Failed to predict risk for order %s: %s", order_id, e)
        base_prob = 0.1
        base_delay = 3.0
    return base_prob, base_delay


@dataclass(frozen=True, slots=True)
class _OrderRecordData:
    """Data for building order records."""

    order_id: str
    order_row: pd.Series
    base_prob: float
    base_delay: float
    shocked_prob: float
    shocked_delay: float
    was_flagged: bool
    now_flagged: bool
    is_affected: bool


def _build_order_records(data: _OrderRecordData) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build before/after order records for scenario result.

    Args:
        data: Order record data.

    Returns:
        Tuple of (before_record, after_record).
    """
    before_record = {
        "order_id": data.order_id,
        "region": data.order_row.get("order_region", "Unknown"),
        "country": data.order_row.get("order_country", "Unknown"),
        "category": data.order_row.get("category", "Unknown"),
        "probability": round(data.base_prob, 4),
        "delay_days": round(data.base_delay, 1),
        "flagged": data.was_flagged,
        "sales": float(data.order_row.get("sales", 0.0)),
    }

    after_record = {
        "order_id": data.order_id,
        "region": data.order_row.get("order_region", "Unknown"),
        "country": data.order_row.get("order_country", "Unknown"),
        "category": data.order_row.get("category", "Unknown"),
        "probability": round(data.shocked_prob, 4),
        "delay_days": round(data.shocked_delay, 1),
        "flagged": data.now_flagged,
        "sales": float(data.order_row.get("sales", 0.0)),
        "affected": data.is_affected,
    }

    return before_record, after_record


def _run_optimization(
    newly_flagged_order_ids: list[str],
    shocked_probabilities: dict[str, float],
    shocked_delays: dict[str, float],
    weekly_budget_usd: float,
    test_df: pd.DataFrame,
) -> tuple[float, float, str]:
    """Run optimizer on newly flagged orders.

    Args:
        newly_flagged_order_ids: List of order IDs that became flagged.
        shocked_probabilities: Shocked probabilities for all orders.
        shocked_delays: Shocked delays for all orders.
        weekly_budget_usd: Weekly budget for mitigation.
        test_df: DataFrame with test order data for context.

    Returns:
        Tuple of (plan_cost_usd, delay_days_avoided, optimization_explanation).
    """
    if not newly_flagged_order_ids:
        return 0.0, 0.0, "No newly flagged orders to optimize."

    problems = _create_mitigation_problems(
        newly_flagged_order_ids,
        shocked_probabilities,
        shocked_delays,
        test_df,
    )

    if not problems:
        return 0.0, 0.0, "No valid mitigation options for newly flagged orders."

    constraints = OptimizationConstraints(
        max_budget_usd=weekly_budget_usd,
        supplier_capacities={},
        min_delay_reduction_days=0.0,
        require_action_per_order=False,
        time_limit_seconds=30.0,
    )

    result = solve_mitigation_plan(problems, constraints)
    return (
        result.total_mitigation_cost_usd,
        result.total_delay_reduction_days,
        result.explanation,
    )


def _apply_risk_uplift(
    base_probability: float,
    base_delay_days: float,
    scenario: Scenario,
) -> tuple[float, float]:
    """Apply scenario risk uplift to an order.

    The uplift rule is bounded:
    - New probability = min(prob + uplift_factor * (1 - prob), MAX_PROBABILITY_CAP)
    - New delay = base_delay + base_delay_increase_days

    Args:
        base_probability: Original calibrated probability of late delivery.
        base_delay_days: Original expected delay days.
        scenario: Scenario with uplift parameters.

    Returns:
        Tuple of (new_probability, new_delay_days).
    """
    # Bounded probability uplift: prob += factor * (1 - prob), capped at 0.99
    headroom = 1.0 - base_probability
    uplift = scenario.probability_uplift_factor * headroom
    new_probability = min(base_probability + uplift, MAX_PROBABILITY_CAP)

    # Add base delay increase
    new_delay_days = base_delay_days + scenario.base_delay_increase_days

    return new_probability, new_delay_days


def _inject_simulated_events(
    scenario: Scenario,
    chroma_path: Path = CHROMA_DB_PATH,
    csv_path: Path = NEWS_CSV_PATH,
) -> int:
    """Inject simulated news events for the scenario into the retrieval index.

    Events are marked with source_name = "Simulated scenario library" and
    source_url = "simulated://scenario/{scenario_name}/{index}".

    Args:
        scenario: Scenario with event templates.
        chroma_path: Path to ChromaDB.
        csv_path: Path to news CSV.

    Returns:
        Number of events injected.
    """
    # Load existing events from CSV
    existing_events = load_news_from_csv(csv_path)

    # Generate new simulated events
    new_events = []
    base_time = datetime.now(UTC)
    for i, template in enumerate(scenario.event_templates):
        event = NewsEvent(
            event_id=uuid4(),
            title=template["title"],
            summary=template["summary"],
            event_type=template["event_type"],
            severity=template["severity"],
            affected_countries=template["affected_countries"],
            affected_regions=template["affected_regions"],
            affected_ports=template["affected_ports"],
            published_at=base_time,
            source_url=f"simulated://scenario/{scenario.name}/{i}",
            source_name="Simulated scenario library",
            relevance_score=1.0,
            extracted_at=base_time,
        )
        new_events.append(event)

    # Combine and save back to CSV
    all_events = existing_events + new_events
    save_news_to_csv(all_events, csv_path)

    # Re-ingest into ChromaDB (force rebuild)
    ingest_news(csv_path=csv_path, chroma_path=chroma_path, force_rebuild=True)

    log.info("Injected %d simulated events for scenario '%s'", len(new_events), scenario.name)
    return len(new_events)


def _create_mitigation_problems(
    order_ids: list[str],
    probabilities: dict[str, float],
    delay_days: dict[str, float],
    test_df: pd.DataFrame,
) -> list[OrderMitigationProblem]:
    """Create mitigation problems for the optimizer.

    Args:
        order_ids: List of order IDs to create problems for.
        probabilities: Mapping of order_id -> late probability.
        delay_days: Mapping of order_id -> expected delay days.
        test_df: DataFrame with test order data for context.

    Returns:
        List of OrderMitigationProblem objects.
    """
    # Create a lookup for order data by order_id
    order_data = test_df.set_index(test_df.index.astype(str)).to_dict(orient="index")

    problems = []
    for order_id in order_ids:
        prob = probabilities.get(order_id, 0.0)
        delay = delay_days.get(order_id, 0.0)

        # Skip if not high risk
        if prob < HIGH_RISK_PROBABILITY_THRESHOLD or delay <= 0:
            continue

        # Get order data for context
        row = order_data.get(order_id)
        if row is None:
            continue

        # Create OrderContext for build_mitigation_options
        ctx = OrderContext(
            order_id=order_id,
            order_value_usd=float(row.get("sales", 0.0)),
            shipping_mode=str(row.get("shipping_mode", "Standard")),
            region=str(row.get("order_region", "Unknown")),
            category=str(row.get("category", "Unknown")),
            quantity=int(row.get("quantity", 1)),
        )

        # Get candidate options for this order
        candidate_options = get_mitigation_options(ctx=ctx)

        if not candidate_options:
            continue

        # Estimate SLA penalty based on order value (10% of order value per day of delay)
        sla_penalty = ctx.order_value_usd * 0.1

        problem = OrderMitigationProblem(
            order_id=order_id,
            base_delay_days=delay,
            sla_penalty_per_day_usd=sla_penalty,
            late_probability=prob,
            quantity=ctx.quantity,
            candidate_options=candidate_options,
        )
        problems.append(problem)

    return problems


async def run_scenario(
    scenario_name: str,
    weekly_budget_usd: float = 50000.0,
    risk_threshold: float | None = None,
    inject_events: bool = True,
) -> ScenarioResult:
    """Run a scenario simulation against test-split orders.

    Process:
    1. Load test-split orders
    2. Score all orders before shock (baseline)
    3. Apply scenario risk uplift to affected orders
    4. Score all orders after shock
    4. Flag orders crossing the risk threshold
    5. Run optimizer on newly flagged orders under weekly budget
    6. Return comparison metrics

    Args:
        scenario_name: Name of scenario to run.
        weekly_budget_usd: Budget for mitigation optimizer.
        risk_threshold: Threshold for high-risk classification (default: from config).
        inject_events: Whether to inject simulated events into retrieval index.

    Returns:
        ScenarioResult with before/after comparison.
    """
    if risk_threshold is None:
        risk_threshold = get_risk_threshold()

    scenario = get_scenario(scenario_name)

    log.info(
        "Running scenario '%s' (threshold=%.3f, budget=$%.0f)",
        scenario_name,
        risk_threshold,
        weekly_budget_usd,
    )

    # Load test orders
    test_df = _load_test_orders()

    # Score all orders before shock
    orders_before = []
    orders_after = []
    affected_order_ids = []
    newly_flagged_order_ids = []

    base_probabilities: dict[str, float] = {}
    base_delays: dict[str, float] = {}
    shocked_probabilities: dict[str, float] = {}
    shocked_delays: dict[str, float] = {}

    for idx, row in test_df.iterrows():
        order_id = str(idx)

        # Get baseline risk prediction
        base_prob, base_delay = _score_order(row)

        base_probabilities[order_id] = base_prob
        base_delays[order_id] = base_delay

        # Check if order is affected by scenario
        is_affected = _is_order_affected(row, scenario)

        if is_affected:
            affected_order_ids.append(order_id)
            # Apply risk uplift
            new_prob, new_delay = _apply_risk_uplift(base_prob, base_delay, scenario)
            shocked_probabilities[order_id] = new_prob
            shocked_delays[order_id] = new_delay

            # Check if newly flagged (was below threshold, now above)
            was_flagged = base_prob >= risk_threshold
            now_flagged = new_prob >= risk_threshold
            if not was_flagged and now_flagged:
                newly_flagged_order_ids.append(order_id)
        else:
            # Unaffected orders keep baseline
            shocked_probabilities[order_id] = base_prob
            shocked_delays[order_id] = base_delay

        # Build before/after records
        was_flagged = base_prob >= risk_threshold
        now_flagged = shocked_probabilities[order_id] >= risk_threshold
        record_data = _OrderRecordData(
            order_id=order_id,
            order_row=row,
            base_prob=base_prob,
            base_delay=base_delay,
            shocked_prob=shocked_probabilities[order_id],
            shocked_delay=shocked_delays[order_id],
            was_flagged=was_flagged,
            now_flagged=now_flagged,
            is_affected=is_affected,
        )
        before_record, after_record = _build_order_records(record_data)
        orders_before.append(before_record)
        orders_after.append(after_record)

    # Compute Value at Risk (VaR) = probability * order_value
    var_before = sum(o["probability"] * o["sales"] for o in orders_before)
    var_after = sum(o["probability"] * o["sales"] for o in orders_after)

    # Inject simulated events into retrieval index
    simulated_events_injected = 0
    if inject_events:
        simulated_events_injected = _inject_simulated_events(scenario)

    # Run optimizer on newly flagged orders
    plan_cost_usd, delay_days_avoided, optimization_explanation = _run_optimization(
        newly_flagged_order_ids,
        shocked_probabilities,
        shocked_delays,
        weekly_budget_usd,
        test_df,
    )

    return ScenarioResult(
        scenario_name=scenario.name,
        scenario_display_name=scenario.display_name,
        affected_order_ids=affected_order_ids,
        newly_flagged_order_ids=newly_flagged_order_ids,
        value_at_risk_before_usd=round(var_before, 2),
        value_at_risk_after_usd=round(var_after, 2),
        plan_cost_usd=round(plan_cost_usd, 2),
        delay_days_avoided=round(delay_days_avoided, 2),
        orders_before=orders_before,
        orders_after=orders_after,
        optimization_explanation=optimization_explanation,
        simulated_events_injected=simulated_events_injected,
    )
