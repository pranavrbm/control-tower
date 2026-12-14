"""Constrained mitigation optimizer using OR-Tools CP-SAT."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final, Literal, cast

from ortools.sat.python import cp_model
from pydantic import BaseModel, ConfigDict, Field

from control_tower.schemas import MitigationActionType, MitigationOption

SolverStatus = Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "MODEL_INVALID", "UNKNOWN"]

# --- Input/Output Models ---


class OrderMitigationProblem(BaseModel):
    """A single order's mitigation problem with candidate options."""

    order_id: str = Field(..., description="Unique order identifier")
    base_delay_days: float = Field(
        ..., ge=0.0, description="Expected delay in days without mitigation"
    )
    sla_penalty_per_day_usd: float = Field(
        ..., ge=0.0, description="SLA penalty per day of delay in USD"
    )
    late_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of late delivery (0-1)"
    )
    quantity: int = Field(..., gt=0, description="Order quantity")
    candidate_options: list[MitigationOption] = Field(
        ..., min_length=1, description="Available mitigation options for this order"
    )

    model_config = ConfigDict(frozen=True)


class OptimizationConstraints(BaseModel):
    """Global constraints for the mitigation optimization."""

    max_budget_usd: float = Field(..., ge=0.0, description="Maximum total mitigation budget in USD")
    supplier_capacities: dict[str, int] = Field(
        default_factory=dict, description="Max units per supplier_id"
    )
    min_delay_reduction_days: float = Field(
        default=0.0, ge=0.0, description="Minimum total delay reduction required (days)"
    )
    require_action_per_order: bool = Field(
        default=False, description="If True, must select an action for every order"
    )
    time_limit_seconds: float = Field(
        default=10.0, gt=0.0, description="Solver time limit in seconds"
    )

    model_config = ConfigDict(frozen=True)


class OptimizationResult(BaseModel):
    """Result of the mitigation optimization."""

    status: Literal["OPTIMAL", "FEASIBLE", "INFEASIBLE", "MODEL_INVALID", "UNKNOWN"] = Field(
        ..., description="Solver status"
    )
    selected_options: dict[str, MitigationOption] = Field(
        default_factory=dict, description="Selected mitigation option per order_id"
    )
    unmitigated_order_ids: list[str] = Field(
        default_factory=list, description="Order IDs with no mitigation selected"
    )
    total_mitigation_cost_usd: float = Field(
        default=0.0, ge=0.0, description="Total cost of selected mitigations in USD"
    )
    total_expected_penalty_usd: float = Field(
        default=0.0, ge=0.0, description="Total expected residual SLA penalty in USD"
    )
    total_objective_usd: float = Field(
        default=0.0, ge=0.0, description="Total objective value (cost + expected penalty) in USD"
    )
    total_delay_reduction_days: float = Field(
        default=0.0, ge=0.0, description="Total expected delay reduction in days"
    )
    budget_utilization_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="Budget utilization percentage"
    )
    solve_time_ms: float = Field(
        default=0.0, ge=0.0, description="Solver wall-clock time in milliseconds"
    )
    explanation: str = Field(default="", description="Human-readable explanation of the result")

    model_config = ConfigDict(frozen=True)


# --- Internal scaling constants ---
#
# CP-SAT requires integer coefficients. All monetary values are scaled to cents (1/100 USD)
# and all delay values are scaled to hundredths of a day (1/100 day).
#
# Scaling constants:
# - COST_SCALE = 100  (cents per dollar) - converts USD to integer cents
# - DELAY_SCALE = 100 (hundredths per day) - converts days to integer hundredths
#
# This ensures exact arithmetic in the solver. The maximum representable value is
# limited by CP-SAT's 64-bit integer range (~9e18). With these scales:
# - Max cost: ~$90 trillion (sufficient for any realistic supply chain budget)
# - Max delay: ~90 trillion days (sufficient for any realistic lead time)
#
# Tolerance: Due to rounding during scaling, the solver's objective may differ from
# the true continuous objective by at most:
#   - Cost: ±0.5 cents per order (from rounding to nearest cent)
#   - Delay: ±0.005 days per order (from rounding to nearest hundredth)
# For N orders, total objective tolerance = N * (0.005 * max_penalty_per_day + 0.005)
# In practice, with typical values, tolerance is < $0.01 per order.

COST_SCALE: Final[int] = 100  # cents per dollar
DELAY_SCALE: Final[int] = 100  # hundredths per day


def _usd_to_cents(usd: float) -> int:
    """Convert USD to integer cents for exact CP-SAT arithmetic.

    Uses COST_SCALE (100) to scale. Rounds to nearest cent.

    Args:
        usd: Amount in USD.

    Returns:
        Amount in integer cents.
    """
    return int(round(usd * COST_SCALE))


def _days_to_hundredths(days: float) -> int:
    """Convert days to integer hundredths for exact CP-SAT arithmetic.

    Uses DELAY_SCALE (100) to scale. Rounds to nearest hundredth of a day.

    Args:
        days: Delay in days.

    Returns:
        Delay in integer hundredths of a day.
    """
    return int(round(days * DELAY_SCALE))


def _cents_to_usd(cents: int) -> float:
    """Convert integer cents back to USD.

    Args:
        cents: Amount in integer cents.

    Returns:
        Amount in USD.
    """
    return cents / COST_SCALE


def _hundredths_to_days(hundredths: int) -> float:
    """Convert integer hundredths back to days.

    Args:
        hundredths: Delay in integer hundredths of a day.

    Returns:
        Delay in days.
    """
    return hundredths / DELAY_SCALE


# --- Solver Implementation ---


@dataclass(frozen=True, slots=True)
class _OptionData:
    """Pre-computed integer-scaled data for a mitigation option."""

    option: MitigationOption | None
    mitigation_cost_cents: int
    delay_reduction_hundredths: int
    expected_penalty_cents: int
    supplier_id: str | None
    quantity: int


def _extract_supplier_id(option: MitigationOption) -> str | None:
    """Extract supplier ID from option metadata if present."""
    if option.action_type == MitigationActionType.ALTERNATE_SUPPLIER:
        # Use word boundary to avoid matching "alternate_supplier" or "cost="
        match = re.search(r"\bsupplier\s+([A-Z0-9\-_]+)", option.description, re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None


def _build_cp_model(  # noqa: PLR0912, PLR0915
    problems: list[OrderMitigationProblem],
    constraints: OptimizationConstraints,
) -> tuple[cp_model.CpModel, dict[Any, Any], dict[Any, Any], dict[Any, Any]]:
    """Build the CP-SAT model with variables and constraints."""
    model = cp_model.CpModel()

    # Decision variables: x[order_id, option_idx] = 1 if option selected for order
    x: dict[tuple[str, int], cp_model.IntVar] = {}
    option_data: dict[tuple[str, int], _OptionData] = {}
    no_action_vars: dict[str, cp_model.IntVar] = {}
    base_penalty_cents: dict[str, int] = {}

    for problem in problems:
        # Compute base penalty (no action) for this order
        base_penalty_usd = (
            problem.late_probability * problem.base_delay_days * problem.sla_penalty_per_day_usd
        )
        base_penalty_cents[problem.order_id] = _usd_to_cents(base_penalty_usd)

        for idx, option in enumerate(problem.candidate_options):
            var_name = f"x_{problem.order_id}_{idx}"
            var = model.new_bool_var(var_name)
            x[(problem.order_id, idx)] = var

            mitigation_cost_cents = _usd_to_cents(option.estimated_cost_usd)
            delay_reduction_hundredths = _days_to_hundredths(option.estimated_delay_reduction_days)

            residual_delay = max(
                0.0, problem.base_delay_days - option.estimated_delay_reduction_days
            )
            expected_penalty_usd = (
                problem.late_probability * residual_delay * problem.sla_penalty_per_day_usd
            )
            expected_penalty_cents = _usd_to_cents(expected_penalty_usd)

            option_data[(problem.order_id, idx)] = _OptionData(
                option=option,
                mitigation_cost_cents=mitigation_cost_cents,
                delay_reduction_hundredths=delay_reduction_hundredths,
                expected_penalty_cents=expected_penalty_cents,
                supplier_id=_extract_supplier_id(option),
                quantity=problem.quantity,
            )

    # Add no-action variables when not required to act
    if not constraints.require_action_per_order:
        for problem in problems:
            var_name = f"no_action_{problem.order_id}"
            var = model.new_bool_var(var_name)
            no_action_vars[problem.order_id] = var

            option_data[(problem.order_id, -1)] = _OptionData(
                option=None,
                mitigation_cost_cents=0,
                delay_reduction_hundredths=0,
                expected_penalty_cents=base_penalty_cents[problem.order_id],
                supplier_id=None,
                quantity=problem.quantity,
            )

    # Constraint: Exactly one option per order (including no-action when allowed)
    for problem in problems:
        order_vars = [x[(problem.order_id, idx)] for idx in range(len(problem.candidate_options))]
        if not constraints.require_action_per_order:
            order_vars.append(no_action_vars[problem.order_id])
        model.add_exactly_one(order_vars)

    # Constraint: Total mitigation cost <= max_budget_usd
    budget_cents = _usd_to_cents(constraints.max_budget_usd)  # COST_SCALE = 100
    cost_terms: list[cp_model.LinearExpr] = []
    for (order_id, idx), var in x.items():
        data = option_data[(order_id, idx)]
        cost_terms.append(var * data.mitigation_cost_cents)
    model.add(sum(cost_terms) <= budget_cents)

    # Constraint: Supplier capacity limits
    if constraints.supplier_capacities:
        supplier_usage: dict[str, list[cp_model.LinearExpr]] = {}
        for (order_id, idx), var in x.items():
            data = option_data[(order_id, idx)]
            if data.supplier_id and data.supplier_id in constraints.supplier_capacities:
                supplier_usage.setdefault(data.supplier_id, []).append(var * data.quantity)
        for supplier_id, terms in supplier_usage.items():
            capacity = constraints.supplier_capacities[supplier_id]
            model.add(sum(terms) <= capacity)

    # Constraint: Minimum total delay reduction
    if constraints.min_delay_reduction_days > 0:
        min_reduction_hundredths = _days_to_hundredths(
            constraints.min_delay_reduction_days
        )  # DELAY_SCALE = 100
        reduction_terms: list[cp_model.LinearExpr] = []
        for (order_id, idx), var in x.items():
            data = option_data[(order_id, idx)]
            reduction_terms.append(var * data.delay_reduction_hundredths)
        model.add(sum(reduction_terms) >= min_reduction_hundredths)

    # Objective: Minimize total expected cost = mitigation cost + expected residual penalty
    objective_terms: list[cp_model.LinearExpr] = []
    for (order_id, idx), var in x.items():
        data = option_data[(order_id, idx)]
        total_cost_cents = data.mitigation_cost_cents + data.expected_penalty_cents
        objective_terms.append(var * total_cost_cents)

    if not constraints.require_action_per_order:
        for order_id, var in no_action_vars.items():
            data = option_data[(order_id, -1)]
            total_cost_cents = data.mitigation_cost_cents + data.expected_penalty_cents
            objective_terms.append(var * total_cost_cents)

    model.minimize(sum(objective_terms))

    return model, x, no_action_vars, option_data


def _extract_solution(  # noqa: PLR0913, PLR0917
    problems: list[OrderMitigationProblem],
    constraints: OptimizationConstraints,
    solver: cp_model.CpSolver,
    x: dict[Any, Any],
    no_action_vars: dict[Any, Any],
    option_data: dict[Any, Any],
    base_penalty_cents: dict[Any, Any],
) -> tuple[dict[str, MitigationOption], list[str], int, int, int]:
    """Extract solution from solver."""
    selected_options: dict[str, MitigationOption] = {}
    unmitigated_order_ids: list[str] = []
    total_mitigation_cost_cents = 0
    total_expected_penalty_cents = 0
    total_delay_reduction_hundredths = 0

    for problem in problems:
        chosen = False
        for idx in range(len(problem.candidate_options)):
            if solver.value(x[(problem.order_id, idx)]) == 1:
                data = option_data[(problem.order_id, idx)]
                selected_options[problem.order_id] = data.option
                total_mitigation_cost_cents += data.mitigation_cost_cents
                total_expected_penalty_cents += data.expected_penalty_cents
                total_delay_reduction_hundredths += data.delay_reduction_hundredths
                chosen = True
                break

        if not chosen and not constraints.require_action_per_order:
            if solver.value(no_action_vars[problem.order_id]) == 1:
                total_expected_penalty_cents += base_penalty_cents[problem.order_id]
                unmitigated_order_ids.append(problem.order_id)
            else:
                unmitigated_order_ids.append(problem.order_id)

    return (
        selected_options,
        unmitigated_order_ids,
        total_mitigation_cost_cents,
        total_expected_penalty_cents,
        total_delay_reduction_hundredths,
    )


def _get_status_explanation(status: str, constraints: OptimizationConstraints) -> str:
    """Generate explanation for infeasible/unknown statuses."""
    if status == "INFEASIBLE":
        return (
            "INFEASIBLE: No feasible solution exists within the given constraints. "
            f"Budget: ${constraints.max_budget_usd:,.2f}, "
            f"Require action per order: {constraints.require_action_per_order}, "
            f"Min delay reduction: {constraints.min_delay_reduction_days} days. "
            "Consider increasing budget, relaxing supplier capacities, or making actions optional."
        )
    if status == "MODEL_INVALID":
        return "MODEL_INVALID: The optimization model is invalid. Check input data for errors."
    if status == "UNKNOWN":
        return "UNKNOWN: Solver did not converge within the time limit. Consider increasing time_limit_seconds."
    return "Unknown solver status."


def _build_explanation(  # noqa: PLR0913, PLR0917
    status: str,
    selected_options: dict[str, MitigationOption],
    unmitigated_order_ids: list[str],
    total_mitigation_cost_usd: float,
    total_expected_penalty_usd: float,
    total_delay_reduction_days: float,
    constraints: OptimizationConstraints,
) -> str:
    """Build human-readable explanation of the solution."""
    lines = [
        f"Optimization status: {status}",
        f"Orders mitigated: {len(selected_options)}",
        f"Orders unmitigated: {len(unmitigated_order_ids)}",
        f"Total mitigation cost: ${total_mitigation_cost_usd:,.2f}",
        f"Total expected residual penalty: ${total_expected_penalty_usd:,.2f}",
        f"Total delay reduction: {total_delay_reduction_days:.2f} days",
        f"Budget utilization: {total_mitigation_cost_usd / constraints.max_budget_usd * 100:.1f}%"
        if constraints.max_budget_usd > 0
        else "Budget utilization: N/A (no budget limit)",
    ]

    if selected_options:
        lines.append("\nSelected actions:")
        for order_id, option in selected_options.items():
            lines.append(
                f"  {order_id}: {option.action_type.value} - "
                f"${option.estimated_cost_usd:,.2f}, "
                f"{option.estimated_delay_reduction_days:.1f} days reduction"
            )

    if unmitigated_order_ids:
        lines.append(f"\nUnmitigated orders: {', '.join(unmitigated_order_ids)}")

    return "\n".join(lines)


def solve_mitigation_plan(
    problems: list[OrderMitigationProblem],
    constraints: OptimizationConstraints,
) -> OptimizationResult:
    """
    Solve the constrained mitigation optimization problem using CP-SAT.

    Args:
        problems: List of order mitigation problems with candidate options.
        constraints: Global optimization constraints.

    Returns:
        OptimizationResult with the optimal/feasible mitigation plan.
    """
    start_time = time.perf_counter()

    # Handle empty input
    if not problems:
        return OptimizationResult(
            status="OPTIMAL",
            selected_options={},
            unmitigated_order_ids=[],
            total_mitigation_cost_usd=0.0,
            total_expected_penalty_usd=0.0,
            total_objective_usd=0.0,
            total_delay_reduction_days=0.0,
            budget_utilization_pct=0.0,
            solve_time_ms=0.0,
            explanation="No orders to optimize.",
        )

    # Build base penalty cents for each order
    base_penalty_cents: dict[str, int] = {}
    for problem in problems:
        base_penalty_usd = (
            problem.late_probability * problem.base_delay_days * problem.sla_penalty_per_day_usd
        )
        base_penalty_cents[problem.order_id] = _usd_to_cents(base_penalty_usd)

    # Build CP-SAT model
    model, x, no_action_vars, option_data = _build_cp_model(problems, constraints)

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = constraints.time_limit_seconds
    solver.parameters.num_search_workers = 8
    solver.parameters.log_search_progress = False

    solve_status = solver.solve(model)

    solve_time_ms = (time.perf_counter() - start_time) * 1000

    # Map solver status to our status
    status_map = {
        cp_model.OPTIMAL: "OPTIMAL",
        cp_model.FEASIBLE: "FEASIBLE",
        cp_model.INFEASIBLE: "INFEASIBLE",
        cp_model.MODEL_INVALID: "MODEL_INVALID",
        cp_model.UNKNOWN: "UNKNOWN",
    }
    status = status_map.get(solve_status, "UNKNOWN")

    if status in ("INFEASIBLE", "MODEL_INVALID", "UNKNOWN"):
        return OptimizationResult(
            status=cast(SolverStatus, status),
            selected_options={},
            unmitigated_order_ids=[p.order_id for p in problems],
            total_mitigation_cost_usd=0.0,
            total_expected_penalty_usd=sum(
                p.late_probability * p.base_delay_days * p.sla_penalty_per_day_usd for p in problems
            ),
            total_objective_usd=sum(
                p.late_probability * p.base_delay_days * p.sla_penalty_per_day_usd for p in problems
            ),
            total_delay_reduction_days=0.0,
            budget_utilization_pct=0.0,
            solve_time_ms=solve_time_ms,
            explanation=_get_status_explanation(status, constraints),
        )

    # Extract solution
    (
        selected_options,
        unmitigated_order_ids,
        total_mitigation_cost_cents,
        total_expected_penalty_cents,
        total_delay_reduction_hundredths,
    ) = _extract_solution(
        problems,
        constraints,
        solver,
        x,
        no_action_vars,
        option_data,
        base_penalty_cents,
    )

    total_mitigation_cost_usd = _cents_to_usd(total_mitigation_cost_cents)
    total_expected_penalty_usd = _cents_to_usd(total_expected_penalty_cents)
    total_objective_usd = total_mitigation_cost_usd + total_expected_penalty_usd
    total_delay_reduction_days = _hundredths_to_days(total_delay_reduction_hundredths)
    budget_utilization_pct = (
        (total_mitigation_cost_usd / constraints.max_budget_usd * 100.0)
        if constraints.max_budget_usd > 0
        else 0.0
    )

    explanation = _build_explanation(
        status,
        selected_options,
        unmitigated_order_ids,
        total_mitigation_cost_usd,
        total_expected_penalty_usd,
        total_delay_reduction_days,
        constraints,
    )

    return OptimizationResult(
        status=cast(SolverStatus, status),
        selected_options=selected_options,
        unmitigated_order_ids=unmitigated_order_ids,
        total_mitigation_cost_usd=total_mitigation_cost_usd,
        total_expected_penalty_usd=total_expected_penalty_usd,
        total_objective_usd=total_objective_usd,
        total_delay_reduction_days=total_delay_reduction_days,
        budget_utilization_pct=budget_utilization_pct,
        solve_time_ms=solve_time_ms,
        explanation=explanation,
    )


@dataclass(frozen=True, slots=True)
class _SingleOrderParams:
    """Parameters for single-order optimization."""

    order_id: str
    base_delay_days: float
    sla_penalty_per_day_usd: float
    late_probability: float
    quantity: int
    candidate_options: list[MitigationOption]
    max_budget_usd: float
    supplier_capacities: dict[str, int] | None
    min_delay_reduction_days: float
    time_limit_seconds: float


def optimize_single_order(params: _SingleOrderParams) -> OptimizationResult:  # noqa: PLR0913
    """
    Convenience wrapper for single-order optimization.

    Args:
        params: Parameters for single-order optimization.

    Returns:
        OptimizationResult for the single order.
    """
    problem = OrderMitigationProblem(
        order_id=params.order_id,
        base_delay_days=params.base_delay_days,
        sla_penalty_per_day_usd=params.sla_penalty_per_day_usd,
        late_probability=params.late_probability,
        quantity=params.quantity,
        candidate_options=params.candidate_options,
    )
    constraints = OptimizationConstraints(
        max_budget_usd=params.max_budget_usd,
        supplier_capacities=params.supplier_capacities or {},
        min_delay_reduction_days=params.min_delay_reduction_days,
        require_action_per_order=False,
        time_limit_seconds=params.time_limit_seconds,
    )
    return solve_mitigation_plan([problem], constraints)


# --- Demo CLI ---


def _run_demo() -> None:
    """Run a realistic 3-order electronic component disruption demo."""
    print("=" * 70)
    print("CONTROL TOWER - MITIGATION OPTIMIZER DEMO")
    print("=" * 70)

    # Scenario: 3 orders disrupted by a factory fire in Malaysia
    # Tight budget ($15k) and supplier capacity constraints

    # Order 1: High-value MCU order, 5 days late, high penalty
    order1_options = [
        MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description="Air freight from Malaysia factory (expedited)",
            estimated_cost_usd=3000.0,
            estimated_delay_reduction_days=3.0,
            confidence=0.85,
            affected_orders=["ORD-1001"],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
            valid_until=datetime.now(UTC) + timedelta(days=7),
        ),
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_SUPPLIER,
            description="Switch to supplier SUPP-001 (Taiwan) for MCU",
            estimated_cost_usd=8000.0,
            estimated_delay_reduction_days=5.0,
            confidence=0.75,
            affected_orders=["ORD-1001"],
            required_approvals=["Procurement", "Quality"],
            implementation_lead_time_days=2.0,
            valid_until=datetime.now(UTC) + timedelta(days=5),
        ),
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_ROUTE,
            description="Reroute via Singapore hub (ocean + air)",
            estimated_cost_usd=2000.0,
            estimated_delay_reduction_days=2.0,
            confidence=0.9,
            affected_orders=["ORD-1001"],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
            valid_until=datetime.now(UTC) + timedelta(days=10),
        ),
    ]

    # Order 2: Medium-value passive components, 3 days late
    order2_options = [
        MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description="Air freight from Vietnam warehouse",
            estimated_cost_usd=2000.0,
            estimated_delay_reduction_days=2.0,
            confidence=0.9,
            affected_orders=["ORD-1002"],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
            valid_until=datetime.now(UTC) + timedelta(days=7),
        ),
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_SUPPLIER,
            description="Switch to supplier SUPP-001 (Taiwan) for passives",
            estimated_cost_usd=3000.0,
            estimated_delay_reduction_days=3.0,
            confidence=0.8,
            affected_orders=["ORD-1002"],
            required_approvals=["Procurement"],
            implementation_lead_time_days=1.0,
            valid_until=datetime.now(UTC) + timedelta(days=5),
        ),
        MitigationOption(
            action_type=MitigationActionType.INVENTORY_REALLOCATION,
            description="Reallocate from Singapore safety stock",
            estimated_cost_usd=1000.0,
            estimated_delay_reduction_days=1.5,
            confidence=0.95,
            affected_orders=["ORD-1002"],
            required_approvals=["Warehouse Manager"],
            implementation_lead_time_days=0.5,
            valid_until=datetime.now(UTC) + timedelta(days=3),
        ),
    ]

    # Order 3: Lower-value connectors, 7 days late, lower penalty
    order3_options = [
        MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description="Air freight from China factory",
            estimated_cost_usd=4000.0,
            estimated_delay_reduction_days=4.0,
            confidence=0.8,
            affected_orders=["ORD-1003"],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
            valid_until=datetime.now(UTC) + timedelta(days=7),
        ),
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_SUPPLIER,
            description="Switch to supplier SUPP-002 (Korea) for connectors",
            estimated_cost_usd=5000.0,
            estimated_delay_reduction_days=5.0,
            confidence=0.7,
            affected_orders=["ORD-1003"],
            required_approvals=["Procurement", "Quality"],
            implementation_lead_time_days=2.0,
            valid_until=datetime.now(UTC) + timedelta(days=5),
        ),
    ]

    problems = [
        OrderMitigationProblem(
            order_id="ORD-1001",
            base_delay_days=5.0,
            sla_penalty_per_day_usd=2000.0,
            late_probability=0.9,
            quantity=5000,
            candidate_options=order1_options,
        ),
        OrderMitigationProblem(
            order_id="ORD-1002",
            base_delay_days=3.0,
            sla_penalty_per_day_usd=800.0,
            late_probability=0.8,
            quantity=20000,
            candidate_options=order2_options,
        ),
        OrderMitigationProblem(
            order_id="ORD-1003",
            base_delay_days=7.0,
            sla_penalty_per_day_usd=300.0,
            late_probability=0.7,
            quantity=10000,
            candidate_options=order3_options,
        ),
    ]

    # Tight budget: $15,000
    # Supplier SUPP-001 capacity: 15000 units (shared by ORD-1001 and ORD-1002)
    # Supplier SUPP-002 capacity: 8000 units (only ORD-1003)
    constraints = OptimizationConstraints(
        max_budget_usd=15000.0,
        supplier_capacities={"SUPP-001": 15000, "SUPP-002": 8000},
        min_delay_reduction_days=0.0,
        require_action_per_order=False,
        time_limit_seconds=10.0,
    )

    print("\nSCENARIO:")
    print("  - 3 orders disrupted by Malaysia factory fire")
    print("  - Budget: $15,000")
    print("  - SUPP-001 (Taiwan) capacity: 15,000 units")
    print("  - SUPP-002 (Korea) capacity: 8,000 units")
    print()

    for p in problems:
        full_penalty = p.late_probability * p.base_delay_days * p.sla_penalty_per_day_usd
        print(
            f"  {p.order_id}: {p.base_delay_days} days late, "
            f"P(late)={p.late_probability:.0%}, "
            f"Penalty=${p.sla_penalty_per_day_usd:,.0f}/day, "
            f"Expected penalty if no action: ${full_penalty:,.2f}"
        )
        for i, opt in enumerate(p.candidate_options):
            residual = max(0.0, p.base_delay_days - opt.estimated_delay_reduction_days)
            exp_penalty = p.late_probability * residual * p.sla_penalty_per_day_usd
            print(
                f"    [{i}] {opt.action_type.value}: ${opt.estimated_cost_usd:,.0f}, "
                f"{opt.estimated_delay_reduction_days:.1f}d reduction, "
                f"exp. penalty=${exp_penalty:,.0f}, total=${opt.estimated_cost_usd + exp_penalty:,.0f}"
            )
    print()

    result = solve_mitigation_plan(problems, constraints)

    print("=" * 70)
    print("OPTIMIZATION RESULT")
    print("=" * 70)
    print(result.explanation)
    print()
    print(f"Solve time: {result.solve_time_ms:.1f} ms")
    print(f"Status: {result.status}")

    # Calculate savings
    no_action_penalty = sum(
        p.late_probability * p.base_delay_days * p.sla_penalty_per_day_usd for p in problems
    )
    savings = no_action_penalty - result.total_objective_usd
    print(f"\nNo-action expected penalty: ${no_action_penalty:,.2f}")
    print(f"Optimized total cost: ${result.total_objective_usd:,.2f}")
    print(f"Net savings: ${savings:,.2f}")


if __name__ == "__main__":
    import sys

    if "--demo" in sys.argv:
        _run_demo()
    else:
        print("Usage: uv run python -m optimizer.mitigation_solver --demo")
