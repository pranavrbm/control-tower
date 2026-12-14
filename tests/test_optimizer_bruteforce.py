"""Brute-force validation tests for CP-SAT mitigation optimizer.

Compares CP-SAT solver results with brute-force enumeration on random small instances.
Objectives must agree within the scaling tolerance (COST_SCALE=100, DELAY_SCALE=100).
"""

from __future__ import annotations

import random
import re
from datetime import UTC, datetime, timedelta
from itertools import product
from typing import Final
from uuid import uuid4

from control_tower.optimizer.mitigation_solver import (
    COST_SCALE,
    DELAY_SCALE,
    OptimizationConstraints,
    OrderMitigationProblem,
    _cents_to_usd,
    _days_to_hundredths,
    _hundredths_to_days,
    _usd_to_cents,
    solve_mitigation_plan,
)
from control_tower.schemas import MitigationActionType, MitigationOption

# Tolerance for objective comparison (in USD)
# Due to scaling: ±0.5 cents per order from COST_SCALE rounding
# For up to 6 orders: max 6 * 0.005 = $0.03, plus small penalty rounding
OBJECTIVE_TOLERANCE_USD: Final[float] = 0.05  # 5 cents


def _make_option(
    action_type: MitigationActionType,
    cost: float,
    delay_reduction: float,
    confidence: float = 0.9,
    supplier_id: str | None = None,
) -> MitigationOption:
    """Helper to create a mitigation option."""
    desc = f"{action_type.value} cost=${cost:.0f} reduction={delay_reduction:.1f}d"
    if supplier_id:
        desc += f" (supplier {supplier_id})"
    return MitigationOption(
        action_id=uuid4(),
        action_type=action_type,
        description=desc,
        estimated_cost_usd=cost,
        estimated_delay_reduction_days=delay_reduction,
        confidence=confidence,
        affected_orders=[],
        required_approvals=[],
        implementation_lead_time_days=0.0,
        valid_until=datetime.now(UTC) + timedelta(days=7),
    )


# --- Helper functions for _brute_force_solve ---


def _generate_order_choices(
    problems: list[OrderMitigationProblem], constraints: OptimizationConstraints
) -> list[list[int]]:
    """Generate possible choices for each order (option indices or -1 for no action)."""
    order_choices = []
    for problem in problems:
        n_opts = len(problem.candidate_options)
        choices = list(range(n_opts))
        if not constraints.require_action_per_order:
            choices.append(-1)  # -1 means no action
        order_choices.append(choices)
    return order_choices


def _compute_no_action_penalty(problem: OrderMitigationProblem) -> float:
    """Compute penalty for taking no action on an order."""
    return problem.late_probability * problem.base_delay_days * problem.sla_penalty_per_day_usd


def _compute_action_cost_and_penalty(
    problem: OrderMitigationProblem,
    option: MitigationOption,
) -> tuple[float, float, float]:
    """Compute mitigation cost, penalty, and delay reduction for an action."""
    total_mitigation_cost = option.estimated_cost_usd
    residual_delay = max(0.0, problem.base_delay_days - option.estimated_delay_reduction_days)
    penalty = problem.late_probability * residual_delay * problem.sla_penalty_per_day_usd
    total_delay_reduction = option.estimated_delay_reduction_days
    return total_mitigation_cost, penalty, total_delay_reduction


def _extract_supplier_id(option: MitigationOption) -> str | None:
    """Extract supplier ID from alternate supplier option description."""
    if option.action_type != MitigationActionType.ALTERNATE_SUPPLIER:
        return None
    match = re.search(r"\bsupplier\s+([A-Z0-9\-_]+)", option.description, re.IGNORECASE)
    if match:
        return match.group(1).upper()
    return None


def _check_constraints(
    total_mitigation_cost: float,
    total_delay_reduction: float,
    supplier_usage: dict[str, float],
    constraints: OptimizationConstraints,
) -> bool:
    """Check if a combination satisfies all constraints."""
    if total_mitigation_cost > constraints.max_budget_usd + 1e-9:
        return False
    for supplier_id, used_qty in supplier_usage.items():
        if used_qty > constraints.supplier_capacities.get(supplier_id, 0) + 1e-9:
            return False
    return not total_delay_reduction < constraints.min_delay_reduction_days - 1e-09


def _build_infeasible_result(
    problems: list[OrderMitigationProblem],
) -> tuple[dict[str, MitigationOption], list[str], float, float, float]:
    """Build result for infeasible problem."""
    total_penalty = sum(
        p.late_probability * p.base_delay_days * p.sla_penalty_per_day_usd for p in problems
    )
    return (
        {},
        [p.order_id for p in problems],
        0.0,
        total_penalty,
        0.0,
    )


def _brute_force_solve(
    problems: list[OrderMitigationProblem],
    constraints: OptimizationConstraints,
) -> tuple[dict[str, MitigationOption], list[str], float, float, float]:
    """Solve the mitigation problem by brute-force enumeration.

    Returns:
        (selected_options, unmitigated_order_ids, total_mitigation_cost, total_expected_penalty, total_delay_reduction)
    """
    best_objective = float("inf")
    best_selection = None

    # For each order, generate option indices: 0..len(options)-1 for actions, -1 for no-action
    order_choices = _generate_order_choices(problems, constraints)

    # Enumerate all combinations
    for combo in product(*order_choices):
        total_mitigation_cost = 0.0
        total_expected_penalty = 0.0
        total_delay_reduction = 0.0
        supplier_usage: dict[str, float] = {}

        for order_idx, choice in enumerate(combo):
            problem = problems[order_idx]
            if choice == -1:
                # No action
                total_expected_penalty += _compute_no_action_penalty(problem)
            else:
                option = problem.candidate_options[choice]
                cost, penalty, delay_reduction = _compute_action_cost_and_penalty(problem, option)
                total_mitigation_cost += cost
                total_expected_penalty += penalty
                total_delay_reduction += delay_reduction

                # Check supplier capacity
                supplier_id = _extract_supplier_id(option)
                if supplier_id and supplier_id in constraints.supplier_capacities:
                    supplier_usage[supplier_id] = (
                        supplier_usage.get(supplier_id, 0) + problem.quantity
                    )

        # Check constraints
        if not _check_constraints(
            total_mitigation_cost, total_delay_reduction, supplier_usage, constraints
        ):
            continue

        objective = total_mitigation_cost + total_expected_penalty
        if objective < best_objective:
            best_objective = objective
            best_selection = combo

    # Build result from best selection
    if best_selection is None:
        # Infeasible
        return _build_infeasible_result(problems)

    selected_options: dict[str, MitigationOption] = {}
    unmitigated_order_ids: list[str] = []
    total_mitigation_cost = 0.0
    total_expected_penalty = 0.0
    total_delay_reduction = 0.0

    for order_idx, choice in enumerate(best_selection):
        problem = problems[order_idx]
        if choice == -1:
            penalty = (
                problem.late_probability * problem.base_delay_days * problem.sla_penalty_per_day_usd
            )
            total_expected_penalty += penalty
            unmitigated_order_ids.append(problem.order_id)
        else:
            option = problem.candidate_options[choice]
            selected_options[problem.order_id] = option
            total_mitigation_cost += option.estimated_cost_usd
            residual_delay = max(
                0.0, problem.base_delay_days - option.estimated_delay_reduction_days
            )
            penalty = problem.late_probability * residual_delay * problem.sla_penalty_per_day_usd
            total_expected_penalty += penalty
            total_delay_reduction += option.estimated_delay_reduction_days

    return (
        selected_options,
        unmitigated_order_ids,
        total_mitigation_cost,
        total_expected_penalty,
        total_delay_reduction,
    )


def _generate_random_problem(rng: random.Random, used_ids: set[str]) -> OrderMitigationProblem:
    """Generate a random single-order mitigation problem with unique order_id."""
    while True:
        order_id = f"ORD-{rng.randint(1000, 9999)}"
        if order_id not in used_ids:
            used_ids.add(order_id)
            break
    base_delay_days = rng.uniform(1.0, 10.0)
    sla_penalty_per_day_usd = rng.uniform(100.0, 5000.0)
    late_probability = rng.uniform(0.1, 0.99)
    quantity = rng.randint(10, 10000)

    n_options = rng.randint(1, 3)
    candidate_options = []
    action_types = list(MitigationActionType)
    for _i in range(n_options):
        action_type = rng.choice(action_types)
        cost = rng.uniform(100.0, 10000.0)
        delay_reduction = rng.uniform(0.5, min(8.0, base_delay_days))
        supplier_id = (
            f"SUPP-{rng.randint(1, 5):03d}"
            if action_type == MitigationActionType.ALTERNATE_SUPPLIER
            else None
        )
        candidate_options.append(
            _make_option(action_type, cost, delay_reduction, supplier_id=supplier_id)
        )

    return OrderMitigationProblem(
        order_id=order_id,
        base_delay_days=base_delay_days,
        sla_penalty_per_day_usd=sla_penalty_per_day_usd,
        late_probability=late_probability,
        quantity=quantity,
        candidate_options=candidate_options,
    )


def _generate_random_constraints(
    rng: random.Random, problems: list[OrderMitigationProblem]
) -> OptimizationConstraints:
    """Generate random constraints."""
    # Budget: sometimes tight, sometimes generous
    budget = rng.uniform(500.0, 50000.0)

    # Supplier capacities
    supplier_capacities = {}
    for problem in problems:
        for opt in problem.candidate_options:
            if opt.action_type == MitigationActionType.ALTERNATE_SUPPLIER:
                match = re.search(r"\bsupplier\s+([A-Z0-9\-_]+)", opt.description, re.IGNORECASE)
                if match:
                    supplier_id = match.group(1).upper()
                    if supplier_id not in supplier_capacities:
                        supplier_capacities[supplier_id] = rng.randint(100, 50000)

    min_delay_reduction = rng.uniform(0.0, 15.0) if rng.random() < 0.3 else 0.0
    require_action = rng.random() < 0.2

    return OptimizationConstraints(
        max_budget_usd=budget,
        supplier_capacities=supplier_capacities,
        min_delay_reduction_days=min_delay_reduction,
        require_action_per_order=require_action,
        time_limit_seconds=5.0,
    )


def test_brute_force_vs_cp_sat_random_instances():
    """Test CP-SAT solver against brute-force on 50 random small instances.

    Each instance has at most 6 orders x 3 options.
    Objectives must agree within scaling tolerance.
    """
    rng = random.Random(42)  # Fixed seed for reproducibility
    n_instances = 50
    max_orders = 6

    for instance_idx in range(n_instances):
        n_orders = rng.randint(1, max_orders)
        used_ids: set[str] = set()
        problems = [_generate_random_problem(rng, used_ids) for _ in range(n_orders)]
        constraints = _generate_random_constraints(rng, problems)

        # Solve with CP-SAT
        cp_result = solve_mitigation_plan(problems, constraints)

        # Solve with brute-force
        bf_selected, bf_unmitigated, bf_cost, bf_penalty, bf_delay = _brute_force_solve(
            problems, constraints
        )

        # Compare objectives
        cp_objective = cp_result.total_objective_usd
        bf_objective = bf_cost + bf_penalty

        # Both should be infeasible or both feasible with close objectives
        if cp_result.status == "INFEASIBLE":
            assert bf_selected == {} and len(bf_unmitigated) == n_orders, (
                f"Instance {instance_idx}: CP-SAT says INFEASIBLE but brute-force found solution"
            )
        else:
            assert cp_result.status in ("OPTIMAL", "FEASIBLE"), (
                f"Instance {instance_idx}: CP-SAT status {cp_result.status}"
            )
            # Objectives should match within tolerance
            obj_diff = abs(cp_objective - bf_objective)
            assert obj_diff <= OBJECTIVE_TOLERANCE_USD, (
                f"Instance {instance_idx}: Objective mismatch: CP-SAT={cp_objective:.4f}, "
                f"Brute-force={bf_objective:.4f}, diff={obj_diff:.4f} > {OBJECTIVE_TOLERANCE_USD}"
            )

            # Selected options should match (or be equivalent in cost)
            # Note: there might be multiple optimal solutions, so we check objective value
            # rather than exact option matching

    print(f"All {n_instances} random instances passed brute-force validation.")


def test_brute_force_vs_cp_sat_known_cases():
    """Test specific known cases where we can verify the optimal solution manually."""
    # Case 1: Single order, one option clearly better
    problem = OrderMitigationProblem(
        order_id="ORD-1",
        base_delay_days=5.0,
        sla_penalty_per_day_usd=1000.0,
        late_probability=0.9,
        quantity=100,
        candidate_options=[
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 3.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 5000.0, 5.0),
        ],
    )
    constraints = OptimizationConstraints(
        max_budget_usd=10000.0,
        supplier_capacities={},
        min_delay_reduction_days=0.0,
        require_action_per_order=False,
        time_limit_seconds=5.0,
    )

    cp_result = solve_mitigation_plan([problem], constraints)
    bf_selected, bf_unmitigated, bf_cost, bf_penalty, bf_delay = _brute_force_solve(
        [problem], constraints
    )

    cp_objective = cp_result.total_objective_usd
    bf_objective = bf_cost + bf_penalty

    assert abs(cp_objective - bf_objective) <= OBJECTIVE_TOLERANCE_USD

    # Case 2: Budget forces no mitigation
    constraints_tight = OptimizationConstraints(
        max_budget_usd=500.0,  # Too low for any option
        supplier_capacities={},
        min_delay_reduction_days=0.0,
        require_action_per_order=False,
        time_limit_seconds=5.0,
    )

    cp_result_tight = solve_mitigation_plan([problem], constraints_tight)
    bf_selected_tight, bf_unmitigated_tight, bf_cost_tight, bf_penalty_tight, bf_delay_tight = (
        _brute_force_solve([problem], constraints_tight)
    )

    assert cp_result_tight.status in ("OPTIMAL", "FEASIBLE")
    assert len(cp_result_tight.selected_options) == 0
    assert bf_selected_tight == {}

    # Objectives should match (both should be just the penalty)
    cp_obj_tight = cp_result_tight.total_objective_usd
    bf_obj_tight = bf_cost_tight + bf_penalty_tight
    assert abs(cp_obj_tight - bf_obj_tight) <= OBJECTIVE_TOLERANCE_USD


def test_scaling_constants_documented():
    """Verify that COST_SCALE and DELAY_SCALE are documented and used correctly."""
    # These constants should be accessible and have the expected values
    assert COST_SCALE == 100
    assert DELAY_SCALE == 100

    # Test round-trip
    usd = 1234.56
    cents = _usd_to_cents(usd)
    back_usd = _cents_to_usd(cents)
    assert abs(usd - back_usd) < 0.01  # Within rounding tolerance

    days = 3.14159
    hundredths = _days_to_hundredths(days)
    back_days = _hundredths_to_days(hundredths)
    assert abs(days - back_days) < 0.01  # Within rounding tolerance


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
