"""Tests for the mitigation optimizer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

from control_tower.optimizer.assumptions import (
    EXPEDITE_DELAY_REDUCTION_DAYS,
    EXPEDITE_FIXED_FEE_USD,
    EXPEDITE_VARIABLE_RATE,
    SLA_PENALTY_RATE_PER_DAY,
)
from control_tower.optimizer.mitigation_solver import (
    OptimizationConstraints,
    OrderMitigationProblem,
    _run_demo,
    _SingleOrderParams,
    optimize_single_order,
    solve_mitigation_plan,
)
from control_tower.schemas import MitigationActionType, MitigationOption


def _make_option(  # noqa: PLR0913, PLR0917
    action_type: MitigationActionType,
    cost: float,
    delay_reduction: float,
    description: str = "",
    confidence: float = 0.9,
    supplier_id: str | None = None,
) -> MitigationOption:
    """Helper to create a mitigation option."""
    desc = description or f"{action_type.value} cost=${cost:.0f} reduction={delay_reduction:.1f}d"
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


class TestSolveMitigationPlan:
    """Tests for the main solve_mitigation_plan function."""

    def test_optimal_multi_order_selection(self) -> None:
        """Test optimal selection across multiple orders minimizing cost + penalty."""
        # Order 1: High penalty, cheap expedite available
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 3.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 5000.0, 5.0),
        ]
        # Order 2: Medium penalty, cheaper options
        order2_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 500.0, 2.0),
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 200.0, 1.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=500.0,
                late_probability=0.8,
                quantity=200,
                candidate_options=order2_opts,
            ),
        ]

        constraints = OptimizationConstraints(
            max_budget_usd=10000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert len(result.selected_options) == 2  # Both orders should be mitigated
        assert result.total_mitigation_cost_usd <= 10000.0
        # Should pick cheaper options that give good reduction
        assert "ORD-1" in result.selected_options
        assert "ORD-2" in result.selected_options

    def test_budget_cap_forces_cheaper_or_unmitigated(self) -> None:
        """Test strict budget forces cheaper options or leaves orders unmitigated."""
        # Two orders: ORD-1 has expensive options, ORD-2 has cheap option that saves money
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 8000.0, 4.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 12000.0, 5.0),
        ]
        # ORD-2: cheap mitigation that saves more in penalties than it costs
        order2_opts = [
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 1000.0, 2.5),
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 3000.0, 2.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=2000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=2000.0,  # Higher penalty to make mitigation worthwhile
                late_probability=0.8,
                quantity=200,
                candidate_options=order2_opts,
            ),
        ]

        # Budget $5000 - can afford ORD-2 mitigation ($1000) but not ORD-1 ($8000)
        constraints = OptimizationConstraints(
            max_budget_usd=5000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert result.total_mitigation_cost_usd <= 5000.0
        # Should mitigate ORD-2 with cheaper option (saves $3200 in penalties vs $1000 cost)
        assert len(result.selected_options) >= 1
        assert "ORD-2" in result.selected_options

    def test_supplier_capacity_constraint_splits_orders(self) -> None:
        """Test supplier capacity forces split across alternate suppliers."""
        # Both orders want SUPP-001 but capacity only allows one
        order1_opts = [
            _make_option(
                MitigationActionType.ALTERNATE_SUPPLIER, 5000.0, 4.0, supplier_id="SUPP-001"
            ),
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 8000.0, 3.0),
        ]
        order2_opts = [
            _make_option(
                MitigationActionType.ALTERNATE_SUPPLIER, 4000.0, 3.0, supplier_id="SUPP-001"
            ),
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 2000.0, 2.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=10000,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=800.0,
                late_probability=0.8,
                quantity=8000,
                candidate_options=order2_opts,
            ),
        ]

        # SUPP-001 capacity: 10000 units - can only serve one order
        constraints = OptimizationConstraints(
            max_budget_usd=20000.0,
            supplier_capacities={"SUPP-001": 10000},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert result.total_mitigation_cost_usd <= 20000.0
        # At most one order can use SUPP-001
        supp001_count = sum(
            1 for opt in result.selected_options.values() if "SUPP-001" in opt.description
        )
        assert supp001_count <= 1

    def test_infeasible_require_action_with_insufficient_budget(self) -> None:
        """Test infeasible when require_action_per_order=True but budget too low."""
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 10000.0, 3.0),
        ]
        order2_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 10000.0, 3.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=500.0,
                late_probability=0.8,
                quantity=100,
                candidate_options=order2_opts,
            ),
        ]

        # Budget $5000 but need $20000 for both orders (require_action=True)
        constraints = OptimizationConstraints(
            max_budget_usd=5000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=True,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status == "INFEASIBLE"
        assert len(result.selected_options) == 0
        assert len(result.unmitigated_order_ids) == 2
        assert "INFEASIBLE" in result.explanation.upper()

    def test_min_delay_reduction_constraint(self) -> None:
        """Test minimum total delay reduction constraint."""
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 1.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 5000.0, 4.0),
        ]
        order2_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 1.0),
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 2000.0, 2.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=500.0,
                late_probability=0.8,
                quantity=100,
                candidate_options=order2_opts,
            ),
        ]

        # Require at least 5 days total reduction
        constraints = OptimizationConstraints(
            max_budget_usd=10000.0,
            supplier_capacities={},
            min_delay_reduction_days=5.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert result.total_delay_reduction_days >= 5.0 - 0.01  # Allow small rounding

    def test_empty_problem_list(self) -> None:
        """Test empty input returns optimal with zero values."""
        constraints = OptimizationConstraints(
            max_budget_usd=10000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan([], constraints)

        assert result.status == "OPTIMAL"
        assert result.selected_options == {}
        assert result.unmitigated_order_ids == []
        assert result.total_mitigation_cost_usd == 0.0
        assert result.total_expected_penalty_usd == 0.0
        assert result.total_objective_usd == 0.0
        assert result.total_delay_reduction_days == 0.0
        assert result.budget_utilization_pct == 0.0
        assert result.solve_time_ms >= 0.0

    def test_require_action_per_order_true(self) -> None:
        """Test require_action_per_order=True selects exactly one per order."""
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 2.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 2000.0, 3.0),
        ]
        order2_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 500.0, 1.0),
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 800.0, 2.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
            OrderMitigationProblem(
                order_id="ORD-2",
                base_delay_days=3.0,
                sla_penalty_per_day_usd=500.0,
                late_probability=0.8,
                quantity=100,
                candidate_options=order2_opts,
            ),
        ]

        constraints = OptimizationConstraints(
            max_budget_usd=10000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=True,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert len(result.selected_options) == 2
        assert result.unmitigated_order_ids == []


class TestOptimizeSingleOrder:
    """Tests for the optimize_single_order convenience wrapper."""

    def test_single_order_wrapper(self) -> None:
        """Test single-order optimization wrapper."""
        options = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 2.0),
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 3000.0, 4.0),
            _make_option(MitigationActionType.INVENTORY_REALLOCATION, 500.0, 1.0),
        ]

        params = _SingleOrderParams(
            order_id="ORD-SINGLE",
            base_delay_days=5.0,
            sla_penalty_per_day_usd=1000.0,
            late_probability=0.9,
            quantity=100,
            candidate_options=options,
            max_budget_usd=5000.0,
            supplier_capacities=None,
            min_delay_reduction_days=0.0,
            time_limit_seconds=5.0,
        )
        result = optimize_single_order(params)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert len(result.selected_options) <= 1
        if result.selected_options:
            assert "ORD-SINGLE" in result.selected_options
        assert result.total_mitigation_cost_usd <= 5000.0

    def test_single_order_with_supplier_capacity(self) -> None:
        """Test single-order with supplier capacity constraint."""
        options = [
            _make_option(
                MitigationActionType.ALTERNATE_SUPPLIER, 2000.0, 3.0, supplier_id="SUPP-001"
            ),
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 3000.0, 2.0),
        ]

        # Capacity 50, order quantity 100 - should not be able to use SUPP-001
        params = _SingleOrderParams(
            order_id="ORD-CAP",
            base_delay_days=5.0,
            sla_penalty_per_day_usd=1000.0,
            late_probability=0.9,
            quantity=100,
            candidate_options=options,
            max_budget_usd=5000.0,
            supplier_capacities={"SUPP-001": 50},
            min_delay_reduction_days=0.0,
            time_limit_seconds=5.0,
        )
        result = optimize_single_order(params)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        if result.selected_options:
            chosen = result.selected_options["ORD-CAP"]
            # Should not pick SUPP-001 due to capacity
            assert "SUPP-001" not in chosen.description


class TestCliDemo:
    """Test the CLI demo execution."""

    def test_demo_runs_without_error(self) -> None:
        """Test that the demo function executes without raising."""
        # Should not raise any exception
        _run_demo()


class TestEdgeCases:
    """Edge case tests."""

    def test_zero_budget(self) -> None:
        """Test with zero budget - should leave all unmitigated."""
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 2.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
        ]

        constraints = OptimizationConstraints(
            max_budget_usd=0.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        assert result.total_mitigation_cost_usd == 0.0
        assert len(result.unmitigated_order_ids) == 1

    def test_high_late_probability_favors_mitigation(self) -> None:
        """Test that high late probability orders are prioritized."""
        # Same cost options, but different late probabilities
        options_high = [_make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 2.0)]
        options_low = [_make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 2.0)]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-HIGH",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.99,  # Very high
                quantity=100,
                candidate_options=options_high,
            ),
            OrderMitigationProblem(
                order_id="ORD-LOW",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.1,  # Very low
                quantity=100,
                candidate_options=options_low,
            ),
        ]

        constraints = OptimizationConstraints(
            max_budget_usd=1000.0,  # Only enough for one
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        # Should prefer mitigating the high-probability order
        assert "ORD-HIGH" in result.selected_options
        assert "ORD-LOW" in result.unmitigated_order_ids

    def test_zero_delay_reduction_option(self) -> None:
        """Test option with zero delay reduction (pure cost, no benefit)."""
        order1_opts = [
            _make_option(MitigationActionType.EXPEDITE_SHIPPING, 1000.0, 0.0),  # No reduction
            _make_option(MitigationActionType.ALTERNATE_SUPPLIER, 2000.0, 3.0),
        ]

        problems = [
            OrderMitigationProblem(
                order_id="ORD-1",
                base_delay_days=5.0,
                sla_penalty_per_day_usd=1000.0,
                late_probability=0.9,
                quantity=100,
                candidate_options=order1_opts,
            ),
        ]

        constraints = OptimizationConstraints(
            max_budget_usd=5000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan(problems, constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")
        # Should not pick the zero-reduction option (waste of money)
        if result.selected_options:
            chosen = result.selected_options["ORD-1"]
            assert chosen.estimated_delay_reduction_days > 0


class TestCostModelBehavior:
    """Tests verifying cost model behavior varies with order value and risk."""

    def test_low_value_order_not_mitigated_high_value_high_risk_mitigated(self) -> None:
        """Test that low-value order is not mitigated while high-value high-risk order is.

        This verifies the cost model correctly scales with order value:
        - Action cost = fixed_fee + variable_rate * order_value
        - SLA penalty = penalty_rate * expected_delay * order_value * late_probability
        - For low-value orders, fixed fee dominates → mitigation not worth it
        - For high-value orders, penalty dominates → mitigation justified
        """

        # Use centralized assumptions to create options
        def make_expedite_option(order_value: float) -> MitigationOption:
            cost = EXPEDITE_FIXED_FEE_USD + EXPEDITE_VARIABLE_RATE * order_value
            return _make_option(
                MitigationActionType.EXPEDITE_SHIPPING,
                cost,
                EXPEDITE_DELAY_REDUCTION_DAYS,
            )

        # Low-value order: $1,000, high late probability (0.9)
        # Expected penalty without mitigation: 0.9 * 5.0 * (0.10 * 1000) = $450
        # Expedite cost: 150 + 0.20 * 1000 = $350
        # Residual penalty: 0.9 * 2.0 * (0.10 * 1000) = $180
        # Total with expedite: $350 + $180 = $530 > $450 → NOT worth it
        low_value_order = OrderMitigationProblem(
            order_id="ORD-LOW-VALUE",
            base_delay_days=5.0,
            sla_penalty_per_day_usd=SLA_PENALTY_RATE_PER_DAY * 1000.0,  # $100/day
            late_probability=0.9,
            quantity=100,
            candidate_options=[make_expedite_option(1000.0)],
        )

        # High-value order: $50,000, high late probability (0.9)
        # Expected penalty without mitigation: 0.9 * 5.0 * (0.10 * 50000) = $22,500
        # Expedite cost: 150 + 0.20 * 50000 = $10,150
        # Residual penalty: 0.9 * 2.0 * (0.10 * 50000) = $9,000
        # Total with expedite: $10,150 + $9,000 = $19,150 < $22,500 → WORTH IT
        high_value_order = OrderMitigationProblem(
            order_id="ORD-HIGH-VALUE",
            base_delay_days=5.0,
            sla_penalty_per_day_usd=SLA_PENALTY_RATE_PER_DAY * 50000.0,  # $5,000/day
            late_probability=0.9,
            quantity=5000,
            candidate_options=[make_expedite_option(50000.0)],
        )

        # Budget large enough for both
        constraints = OptimizationConstraints(
            max_budget_usd=20000.0,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=5.0,
        )

        result = solve_mitigation_plan([low_value_order, high_value_order], constraints)

        assert result.status in ("OPTIMAL", "FEASIBLE")

        # Low-value order should NOT be mitigated (mitigation costs more than penalty savings)
        assert "ORD-LOW-VALUE" in result.unmitigated_order_ids, (
            f"Low-value order should not be mitigated. "
            f"Selected: {result.selected_options.keys()}, "
            f"Unmitigated: {result.unmitigated_order_ids}"
        )

        # High-value order SHOULD be mitigated (penalty savings exceed mitigation cost)
        assert "ORD-HIGH-VALUE" in result.selected_options, (
            f"High-value high-risk order should be mitigated. "
            f"Selected: {result.selected_options.keys()}, "
            f"Unmitigated: {result.unmitigated_order_ids}"
        )

        # Verify the math: high-value order selected option is expedite
        chosen = result.selected_options["ORD-HIGH-VALUE"]
        assert chosen.action_type == MitigationActionType.EXPEDITE_SHIPPING
