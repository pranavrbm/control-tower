"""Backtest Evaluation Suite for the Control Tower.

Compares seven policies on REALIZED outcomes from the test split, grouped into
weekly batches by order date:

1. no_action: $0 spend, 0 delay reduction, full realized SLA penalty
2. always_expedite_flagged: always expedites every order flagged by the model
3. lookup_flagging: shipping-mode lookup (TRAIN late rate > threshold) + fixed expedite
4. model_flagging_fixed: model flagging plus fixed expedite action
5. full_system: model flagging plus optimizer (CP-SAT) under weekly budget
6. optimizer_all_orders: optimizer (CP-SAT) on ALL orders (no flag gate) under weekly budget
7. oracle: knows true labels (upper bound, NOT deployable)

Decision code uses ONLY feature columns and the model's calibrated predicted probability.
It NEVER reads late_delivery_risk or delay_days; those are used only to compute realized outcomes.

Each mitigation applies its expected delay reduction (scaled by confidence) from
optimizer/options.py to a late order's REALIZED delay.
Realized penalty = penalty_rate_per_day × remaining delay days × order value.
Each batch has a budget parameter from assumptions.py.

Reports per policy: mitigation cost, realized penalty, net total cost,
orders flagged, orders mitigated, recall on truly late orders,
false-alert rate, and net benefit versus no action with a 95% bootstrap
confidence interval over weekly batches.

Sensitivity: a grid over penalty rate, action effectiveness, and fixed-fee multiplier;
reports where each policy wins. Includes break-even analysis and results
with/without inventory reallocation.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import warnings
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from core.config import get_risk_threshold
from ml.calibration import IsotonicCalibratedModel, PlattCalibratedModel, XGBoostWrapper  # noqa: F401 - needed for unpickling
from ml.data import FEATURE_COLUMNS
from ml.predict import _load_models, _model_cache
from ml.train import load_data  # noqa: F401 - needed for unpickling
from optimizer.assumptions import (
    SLA_PENALTY_RATE_PER_DAY,
    load_expected_delay_by_mode,
)
from optimizer.mitigation_solver import (
    OptimizationConstraints,
    OrderMitigationProblem,
    solve_mitigation_plan,
)
from optimizer.options import OrderContext, build_mitigation_options, estimate_mitigation_cost
from schemas import MitigationActionType, MitigationOption

log = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION CONSTANTS (from assumptions.py, not tuned for any policy)
# =============================================================================

# Weekly budget for mitigation (from assumptions.py rationale: typical weekly
# mitigation budget for a mid-size electronics distributor)
WEEKLY_BUDGET_USD: float = 50000.0

# Shipping-mode lookup threshold: flag modes with TRAIN late rate above this
LOOKUP_LATE_RATE_THRESHOLD: float = 0.50

# Default action effectiveness scaling (confidence from assumptions)
DEFAULT_ACTION_EFFECTIVENESS: float = 1.0

# Fixed-fee multiplier for sensitivity (1.0 = base assumptions)
DEFAULT_FIXED_FEE_MULTIPLIER: float = 1.0

# Bootstrap configuration
BOOTSTRAP_N_ITERATIONS: int = 1000
BOOTSTRAP_CONFIDENCE_LEVEL: float = 0.95
MIN_BATCHES_FOR_BOOTSTRAP: int = 2
TIE_TOLERANCE: float = 1e-6

# Sensitivity grid
PENALTY_RATE_GRID: list[float] = [
    0.01,
    0.02,
    0.05,
    0.10,
    0.25,
    0.50,
    1.0,
    2.0,
]  # fraction of order value per day
EFFECTIVENESS_GRID: list[float] = [0.5, 1.0, 1.5]  # multiplier on delay reduction
FIXED_FEE_MULTIPLIER_GRID: list[float] = [0.1, 0.25, 1.0]  # multiplier on fixed fees

# Policy names - oracle is the 6th policy (upper bound, not deployable)
PolicyName = Literal[
    "no_action",
    "always_expedite_flagged",
    "lookup_flagging",
    "model_flagging_fixed",
    "full_system",
    "optimizer_all_orders",
    "oracle",
]

# Columns that decision code is FORBIDDEN from accessing (OrderRecord attribute names)
FORBIDDEN_DECISION_COLUMNS = frozenset({"actual_late", "actual_delay_days"})


def _verify_no_forbidden_columns(func_name: str, order: Any) -> None:
    """Verify that decision functions don't receive forbidden columns.

    This is a runtime check to enforce the rule that decision code
    must only use feature columns + calibrated probability.
    """
    for col in FORBIDDEN_DECISION_COLUMNS:
        if hasattr(order, col):
            raise RuntimeError(
                f"DECISION FUNCTION VIOLATION: {func_name} received OrderRecord with "
                f"forbidden column '{col}'. Decision code must only use feature columns "
                f"and calibrated predicted probability. Forbidden columns are only for "
                f"computing realized outcomes."
            )


# =============================================================================
# DATA CLASSES
# =============================================================================


@dataclass(frozen=True, slots=True)
class DecisionInput:
    """Input for decision functions - ONLY feature columns + calibrated probability.

    This is the ONLY data that decision-making code should receive.
    It explicitly excludes late_delivery_risk and delay_days.
    """

    order_id: str
    order_date: pd.Timestamp
    week_start: pd.Timestamp
    shipping_mode: str
    scheduled_shipping_days: int
    quantity: int
    sales: float
    region: str
    category: str
    late_probability: float  # Model's calibrated probability
    expected_delay_if_late: float  # From delay_stats.json by shipping_mode


@dataclass(frozen=True, slots=True)
class OrderRecord:
    """Single order with all fields needed for backtest.

    Includes both decision inputs and realized outcomes (for evaluation only).
    """

    # Decision inputs (feature columns + calibrated probability)
    order_id: str
    order_date: pd.Timestamp
    week_start: pd.Timestamp
    shipping_mode: str
    scheduled_shipping_days: int
    quantity: int
    sales: float
    region: str
    category: str
    late_probability: float
    expected_delay_if_late: float

    # Realized outcomes (ONLY for computing realized penalties/metrics)
    actual_late: int
    actual_delay_days: float

    def to_decision_input(self) -> DecisionInput:
        """Extract only the decision-relevant fields."""
        return DecisionInput(
            order_id=self.order_id,
            order_date=self.order_date,
            week_start=self.week_start,
            shipping_mode=self.shipping_mode,
            scheduled_shipping_days=self.scheduled_shipping_days,
            quantity=self.quantity,
            sales=self.sales,
            region=self.region,
            category=self.category,
            late_probability=self.late_probability,
            expected_delay_if_late=self.expected_delay_if_late,
        )


@dataclass(frozen=True, slots=True)
class BatchResult:
    """Results for a single weekly batch."""

    week_start: pd.Timestamp
    num_orders: int
    policy_results: dict[str, PolicyBatchMetrics]


@dataclass(frozen=True, slots=True)
class PolicyBatchMetrics:
    """Metrics for one policy on one batch."""

    mitigation_cost_usd: float
    realized_penalty_usd: float
    net_total_cost_usd: float
    orders_flagged: int
    orders_mitigated: int
    recall_on_truly_late: float
    false_alert_rate: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int


@dataclass(frozen=True, slots=True)
class AggregatedPolicyMetrics:
    """Aggregated metrics across all batches for one policy."""

    policy: str
    total_mitigation_cost_usd: float
    total_realized_penalty_usd: float
    total_net_cost_usd: float
    total_orders_flagged: int
    total_orders_mitigated: int
    total_true_positives: int
    total_false_positives: int
    total_true_negatives: int
    total_false_negatives: int
    weighted_recall: float
    weighted_false_alert_rate: float
    net_benefit_vs_no_action_mean: float
    net_benefit_vs_no_action_ci_lower: float
    net_benefit_vs_no_action_ci_upper: float


@dataclass(frozen=True, slots=True)
class SensitivityResult:
    """Result of sensitivity analysis for one parameter combination."""

    penalty_rate: float
    effectiveness: float
    fixed_fee_multiplier: float
    best_policy: str
    policy_costs: dict[str, float]


@dataclass(frozen=True, slots=True)
class BreakEvenResult:
    """Break-even analysis result for one (effectiveness, fixed_fee_multiplier) pair."""

    effectiveness: float
    fixed_fee_multiplier: float
    break_even_penalty_rate: float | None  # None if never beats no_action
    full_system_beats_no_action: bool


@dataclass(frozen=True, slots=True)
class ActionUsageStats:
    """Action usage statistics for a policy."""

    action_type: str
    count: int
    total_cost_usd: float
    total_delay_reduction_days: float


@dataclass(frozen=True, slots=True)
class EqualFlagVolumeResult:
    """Comparison at equal flag volume."""

    policy_a_name: str
    policy_b_name: str
    flag_volume_pct: float
    policy_a_metrics: AggregatedPolicyMetrics
    policy_b_metrics: AggregatedPolicyMetrics


@dataclass(frozen=True, slots=True)
class InventoryReallocationComparison:
    """Comparison with/without inventory reallocation."""

    with_reallocation: AggregatedPolicyMetrics
    without_reallocation: AggregatedPolicyMetrics


@dataclass(frozen=True, slots=True)
class EvalConfig:
    """Configuration for evaluation policies."""

    penalty_rate: float
    effectiveness_multiplier: float
    fixed_fee_multiplier: float
    weekly_budget: float
    threshold: float
    high_risk_modes: set[str]
    include_inventory_reallocation: bool = True


# =============================================================================
# SHIPPING-MODE LOOKUP (TRAIN late rates)
# =============================================================================


def _load_train_late_rates() -> dict[str, float]:
    """Load late rates by shipping mode from TRAIN split.

    Returns:
        Dict mapping shipping_mode -> late_rate on TRAIN split.
    """
    train_df, _, _ = load_data()
    late_rates = train_df.groupby("shipping_mode")["late_delivery_risk"].mean()
    return {str(k): float(v) for k, v in late_rates.to_dict().items()}


def _get_high_risk_modes(
    train_late_rates: dict[str, float], threshold: float = LOOKUP_LATE_RATE_THRESHOLD
) -> set[str]:
    """Get shipping modes with TRAIN late rate above threshold."""
    return {mode for mode, rate in train_late_rates.items() if rate > threshold}


def _compute_lookup_auc(train_late_rates: dict[str, float], test_df: pd.DataFrame) -> float:
    """Compute AUC of shipping-mode lookup on test split.

    The lookup is a binary classifier: flag if shipping_mode in high_risk_modes.
    """
    high_risk_modes = _get_high_risk_modes(train_late_rates)
    test_df = test_df.copy()
    test_df["lookup_flag"] = test_df["shipping_mode"].isin(high_risk_modes).astype(int)
    auc = roc_auc_score(test_df["late_delivery_risk"], test_df["lookup_flag"])
    return float(auc)


# =============================================================================
# DATA LOADING & MODEL PREDICTION
# =============================================================================


def load_test_data_with_predictions() -> pd.DataFrame:
    """Load test split, run model predictions, return DataFrame with all needed columns.

    Returns:
        DataFrame with columns: order_id (index), order_datetime, shipping_mode,
        scheduled_shipping_days, quantity, sales, order_region, order_country,
        category, late_delivery_risk (actual label), delay_days (actual),
        late_probability (model prediction), expected_delay_if_late.
    """
    log.info("Loading test data and generating model predictions...")

    # Load raw train/val/test splits
    train_df, val_df, test_df = load_data()

    # Load model artifacts (this populates _model_cache)
    _load_models()

    # Get calibrated model for predictions
    calibrated_model = _model_cache["_calibrated_model"]
    preprocessor = _model_cache["_preprocessor"]

    # Prepare test features using ONLY feature columns
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])

    # Get calibrated probabilities
    if calibrated_model is not None:
        test_proba = calibrated_model.predict_proba(X_test)[:, 1]
    else:
        # Fallback to raw XGBoost
        xgb_model = _model_cache["_xgboost_model"]
        dtest = xgb.DMatrix(X_test)
        test_proba = xgb_model.predict(dtest)

    # Build result DataFrame
    result = test_df.copy()
    result["late_probability"] = test_proba

    # Add expected delay if late (from delay_stats.json)
    delay_stats = load_expected_delay_by_mode()
    result["expected_delay_if_late"] = result["shipping_mode"].map(
        lambda m: delay_stats.get(m, 5.0)
    )

    # Ensure we have all required columns
    required_cols = [
        "order_datetime",
        "shipping_mode",
        "scheduled_shipping_days",
        "quantity",
        "sales",
        "order_region",
        "order_country",
        "category",
        "late_delivery_risk",
        "delay_days",
        "late_probability",
        "expected_delay_if_late",
    ]
    for col in required_cols:
        if col not in result.columns:
            raise ValueError(f"Required column '{col}' not found in test data")

    log.info("Loaded %d test orders with predictions", len(result))
    log.info("Actual late rate: %.3f", result["late_delivery_risk"].mean())
    log.info("Mean predicted probability: %.3f", result["late_probability"].mean())

    return result


def create_weekly_batches(df: pd.DataFrame) -> list[pd.DataFrame]:
    """Split DataFrame into weekly batches by order_date (Monday-start weeks).

    Args:
        df: DataFrame with 'order_datetime' column.

    Returns:
        List of DataFrames, one per week, sorted chronologically.
    """
    df = df.copy()
    df["week_start"] = df["order_datetime"].dt.to_period("W-MON").dt.to_timestamp()
    batches = [group for _, group in df.groupby("week_start", sort=True)]
    log.info("Created %d weekly batches", len(batches))
    for i, batch in enumerate(batches):
        log.debug(
            "  Batch %d: week_start=%s, orders=%d, late_rate=%.3f",
            i,
            batch["week_start"].iloc[0].strftime("%Y-%m-%d"),
            len(batch),
            batch["late_delivery_risk"].mean(),
        )
    return batches


def load_threshold() -> float:
    """Load the calibrated risk threshold via the single config source."""
    return get_risk_threshold()


# =============================================================================
# POLICY IMPLEMENTATIONS
# =============================================================================


def _apply_mitigation_to_order(
    decision_input: DecisionInput,
    action_type: MitigationActionType,
    effectiveness_multiplier: float = 1.0,
    fixed_fee_multiplier: float = 1.0,
) -> tuple[float, float]:
    """Apply a mitigation action to an order, return (cost_usd, delay_reduction_days).

    Uses centralized assumptions from optimizer/options.py. The delay reduction
    is scaled by the action's confidence and the effectiveness_multiplier.
    Fixed fees are scaled by fixed_fee_multiplier.

    Args:
        decision_input: DecisionInput with ONLY feature columns + probability.
        action_type: Type of mitigation action.
        effectiveness_multiplier: Sensitivity parameter (1.0 = base assumptions).
        fixed_fee_multiplier: Sensitivity parameter for fixed fees (1.0 = base).

    Returns:
        Tuple of (mitigation_cost_usd, realized_delay_reduction_days).
    """
    # Verify decision function doesn't have access to forbidden columns
    _verify_no_forbidden_columns("_apply_mitigation_to_order", decision_input)

    ctx = OrderContext(
        order_id=decision_input.order_id,
        order_value_usd=decision_input.sales,
        shipping_mode=decision_input.shipping_mode,
        region=decision_input.region,
        category=decision_input.category,
        quantity=decision_input.quantity,
    )

    # Get base estimate
    estimate = estimate_mitigation_cost(ctx, action_type)
    _ = float(estimate["cost_delta_usd"])  # unused, but kept for reference
    base_delay_reduction = float(estimate["expected_delay_reduction_days"])
    confidence = float(estimate["confidence"])

    # Scale fixed fee component
    action_params = {
        MitigationActionType.EXPEDITE_SHIPPING: {"fixed_fee": 150.0, "variable_rate": 0.20},
        MitigationActionType.ALTERNATE_SUPPLIER: {"fixed_fee": 1000.0, "variable_rate": 0.15},
        MitigationActionType.ALTERNATE_ROUTE: {"fixed_fee": 200.0, "variable_rate": 0.12},
        MitigationActionType.INVENTORY_REALLOCATION: {"fixed_fee": 50.0, "variable_rate": 0.0},
    }
    params = action_params.get(action_type, {"fixed_fee": 0.0, "variable_rate": 0.0})
    fixed_fee = params["fixed_fee"] * fixed_fee_multiplier
    variable_cost = params["variable_rate"] * decision_input.sales
    cost_usd = fixed_fee + variable_cost

    # Scale delay reduction by confidence and effectiveness multiplier
    realized_reduction = base_delay_reduction * confidence * effectiveness_multiplier

    return cost_usd, realized_reduction


def _get_flagged_orders(
    orders: list[DecisionInput],
    threshold: float,
) -> list[DecisionInput]:
    """Get orders flagged as high-risk by the model."""
    return [o for o in orders if o.late_probability >= threshold]


def _get_lookup_flagged_orders(
    orders: list[DecisionInput],
    high_risk_modes: set[str],
) -> list[DecisionInput]:
    """Get orders flagged by shipping-mode lookup (TRAIN late rate > threshold)."""
    return [o for o in orders if o.shipping_mode in high_risk_modes]


def _compute_classification_metrics(
    orders: list[OrderRecord],
    flagged_ids: set[str],
) -> dict[str, int]:
    """Compute TP/FP/TN/FN for flagged vs actual late (using realized outcomes)."""
    metrics = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for order in orders:
        is_flagged = order.order_id in flagged_ids
        is_late = order.actual_late == 1
        if is_flagged and is_late:
            metrics["tp"] += 1
        elif is_flagged and not is_late:
            metrics["fp"] += 1
        elif not is_flagged and is_late:
            metrics["fn"] += 1
        else:
            metrics["tn"] += 1
    return metrics


def evaluate_no_action(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],  # Only for realized outcomes
    penalty_rate: float,
) -> PolicyBatchMetrics:
    """Policy (a): No action - full realized penalty for late orders."""
    # Decision code only uses decision_inputs (no actual_late, no delay_days)
    _verify_no_forbidden_columns(
        "evaluate_no_action", decision_inputs[0] if decision_inputs else None
    )

    mitigation_cost = 0.0
    realized_penalty = 0.0
    tp = fp = tn = fn = 0

    # Compute realized outcomes using orders (which have actual_late, actual_delay_days)
    for order in orders:
        if order.actual_late == 1 and order.actual_delay_days > 0:
            penalty = penalty_rate * order.actual_delay_days * order.sales
            realized_penalty += penalty

        # No orders flagged
        if order.actual_late == 1:
            fn += 1
        else:
            tn += 1

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=0,
        orders_mitigated=0,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_always_expedite_flagged(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (b): Always expedite EVERY order (not just model-flagged).

    This is a naive baseline that applies expedite shipping to all orders
    regardless of model prediction, to show the cost of blanket expediting.
    """
    _verify_no_forbidden_columns(
        "evaluate_always_expedite_flagged", decision_inputs[0] if decision_inputs else None
    )

    # Always expedite ALL orders - flag every order
    flagged_ids = {o.order_id for o in decision_inputs}

    mitigation_cost = 0.0
    realized_penalty = 0.0
    orders_mitigated = 0
    tp = fp = tn = fn = 0

    for order in orders:
        is_flagged = True  # All orders are flagged
        is_late = order.actual_late == 1

        # Classification metrics (using realized outcomes)
        if is_flagged and is_late:
            tp += 1
        elif is_flagged and not is_late:
            fp += 1
        elif not is_flagged and is_late:
            fn += 1
        else:
            tn += 1

        # Apply expedite shipping to ALL orders
        decision_input = next(o for o in decision_inputs if o.order_id == order.order_id)
        cost, delay_reduction = _apply_mitigation_to_order(
            decision_input,
            MitigationActionType.EXPEDITE_SHIPPING,
            config.effectiveness_multiplier,
            config.fixed_fee_multiplier,
        )
        mitigation_cost += cost
        orders_mitigated += 1

        # Realized penalty: remaining delay after mitigation
        if is_late and order.actual_delay_days > 0:
            remaining_delay = max(0.0, order.actual_delay_days - delay_reduction)
            penalty = config.penalty_rate * remaining_delay * order.sales
            realized_penalty += penalty

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged_ids),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_lookup_flagging(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (c): Shipping-mode lookup flagging (TRAIN late rate > threshold) plus fixed expedite."""
    _verify_no_forbidden_columns(
        "evaluate_lookup_flagging", decision_inputs[0] if decision_inputs else None
    )

    flagged = _get_lookup_flagged_orders(decision_inputs, config.high_risk_modes)
    flagged_ids = {o.order_id for o in flagged}

    mitigation_cost = 0.0
    realized_penalty = 0.0
    orders_mitigated = 0
    tp = fp = tn = fn = 0

    for order in orders:
        is_flagged = order.order_id in flagged_ids
        is_late = order.actual_late == 1

        if is_flagged and is_late:
            tp += 1
        elif is_flagged and not is_late:
            fp += 1
        elif not is_flagged and is_late:
            fn += 1
        else:
            tn += 1

        if is_flagged:
            decision_input = next(o for o in decision_inputs if o.order_id == order.order_id)
            cost, delay_reduction = _apply_mitigation_to_order(
                decision_input,
                MitigationActionType.EXPEDITE_SHIPPING,
                config.effectiveness_multiplier,
                config.fixed_fee_multiplier,
            )
            mitigation_cost += cost
            orders_mitigated += 1

            if is_late and order.actual_delay_days > 0:
                remaining_delay = max(0.0, order.actual_delay_days - delay_reduction)
                penalty = config.penalty_rate * remaining_delay * order.sales
                realized_penalty += penalty
        elif is_late and order.actual_delay_days > 0:
            penalty = config.penalty_rate * order.actual_delay_days * order.sales
            realized_penalty += penalty

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_model_flagging_fixed(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (d): Model flagging plus fixed expedite action (no optimization).

    Only orders with predicted probability >= threshold are expedited.
    """
    _verify_no_forbidden_columns(
        "evaluate_model_flagging_fixed", decision_inputs[0] if decision_inputs else None
    )

    flagged = _get_flagged_orders(decision_inputs, config.threshold)
    flagged_ids = {o.order_id for o in flagged}

    mitigation_cost = 0.0
    realized_penalty = 0.0
    orders_mitigated = 0
    tp = fp = tn = fn = 0

    for order in orders:
        is_flagged = order.order_id in flagged_ids
        is_late = order.actual_late == 1

        # Classification metrics (using realized outcomes)
        if is_flagged and is_late:
            tp += 1
        elif is_flagged and not is_late:
            fp += 1
        elif not is_flagged and is_late:
            fn += 1
        else:
            tn += 1

        if is_flagged:
            # Apply expedite shipping using ONLY decision_input
            decision_input = next(o for o in decision_inputs if o.order_id == order.order_id)
            cost, delay_reduction = _apply_mitigation_to_order(
                decision_input,
                MitigationActionType.EXPEDITE_SHIPPING,
                config.effectiveness_multiplier,
                config.fixed_fee_multiplier,
            )
            mitigation_cost += cost
            orders_mitigated += 1

            # Realized penalty: remaining delay after mitigation
            if is_late and order.actual_delay_days > 0:
                remaining_delay = max(0.0, order.actual_delay_days - delay_reduction)
                penalty = config.penalty_rate * remaining_delay * order.sales
                realized_penalty += penalty
        elif is_late and order.actual_delay_days > 0:
            penalty = config.penalty_rate * order.actual_delay_days * order.sales
            realized_penalty += penalty

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def _build_optimization_problems(
    flagged: list[DecisionInput],
    penalty_rate: float,
    effectiveness_multiplier: float,
    fixed_fee_multiplier: float,
    include_inventory_reallocation: bool = True,
) -> list[OrderMitigationProblem]:
    """Build OrderMitigationProblem list for flagged orders using optimizer/options.py."""
    # Verify decision inputs don't have forbidden columns
    _verify_no_forbidden_columns("_build_optimization_problems", flagged[0] if flagged else None)

    problems: list[OrderMitigationProblem] = []
    for order in flagged:
        ctx = OrderContext(
            order_id=order.order_id,
            order_value_usd=order.sales,
            shipping_mode=order.shipping_mode,
            region=order.region,
            category=order.category,
            quantity=order.quantity,
        )
        options = build_mitigation_options(ctx)

        # Optionally remove inventory reallocation
        if not include_inventory_reallocation:
            options = [
                o for o in options if o.action_type != MitigationActionType.INVENTORY_REALLOCATION
            ]

        scaled_options = []
        for opt in options:
            base_reduction = opt.estimated_delay_reduction_days
            confidence = opt.confidence
            scaled_reduction = base_reduction * confidence * effectiveness_multiplier

            # Scale fixed fee
            action_params = {
                MitigationActionType.EXPEDITE_SHIPPING: {"fixed_fee": 150.0, "variable_rate": 0.20},
                MitigationActionType.ALTERNATE_SUPPLIER: {
                    "fixed_fee": 1000.0,
                    "variable_rate": 0.15,
                },
                MitigationActionType.ALTERNATE_ROUTE: {"fixed_fee": 200.0, "variable_rate": 0.12},
                MitigationActionType.INVENTORY_REALLOCATION: {
                    "fixed_fee": 50.0,
                    "variable_rate": 0.0,
                },
            }
            params = action_params.get(opt.action_type, {"fixed_fee": 0.0, "variable_rate": 0.0})
            fixed_fee = params["fixed_fee"] * fixed_fee_multiplier
            variable_cost = params["variable_rate"] * order.sales
            scaled_cost = fixed_fee + variable_cost

            scaled_options.append(
                MitigationOption(
                    action_id=opt.action_id,
                    action_type=opt.action_type,
                    description=opt.description,
                    estimated_cost_usd=round(scaled_cost, 2),
                    estimated_delay_reduction_days=round(scaled_reduction, 1),
                    confidence=opt.confidence,
                    affected_orders=opt.affected_orders,
                    required_approvals=opt.required_approvals,
                    implementation_lead_time_days=opt.implementation_lead_time_days,
                    valid_until=opt.valid_until,
                )
            )

        problem = OrderMitigationProblem(
            order_id=order.order_id,
            base_delay_days=order.expected_delay_if_late,
            sla_penalty_per_day_usd=penalty_rate * order.sales,
            late_probability=order.late_probability,
            quantity=order.quantity,
            candidate_options=scaled_options,
        )
        problems.append(problem)
    return problems


def _compute_realized_penalty_from_optimizer(
    orders: list[OrderRecord],
    result: Any,
    penalty_rate: float,
) -> float:
    """Compute realized penalty using optimizer's selected options (uses realized outcomes)."""
    selected_by_order = dict(result.selected_options.items())
    mitigated_ids = set(selected_by_order.keys())

    total_realized_penalty = 0.0
    for order in orders:
        is_late = order.actual_late == 1
        if not is_late or order.actual_delay_days <= 0:
            continue

        if order.order_id in mitigated_ids:
            opt = selected_by_order[order.order_id]
            delay_reduction = opt.estimated_delay_reduction_days
            remaining_delay = max(0.0, order.actual_delay_days - delay_reduction)
            penalty = penalty_rate * remaining_delay * order.sales
        else:
            penalty = penalty_rate * order.actual_delay_days * order.sales

        total_realized_penalty += penalty
    return total_realized_penalty


def _compute_realized_penalty_no_mitigation(
    orders: list[OrderRecord], penalty_rate: float
) -> float:
    """Compute realized penalty when no mitigation is applied."""
    return sum(
        penalty_rate * o.actual_delay_days * o.sales
        for o in orders
        if o.actual_late == 1 and o.actual_delay_days > 0
    )


def evaluate_full_system(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (e): Model flagging plus optimizer (CP-SAT) under weekly budget."""
    _verify_no_forbidden_columns(
        "evaluate_full_system", decision_inputs[0] if decision_inputs else None
    )

    flagged = _get_flagged_orders(decision_inputs, config.threshold)
    flagged_ids = {o.order_id for o in flagged}

    cls_metrics = _compute_classification_metrics(orders, flagged_ids)

    problems = _build_optimization_problems(
        flagged,
        config.penalty_rate,
        config.effectiveness_multiplier,
        config.fixed_fee_multiplier,
        config.include_inventory_reallocation,
    )

    if problems:
        constraints = OptimizationConstraints(
            max_budget_usd=config.weekly_budget,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=10.0,
        )
        result = solve_mitigation_plan(problems, constraints)

        mitigation_cost = result.total_mitigation_cost_usd
        orders_mitigated = len(result.selected_options)
        realized_penalty = _compute_realized_penalty_from_optimizer(
            orders, result, config.penalty_rate
        )
    else:
        mitigation_cost = 0.0
        orders_mitigated = 0
        realized_penalty = _compute_realized_penalty_no_mitigation(orders, config.penalty_rate)

    tp = cls_metrics["tp"]
    fp = cls_metrics["fp"]
    tn = cls_metrics["tn"]
    fn = cls_metrics["fn"]

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_optimizer_all_orders(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (f): Optimizer (CP-SAT) on ALL orders - no flag gate.

    This policy runs the optimizer on every order using the calibrated probability
    (no threshold filtering), under the same weekly budget constraint.
    It represents the performance if we optimize without a pre-selection gate.
    """
    _verify_no_forbidden_columns(
        "evaluate_optimizer_all_orders", decision_inputs[0] if decision_inputs else None
    )

    # No flag gate - all orders go to optimizer
    flagged = decision_inputs
    flagged_ids = {o.order_id for o in flagged}

    cls_metrics = _compute_classification_metrics(orders, flagged_ids)

    problems = _build_optimization_problems(
        flagged,
        config.penalty_rate,
        config.effectiveness_multiplier,
        config.fixed_fee_multiplier,
        config.include_inventory_reallocation,
    )

    if problems:
        constraints = OptimizationConstraints(
            max_budget_usd=config.weekly_budget,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=10.0,
        )
        result = solve_mitigation_plan(problems, constraints)

        mitigation_cost = result.total_mitigation_cost_usd
        orders_mitigated = len(result.selected_options)
        realized_penalty = _compute_realized_penalty_from_optimizer(
            orders, result, config.penalty_rate
        )
    else:
        mitigation_cost = 0.0
        orders_mitigated = 0
        realized_penalty = _compute_realized_penalty_no_mitigation(orders, config.penalty_rate)

    tp = cls_metrics["tp"]
    fp = cls_metrics["fp"]
    tn = cls_metrics["tn"]
    fn = cls_metrics["fn"]

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_oracle(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Policy (g): Oracle - knows true labels (upper bound, NOT deployable).

    This policy knows which orders are actually late and optimizes mitigation
    only for those orders. It represents the theoretical ceiling of performance.
    """
    _verify_no_forbidden_columns("evaluate_oracle", decision_inputs[0] if decision_inputs else None)

    # Oracle knows true labels - flag only actually late orders
    actually_late_ids = {o.order_id for o in orders if o.actual_late == 1}
    flagged_decision_inputs = [d for d in decision_inputs if d.order_id in actually_late_ids]

    # Build optimization problems only for actually late orders
    flagged_for_oracle = [d for d in decision_inputs if d.order_id in actually_late_ids]

    problems = _build_optimization_problems(
        flagged_for_oracle,
        config.penalty_rate,
        config.effectiveness_multiplier,
        config.fixed_fee_multiplier,
        config.include_inventory_reallocation,
    )

    if problems:
        constraints = OptimizationConstraints(
            max_budget_usd=config.weekly_budget,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=10.0,
        )
        result = solve_mitigation_plan(problems, constraints)

        mitigation_cost = result.total_mitigation_cost_usd
        orders_mitigated = len(result.selected_options)
        realized_penalty = _compute_realized_penalty_from_optimizer(
            orders, result, config.penalty_rate
        )
    else:
        mitigation_cost = 0.0
        orders_mitigated = 0
        realized_penalty = _compute_realized_penalty_no_mitigation(orders, config.penalty_rate)

    # Oracle has perfect classification
    tp = len(actually_late_ids)
    fp = 0
    tn = len(orders) - len(actually_late_ids)
    fn = 0

    net_cost = mitigation_cost + realized_penalty
    recall = 1.0 if (tp + fn) > 0 else 0.0
    far = 0.0

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged_decision_inputs),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def evaluate_all_policies_on_batch(
    decision_inputs: list[DecisionInput],
    orders: list[OrderRecord],
    config: EvalConfig,
) -> dict[str, PolicyBatchMetrics]:
    """Evaluate all seven policies on a single batch of orders."""
    return {
        "no_action": evaluate_no_action(decision_inputs, orders, config.penalty_rate),
        "always_expedite_flagged": evaluate_always_expedite_flagged(
            decision_inputs, orders, config
        ),
        "lookup_flagging": evaluate_lookup_flagging(decision_inputs, orders, config),
        "model_flagging_fixed": evaluate_model_flagging_fixed(decision_inputs, orders, config),
        "full_system": evaluate_full_system(decision_inputs, orders, config),
        "optimizer_all_orders": evaluate_optimizer_all_orders(decision_inputs, orders, config),
        "oracle": evaluate_oracle(decision_inputs, orders, config),
    }


# =============================================================================
# ACTION USAGE ANALYSIS
# =============================================================================


def compute_action_usage(
    _batch_results: list[BatchResult],
    all_decision_inputs: list[DecisionInput],
    all_orders: list[OrderRecord],
    config: EvalConfig,
) -> dict[str, list[ActionUsageStats]]:
    """Compute action usage statistics for full_system and oracle policies.

    Returns:
        Dict mapping policy name -> list of ActionUsageStats per action type.
    """
    # Re-run full_system and oracle on full data to capture selected options
    # We need to collect all selected options across all batches

    action_usage: dict[str, dict[str, dict[str, Any]]] = {
        "full_system": {},
        "oracle": {},
    }

    # Re-evaluate full_system on full dataset to get selected options
    threshold = config.threshold
    flagged_fs = [di for di in all_decision_inputs if di.late_probability >= threshold]
    problems_fs = _build_optimization_problems(
        flagged_fs,
        config.penalty_rate,
        config.effectiveness_multiplier,
        config.fixed_fee_multiplier,
        config.include_inventory_reallocation,
    )
    if problems_fs:
        constraints = OptimizationConstraints(
            max_budget_usd=config.weekly_budget,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=30.0,
        )
        result_fs = solve_mitigation_plan(problems_fs, constraints)
        for _order_id, opt in result_fs.selected_options.items():
            action_type = opt.action_type.value
            cost = opt.estimated_cost_usd
            delay_red = opt.estimated_delay_reduction_days
            if action_type not in action_usage["full_system"]:
                action_usage["full_system"][action_type] = {
                    "count": 0,
                    "cost": 0.0,
                    "delay_red": 0.0,
                }
            action_usage["full_system"][action_type]["count"] += 1
            action_usage["full_system"][action_type]["cost"] += cost
            action_usage["full_system"][action_type]["delay_red"] += delay_red

    # Re-evaluate oracle on full dataset
    actually_late_ids = {o.order_id for o in all_orders if o.actual_late == 1}
    flagged_oracle = [di for di in all_decision_inputs if di.order_id in actually_late_ids]
    problems_oracle = _build_optimization_problems(
        flagged_oracle,
        config.penalty_rate,
        config.effectiveness_multiplier,
        config.fixed_fee_multiplier,
        config.include_inventory_reallocation,
    )
    if problems_oracle:
        constraints = OptimizationConstraints(
            max_budget_usd=config.weekly_budget,
            supplier_capacities={},
            min_delay_reduction_days=0.0,
            require_action_per_order=False,
            time_limit_seconds=30.0,
        )
        result_oracle = solve_mitigation_plan(problems_oracle, constraints)
        for _order_id, opt in result_oracle.selected_options.items():
            action_type = opt.action_type.value
            cost = opt.estimated_cost_usd
            delay_red = opt.estimated_delay_reduction_days
            if action_type not in action_usage["oracle"]:
                action_usage["oracle"][action_type] = {"count": 0, "cost": 0.0, "delay_red": 0.0}
            action_usage["oracle"][action_type]["count"] += 1
            action_usage["oracle"][action_type]["cost"] += cost
            action_usage["oracle"][action_type]["delay_red"] += delay_red

    # Convert to list of ActionUsageStats
    result: dict[str, list[ActionUsageStats]] = {}
    for policy in ["full_system", "oracle"]:
        stats_list = []
        for action_type, data in sorted(action_usage[policy].items()):
            stats_list.append(
                ActionUsageStats(
                    action_type=action_type,
                    count=data["count"],
                    total_cost_usd=data["cost"],
                    total_delay_reduction_days=data["delay_red"],
                )
            )
        result[policy] = stats_list

    return result


def run_equal_flag_volume_comparison(
    all_decision_inputs: list[DecisionInput],
    all_orders: list[OrderRecord],
    config: EvalConfig,
    flag_volume_pct: float = 0.35,
) -> EqualFlagVolumeResult:
    """Compare model flagging at top X% vs lookup flagging at same volume.

    Args:
        all_decision_inputs: All decision inputs.
        all_orders: All order records.
        config: Evaluation config.
        flag_volume_pct: Fraction of orders to flag (default 35%).
    """
    # Model flagging at top X% by probability
    sorted_by_prob = sorted(all_decision_inputs, key=lambda x: x.late_probability, reverse=True)
    n_flag = int(len(sorted_by_prob) * flag_volume_pct)
    model_top_ids = {di.order_id for di in sorted_by_prob[:n_flag]}

    # Lookup flagging - use the high_risk_modes which should give ~35% flag rate
    flagged_lookup = _get_lookup_flagged_orders(all_decision_inputs, config.high_risk_modes)
    lookup_ids = {o.order_id for o in flagged_lookup}

    # Model top X% with fixed expedite
    metrics_model = _evaluate_pre_flagged_fixed(
        all_decision_inputs, all_orders, model_top_ids, config
    )
    metrics_lookup = _evaluate_pre_flagged_fixed(
        all_decision_inputs, all_orders, lookup_ids, config
    )

    # Aggregate metrics to AggregatedPolicyMetrics format
    def to_aggregated(policy_name: str, metrics: PolicyBatchMetrics) -> AggregatedPolicyMetrics:
        return AggregatedPolicyMetrics(
            policy=policy_name,
            total_mitigation_cost_usd=metrics.mitigation_cost_usd,
            total_realized_penalty_usd=metrics.realized_penalty_usd,
            total_net_cost_usd=metrics.net_total_cost_usd,
            total_orders_flagged=metrics.orders_flagged,
            total_orders_mitigated=metrics.orders_mitigated,
            total_true_positives=metrics.true_positives,
            total_false_positives=metrics.false_positives,
            total_true_negatives=metrics.true_negatives,
            total_false_negatives=metrics.false_negatives,
            weighted_recall=metrics.recall_on_truly_late,
            weighted_false_alert_rate=metrics.false_alert_rate,
            net_benefit_vs_no_action_mean=0.0,  # Not computed here
            net_benefit_vs_no_action_ci_lower=0.0,
            net_benefit_vs_no_action_ci_upper=0.0,
        )

    return EqualFlagVolumeResult(
        policy_a_name=f"model_top_{int(flag_volume_pct * 100)}pct",
        policy_b_name="lookup_flagging",
        flag_volume_pct=flag_volume_pct,
        policy_a_metrics=to_aggregated(f"model_top_{int(flag_volume_pct * 100)}pct", metrics_model),
        policy_b_metrics=to_aggregated("lookup_flagging", metrics_lookup),
    )


def _evaluate_pre_flagged_fixed(
    all_decision_inputs: list[DecisionInput],
    all_orders: list[OrderRecord],
    flagged_ids: set[str],
    config: EvalConfig,
) -> PolicyBatchMetrics:
    """Evaluate fixed expedite on a pre-determined set of flagged order IDs."""
    _verify_no_forbidden_columns(
        "_evaluate_pre_flagged_fixed", all_decision_inputs[0] if all_decision_inputs else None
    )

    mitigation_cost = 0.0
    realized_penalty = 0.0
    orders_mitigated = 0
    tp = fp = tn = fn = 0

    for order in all_orders:
        is_flagged = order.order_id in flagged_ids
        is_late = order.actual_late == 1

        if is_flagged and is_late:
            tp += 1
        elif is_flagged and not is_late:
            fp += 1
        elif not is_flagged and is_late:
            fn += 1
        else:
            tn += 1

        if is_flagged:
            decision_input = next(o for o in all_decision_inputs if o.order_id == order.order_id)
            cost, delay_reduction = _apply_mitigation_to_order(
                decision_input,
                MitigationActionType.EXPEDITE_SHIPPING,
                config.effectiveness_multiplier,
                config.fixed_fee_multiplier,
            )
            mitigation_cost += cost
            orders_mitigated += 1

            if is_late and order.actual_delay_days > 0:
                remaining_delay = max(0.0, order.actual_delay_days - delay_reduction)
                penalty = config.penalty_rate * remaining_delay * order.sales
                realized_penalty += penalty
        elif is_late and order.actual_delay_days > 0:
            penalty = config.penalty_rate * order.actual_delay_days * order.sales
            realized_penalty += penalty

    net_cost = mitigation_cost + realized_penalty
    recall = 0.0 if (tp + fn) == 0 else tp / (tp + fn)
    far = 0.0 if (fp + tn) == 0 else fp / (fp + tn)

    return PolicyBatchMetrics(
        mitigation_cost_usd=mitigation_cost,
        realized_penalty_usd=realized_penalty,
        net_total_cost_usd=net_cost,
        orders_flagged=len(flagged_ids),
        orders_mitigated=orders_mitigated,
        recall_on_truly_late=recall,
        false_alert_rate=far,
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
    )


def run_inventory_reallocation_comparison(
    all_decision_inputs: list[DecisionInput],
    all_orders: list[OrderRecord],
    config: EvalConfig,
) -> dict[str, InventoryReallocationComparison]:
    """Run full_system and oracle with and without inventory reallocation."""
    results = {}

    for policy_name in ["full_system", "oracle"]:
        # With inventory reallocation
        config_with = EvalConfig(
            penalty_rate=config.penalty_rate,
            effectiveness_multiplier=config.effectiveness_multiplier,
            fixed_fee_multiplier=config.fixed_fee_multiplier,
            weekly_budget=config.weekly_budget,
            threshold=config.threshold,
            high_risk_modes=config.high_risk_modes,
            include_inventory_reallocation=True,
        )

        # Without inventory reallocation
        config_without = EvalConfig(
            penalty_rate=config.penalty_rate,
            effectiveness_multiplier=config.effectiveness_multiplier,
            fixed_fee_multiplier=config.fixed_fee_multiplier,
            weekly_budget=config.weekly_budget,
            threshold=config.threshold,
            high_risk_modes=config.high_risk_modes,
            include_inventory_reallocation=False,
        )

        # Evaluate on full dataset
        if policy_name == "full_system":
            with_metrics = evaluate_full_system(all_decision_inputs, all_orders, config_with)
            without_metrics = evaluate_full_system(all_decision_inputs, all_orders, config_without)
        else:  # oracle
            with_metrics = evaluate_oracle(all_decision_inputs, all_orders, config_with)
            without_metrics = evaluate_oracle(all_decision_inputs, all_orders, config_without)

        def to_aggregated(policy: str, metrics: PolicyBatchMetrics) -> AggregatedPolicyMetrics:
            return AggregatedPolicyMetrics(
                policy=policy,
                total_mitigation_cost_usd=metrics.mitigation_cost_usd,
                total_realized_penalty_usd=metrics.realized_penalty_usd,
                total_net_cost_usd=metrics.net_total_cost_usd,
                total_orders_flagged=metrics.orders_flagged,
                total_orders_mitigated=metrics.orders_mitigated,
                total_true_positives=metrics.true_positives,
                total_false_positives=metrics.false_positives,
                total_true_negatives=metrics.true_negatives,
                total_false_negatives=metrics.false_negatives,
                weighted_recall=metrics.recall_on_truly_late,
                weighted_false_alert_rate=metrics.false_alert_rate,
                net_benefit_vs_no_action_mean=0.0,
                net_benefit_vs_no_action_ci_lower=0.0,
                net_benefit_vs_no_action_ci_upper=0.0,
            )

        results[policy_name] = InventoryReallocationComparison(
            with_reallocation=to_aggregated(f"{policy_name}_with", with_metrics),
            without_reallocation=to_aggregated(f"{policy_name}_without", without_metrics),
        )

    return results


# =============================================================================
# BOOTSTRAP CONFIDENCE INTERVALS
# =============================================================================


def bootstrap_net_benefit_ci(
    batch_results: list[BatchResult],
    policy_a: str,
    policy_b: str = "no_action",
    n_iterations: int = BOOTSTRAP_N_ITERATIONS,
    confidence: float = BOOTSTRAP_CONFIDENCE_LEVEL,
) -> tuple[float, float, float]:
    """Compute bootstrap 95% CI for net benefit of policy_a vs policy_b.

    Net benefit = (cost_b - cost_a) where cost = net_total_cost_usd.
    Positive means policy_a is better (lower cost).

    Args:
        batch_results: List of BatchResult objects.
        policy_a: Policy name to evaluate (e.g., "full_system").
        policy_b: Baseline policy name (default: "no_action").
        n_iterations: Number of bootstrap resamples.
        confidence: Confidence level (default: 0.95).

    Returns:
        Tuple of (mean_net_benefit, ci_lower, ci_upper).
    """
    costs_a_list: list[float] = []
    costs_b_list: list[float] = []
    for batch in batch_results:
        costs_a_list.append(batch.policy_results[policy_a].net_total_cost_usd)
        costs_b_list.append(batch.policy_results[policy_b].net_total_cost_usd)

    costs_a = np.array(costs_a_list)
    costs_b = np.array(costs_b_list)
    n_batches = len(costs_a)

    if n_batches < MIN_BATCHES_FOR_BOOTSTRAP:
        mean_benefit = float(np.mean(costs_b - costs_a))
        return mean_benefit, mean_benefit, mean_benefit

    benefits_list: list[float] = []
    rng = np.random.default_rng(42)
    for _ in range(n_iterations):
        indices = rng.integers(0, n_batches, n_batches)
        benefit = float(np.mean(costs_b[indices] - costs_a[indices]))
        benefits_list.append(benefit)

    benefits = np.array(benefits_list)
    mean_benefit = float(np.mean(benefits))
    alpha = (1 - confidence) / 2
    ci_lower = float(np.percentile(benefits, alpha * 100))
    ci_upper = float(np.percentile(benefits, (1 - alpha) * 100))

    return mean_benefit, ci_lower, ci_upper


# =============================================================================
# AGGREGATION & REPORTING
# =============================================================================


def aggregate_batch_results(
    batch_results: list[BatchResult],
) -> dict[str, AggregatedPolicyMetrics]:
    """Aggregate per-batch results into overall policy metrics with bootstrap CIs."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]
    aggregated = {}

    for policy in policies:
        total_mitigation = sum(b.policy_results[policy].mitigation_cost_usd for b in batch_results)
        total_penalty = sum(b.policy_results[policy].realized_penalty_usd for b in batch_results)
        total_net = sum(b.policy_results[policy].net_total_cost_usd for b in batch_results)
        total_flagged = sum(b.policy_results[policy].orders_flagged for b in batch_results)
        total_mitigated = sum(b.policy_results[policy].orders_mitigated for b in batch_results)
        total_tp = sum(b.policy_results[policy].true_positives for b in batch_results)
        total_fp = sum(b.policy_results[policy].false_positives for b in batch_results)
        total_tn = sum(b.policy_results[policy].true_negatives for b in batch_results)
        total_fn = sum(b.policy_results[policy].false_negatives for b in batch_results)

        weighted_recall = 0.0 if (total_tp + total_fn) == 0 else total_tp / (total_tp + total_fn)
        weighted_far = 0.0 if (total_fp + total_tn) == 0 else total_fp / (total_fp + total_tn)

        if policy == "no_action":
            mean_benefit = ci_lower = ci_upper = 0.0
        else:
            mean_benefit, ci_lower, ci_upper = bootstrap_net_benefit_ci(batch_results, policy)

        aggregated[policy] = AggregatedPolicyMetrics(
            policy=policy,
            total_mitigation_cost_usd=total_mitigation,
            total_realized_penalty_usd=total_penalty,
            total_net_cost_usd=total_net,
            total_orders_flagged=total_flagged,
            total_orders_mitigated=total_mitigated,
            total_true_positives=total_tp,
            total_false_positives=total_fp,
            total_true_negatives=total_tn,
            total_false_negatives=total_fn,
            weighted_recall=weighted_recall,
            weighted_false_alert_rate=weighted_far,
            net_benefit_vs_no_action_mean=mean_benefit,
            net_benefit_vs_no_action_ci_lower=ci_lower,
            net_benefit_vs_no_action_ci_upper=ci_upper,
        )

    return aggregated


def run_sensitivity_analysis(  # noqa: PLR0913, PLR0917
    all_decision_inputs: list[DecisionInput],
    all_orders: list[OrderRecord],
    threshold: float,
    high_risk_modes: set[str],
    weekly_budget: float,
) -> list[SensitivityResult]:
    """Run sensitivity grid over penalty rate, action effectiveness, and fixed-fee multiplier.

    For expensive policies (full_system, oracle), use a stratified sample to approximate.
    For simple policies, evaluate on full dataset.
    """
    # Create a stratified sample for expensive policies (full_system, oracle)
    # Sample ~2000 orders maintaining late/on-time ratio
    rng = np.random.default_rng(42)
    late_orders = [o for o in all_orders if o.actual_late == 1]
    on_time_orders = [o for o in all_orders if o.actual_late == 0]
    sample_size = min(2000, len(all_orders))
    late_sample_size = int(sample_size * len(late_orders) / len(all_orders))
    on_time_sample_size = sample_size - late_sample_size

    sampled_late_indices: np.ndarray = (
        rng.choice(len(late_orders), size=late_sample_size, replace=False)
        if late_orders
        else np.array([], dtype=int)
    )
    sampled_on_time_indices: np.ndarray = (
        rng.choice(len(on_time_orders), size=on_time_sample_size, replace=False).astype(int)
        if on_time_orders
        else np.array([], dtype=int)
    )
    sampled_late = [late_orders[i] for i in sampled_late_indices]
    sampled_on_time = [on_time_orders[i] for i in sampled_on_time_indices]
    sampled_orders = sampled_late + sampled_on_time
    sampled_order_ids = {o.order_id for o in sampled_orders}
    sampled_decision_inputs = [d for d in all_decision_inputs if d.order_id in sampled_order_ids]

    log.info(
        "Sensitivity analysis: using %d sampled orders for optimizer (CP-SAT) policies (full_system, oracle)",
        len(sampled_orders),
    )

    results = []

    for penalty_rate in PENALTY_RATE_GRID:
        for effectiveness in EFFECTIVENESS_GRID:
            for fixed_fee_mult in FIXED_FEE_MULTIPLIER_GRID:
                # Create configs for full and sampled datasets
                config_full = EvalConfig(
                    penalty_rate=penalty_rate,
                    effectiveness_multiplier=effectiveness,
                    fixed_fee_multiplier=fixed_fee_mult,
                    weekly_budget=weekly_budget,
                    threshold=threshold,
                    high_risk_modes=high_risk_modes,
                    include_inventory_reallocation=True,
                )
                config_sampled = EvalConfig(
                    penalty_rate=penalty_rate,
                    effectiveness_multiplier=effectiveness,
                    fixed_fee_multiplier=fixed_fee_mult,
                    weekly_budget=weekly_budget * (len(sampled_orders) / len(all_orders)),
                    threshold=threshold,
                    high_risk_modes=high_risk_modes,
                    include_inventory_reallocation=True,
                )

                policy_costs: dict[str, float] = {}

                # Simple policies: evaluate on FULL dataset
                metrics = evaluate_no_action(
                    all_decision_inputs, all_orders, config_full.penalty_rate
                )
                policy_costs["no_action"] = metrics.net_total_cost_usd

                metrics = evaluate_always_expedite_flagged(
                    all_decision_inputs, all_orders, config_full
                )
                policy_costs["always_expedite_flagged"] = metrics.net_total_cost_usd

                metrics = evaluate_lookup_flagging(all_decision_inputs, all_orders, config_full)
                policy_costs["lookup_flagging"] = metrics.net_total_cost_usd

                metrics = evaluate_model_flagging_fixed(
                    all_decision_inputs, all_orders, config_full
                )
                policy_costs["model_flagging_fixed"] = metrics.net_total_cost_usd

                # Expensive policies: evaluate on SAMPLED dataset, then scale
                metrics = evaluate_full_system(
                    sampled_decision_inputs, sampled_orders, config_sampled
                )
                scale_factor = len(all_orders) / len(sampled_orders)
                policy_costs["full_system"] = metrics.net_total_cost_usd * scale_factor

                metrics = evaluate_optimizer_all_orders(
                    sampled_decision_inputs, sampled_orders, config_sampled
                )
                policy_costs["optimizer_all_orders"] = metrics.net_total_cost_usd * scale_factor

                metrics = evaluate_oracle(sampled_decision_inputs, sampled_orders, config_sampled)
                policy_costs["oracle"] = metrics.net_total_cost_usd * scale_factor

                best_policy = min(policy_costs, key=lambda k: policy_costs[k])
                results.append(
                    SensitivityResult(
                        penalty_rate=penalty_rate,
                        effectiveness=effectiveness,
                        fixed_fee_multiplier=fixed_fee_mult,
                        best_policy=best_policy,
                        policy_costs=policy_costs,
                    )
                )

    return results


def run_break_even_analysis(
    sensitivity_results: list[SensitivityResult],
) -> list[BreakEvenResult]:
    """Compute break-even penalty rate for each (effectiveness, fixed_fee_multiplier) pair.

    Break-even = lowest penalty rate where full_system beats no_action.
    """
    results = []

    for effectiveness in EFFECTIVENESS_GRID:
        for fixed_fee_mult in FIXED_FEE_MULTIPLIER_GRID:
            # Filter results for this combination
            combo_results = [
                sr
                for sr in sensitivity_results
                if sr.effectiveness == effectiveness and sr.fixed_fee_multiplier == fixed_fee_mult
            ]
            combo_results.sort(key=lambda x: x.penalty_rate)

            break_even_rate = None
            full_system_beats = False
            for sr in combo_results:
                fs_cost = sr.policy_costs["full_system"]
                na_cost = sr.policy_costs["no_action"]
                if fs_cost < na_cost - TIE_TOLERANCE:
                    break_even_rate = sr.penalty_rate
                    full_system_beats = True
                    break

            results.append(
                BreakEvenResult(
                    effectiveness=effectiveness,
                    fixed_fee_multiplier=fixed_fee_mult,
                    break_even_penalty_rate=break_even_rate,
                    full_system_beats_no_action=full_system_beats,
                )
            )

    return results


def check_full_system_dominance(aggregated: dict[str, AggregatedPolicyMetrics]) -> list[str]:
    """Check if full_system equals or loses to any other deployable policy.

    Note: oracle is excluded from this check as it's an upper bound, not deployable.
    """
    warnings_list = []
    full_sys_cost = aggregated["full_system"].total_net_cost_usd

    # Only compare against deployable policies (not oracle)
    deployable_policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
    ]

    for policy in deployable_policies:
        other_cost = aggregated[policy].total_net_cost_usd
        if full_sys_cost >= other_cost - TIE_TOLERANCE:
            diff = full_sys_cost - other_cost
            if abs(diff) < TIE_TOLERANCE:
                msg = f"WARNING: full_system TIES with {policy} (net cost: ${full_sys_cost:,.2f} vs ${other_cost:,.2f})"
            else:
                msg = f"WARNING: full_system LOSES to {policy} by ${diff:,.2f} (net cost: ${full_sys_cost:,.2f} vs ${other_cost:,.2f})"
            warnings_list.append(msg)

    return warnings_list


def print_results_table(
    aggregated: dict[str, AggregatedPolicyMetrics], warnings_list: list[str]
) -> None:
    """Print formatted comparison table."""
    # Order: deployable policies first, then oracle (upper bound)
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]

    print("\n" + "=" * 180)
    print("CONTROL TOWER - BACKTEST EVALUATION REPORT (Realized Outcomes)")
    print("=" * 180)

    def _fmt_flag_metric(policy: str, value: int | float, is_float: bool = False) -> str:
        """Format flag-based metric, returning 'n/a' for optimizer_all_orders."""
        if policy == "optimizer_all_orders":
            return "n/a"
        return f"{value:,.3f}" if is_float else f"{value:,}"

    headers = [
        "Metric",
        "No Action",
        "Always Expedite",
        "Lookup Flag",
        "Model Flag + Fixed",
        "Full System (optimizer)",
        "Optimizer All Orders",
        "Oracle (Upper Bound)",
    ]
    no_action_net_cost = aggregated["no_action"].total_net_cost_usd

    rows = [
        [
            "Total Mitigation Cost (USD)",
            *[f"${aggregated[p].total_mitigation_cost_usd:,.2f}" for p in policies],
        ],
        [
            "Total Realized Penalty (USD)",
            *[f"${aggregated[p].total_realized_penalty_usd:,.2f}" for p in policies],
        ],
        [
            "Total Net Cost (USD)",
            *[f"${aggregated[p].total_net_cost_usd:,.2f}" for p in policies],
        ],
        [
            "Orders Flagged",
            *[_fmt_flag_metric(p, aggregated[p].total_orders_flagged) for p in policies],
        ],
        [
            "Orders Mitigated",
            *[_fmt_flag_metric(p, aggregated[p].total_orders_mitigated) for p in policies],
        ],
        [
            "Recall on Truly Late",
            *[_fmt_flag_metric(p, aggregated[p].weighted_recall, is_float=True) for p in policies],
        ],
        [
            "False Alert Rate",
            *[
                _fmt_flag_metric(p, aggregated[p].weighted_false_alert_rate, is_float=True)
                for p in policies
            ],
        ],
        [
            "Mean weekly net benefit vs no action (USD)",
            *[
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_mean:,.2f}"
                )
                for p in policies
            ],
        ],
        [
            "  95% CI Lower",
            *[
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_ci_lower:,.2f}"
                )
                for p in policies
            ],
        ],
        [
            "  95% CI Upper",
            *[
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_ci_upper:,.2f}"
                )
                for p in policies
            ],
        ],
        [
            "Total net benefit over test period (USD)",
            *[
                (
                    "—"
                    if p == "no_action"
                    else f"${no_action_net_cost - aggregated[p].total_net_cost_usd:,.2f}"
                )
                for p in policies
            ],
        ],
        [
            "Change vs no action (%)",
            *[
                (
                    "—"
                    if p == "no_action"
                    else f"{(no_action_net_cost - aggregated[p].total_net_cost_usd) / no_action_net_cost * 100:,.2f}%"
                )
                for p in policies
            ],
        ],
    ]

    col_widths = [32, 19, 19, 19, 19, 19, 19, 19]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False))
    separator = "-+-".join("-" * w for w in col_widths)
    print(header_line)
    print(separator)
    for row in rows:
        print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

    print()
    print("DOMINANCE CHECKS (full_system vs other DEPLOYABLE policies):")
    if warnings_list:
        for w in warnings_list:
            print(f"  {w}")
    else:
        print("  full_system BEATS all other deployable policies (lower net total cost)")

    print()
    print("NOTE: 'oracle' is an UPPER BOUND (knows true labels) - NOT DEPLOYABLE")
    print("=" * 180)


def print_action_usage_table(action_usage: dict[str, list[ActionUsageStats]]) -> None:
    """Print action usage table for full_system and oracle."""
    print("\n" + "=" * 100)
    print("ACTION USAGE: Full System (optimizer) vs Oracle")
    print("=" * 100)

    for policy_name in ["full_system", "oracle"]:
        label = (
            "Full System (optimizer)" if policy_name == "full_system" else "Oracle (Upper Bound)"
        )
        print(f"\n{label}:")
        if not action_usage.get(policy_name):
            print("  No actions selected")
            continue

        headers = ["Action Type", "Count", "Total Cost (USD)", "Total Delay Reduction (days)"]
        col_widths = [25, 10, 20, 28]
        header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False))
        separator = "-+-".join("-" * w for w in col_widths)
        print(header_line)
        print(separator)

        for stat in action_usage[policy_name]:
            row = [
                stat.action_type.replace("_", " ").title(),
                f"{stat.count:,}",
                f"${stat.total_cost_usd:,.2f}",
                f"{stat.total_delay_reduction_days:,.1f}",
            ]
            print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

        # Print totals
        total_count = sum(s.count for s in action_usage[policy_name])
        total_cost = sum(s.total_cost_usd for s in action_usage[policy_name])
        total_delay = sum(s.total_delay_reduction_days for s in action_usage[policy_name])
        row = ["TOTAL", f"{total_count:,}", f"${total_cost:,.2f}", f"{total_delay:,.1f}"]
        print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

    print("=" * 100)


def print_equal_flag_volume_table(result: EqualFlagVolumeResult) -> None:
    """Print equal flag volume comparison table."""
    print("\n" + "=" * 120)
    print(f"EQUAL FLAG VOLUME COMPARISON (Top {result.flag_volume_pct:.0%} of orders)")
    print("=" * 120)

    headers = [
        "Metric",
        f"{result.policy_a_name} (Model Top {result.flag_volume_pct:.0%})",
        f"{result.policy_b_name} (Lookup Flagging)",
    ]
    a = result.policy_a_metrics
    b = result.policy_b_metrics

    rows = [
        [
            "Total Mitigation Cost (USD)",
            f"${a.total_mitigation_cost_usd:,.2f}",
            f"${b.total_mitigation_cost_usd:,.2f}",
        ],
        [
            "Total Realized Penalty (USD)",
            f"${a.total_realized_penalty_usd:,.2f}",
            f"${b.total_realized_penalty_usd:,.2f}",
        ],
        ["Total Net Cost (USD)", f"${a.total_net_cost_usd:,.2f}", f"${b.total_net_cost_usd:,.2f}"],
        ["Orders Flagged", f"{a.total_orders_flagged:,}", f"{b.total_orders_flagged:,}"],
        ["Orders Mitigated", f"{a.total_orders_mitigated:,}", f"{b.total_orders_mitigated:,}"],
        ["Recall on Truly Late", f"{a.weighted_recall:.3f}", f"{b.weighted_recall:.3f}"],
        [
            "False Alert Rate",
            f"{a.weighted_false_alert_rate:.3f}",
            f"{b.weighted_false_alert_rate:.3f}",
        ],
        ["True Positives", f"{a.total_true_positives:,}", f"{b.total_true_positives:,}"],
        ["False Positives", f"{a.total_false_positives:,}", f"{b.total_false_positives:,}"],
        ["True Negatives", f"{a.total_true_negatives:,}", f"{b.total_true_negatives:,}"],
        ["False Negatives", f"{a.total_false_negatives:,}", f"{b.total_false_negatives:,}"],
    ]

    col_widths = [30, 40, 40]
    header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False))
    separator = "-+-".join("-" * w for w in col_widths)
    print(header_line)
    print(separator)
    for row in rows:
        print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

    # Net benefit comparison
    net_benefit_a = b.total_net_cost_usd - a.total_net_cost_usd  # positive = a better
    net_benefit_b = a.total_net_cost_usd - b.total_net_cost_usd  # positive = b better
    print(
        f"\nNet benefit of {result.policy_a_name} vs {result.policy_b_name}: ${net_benefit_a:,.2f}"
    )
    print(f"Net benefit of {result.policy_b_name} vs {result.policy_a_name}: ${net_benefit_b:,.2f}")

    print("=" * 120)


def print_inventory_reallocation_table(
    comparison: dict[str, InventoryReallocationComparison],
) -> None:
    """Print inventory reallocation comparison table."""
    print("\n" + "=" * 140)
    print("INVENTORY REALLOCATION COMPARISON (With vs Without)")
    print("=" * 140)

    for policy_name in ["full_system", "oracle"]:
        label = (
            "Full System (optimizer)" if policy_name == "full_system" else "Oracle (Upper Bound)"
        )
        print(f"\n{label}:")
        comp = comparison[policy_name]
        with_m = comp.with_reallocation
        without_m = comp.without_reallocation

        headers = [
            "Metric",
            "With Inventory Reallocation",
            "Without Inventory Reallocation",
            "Difference",
        ]
        col_widths = [30, 30, 30, 25]
        header_line = " | ".join(h.ljust(w) for h, w in zip(headers, col_widths, strict=False))
        separator = "-+-".join("-" * w for w in col_widths)
        print(header_line)
        print(separator)

        rows = [
            [
                "Total Mitigation Cost (USD)",
                f"${with_m.total_mitigation_cost_usd:,.2f}",
                f"${without_m.total_mitigation_cost_usd:,.2f}",
                f"${with_m.total_mitigation_cost_usd - without_m.total_mitigation_cost_usd:,.2f}",
            ],
            [
                "Total Realized Penalty (USD)",
                f"${with_m.total_realized_penalty_usd:,.2f}",
                f"${without_m.total_realized_penalty_usd:,.2f}",
                f"${with_m.total_realized_penalty_usd - without_m.total_realized_penalty_usd:,.2f}",
            ],
            [
                "Total Net Cost (USD)",
                f"${with_m.total_net_cost_usd:,.2f}",
                f"${without_m.total_net_cost_usd:,.2f}",
                f"${with_m.total_net_cost_usd - without_m.total_net_cost_usd:,.2f}",
            ],
            [
                "Orders Mitigated",
                f"{with_m.total_orders_mitigated:,}",
                f"{without_m.total_orders_mitigated:,}",
                f"{with_m.total_orders_mitigated - without_m.total_orders_mitigated:+,}",
            ],
            [
                "Recall on Truly Late",
                f"{with_m.weighted_recall:.3f}",
                f"{without_m.weighted_recall:.3f}",
                f"{with_m.weighted_recall - without_m.weighted_recall:+.3f}",
            ],
            [
                "False Alert Rate",
                f"{with_m.weighted_false_alert_rate:.3f}",
                f"{without_m.weighted_false_alert_rate:.3f}",
                f"{with_m.weighted_false_alert_rate - without_m.weighted_false_alert_rate:+.3f}",
            ],
        ]

        for row in rows:
            print(" | ".join(r.ljust(w) for r, w in zip(row, col_widths, strict=False)))

    print("=" * 140)


def generate_markdown_report(  # noqa: PLR0912, PLR0913, PLR0915, PLR0917
    aggregated: dict[str, AggregatedPolicyMetrics],
    warnings_list: list[str],
    sensitivity_results: list[SensitivityResult],
    break_even_results: list[BreakEvenResult],
    train_late_rates: dict[str, float],
    model_auc: float,
    lookup_auc: float,
    avg_order_value: float,
    output_path: Path,
    action_usage: dict[str, list[ActionUsageStats]] | None = None,
    equal_flag_result: EqualFlagVolumeResult | None = None,
    inventory_comparison: dict[str, InventoryReallocationComparison] | None = None,
) -> None:
    """Generate markdown table report."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]

    lines = [
        "# Control Tower Backtest Evaluation Report (Realized Outcomes)",
        f"Generated: {datetime.now(UTC).isoformat()}",
        "## AUC Comparison",
        f"- **Model AUC (test)**: {model_auc:.4f}",
        f"- **Shipping-Mode Lookup AUC (test)**: {lookup_auc:.4f}",
        "- **TRAIN Late Rates by Shipping Mode**:",
    ]
    for mode, rate in sorted(train_late_rates.items(), key=lambda x: -x[1]):
        lines.append(f"  - {mode}: {rate:.1%}")
    lines.append(
        f"\n- **Lookup Threshold**: {LOOKUP_LATE_RATE_THRESHOLD:.0%} (modes above: {', '.join(sorted([m for m, r in train_late_rates.items() if r > LOOKUP_LATE_RATE_THRESHOLD]))})"
    )

    no_action_net_cost = aggregated["no_action"].total_net_cost_usd

    lines.extend(
        [
            "## Policy Comparison",
            "| Metric | No Action | Always Expedite | Lookup Flag | Model Flag + Fixed | Full System (optimizer) | Optimizer All Orders | Oracle (Upper Bound) |",
            "|--------|-----------|-----------------|-------------|--------------------|-------------------------|----------------------|----------------------|",
        ]
    )

    def _fmt_flag_metric(policy: str, value: int | float, is_float: bool = False) -> str:
        """Format flag-based metric, returning 'n/a' for optimizer_all_orders."""
        if policy == "optimizer_all_orders":
            return "n/a"
        return f"{value:,.3f}" if is_float else f"{value:,}"

    rows_data = [
        (
            "Total Mitigation Cost (USD)",
            [f"${aggregated[p].total_mitigation_cost_usd:,.2f}" for p in policies],
        ),
        (
            "Total Realized Penalty (USD)",
            [f"${aggregated[p].total_realized_penalty_usd:,.2f}" for p in policies],
        ),
        ("Total Net Cost (USD)", [f"${aggregated[p].total_net_cost_usd:,.2f}" for p in policies]),
        (
            "Orders Flagged",
            [_fmt_flag_metric(p, aggregated[p].total_orders_flagged) for p in policies],
        ),
        (
            "Orders Mitigated",
            [_fmt_flag_metric(p, aggregated[p].total_orders_mitigated) for p in policies],
        ),
        (
            "Recall on Truly Late",
            [_fmt_flag_metric(p, aggregated[p].weighted_recall, is_float=True) for p in policies],
        ),
        (
            "False Alert Rate",
            [
                _fmt_flag_metric(p, aggregated[p].weighted_false_alert_rate, is_float=True)
                for p in policies
            ],
        ),
        (
            "Mean weekly net benefit vs no action (USD)",
            [
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_mean:,.2f}"
                )
                for p in policies
            ],
        ),
        (
            "95% CI Lower",
            [
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_ci_lower:,.2f}"
                )
                for p in policies
            ],
        ),
        (
            "95% CI Upper",
            [
                (
                    "—"
                    if p == "no_action"
                    else f"${aggregated[p].net_benefit_vs_no_action_ci_upper:,.2f}"
                )
                for p in policies
            ],
        ),
        (
            "Total net benefit over test period (USD)",
            [
                (
                    "—"
                    if p == "no_action"
                    else f"${no_action_net_cost - aggregated[p].total_net_cost_usd:,.2f}"
                )
                for p in policies
            ],
        ),
        (
            "Change vs no action (%)",
            [
                (
                    "—"
                    if p == "no_action"
                    else f"{(no_action_net_cost - aggregated[p].total_net_cost_usd) / no_action_net_cost * 100:,.2f}%"
                )
                for p in policies
            ],
        ),
    ]

    for metric, values in rows_data:
        lines.append(f"| {metric} | {' | '.join(values)} |")

    lines.extend(
        [
            "## Dominance Checks (All DEPLOYABLE Policies)",
        ]
    )

    # Find the best deployable policy (lowest net cost)
    deployable_policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
    ]
    best_policy = min(deployable_policies, key=lambda p: aggregated[p].total_net_cost_usd)
    best_cost = aggregated[best_policy].total_net_cost_usd

    # Compare full_system against all other deployable policies
    full_sys_cost = aggregated["full_system"].total_net_cost_usd
    warnings_list = []
    for policy in deployable_policies:
        if policy == "full_system":
            continue
        other_cost = aggregated[policy].total_net_cost_usd
        if full_sys_cost >= other_cost - TIE_TOLERANCE:
            diff = full_sys_cost - other_cost
            if abs(diff) < TIE_TOLERANCE:
                msg = f"WARNING: full_system TIES with {policy} (net cost: ${full_sys_cost:,.2f} vs ${other_cost:,.2f})"
            else:
                msg = f"WARNING: full_system LOSES to {policy} by ${diff:,.2f} (net cost: ${full_sys_cost:,.2f} vs ${other_cost:,.2f})"
            warnings_list.append(msg)

    if warnings_list:
        for w in warnings_list:
            lines.append(f"- {w}")
    else:
        lines.append("- full_system BEATS all other deployable policies (lower net total cost)")

    lines.append(f"- **Best deployable policy: {best_policy}** (net cost: ${best_cost:,.2f})")

    lines.extend(
        [
            "",
            "> **Note**: `oracle` is an **UPPER BOUND** (knows true labels) - **NOT DEPLOYABLE**",
            "## Break-Even Analysis",
            "| Effectiveness | Fixed-Fee Multiplier | Break-Even Penalty Rate | Full System Beats No Action |",
            "|---------------|---------------------|------------------------|-----------------------------|",
        ]
    )

    for ber in break_even_results:
        be_str = (
            f"{ber.break_even_penalty_rate:.2f}"
            if ber.break_even_penalty_rate is not None
            else "Never"
        )
        lines.append(
            f"| {ber.effectiveness:.2f} | {ber.fixed_fee_multiplier:.2f} | {be_str} | {'Yes' if ber.full_system_beats_no_action else 'No'} |"
        )

    # Action Usage Table
    if action_usage:
        lines.extend(
            [
                "",
                "## Action Usage: Full System (optimizer) vs Oracle",
            ]
        )
        for policy_name in ["full_system", "oracle"]:
            label = (
                "Full System (optimizer)"
                if policy_name == "full_system"
                else "Oracle (Upper Bound)"
            )
            lines.append(f"\n### {label}")
            if not action_usage.get(policy_name):
                lines.append("No actions selected")
                continue

            lines.append(
                "| Action Type | Count | Total Cost (USD) | Total Delay Reduction (days) |"
            )
            lines.append(
                "|-------------|-------|------------------|------------------------------|"
            )

            for stat in action_usage[policy_name]:
                lines.append(
                    f"| {stat.action_type.replace('_', ' ').title()} | {stat.count:,} | "
                    f"${stat.total_cost_usd:,.2f} | {stat.total_delay_reduction_days:,.1f} |"
                )

            # Totals
            total_count = sum(s.count for s in action_usage[policy_name])
            total_cost = sum(s.total_cost_usd for s in action_usage[policy_name])
            total_delay = sum(s.total_delay_reduction_days for s in action_usage[policy_name])
            lines.append(
                f"| **TOTAL** | **{total_count:,}** | **${total_cost:,.2f}** | **{total_delay:,.1f}** |"
            )

    # Equal Flag Volume Comparison
    if equal_flag_result:
        result = equal_flag_result
        a = result.policy_a_metrics
        b = result.policy_b_metrics
        net_benefit_a = b.total_net_cost_usd - a.total_net_cost_usd

        lines.extend(
            [
                "",
                f"## Equal Flag Volume Comparison (Top {result.flag_volume_pct:.0%} of Orders)",
                f"**{result.policy_a_name} (Model Top {result.flag_volume_pct:.0%}) vs {result.policy_b_name} (Lookup Flagging)**",
                "",
                "| Metric | Model Top 35% | Lookup Flagging |",
                "|--------|---------------|-----------------|",
                f"| Total Mitigation Cost (USD) | ${a.total_mitigation_cost_usd:,.2f} | ${b.total_mitigation_cost_usd:,.2f} |",
                f"| Total Realized Penalty (USD) | ${a.total_realized_penalty_usd:,.2f} | ${b.total_realized_penalty_usd:,.2f} |",
                f"| Total Net Cost (USD) | ${a.total_net_cost_usd:,.2f} | ${b.total_net_cost_usd:,.2f} |",
                f"| Orders Flagged | {a.total_orders_flagged:,} | {b.total_orders_flagged:,} |",
                f"| Orders Mitigated | {a.total_orders_mitigated:,} | {b.total_orders_mitigated:,} |",
                f"| Recall on Truly Late | {a.weighted_recall:.3f} | {b.weighted_recall:.3f} |",
                f"| False Alert Rate | {a.weighted_false_alert_rate:.3f} | {b.weighted_false_alert_rate:.3f} |",
                f"| True Positives | {a.total_true_positives:,} | {b.total_true_positives:,} |",
                f"| False Positives | {a.total_false_positives:,} | {b.total_false_positives:,} |",
                f"| True Negatives | {a.total_true_negatives:,} | {b.total_true_negatives:,} |",
                f"| False Negatives | {a.total_false_negatives:,} | {b.total_false_negatives:,} |",
                "",
                f"**Net benefit of Model Top 35% vs Lookup Flagging: ${net_benefit_a:,.2f}**",
            ]
        )

    # Inventory Reallocation Comparison
    if inventory_comparison:
        lines.extend(
            [
                "",
                "## Inventory Reallocation Comparison (With vs Without)",
            ]
        )
        for policy_name in ["full_system", "oracle"]:
            label = (
                "Full System (optimizer)"
                if policy_name == "full_system"
                else "Oracle (Upper Bound)"
            )
            lines.append(f"\n### {label}")
            comp = inventory_comparison[policy_name]
            with_m = comp.with_reallocation
            without_m = comp.without_reallocation

            lines.append(
                "| Metric | With Inventory Reallocation | Without Inventory Reallocation | Difference |"
            )
            lines.append(
                "|--------|-----------------------------|--------------------------------|------------|"
            )

            rows: list[tuple[str, str, str, str]] = [
                (
                    "Total Mitigation Cost (USD)",
                    f"${with_m.total_mitigation_cost_usd:,.2f}",
                    f"${without_m.total_mitigation_cost_usd:,.2f}",
                    f"${with_m.total_mitigation_cost_usd - without_m.total_mitigation_cost_usd:,.2f}",
                ),
                (
                    "Total Realized Penalty (USD)",
                    f"${with_m.total_realized_penalty_usd:,.2f}",
                    f"${without_m.total_realized_penalty_usd:,.2f}",
                    f"${with_m.total_realized_penalty_usd - without_m.total_realized_penalty_usd:,.2f}",
                ),
                (
                    "Total Net Cost (USD)",
                    f"${with_m.total_net_cost_usd:,.2f}",
                    f"${without_m.total_net_cost_usd:,.2f}",
                    f"${with_m.total_net_cost_usd - without_m.total_net_cost_usd:,.2f}",
                ),
                (
                    "Orders Mitigated",
                    f"{with_m.total_orders_mitigated:,}",
                    f"{without_m.total_orders_mitigated:,}",
                    f"{with_m.total_orders_mitigated - without_m.total_orders_mitigated:+,}",
                ),
                (
                    "Recall on Truly Late",
                    f"{with_m.weighted_recall:.3f}",
                    f"{without_m.weighted_recall:.3f}",
                    f"{with_m.weighted_recall - without_m.weighted_recall:+.3f}",
                ),
                (
                    "False Alert Rate",
                    f"{with_m.weighted_false_alert_rate:.3f}",
                    f"{without_m.weighted_false_alert_rate:.3f}",
                    f"{with_m.weighted_false_alert_rate - without_m.weighted_false_alert_rate:+.3f}",
                ),
            ]  # type: list[tuple[str, str, str, str]]

            for metric, with_val, without_val, diff in rows:  # type: ignore[assignment]
                lines.append(f"| {metric} | {with_val} | {without_val} | {diff} |")

    lines.extend(
        [
            "",
            "## Sensitivity Analysis",
            "| Penalty Rate | Effectiveness | Fixed-Fee Mult | Best Policy | No Action | Always Expedite | Lookup Flag | Model Fixed | Full System | Optimizer All Orders | Oracle |",
            "|--------------|---------------|----------------|-------------|-----------|-----------------|-------------|-------------|-------------|----------------------|--------|",
        ]
    )

    for sr in sensitivity_results:
        costs = sr.policy_costs
        lines.append(
            f"| {sr.penalty_rate:.2f} | {sr.effectiveness:.2f} | {sr.fixed_fee_multiplier:.2f} | {sr.best_policy} | "
            f"${costs['no_action']:,.0f} | ${costs['always_expedite_flagged']:,.0f} | "
            f"${costs['lookup_flagging']:,.0f} | ${costs['model_flagging_fixed']:,.0f} | "
            f"${costs['full_system']:,.0f} | ${costs['optimizer_all_orders']:,.0f} | ${costs['oracle']:,.0f} |"
        )

    lines.extend(
        [
            "",
            "## Assumptions & Caveats",
            "- All cost and delay reduction parameters from `optimizer/assumptions.py` (not tuned for any policy).",
            "- These are **assumptions, not observed facts**. They should be calibrated with real operational data before production use.",
            "- **No assumptions were tuned to favor any policy**, including the full system.",
            "### Mitigation Action Parameters (Base Values)",
            f"- Average order value (test): **${avg_order_value:.2f}**",
            "| Action | Fixed Fee (base) | Variable Rate | Base Delay Reduction | Confidence |",
            "|--------|------------------|---------------|---------------------|------------|",
            f"| Expedite Shipping | ${150:.0f} | 20% | 3.0 days | 0.85 |",
            f"| Alternate Supplier | ${1000:.0f} | 15% | 7.0 days | 0.75 |",
            f"| Alternate Route | ${200:.0f} | 12% | 5.0 days | 0.80 |",
            f"| Inventory Reallocation | ${50:.0f} | 0% | 2.0 days | 0.95 |",
            "",
            "### Realized Penalty Model",
            "- Realized penalty = `penalty_rate_per_day` × `remaining_delay_days` × `order_value_usd`.",
            "- Base `penalty_rate_per_day` = 10% of order value per day (from `SLA_PENALTY_RATE_PER_DAY`).",
            "- `remaining_delay_days` = max(0, actual_delay_days - mitigation_delay_reduction × confidence × effectiveness_multiplier).",
            "### Weekly Budget",
            f"- Fixed weekly mitigation budget: **${WEEKLY_BUDGET_USD:,.0f}** (applies to full_system policy only).",
            "### Model Threshold",
            "- Uses optimal threshold from `models/metrics.json` (higher of cost-based and review-capacity thresholds).",
            "- Cost-based threshold (c_false / (c_false + c_miss)): **0.241**.",
            "- Review-capacity threshold (80th percentile of validation probabilities): **0.844**.",
            "- **Binding threshold: 0.844 (review-capacity)**, because it is higher than the cost-based threshold.",
            f"- Current value: **{load_threshold():.3f}**.",
            "## Evaluation Methodology",
            "- **Test data**: Chronological split (last 15% of data by order date), no leakage.",
            "- **Weekly batches**: Orders grouped by Monday-start week of `order_datetime`.",
            "- **Realized outcomes**: Actual `late_delivery_risk` (0/1) and `delay_days` from test data.",
            "- **Model predictions**: Calibrated XGBoost probabilities (isotonic regression on validation).",
            "- **Bootstrap CI**: "
            + f"{BOOTSTRAP_N_ITERATIONS}"
            + " resamples over weekly batches, 95% percentile CI for net benefit vs no_action.",
            "- **Decision code uses ONLY feature columns + calibrated probability; never reads late_delivery_risk or delay_days.**",
            "## Policies Evaluated",
            "1. **no_action**: No mitigation, full realized penalty for late orders.",
            "2. **always_expedite_flagged**: Expedite EVERY order (naive baseline).",
            "3. **lookup_flagging**: Flag orders whose shipping_mode has TRAIN late rate > "
            + f"{LOOKUP_LATE_RATE_THRESHOLD:.0%}"
            + ", apply fixed expedite.",
            "4. **model_flagging_fixed**: Flag by model, apply fixed expedite (no optimization).",
            "5. **full_system**: Flag by model, run optimizer (CP-SAT) under weekly budget to select best mix of actions.",
            "6. **optimizer_all_orders**: Run optimizer (CP-SAT) on ALL orders (no flag gate) under weekly budget.",
            "7. **oracle**: Knows true labels - **upper bound, NOT DEPLOYABLE**.",
            "## Key Caveats",
            "1. **Assumptions are not validated**: Delay reductions, costs, and confidences are illustrative assumptions with no source.",
            "2. **Single action per order**: Full system optimizer selects at most one action per order (or none).",
            "3. **No capacity constraints**: Supplier/inventory capacity limits not modeled in backtest.",
            "4. **Perfect execution assumed**: Mitigation actions assumed to execute with estimated cost/delay reduction.",
            "5. **No demand shaping**: Only supply-side mitigations considered.",
            "6. **Weekly budget is fixed**: Does not adapt to batch size or risk level.",
            "7. **Model threshold fixed**: Uses single threshold from validation; not re-optimized per batch.",
            "8. **Bootstrap limitations**: Weekly batches may not be independent (serial correlation possible).",
            "9. **No implementation lag**: Mitigations assumed to take effect immediately.",
            "10. **Sensitivity grid is coarse**: Only 6×3×3 grid; real optima may lie between points.",
            "11. **Oracle is not deployable**: It knows true labels and represents a theoretical ceiling.",
            "12. **Expedite shipping** is modeled as faster freight handling (e.g., ocean→air upgrade) with an assumed delay reduction of 3 days × 0.85 confidence = 2.55 effective days. It is NOT a DataCo shipping-class change.",
            "## Reproducibility",
            "- Run: `python -m eval.benchmark --output reports/backtest_summary.json`",
            "- Requires: trained models in `models/`, test data in `data/processed/test.parquet`.",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Markdown report saved to %s", output_path)


# =============================================================================
# CHARTS
# =============================================================================


def _plot_cost_breakdown(aggregated: dict[str, AggregatedPolicyMetrics], output_dir: Path) -> None:
    """Chart 1: Stacked bar - mitigation cost vs realized penalty per policy."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]
    policy_labels = {
        "no_action": "No Action",
        "always_expedite_flagged": "Always Expedite",
        "lookup_flagging": "Lookup Flag",
        "model_flagging_fixed": "Model Flag + Fixed",
        "full_system": "Full System (optimizer)",
        "optimizer_all_orders": "Optimizer All Orders",
        "oracle": "Oracle (Upper Bound)",
    }
    colors = ["#999999", "#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#1abc9c", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(policies))
    width = 0.6

    mitigation = [aggregated[p].total_mitigation_cost_usd for p in policies]
    penalty = [aggregated[p].total_realized_penalty_usd for p in policies]

    ax.bar(x, mitigation, width, label="Mitigation Cost", color=colors, alpha=0.7)
    ax.bar(x, penalty, width, bottom=mitigation, label="Realized Penalty", color=colors, alpha=0.4)

    ax.set_ylabel("Cost (USD)")
    ax.set_title("Total Cost Breakdown by Policy")
    ax.set_xticks(x)
    ax.set_xticklabels([policy_labels[p] for p in policies], rotation=15, ha="right")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_dir / "cost_breakdown.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_net_cost_comparison(
    aggregated: dict[str, AggregatedPolicyMetrics], output_dir: Path
) -> None:
    """Chart 2: Net total cost comparison."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]
    policy_labels = {
        "no_action": "No Action",
        "always_expedite_flagged": "Always Expedite",
        "lookup_flagging": "Lookup Flag",
        "model_flagging_fixed": "Model Flag + Fixed",
        "full_system": "Full System (optimizer)",
        "optimizer_all_orders": "Optimizer All Orders",
        "oracle": "Oracle (Upper Bound)",
    }
    colors = ["#999999", "#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#1abc9c", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(policies))
    width = 0.6
    net_costs = [aggregated[p].total_net_cost_usd for p in policies]
    bars = ax.bar(x, net_costs, width, color=colors, alpha=0.7)

    # Highlight full_system
    full_sys_idx = policies.index("full_system")
    bars[full_sys_idx].set_edgecolor("black")
    bars[full_sys_idx].set_linewidth(2)
    # Oracle gets different style
    oracle_idx = policies.index("oracle")
    bars[oracle_idx].set_hatch("//")
    bars[oracle_idx].set_edgecolor("black")
    bars[oracle_idx].set_linewidth(1)

    ax.set_ylabel("Net Total Cost (USD)")
    ax.set_title("Net Total Cost by Policy (Lower is Better)")
    ax.set_xticks(x)
    ax.set_xticklabels([policy_labels[p] for p in policies], rotation=15, ha="right")
    ax.grid(True, axis="y", alpha=0.3)

    for bar, val in zip(bars, net_costs, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"${val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout()
    plt.savefig(output_dir / "net_cost_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_recall_vs_far(aggregated: dict[str, AggregatedPolicyMetrics], output_dir: Path) -> None:
    """Chart 3: Recall vs False Alert Rate."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]
    policy_labels = {
        "no_action": "No Action",
        "always_expedite_flagged": "Always Expedite",
        "lookup_flagging": "Lookup Flag",
        "model_flagging_fixed": "Model Flag + Fixed",
        "full_system": "Full System (optimizer)",
        "optimizer_all_orders": "Optimizer All Orders",
        "oracle": "Oracle (Upper Bound)",
    }
    colors = ["#999999", "#e74c3c", "#f39c12", "#3498db", "#2ecc71", "#1abc9c", "#9b59b6"]

    fig, ax = plt.subplots(figsize=(8, 6))
    for i, p in enumerate(policies):
        recall = aggregated[p].weighted_recall
        far = aggregated[p].weighted_false_alert_rate
        ax.scatter(
            far,
            recall,
            s=200,
            color=colors[i],
            label=policy_labels[p],
            alpha=0.7,
            edgecolors="black",
        )

    ax.set_xlabel("False Alert Rate (Lower is Better)")
    ax.set_ylabel("Recall on Truly Late (Higher is Better)")
    ax.set_title("Recall vs False Alert Rate by Policy")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)

    plt.tight_layout()
    plt.savefig(output_dir / "recall_vs_far.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_weekly_trend(batch_results: list[BatchResult], output_dir: Path) -> None:
    """Chart 4: Weekly net cost over time (full_system vs no_action)."""
    fig, ax = plt.subplots(figsize=(14, 6))
    weeks = [b.week_start for b in batch_results]
    full_sys_weekly = [b.policy_results["full_system"].net_total_cost_usd for b in batch_results]
    no_action_weekly = [b.policy_results["no_action"].net_total_cost_usd for b in batch_results]
    oracle_weekly = [b.policy_results["oracle"].net_total_cost_usd for b in batch_results]

    ax.plot(weeks, no_action_weekly, "o-", label="No Action", color="#999999", alpha=0.7)
    ax.plot(
        weeks, full_sys_weekly, "s-", label="Full System (optimizer)", color="#2ecc71", alpha=0.8
    )
    ax.plot(
        weeks,
        oracle_weekly,
        "^-",
        label="Oracle (Upper Bound)",
        color="#9b59b6",
        alpha=0.8,
        linestyle="--",
    )

    ax.set_ylabel("Net Total Cost (USD)")
    ax.set_title("Weekly Net Cost: Full System vs No Action vs Oracle")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.xticks(rotation=45, ha="right")

    plt.tight_layout()
    plt.savefig(output_dir / "weekly_cost_trend.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_sensitivity_heatmap(
    sensitivity_results: list[SensitivityResult], output_dir: Path
) -> None:
    """Chart 5: Sensitivity heatmap - which policy wins (for base fixed_fee_multiplier=1.0)."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "optimizer_all_orders",
        "oracle",
    ]
    policy_labels = {
        "no_action": "No Action",
        "always_expedite_flagged": "Always Expedite",
        "lookup_flagging": "Lookup Flag",
        "model_flagging_fixed": "Model Fixed",
        "full_system": "Full System",
        "optimizer_all_orders": "Optimizer All Orders",
        "oracle": "Oracle",
    }

    # Show heatmap for fixed_fee_multiplier = 1.0
    base_fee_results = [sr for sr in sensitivity_results if sr.fixed_fee_multiplier == 1.0]

    fig, ax = plt.subplots(figsize=(10, 8))
    penalty_rates = PENALTY_RATE_GRID
    effectivenesses = EFFECTIVENESS_GRID

    policy_to_num = {p: i for i, p in enumerate(policies)}
    heatmap_data = np.zeros((len(effectivenesses), len(penalty_rates)), dtype=int)

    for sr in base_fee_results:
        i = effectivenesses.index(sr.effectiveness)
        j = penalty_rates.index(sr.penalty_rate)
        heatmap_data[i, j] = policy_to_num[sr.best_policy]

    ax.imshow(heatmap_data, cmap="tab10", aspect="auto", vmin=0, vmax=len(policies) - 1)

    ax.set_xticks(range(len(penalty_rates)))
    ax.set_xticklabels([f"{r:.0%}" for r in penalty_rates])
    ax.set_yticks(range(len(effectivenesses)))
    ax.set_yticklabels([f"{e:.2f}" for e in effectivenesses])
    ax.set_xlabel("Penalty Rate (fraction of order value/day)")
    ax.set_ylabel("Action Effectiveness Multiplier")
    ax.set_title("Best Policy by Penalty Rate & Action Effectiveness (Fixed-Fee Mult = 1.0)")

    for i in range(len(effectivenesses)):
        for j in range(len(penalty_rates)):
            policy = policies[heatmap_data[i, j]]
            ax.text(
                j,
                i,
                policy_labels[policy].split("(")[0].strip(),
                ha="center",
                va="center",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(output_dir / "sensitivity_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_break_even(break_even_results: list[BreakEvenResult], output_dir: Path) -> None:
    """Chart 6: Break-even penalty rate by effectiveness and fixed-fee multiplier."""
    fig, axes = plt.subplots(1, len(FIXED_FEE_MULTIPLIER_GRID), figsize=(15, 5), sharey=True)
    if len(FIXED_FEE_MULTIPLIER_GRID) == 1:
        axes = [axes]

    for idx, fixed_fee_mult in enumerate(FIXED_FEE_MULTIPLIER_GRID):
        ax = axes[idx]
        ber_subset = [
            ber for ber in break_even_results if ber.fixed_fee_multiplier == fixed_fee_mult
        ]
        ber_subset.sort(key=lambda x: x.effectiveness)

        effectivenesses = [ber.effectiveness for ber in ber_subset]
        break_even_rates = [
            ber.break_even_penalty_rate
            if ber.break_even_penalty_rate is not None
            else max(PENALTY_RATE_GRID) * 1.5
            for ber in ber_subset
        ]

        bars = ax.bar(
            range(len(effectivenesses)),
            break_even_rates,
            color="#2ecc71",
            alpha=0.7,
            edgecolor="black",
        )
        ax.set_xticks(range(len(effectivenesses)))
        ax.set_xticklabels([f"{e:.2f}" for e in effectivenesses])
        ax.set_xlabel("Effectiveness Multiplier")
        ax.set_title(f"Fixed-Fee Multiplier = {fixed_fee_mult}")
        ax.grid(True, axis="y", alpha=0.3)

        for bar, val in zip(bars, break_even_rates, strict=False):
            label = f"{val:.2f}" if val <= max(PENALTY_RATE_GRID) else "Never"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                label,
                ha="center",
                va="bottom",
                fontsize=9,
            )

    axes[0].set_ylabel("Break-Even Penalty Rate (fraction of order value/day)")
    fig.suptitle("Break-Even Penalty Rate: Full System vs No Action")

    plt.tight_layout()
    plt.savefig(output_dir / "break_even.png", dpi=150, bbox_inches="tight")
    plt.close()


def generate_charts(
    batch_results: list[BatchResult],
    aggregated: dict[str, AggregatedPolicyMetrics],
    sensitivity_results: list[SensitivityResult],
    break_even_results: list[BreakEvenResult],
    output_dir: Path,
) -> None:
    """Generate and save visualization charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    _plot_cost_breakdown(aggregated, output_dir)
    _plot_net_cost_comparison(aggregated, output_dir)
    _plot_recall_vs_far(aggregated, output_dir)
    _plot_weekly_trend(batch_results, output_dir)
    _plot_sensitivity_heatmap(sensitivity_results, output_dir)
    _plot_break_even(break_even_results, output_dir)

    log.info("Charts saved to %s", output_dir)


def save_json_summary(  # noqa: PLR0913, PLR0917
    aggregated: dict[str, AggregatedPolicyMetrics],
    warnings_list: list[str],
    sensitivity_results: list[SensitivityResult],
    break_even_results: list[BreakEvenResult],
    batch_results: list[BatchResult],
    train_late_rates: dict[str, float],
    model_auc: float,
    lookup_auc: float,
    output_path: Path,
    action_usage: dict[str, list[ActionUsageStats]] | None = None,
    equal_flag_result: EqualFlagVolumeResult | None = None,
    inventory_comparison: dict[str, InventoryReallocationComparison] | None = None,
) -> None:
    """Save complete results as JSON."""
    policies = [
        "no_action",
        "always_expedite_flagged",
        "lookup_flagging",
        "model_flagging_fixed",
        "full_system",
        "oracle",
    ]

    data: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "config": {
            "weekly_budget_usd": WEEKLY_BUDGET_USD,
            "penalty_rate_base": SLA_PENALTY_RATE_PER_DAY,
            "effectiveness_base": DEFAULT_ACTION_EFFECTIVENESS,
            "fixed_fee_multiplier_base": DEFAULT_FIXED_FEE_MULTIPLIER,
            "lookup_threshold": LOOKUP_LATE_RATE_THRESHOLD,
            "bootstrap_iterations": BOOTSTRAP_N_ITERATIONS,
            "bootstrap_confidence": BOOTSTRAP_CONFIDENCE_LEVEL,
        },
        "auc_comparison": {
            "model_auc": model_auc,
            "lookup_auc": lookup_auc,
            "train_late_rates": {k: float(v) for k, v in train_late_rates.items()},
        },
        "policies": {
            p: {
                "total_mitigation_cost_usd": aggregated[p].total_mitigation_cost_usd,
                "total_realized_penalty_usd": aggregated[p].total_realized_penalty_usd,
                "total_net_cost_usd": aggregated[p].total_net_cost_usd,
                "total_orders_flagged": aggregated[p].total_orders_flagged,
                "total_orders_mitigated": aggregated[p].total_orders_mitigated,
                "total_true_positives": aggregated[p].total_true_positives,
                "total_false_positives": aggregated[p].total_false_positives,
                "total_true_negatives": aggregated[p].total_true_negatives,
                "total_false_negatives": aggregated[p].total_false_negatives,
                "weighted_recall": aggregated[p].weighted_recall,
                "weighted_false_alert_rate": aggregated[p].weighted_false_alert_rate,
                "net_benefit_vs_no_action": {
                    "mean": aggregated[p].net_benefit_vs_no_action_mean,
                    "ci_lower": aggregated[p].net_benefit_vs_no_action_ci_lower,
                    "ci_upper": aggregated[p].net_benefit_vs_no_action_ci_upper,
                },
            }
            for p in policies
        },
        "dominance_warnings": warnings_list,
        "sensitivity_analysis": [
            {
                "penalty_rate": sr.penalty_rate,
                "effectiveness": sr.effectiveness,
                "fixed_fee_multiplier": sr.fixed_fee_multiplier,
                "best_policy": sr.best_policy,
                "policy_costs": sr.policy_costs,
            }
            for sr in sensitivity_results
        ],
        "break_even_analysis": [
            {
                "effectiveness": ber.effectiveness,
                "fixed_fee_multiplier": ber.fixed_fee_multiplier,
                "break_even_penalty_rate": ber.break_even_penalty_rate,
                "full_system_beats_no_action": ber.full_system_beats_no_action,
            }
            for ber in break_even_results
        ],
        "weekly_batch_summary": [
            {
                "week_start": b.week_start.isoformat(),
                "num_orders": b.num_orders,
                "policies": {
                    p: {
                        "mitigation_cost_usd": b.policy_results[p].mitigation_cost_usd,
                        "realized_penalty_usd": b.policy_results[p].realized_penalty_usd,
                        "net_total_cost_usd": b.policy_results[p].net_total_cost_usd,
                        "orders_flagged": b.policy_results[p].orders_flagged,
                        "orders_mitigated": b.policy_results[p].orders_mitigated,
                        "recall": b.policy_results[p].recall_on_truly_late,
                        "false_alert_rate": b.policy_results[p].false_alert_rate,
                    }
                    for p in policies
                },
            }
            for b in batch_results
        ],
    }

    # Add action usage
    if action_usage:
        data["action_usage"] = {
            policy: [
                {
                    "action_type": stat.action_type,
                    "count": stat.count,
                    "total_cost_usd": stat.total_cost_usd,
                    "total_delay_reduction_days": stat.total_delay_reduction_days,
                }
                for stat in stats
            ]
            for policy, stats in action_usage.items()
        }

    # Add equal flag volume comparison
    if equal_flag_result:
        result = equal_flag_result
        a = result.policy_a_metrics
        b = result.policy_b_metrics
        data["equal_flag_volume_comparison"] = {
            "flag_volume_pct": result.flag_volume_pct,
            "policy_a_name": result.policy_a_name,
            "policy_b_name": result.policy_b_name,
            "policy_a": {
                "total_mitigation_cost_usd": a.total_mitigation_cost_usd,
                "total_realized_penalty_usd": a.total_realized_penalty_usd,
                "total_net_cost_usd": a.total_net_cost_usd,
                "total_orders_flagged": a.total_orders_flagged,
                "total_orders_mitigated": a.total_orders_mitigated,
                "weighted_recall": a.weighted_recall,
                "weighted_false_alert_rate": a.weighted_false_alert_rate,
                "total_true_positives": a.total_true_positives,
                "total_false_positives": a.total_false_positives,
                "total_true_negatives": a.total_true_negatives,
                "total_false_negatives": a.total_false_negatives,
            },
            "policy_b": {
                "total_mitigation_cost_usd": b.total_mitigation_cost_usd,
                "total_realized_penalty_usd": b.total_realized_penalty_usd,
                "total_net_cost_usd": b.total_net_cost_usd,
                "total_orders_flagged": b.total_orders_flagged,
                "total_orders_mitigated": b.total_orders_mitigated,
                "weighted_recall": b.weighted_recall,
                "weighted_false_alert_rate": b.weighted_false_alert_rate,
                "total_true_positives": b.total_true_positives,
                "total_false_positives": b.total_false_positives,
                "total_true_negatives": b.total_true_negatives,
                "total_false_negatives": b.total_false_negatives,
            },
            "net_benefit_a_vs_b_usd": b.total_net_cost_usd - a.total_net_cost_usd,
        }

    # Add inventory reallocation comparison
    if inventory_comparison:
        data["inventory_reallocation_comparison"] = {}
        for policy_name in ["full_system", "oracle"]:
            comp = inventory_comparison[policy_name]
            with_m = comp.with_reallocation
            without_m = comp.without_reallocation
            data["inventory_reallocation_comparison"][policy_name] = {
                "with_reallocation": {
                    "total_mitigation_cost_usd": with_m.total_mitigation_cost_usd,
                    "total_realized_penalty_usd": with_m.total_realized_penalty_usd,
                    "total_net_cost_usd": with_m.total_net_cost_usd,
                    "total_orders_mitigated": with_m.total_orders_mitigated,
                    "weighted_recall": with_m.weighted_recall,
                    "weighted_false_alert_rate": with_m.weighted_false_alert_rate,
                },
                "without_reallocation": {
                    "total_mitigation_cost_usd": without_m.total_mitigation_cost_usd,
                    "total_realized_penalty_usd": without_m.total_realized_penalty_usd,
                    "total_net_cost_usd": without_m.total_net_cost_usd,
                    "total_orders_mitigated": without_m.total_orders_mitigated,
                    "weighted_recall": without_m.weighted_recall,
                    "weighted_false_alert_rate": without_m.weighted_false_alert_rate,
                },
                "difference": {
                    "total_mitigation_cost_usd": with_m.total_mitigation_cost_usd
                    - without_m.total_mitigation_cost_usd,
                    "total_realized_penalty_usd": with_m.total_realized_penalty_usd
                    - without_m.total_realized_penalty_usd,
                    "total_net_cost_usd": with_m.total_net_cost_usd - without_m.total_net_cost_usd,
                    "total_orders_mitigated": with_m.total_orders_mitigated
                    - without_m.total_orders_mitigated,
                    "weighted_recall": with_m.weighted_recall - without_m.weighted_recall,
                    "weighted_false_alert_rate": with_m.weighted_false_alert_rate
                    - without_m.weighted_false_alert_rate,
                },
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w") as f:
        json.dump(data, f, indent=2, default=str)
    log.info("JSON summary saved to %s", output_path)


def write_backtest_docs(  # noqa: PLR0913, PLR0917
    warnings_list: list[str],
    train_late_rates: dict[str, float],
    model_auc: float,
    lookup_auc: float,
    avg_order_value: float,
    output_path: Path,
    action_usage: dict[str, list[ActionUsageStats]] | None = None,
    equal_flag_result: EqualFlagVolumeResult | None = None,
    inventory_comparison: dict[str, InventoryReallocationComparison] | None = None,
) -> None:
    """Write assumptions and caveats to docs/backtest.md."""
    lines = [
        "# Backtest Assumptions & Caveats\n",
        f"Generated: {datetime.now(UTC).isoformat()}\n",
        "## Core Assumptions (from `optimizer/assumptions.py`)\n",
        "- All mitigation cost, delay reduction, and confidence parameters are sourced from `optimizer/assumptions.py`.",
        "- These are **assumptions, not observed facts**. They should be calibrated with real operational data before production use.",
        "- **No assumptions were tuned to favor any policy**, including the full system.\n",
        "### AUC Comparison\n",
        f"- **Model AUC (test)**: {model_auc:.4f}\n",
        f"- **Shipping-Mode Lookup AUC (test)**: {lookup_auc:.4f}\n",
        "- **TRAIN Late Rates by Shipping Mode**:\n",
    ]
    for mode, rate in sorted(train_late_rates.items(), key=lambda x: -x[1]):
        lines.append(f"  - {mode}: {rate:.1%}\n")
    lines.append(
        f"\n- **Lookup Threshold**: {LOOKUP_LATE_RATE_THRESHOLD:.0%} (modes above: {', '.join(sorted([m for m, r in train_late_rates.items() if r > LOOKUP_LATE_RATE_THRESHOLD]))})\n"
    )

    lines.extend(
        [
            "### Mitigation Action Parameters (Base Values)\n",
            f"- Average order value (test): **${avg_order_value:.2f}**\n",
            "| Action | Fixed Fee (base) | Variable Rate | Base Delay Reduction | Confidence |\n",
            "|--------|------------------|---------------|---------------------|------------|\n",
            f"| Expedite Shipping | ${150:.0f} | 20% | 3.0 days | 0.85 |\n",
            f"| Alternate Supplier | ${1000:.0f} | 15% | 7.0 days | 0.75 |\n",
            f"| Alternate Route | ${200:.0f} | 12% | 5.0 days | 0.80 |\n",
            f"| Inventory Reallocation | ${50:.0f} | 0% | 2.0 days | 0.95 |\n",
            "\n",
            "### Realized Penalty Model\n",
            "- Realized penalty = `penalty_rate_per_day` × `remaining_delay_days` × `order_value_usd`.\n",
            "- Base `penalty_rate_per_day` = 10% of order value per day (from `SLA_PENALTY_RATE_PER_DAY`).\n",
            "- `remaining_delay_days` = max(0, actual_delay_days - mitigation_delay_reduction × confidence × effectiveness_multiplier).\n",
            "### Weekly Budget\n",
            f"- Fixed weekly mitigation budget: **${WEEKLY_BUDGET_USD:,.0f}** (applies to full_system policy only).\n",
            "### Model Threshold\n",
            "- Uses optimal threshold from `models/metrics.json` (higher of cost-based and review-capacity thresholds).\n",
            "- Cost-based threshold (c_false / (c_false + c_miss)): **0.241**.\n",
            "- Review-capacity threshold (80th percentile of validation probabilities): **0.844**.\n",
            "- **Binding threshold: 0.844 (review-capacity)**, because it is higher than the cost-based threshold.\n",
            f"- Current value: **{load_threshold():.3f}**.\n",
            "## Evaluation Methodology\n",
            "- **Test data**: Chronological split (last 15% of data by order date), no leakage.\n",
            "- **Weekly batches**: Orders grouped by Monday-start week of `order_datetime`.\n",
            "- **Realized outcomes**: Actual `late_delivery_risk` (0/1) and `delay_days` from test data.\n",
            "- **Model predictions**: Calibrated XGBoost probabilities (isotonic regression on validation).\n",
            "- **Bootstrap CI**: "
            + f"{BOOTSTRAP_N_ITERATIONS}"
            + " resamples over weekly batches, 95% percentile CI for net benefit vs no_action.\n",
            "- **Decision code uses ONLY feature columns + calibrated probability; never reads late_delivery_risk or delay_days.**\n",
            "## Policies Evaluated\n",
            "1. **no_action**: No mitigation, full realized penalty for late orders.\n",
            "2. **always_expedite_flagged**: Expedite every order flagged by model (prob ≥ threshold).\n",
            "3. **lookup_flagging**: Flag orders whose shipping_mode has TRAIN late rate > "
            + f"{LOOKUP_LATE_RATE_THRESHOLD:.0%}"
            + ", apply fixed expedite.\n",
            "4. **model_flagging_fixed**: Flag by model, apply fixed expedite (no optimization).\n",
            "5. **full_system**: Flag by model, run optimizer (CP-SAT) under weekly budget to select best mix of actions.\n",
            "6. **optimizer_all_orders**: Run optimizer (CP-SAT) on ALL orders (no flag gate) under weekly budget.\n",
            "7. **oracle**: Knows true labels - **upper bound, NOT DEPLOYABLE**.\n",
            "## Dominance Check Results\n",
        ]
    )

    if warnings_list:
        for w in warnings_list:
            lines.append(f"- {w}")
    else:
        lines.append("- full_system BEATS all other deployable policies (lower net total cost)")

    lines.extend(
        [
            "\n> **Note**: `oracle` is an **UPPER BOUND** (knows true labels) - **NOT DEPLOYABLE**\n",
        ]
    )

    # Action Usage Table
    if action_usage:
        lines.extend(
            [
                "## Action Usage: Full System (optimizer) vs Oracle",
            ]
        )
        for policy_name in ["full_system", "oracle"]:
            label = (
                "Full System (optimizer)"
                if policy_name == "full_system"
                else "Oracle (Upper Bound)"
            )
            lines.append(f"\n### {label}")
            if not action_usage.get(policy_name):
                lines.append("No actions selected\n")
                continue

            lines.append(
                "| Action Type | Count | Total Cost (USD) | Total Delay Reduction (days) |"
            )
            lines.append(
                "|-------------|-------|------------------|------------------------------|"
            )

            for stat in action_usage[policy_name]:
                lines.append(
                    f"| {stat.action_type.replace('_', ' ').title()} | {stat.count:,} | "
                    f"${stat.total_cost_usd:,.2f} | {stat.total_delay_reduction_days:,.1f} |"
                )

            # Totals
            total_count = sum(s.count for s in action_usage[policy_name])
            total_cost = sum(s.total_cost_usd for s in action_usage[policy_name])
            total_delay = sum(s.total_delay_reduction_days for s in action_usage[policy_name])
            lines.append(
                f"| **TOTAL** | **{total_count:,}** | **${total_cost:,.2f}** | **{total_delay:,.1f}** |"
            )
        lines.append("")

    # Equal Flag Volume Comparison
    if equal_flag_result:
        result = equal_flag_result
        a = result.policy_a_metrics
        b = result.policy_b_metrics
        net_benefit_a = b.total_net_cost_usd - a.total_net_cost_usd

        lines.extend(
            [
                f"## Equal Flag Volume Comparison (Top {result.flag_volume_pct:.0%} of Orders)",
                f"**{result.policy_a_name} (Model Top {result.flag_volume_pct:.0%}) vs {result.policy_b_name} (Lookup Flagging)**",
                "",
                "| Metric | Model Top 35% | Lookup Flagging |",
                "|--------|---------------|-----------------|",
                f"| Total Mitigation Cost (USD) | ${a.total_mitigation_cost_usd:,.2f} | ${b.total_mitigation_cost_usd:,.2f} |",
                f"| Total Realized Penalty (USD) | ${a.total_realized_penalty_usd:,.2f} | ${b.total_realized_penalty_usd:,.2f} |",
                f"| Total Net Cost (USD) | ${a.total_net_cost_usd:,.2f} | ${b.total_net_cost_usd:,.2f} |",
                f"| Orders Flagged | {a.total_orders_flagged:,} | {b.total_orders_flagged:,} |",
                f"| Orders Mitigated | {a.total_orders_mitigated:,} | {b.total_orders_mitigated:,} |",
                f"| Recall on Truly Late | {a.weighted_recall:.3f} | {b.weighted_recall:.3f} |",
                f"| False Alert Rate | {a.weighted_false_alert_rate:.3f} | {b.weighted_false_alert_rate:.3f} |",
                f"| True Positives | {a.total_true_positives:,} | {b.total_true_positives:,} |",
                f"| False Positives | {a.total_false_positives:,} | {b.total_false_positives:,} |",
                f"| True Negatives | {a.total_true_negatives:,} | {b.total_true_negatives:,} |",
                f"| False Negatives | {a.total_false_negatives:,} | {b.total_false_negatives:,} |",
                "",
                f"**Net benefit of Model Top 35% vs Lookup Flagging: ${net_benefit_a:,.2f}**",
                "",
            ]
        )

    # Inventory Reallocation Comparison
    if inventory_comparison:
        lines.extend(
            [
                "## Inventory Reallocation Comparison (With vs Without)",
            ]
        )
        for policy_name in ["full_system", "oracle"]:
            label = (
                "Full System (optimizer)"
                if policy_name == "full_system"
                else "Oracle (Upper Bound)"
            )
            lines.append(f"\n### {label}")
            comp = inventory_comparison[policy_name]
            with_m = comp.with_reallocation
            without_m = comp.without_reallocation

            lines.append(
                "| Metric | With Inventory Reallocation | Without Inventory Reallocation | Difference |"
            )
            lines.append(
                "|--------|-----------------------------|--------------------------------|------------|"
            )

            rows: list[tuple[str, str, str, str]] = [
                (
                    "Total Mitigation Cost (USD)",
                    f"${with_m.total_mitigation_cost_usd:,.2f}",
                    f"${without_m.total_mitigation_cost_usd:,.2f}",
                    f"${with_m.total_mitigation_cost_usd - without_m.total_mitigation_cost_usd:,.2f}",
                ),
                (
                    "Total Realized Penalty (USD)",
                    f"${with_m.total_realized_penalty_usd:,.2f}",
                    f"${without_m.total_realized_penalty_usd:,.2f}",
                    f"${with_m.total_realized_penalty_usd - without_m.total_realized_penalty_usd:,.2f}",
                ),
                (
                    "Total Net Cost (USD)",
                    f"${with_m.total_net_cost_usd:,.2f}",
                    f"${without_m.total_net_cost_usd:,.2f}",
                    f"${with_m.total_net_cost_usd - without_m.total_net_cost_usd:,.2f}",
                ),
                (
                    "Orders Mitigated",
                    f"{with_m.total_orders_mitigated:,}",
                    f"{without_m.total_orders_mitigated:,}",
                    f"{with_m.total_orders_mitigated - without_m.total_orders_mitigated:+,}",
                ),
                (
                    "Recall on Truly Late",
                    f"{with_m.weighted_recall:.3f}",
                    f"{without_m.weighted_recall:.3f}",
                    f"{with_m.weighted_recall - without_m.weighted_recall:+.3f}",
                ),
                (
                    "False Alert Rate",
                    f"{with_m.weighted_false_alert_rate:.3f}",
                    f"{without_m.weighted_false_alert_rate:.3f}",
                    f"{with_m.weighted_false_alert_rate - without_m.weighted_false_alert_rate:+.3f}",
                ),
            ]  # type: list[tuple[str, str, str, str]]

            for metric, with_val, without_val, diff in rows:
                lines.append(f"| {metric} | {with_val} | {without_val} | {diff} |")
        lines.append("")

    lines.extend(
        [
            "## Key Caveats\n",
            "1. **Assumptions are not validated**: Delay reductions, costs, and confidences are illustrative assumptions with no source.\n",
            "2. **Single action per order**: Full system optimizer selects at most one action per order (or none).\n",
            "3. **No capacity constraints**: Supplier/inventory capacity limits not modeled in backtest.\n",
            "4. **Perfect execution assumed**: Mitigation actions assumed to execute with estimated cost/delay reduction.\n",
            "5. **No demand shaping**: Only supply-side mitigations considered.\n",
            "6. **Weekly budget is fixed**: Does not adapt to batch size or risk level.\n",
            "7. **Model threshold fixed**: Uses single threshold from validation; not re-optimized per batch.\n",
            "8. **Bootstrap limitations**: Weekly batches may not be independent (serial correlation possible).\n",
            "9. **No implementation lag**: Mitigations assumed to take effect immediately.\n",
            "10. **Sensitivity grid is coarse**: Only 6×3×3 grid; real optima may lie between points.\n",
            "11. **Oracle is not deployable**: It knows true labels and represents a theoretical ceiling.\n",
            "12. **Expedite shipping** is modeled as faster freight handling (e.g., ocean→air upgrade) with an assumed delay reduction of 3 days × 0.85 confidence = 2.55 effective days. It is NOT a DataCo shipping-class change.\n",
            "## Reproducibility\n",
            "- Run: `python -m eval.benchmark --output reports/backtest_summary.json`\n",
            "- Requires: trained models in `models/`, test data in `data/processed/test.parquet`.\n",
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")
    log.info("Backtest docs saved to %s", output_path)


# =============================================================================
# MAIN BACKTEST ENTRYPOINT
# =============================================================================


def run_backtest(  # noqa: PLR0913, PLR0915, PLR0917
    penalty_rate: float = SLA_PENALTY_RATE_PER_DAY,
    effectiveness_multiplier: float = DEFAULT_ACTION_EFFECTIVENESS,
    fixed_fee_multiplier: float = DEFAULT_FIXED_FEE_MULTIPLIER,
    weekly_budget: float = WEEKLY_BUDGET_USD,
    output_json: Path | None = None,
    output_md: Path | None = None,
    output_charts_dir: Path | None = None,
    output_docs: Path | None = None,
    include_inventory_reallocation: bool = True,
) -> dict[str, Any]:
    """Run the complete backtest evaluation using the WHOLE test split.

    Args:
        penalty_rate: SLA penalty rate per day as fraction of order value.
        effectiveness_multiplier: Multiplier on action delay reduction (sensitivity).
        fixed_fee_multiplier: Multiplier on fixed fees (sensitivity).
        weekly_budget: Weekly mitigation budget for full_system policy.
        output_json: Path to save JSON summary.
        output_md: Path to save markdown report.
        output_charts_dir: Directory to save charts.
        output_docs: Path to save assumptions/caveats document.
        include_inventory_reallocation: Whether to include inventory reallocation option.

    Returns:
        Dictionary with aggregated results and warnings.
    """
    log.info("Starting backtest evaluation...")
    log.info(
        "Config: penalty_rate=%.3f, effectiveness=%.2f, fixed_fee_mult=%.2f, weekly_budget=$%.0f",
        penalty_rate,
        effectiveness_multiplier,
        fixed_fee_multiplier,
        weekly_budget,
    )

    # Load test data with model predictions
    test_df = load_test_data_with_predictions()

    # Load threshold
    threshold = load_threshold()
    log.info("Using model threshold: %.3f", threshold)

    # Load TRAIN late rates for shipping-mode lookup
    train_late_rates = _load_train_late_rates()
    log.info(
        "TRAIN late rates by shipping mode: %s",
        {k: f"{v:.1%}" for k, v in train_late_rates.items()},
    )

    # Compute AUCs
    model_auc = roc_auc_score(test_df["late_delivery_risk"], test_df["late_probability"])
    lookup_auc = _compute_lookup_auc(train_late_rates, test_df)
    log.info("Model AUC (test): %.4f", model_auc)
    log.info("Lookup AUC (test): %.4f", lookup_auc)

    high_risk_modes = _get_high_risk_modes(train_late_rates)
    log.info(
        "High-risk modes (threshold=%.0f%%): %s",
        LOOKUP_LATE_RATE_THRESHOLD * 100,
        sorted(high_risk_modes),
    )

    # Average order value
    avg_order_value = test_df["sales"].mean()

    # Create weekly batches
    batch_dfs = create_weekly_batches(test_df)

    # Convert to OrderRecord and DecisionInput objects
    all_order_records: list[OrderRecord] = []
    all_decision_inputs: list[DecisionInput] = []
    batch_results: list[BatchResult] = []

    for batch_df in batch_dfs:
        week_start = batch_df["week_start"].iloc[0]
        orders: list[OrderRecord] = []
        decision_inputs: list[DecisionInput] = []

        for _, row in batch_df.iterrows():
            order = OrderRecord(
                order_id=str(row.name),
                order_date=row["order_datetime"],
                week_start=week_start,
                shipping_mode=row["shipping_mode"],
                scheduled_shipping_days=int(row["scheduled_shipping_days"]),
                quantity=int(row["quantity"]),
                sales=float(row["sales"]),
                region=row["order_region"],
                category=row["category"],
                late_probability=float(row["late_probability"]),
                actual_late=int(row["late_delivery_risk"]),
                actual_delay_days=float(row["delay_days"]),
                expected_delay_if_late=float(row["expected_delay_if_late"]),
            )
            orders.append(order)
            decision_inputs.append(order.to_decision_input())
            all_order_records.append(order)
            all_decision_inputs.append(order.to_decision_input())

        # Evaluate all policies on this batch
        config = EvalConfig(
            penalty_rate=penalty_rate,
            effectiveness_multiplier=effectiveness_multiplier,
            fixed_fee_multiplier=fixed_fee_multiplier,
            weekly_budget=weekly_budget,
            threshold=threshold,
            high_risk_modes=high_risk_modes,
            include_inventory_reallocation=include_inventory_reallocation,
        )
        policy_results = evaluate_all_policies_on_batch(decision_inputs, orders, config)

        batch_results.append(
            BatchResult(
                week_start=week_start,
                num_orders=len(orders),
                policy_results=policy_results,
            )
        )

    log.info(
        "Evaluated %d weekly batches, %d total orders", len(batch_results), len(all_order_records)
    )

    # Aggregate results
    aggregated = aggregate_batch_results(batch_results)

    # Dominance checks
    warnings_list = check_full_system_dominance(aggregated)

    # Sensitivity analysis
    log.info("Running sensitivity analysis...")
    sensitivity_results = run_sensitivity_analysis(
        all_decision_inputs,
        all_order_records,
        threshold,
        high_risk_modes,
        weekly_budget,
    )

    # Break-even analysis
    break_even_results = run_break_even_analysis(sensitivity_results)

    # Action usage analysis
    log.info("Computing action usage statistics...")
    config = EvalConfig(
        penalty_rate=penalty_rate,
        effectiveness_multiplier=effectiveness_multiplier,
        fixed_fee_multiplier=fixed_fee_multiplier,
        weekly_budget=weekly_budget,
        threshold=threshold,
        high_risk_modes=high_risk_modes,
        include_inventory_reallocation=include_inventory_reallocation,
    )
    action_usage = compute_action_usage(
        batch_results, all_decision_inputs, all_order_records, config
    )

    # Equal flag volume comparison
    log.info("Running equal flag volume comparison...")
    equal_flag_result = run_equal_flag_volume_comparison(
        all_decision_inputs, all_order_records, config, flag_volume_pct=0.35
    )

    # Inventory reallocation comparison
    log.info("Running inventory reallocation comparison...")
    inventory_comparison = run_inventory_reallocation_comparison(
        all_decision_inputs, all_order_records, config
    )

    # Print results
    print_results_table(aggregated, warnings_list)

    # Print additional tables
    print_action_usage_table(action_usage)
    print_equal_flag_volume_table(equal_flag_result)
    print_inventory_reallocation_table(inventory_comparison)

    # Save outputs
    if output_json:
        save_json_summary(
            aggregated,
            warnings_list,
            sensitivity_results,
            break_even_results,
            batch_results,
            train_late_rates,
            model_auc,
            lookup_auc,
            output_json,
            action_usage=action_usage,
            equal_flag_result=equal_flag_result,
            inventory_comparison=inventory_comparison,
        )
    if output_md:
        generate_markdown_report(
            aggregated,
            warnings_list,
            sensitivity_results,
            break_even_results,
            train_late_rates,
            model_auc,
            lookup_auc,
            avg_order_value,
            output_md,
            action_usage=action_usage,
            equal_flag_result=equal_flag_result,
            inventory_comparison=inventory_comparison,
        )
    if output_charts_dir:
        generate_charts(
            batch_results, aggregated, sensitivity_results, break_even_results, output_charts_dir
        )
    if output_docs:
        write_backtest_docs(
            warnings_list,
            train_late_rates,
            model_auc,
            lookup_auc,
            avg_order_value,
            output_docs,
            action_usage=action_usage,
            equal_flag_result=equal_flag_result,
            inventory_comparison=inventory_comparison,
        )

    return {
        "aggregated": aggregated,
        "warnings": warnings_list,
        "sensitivity": sensitivity_results,
        "break_even": break_even_results,
        "batch_results": batch_results,
        "train_late_rates": train_late_rates,
        "model_auc": model_auc,
        "lookup_auc": lookup_auc,
        "avg_order_value": avg_order_value,
        "action_usage": action_usage,
        "equal_flag_result": equal_flag_result,
        "inventory_comparison": inventory_comparison,
    }


# =============================================================================
# SMOKE TEST (10 orders - backwards compatibility)
# =============================================================================


def run_smoke_test() -> dict[str, Any]:
    """Quick smoke test using first 10 orders from test split (backwards compatibility)."""
    log.info("Running smoke test (10 orders)...")

    test_df = load_test_data_with_predictions()
    threshold = load_threshold()

    # Load TRAIN late rates for lookup
    train_late_rates = _load_train_late_rates()
    high_risk_modes = _get_high_risk_modes(train_late_rates)

    # Take first 10 orders
    sample_df = test_df.head(10)
    orders: list[OrderRecord] = []
    decision_inputs: list[DecisionInput] = []
    for _, row in sample_df.iterrows():
        order = OrderRecord(
            order_id=str(row.name),
            order_date=row["order_datetime"],
            week_start=row["order_datetime"],
            shipping_mode=row["shipping_mode"],
            scheduled_shipping_days=int(row["scheduled_shipping_days"]),
            quantity=int(row["quantity"]),
            sales=float(row["sales"]),
            region=row["order_region"],
            category=row["category"],
            late_probability=float(row["late_probability"]),
            actual_late=int(row["late_delivery_risk"]),
            actual_delay_days=float(row["delay_days"]),
            expected_delay_if_late=float(row["expected_delay_if_late"]),
        )
        orders.append(order)
        decision_inputs.append(order.to_decision_input())

    config = EvalConfig(
        threshold=threshold,
        penalty_rate=SLA_PENALTY_RATE_PER_DAY,
        effectiveness_multiplier=DEFAULT_ACTION_EFFECTIVENESS,
        fixed_fee_multiplier=DEFAULT_FIXED_FEE_MULTIPLIER,
        weekly_budget=WEEKLY_BUDGET_USD,
        high_risk_modes=high_risk_modes,
        include_inventory_reallocation=False,
    )
    policy_results = evaluate_all_policies_on_batch(
        decision_inputs,
        orders,
        config,
    )

    print("\n" + "=" * 100)
    print("SMOKE TEST (10 orders) - Quick Sanity Check")
    print("=" * 100)
    for policy, metrics in policy_results.items():
        print(
            f"{policy:30s}  Net Cost: ${metrics.net_total_cost_usd:>10.2f}  "
            f"Flagged: {metrics.orders_flagged:2d}  Mitigated: {metrics.orders_mitigated:2d}  "
            f"Recall: {metrics.recall_on_truly_late:.3f}  FAR: {metrics.false_alert_rate:.3f}"
        )
    print("=" * 100)

    return {
        p: {
            "mitigation_cost_usd": m.mitigation_cost_usd,
            "realized_penalty_usd": m.realized_penalty_usd,
            "net_total_cost_usd": m.net_total_cost_usd,
            "orders_flagged": m.orders_flagged,
            "orders_mitigated": m.orders_mitigated,
            "recall_on_truly_late": m.recall_on_truly_late,
            "false_alert_rate": m.false_alert_rate,
            "true_positives": m.true_positives,
            "false_positives": m.false_positives,
            "true_negatives": m.true_negatives,
            "false_negatives": m.false_negatives,
        }
        for p, m in policy_results.items()
    }


# =============================================================================
# TEST: Verify decision functions don't receive forbidden columns
# =============================================================================


def test_decision_functions_no_forbidden_columns() -> None:
    """Test that decision functions only receive DecisionInput (feature columns + probability).

    This test FAILS if any decision function receives late_delivery_risk or delay_days.
    """
    # Create a mock OrderRecord with forbidden columns
    mock_order = OrderRecord(
        order_id="TEST-001",
        order_date=pd.Timestamp("2024-01-01"),
        week_start=pd.Timestamp("2024-01-01"),
        shipping_mode="Standard Class",
        scheduled_shipping_days=14,
        quantity=100,
        sales=1000.0,
        region="Test",
        category="Test",
        late_probability=0.5,
        actual_late=1,
        actual_delay_days=5.0,
        expected_delay_if_late=3.0,
    )

    decision_input = mock_order.to_decision_input()

    # Verify DecisionInput doesn't have forbidden columns
    assert not hasattr(decision_input, "actual_late"), "DecisionInput must not have actual_late"
    assert not hasattr(decision_input, "actual_delay_days"), (
        "DecisionInput must not have actual_delay_days"
    )
    assert not hasattr(decision_input, "late_delivery_risk"), (
        "DecisionInput must not have late_delivery_risk"
    )
    assert not hasattr(decision_input, "delay_days"), "DecisionInput must not have delay_days"

    # Test that _verify_no_forbidden_columns catches violations
    try:
        _verify_no_forbidden_columns("test_func", mock_order)
        raise AssertionError(
            "_verify_no_forbidden_columns should have raised for OrderRecord with forbidden columns"
        )
    except RuntimeError as e:
        assert "forbidden column" in str(e).lower()

    # Test that DecisionInput passes verification
    _verify_no_forbidden_columns("test_func", decision_input)  # Should not raise

    log.info("test_decision_functions_no_forbidden_columns PASSED")


# =============================================================================
# BACKWARD COMPATIBILITY: Old run_benchmark interface for existing tests
# =============================================================================

# Synthetic orders from the original benchmark (kept for test compatibility)
_SYNTHETIC_ORDERS: list[dict[str, Any]] = [
    {
        "order_id": "ORD-1001",
        "region": "East Asia",
        "country": "China",
        "category": "Semiconductors",
        "shipping_mode": "Standard Class",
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
        "shipping_mode": "Express Class",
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
        "shipping_mode": "Standard Class",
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
        "shipping_mode": "First Class",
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
        "shipping_mode": "Standard Class",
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
        "shipping_mode": "Express Class",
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
        "shipping_mode": "Standard Class",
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
        "shipping_mode": "Standard Class",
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
        "shipping_mode": "Express Class",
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
        "shipping_mode": "Standard Class",
        "scheduled_shipping_days": 7,
        "quantity": 7000,
        "sales": 35000.0,
        "late_probability": 0.50,
        "base_delay_days": 4.0,
        "sla_penalty_per_day_usd": 900.0,
    },
]


class _OldBenchmarkReport:
    """Backward-compatible report object matching old interface."""

    def __init__(self, results: dict[str, dict[str, Any]], num_orders: int) -> None:
        self.results = results
        self.num_orders = num_orders


def _evaluate_old_no_mitigation(orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate no-mitigation policy (old interface)."""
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


def _evaluate_old_always_expedite(orders: list[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate always-expedite policy (old interface)."""
    threshold = load_threshold()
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

        if late_prob >= threshold:
            expedite_cost = 150.0 + 0.20 * order_value
            expedite_reduction = 3.0

            residual_delay = max(0.0, base_delay - expedite_reduction)
            expected_penalty = late_prob * residual_delay * sla_penalty

            total_cost += expedite_cost
            total_penalty += expected_penalty
            total_delay_reduction += expedite_reduction
            mitigated += 1
        else:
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


def _evaluate_old_control_tower(  # noqa: PLR0915
    orders: list[dict[str, Any]], _use_fake_llm: bool = True
) -> dict[str, Any]:
    """Evaluate control tower policy (old interface - simplified)."""
    threshold = load_threshold()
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

        if late_prob < threshold:
            expected_penalty = late_prob * base_delay * sla_penalty
            total_penalty += expected_penalty
            latencies.append((time.perf_counter() - start) * 1000)
            continue

        order_value = order["sales"]
        best_cost = float("inf")
        best_penalty = float("inf")
        best_reduction = 0.0

        # Expedite
        expedite_cost = 150.0 + 0.20 * order_value
        expedite_reduction = 3.0
        residual = max(0.0, base_delay - expedite_reduction)
        exp_penalty = late_prob * residual * sla_penalty
        if expedite_cost + exp_penalty < best_cost + best_penalty:
            best_cost = expedite_cost
            best_penalty = exp_penalty
            best_reduction = expedite_reduction

        # Alternate supplier
        alt_cost = 1000.0 + 0.15 * order_value
        alt_reduction = 7.0
        residual = max(0.0, base_delay - alt_reduction)
        exp_penalty = late_prob * residual * sla_penalty
        if alt_cost + exp_penalty < best_cost + best_penalty:
            best_cost = alt_cost
            best_penalty = exp_penalty
            best_reduction = alt_reduction

        # Alternate route
        route_cost = 200.0 + 0.12 * order_value
        route_reduction = 5.0
        residual = max(0.0, base_delay - route_reduction)
        exp_penalty = late_prob * residual * sla_penalty
        if route_cost + exp_penalty < best_cost + best_penalty:
            best_cost = route_cost
            best_penalty = exp_penalty
            best_reduction = route_reduction

        # Inventory reallocation
        inv_cost = 50.0
        inv_reduction = 2.0
        residual = max(0.0, base_delay - inv_reduction)
        exp_penalty = late_prob * residual * sla_penalty
        if inv_cost + exp_penalty < best_cost + best_penalty:
            best_cost = inv_cost
            best_penalty = exp_penalty
            best_reduction = inv_reduction

        total_cost += best_cost
        total_penalty += best_penalty
        total_delay_reduction += best_reduction
        mitigated += 1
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


def run_benchmark(
    samples: int = 10,
    use_fake_llm: bool = True,
    output_path: Path | None = None,
) -> _OldBenchmarkReport:
    """Run the offline benchmark comparing three policies (backward compatible).

    Args:
        samples: Number of orders to evaluate (uses first N from synthetic orders).
        use_fake_llm: Whether to use FakeLLM for control tower workflows (ignored).
        output_path: Optional path to save JSON report.

    Returns:
        BenchmarkReport with results and comparison.
    """
    log.info("Running backward-compatible benchmark with %d samples", samples)

    all_orders = _SYNTHETIC_ORDERS
    orders = all_orders[:samples]

    log.info("Evaluating no_mitigation policy...")
    no_mit = _evaluate_old_no_mitigation(orders)

    log.info("Evaluating always_expedite policy...")
    always_exp = _evaluate_old_always_expedite(orders)

    log.info("Evaluating control_tower policy...")
    ctrl_tower = _evaluate_old_control_tower(orders, use_fake_llm)

    results = {
        "no_mitigation": no_mit,
        "always_expedite": always_exp,
        "control_tower": ctrl_tower,
    }

    report = _OldBenchmarkReport(results, len(orders))

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        no_mit = results["no_mitigation"]
        always_exp = results["always_expedite"]
        ctrl_tower = results["control_tower"]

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

        json_data = {
            "num_orders": len(orders),
            "policies": results,
            "summary": {
                "cost_savings_vs_heuristic_pct": round(cost_savings_vs_heuristic, 2),
                "penalty_reduction_vs_baseline_pct": round(penalty_reduction_vs_baseline, 2),
                "control_tower_objective_usd": ctrl_tower["total_objective_usd"],
                "no_mitigation_objective_usd": no_mit["total_objective_usd"],
                "always_expedite_objective_usd": always_exp["total_objective_usd"],
            },
            "generated_at": datetime.now(UTC).isoformat(),
        }
        with output_path.open("w") as f:
            json.dump(json_data, f, indent=2)
        log.info("Benchmark report saved to %s", output_path)

    return report


# =============================================================================
# CLI
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Control Tower Backtest Evaluation (Realized Outcomes)"
    )
    parser.add_argument(
        "--penalty-rate",
        type=float,
        default=SLA_PENALTY_RATE_PER_DAY,
        help=f"SLA penalty rate per day as fraction of order value (default: {SLA_PENALTY_RATE_PER_DAY})",
    )
    parser.add_argument(
        "--effectiveness",
        type=float,
        default=DEFAULT_ACTION_EFFECTIVENESS,
        help=f"Action effectiveness multiplier (default: {DEFAULT_ACTION_EFFECTIVENESS})",
    )
    parser.add_argument(
        "--fixed-fee-multiplier",
        type=float,
        default=DEFAULT_FIXED_FEE_MULTIPLIER,
        help=f"Fixed fee multiplier (default: {DEFAULT_FIXED_FEE_MULTIPLIER})",
    )
    parser.add_argument(
        "--weekly-budget",
        type=float,
        default=WEEKLY_BUDGET_USD,
        help=f"Weekly mitigation budget for full_system (default: {WEEKLY_BUDGET_USD:,.0f})",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default="reports/backtest_summary.json",
        help="Output JSON summary path",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="reports/backtest_table.md",
        help="Output markdown report path",
    )
    parser.add_argument(
        "--output-charts",
        type=str,
        default="reports/charts",
        help="Output charts directory",
    )
    parser.add_argument(
        "--output-docs",
        type=str,
        default="docs/backtest.md",
        help="Output assumptions/caveats document path",
    )
    parser.add_argument(
        "--no-inventory-reallocation",
        action="store_true",
        help="Exclude inventory reallocation option from optimizer",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run quick 10-order smoke test instead of full backtest",
    )
    parser.add_argument(
        "--test-decision-columns",
        action="store_true",
        help="Run test to verify decision functions don't receive forbidden columns",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Suppress matplotlib warnings
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")

    if args.test_decision_columns:
        test_decision_functions_no_forbidden_columns()
        return 0

    if args.smoke_test:
        run_smoke_test()
        return 0

    output_json = Path(args.output_json) if args.output_json else None
    output_md = Path(args.output_md) if args.output_md else None
    output_charts = Path(args.output_charts) if args.output_charts else None
    output_docs = Path(args.output_docs) if args.output_docs else None

    run_backtest(
        penalty_rate=args.penalty_rate,
        effectiveness_multiplier=args.effectiveness,
        fixed_fee_multiplier=args.fixed_fee_multiplier,
        weekly_budget=args.weekly_budget,
        output_json=output_json,
        output_md=output_md,
        output_charts_dir=output_charts,
        output_docs=output_docs,
        include_inventory_reallocation=not args.no_inventory_reallocation,
    )

    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
