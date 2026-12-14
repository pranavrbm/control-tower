"""Centralized cost-model assumptions for the Control Tower mitigation optimizer.

All parameters here are ASSUMPTIONS, not observed facts. They are grounded in stated
logistics rationale and should be calibrated with real operational data before production use.

IMPORTANT: Changing these values changes optimization behavior. Do not tune defaults to make
any particular policy look better.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Final

import pandas as pd

from control_tower.core.config import DATA_PROCESSED_DIR, MODELS_DIR

log = logging.getLogger(__name__)

# =============================================================================
# DELAY STATISTICS (loaded from models/delay_stats.json, computed from TRAIN split)
# =============================================================================

DEFAULT_DELAY_STATS_PATH: Final[Path] = MODELS_DIR / "delay_stats.json"

# Fallback expected delay days by shipping mode if delay_stats.json is missing or
# a shipping mode is not present.
# Rationale: Based on typical international shipping lead time variances.
# Standard ocean: ~5 days average delay when late; Express air: ~3 days; Overnight: ~1 day.
FALLBACK_EXPECTED_DELAY_BY_MODE: Final[dict[str, float]] = {
    "Standard": 5.0,
    "Standard Class": 5.0,
    "Express": 3.0,
    "Express Class": 3.0,
    "Overnight": 1.0,
    "First Class": 2.0,
    "Second Class": 4.0,
}


def load_expected_delay_by_mode(path: Path = DEFAULT_DELAY_STATS_PATH) -> dict[str, float]:
    """Load expected delay days for late orders by shipping mode from JSON file.

    Args:
        path: Path to delay_stats.json (computed from TRAIN split by ml/data.py).

    Returns:
        Dictionary mapping shipping_mode -> mean delay_days for late orders.
        Falls back to FALLBACK_EXPECTED_DELAY_BY_MODE if file missing or empty.
    """
    if not path.exists():
        return FALLBACK_EXPECTED_DELAY_BY_MODE.copy()

    try:
        with path.open() as f:
            data = json.load(f)
        if not isinstance(data, dict) or not data:
            return FALLBACK_EXPECTED_DELAY_BY_MODE.copy()
        # Ensure all values are float
        return {str(k): float(v) for k, v in data.items()}
    except (json.JSONDecodeError, OSError, ValueError):
        return FALLBACK_EXPECTED_DELAY_BY_MODE.copy()


# =============================================================================
# THRESHOLD OPTIMIZATION COST PARAMETERS
# =============================================================================

# Default cost of a false alarm (false positive) in USD.
# ILLUSTRATIVE ASSUMPTION WITH NO EXTERNAL SOURCE: analyst time and overhead for
# investigating one flagged order that turns out to be on time.
C_FALSE_DEFAULT: Final[float] = 10.0

# Share of orders that planners can realistically review.
# ILLUSTRATIVE ASSUMPTION WITH NO EXTERNAL SOURCE: a planning desk can triage
# roughly one in five orders without building a backlog.
REVIEW_CAPACITY_SHARE: Final[float] = 0.20

# TRAIN split used to derive the average order value for C_miss.
DEFAULT_TRAIN_SPLIT_PATH: Final[Path] = DATA_PROCESSED_DIR / "train.parquet"
ORDER_VALUE_COLUMN: Final[str] = "sales"
SHIPPING_MODE_COLUMN: Final[str] = "shipping_mode"


class CostAssumptionError(RuntimeError):
    """Raised when cost assumptions cannot be derived from the required inputs."""


def _load_required_delay_stats(path: Path) -> dict[str, float]:
    """Load delay statistics that MUST exist, without inventing fallbacks.

    Args:
        path: Path to delay_stats.json.

    Returns:
        Mapping of shipping_mode -> mean delay_days for late orders.

    Raises:
        CostAssumptionError: If the file is missing, unreadable, or malformed.
    """
    if not path.exists():
        raise CostAssumptionError(
            f"Delay statistics not found at {path}. Run `make prepare` to generate them."
        )

    try:
        with path.open() as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        raise CostAssumptionError(f"Failed to read delay statistics from {path}: {e}") from e

    if not isinstance(data, dict) or not data:
        raise CostAssumptionError(f"Delay statistics at {path} are empty or malformed")

    try:
        return {str(k): float(v) for k, v in data.items()}
    except (TypeError, ValueError) as e:
        raise CostAssumptionError(
            f"Delay statistics at {path} contain non-numeric values: {e}"
        ) from e


def _load_train_columns(path: Path, columns: list[str]) -> pd.DataFrame:
    """Load selected columns from the TRAIN split parquet file.

    Args:
        path: Path to train.parquet.
        columns: Columns to read.

    Returns:
        DataFrame containing the requested columns.

    Raises:
        CostAssumptionError: If the file is missing, unreadable, or lacks a column.
    """
    if not path.exists():
        raise CostAssumptionError(f"TRAIN split not found at {path}. Run `make prepare` first.")

    try:
        train_df = pd.read_parquet(path, columns=columns)
    except (OSError, ValueError) as e:
        raise CostAssumptionError(f"Failed to read TRAIN split from {path}: {e}") from e

    missing = set(columns) - set(train_df.columns)
    if missing or train_df.empty:
        raise CostAssumptionError(f"TRAIN split at {path} is empty or missing columns: {missing}")

    return train_df


def compute_c_miss(
    avg_order_value_usd: float,
    avg_expected_delay_days: float,
    sla_penalty_rate_per_day: float | None = None,
) -> float:
    """Compute cost of a missed late delivery (C_miss) from cost model assumptions.

    C_miss = SLA penalty rate per day * average expected delay days * average order value.

    This represents the expected SLA penalty exposure when a late order is not flagged
    and no mitigation is applied.

    Args:
        avg_order_value_usd: Average order value (sales) in the TRAIN split.
        avg_expected_delay_days: Average expected delay days for late orders
            (weighted by shipping mode frequency).
        sla_penalty_rate_per_day: SLA penalty rate as fraction of order value per day.
            Defaults to SLA_PENALTY_RATE_PER_DAY.

    Returns:
        C_miss in USD.

    Raises:
        ValueError: If any input is non-positive (penalty rate must be non-negative).
    """
    penalty_rate = (
        SLA_PENALTY_RATE_PER_DAY if sla_penalty_rate_per_day is None else sla_penalty_rate_per_day
    )
    if avg_order_value_usd <= 0:
        raise ValueError(f"Average order value must be positive, got {avg_order_value_usd}")
    if avg_expected_delay_days <= 0:
        raise ValueError(f"Average expected delay must be positive, got {avg_expected_delay_days}")
    if penalty_rate < 0:
        raise ValueError(f"SLA penalty rate must be non-negative, got {penalty_rate}")

    return penalty_rate * avg_expected_delay_days * avg_order_value_usd


def compute_cost_based_threshold(
    c_miss: float,
    c_false: float = C_FALSE_DEFAULT,
) -> float:
    """Compute the cost-based break-even probability threshold.

    The optimal threshold from a pure cost-minimization perspective is:
        P(break-even) = C_false / (C_false + C_miss)

    At this probability, the expected cost of flagging (C_false) equals
    the expected cost of not flagging (C_miss * P).

    Args:
        c_miss: Cost of a missed late delivery (false negative).
        c_false: Cost of a false alarm (false positive). Default 10 USD.

    Returns:
        Break-even probability threshold.

    Raises:
        ValueError: If either cost is negative.
    """
    if c_miss < 0 or c_false < 0:
        raise ValueError(f"Costs must be non-negative, got c_miss={c_miss}, c_false={c_false}")

    denominator = c_false + c_miss
    threshold = 1.0 if denominator <= 0 else c_false / denominator

    log.info(
        "Cost-based break-even threshold: %.4f (c_miss=%.2f, c_false=%.2f)",
        threshold,
        c_miss,
        c_false,
    )
    return threshold


def compute_average_expected_delay_days(
    train_data_path: Path = DEFAULT_TRAIN_SPLIT_PATH,
    delay_stats_path: Path = DEFAULT_DELAY_STATS_PATH,
) -> float:
    """Compute average expected delay days weighted by shipping mode frequency in TRAIN.

    Args:
        train_data_path: Path to training data parquet file.
        delay_stats_path: Path to delay_stats.json (computed from TRAIN split).

    Returns:
        Weighted average expected delay days for late orders.

    Raises:
        CostAssumptionError: If delay statistics or the TRAIN split are unavailable.
    """
    delay_stats = _load_required_delay_stats(delay_stats_path)
    train_df = _load_train_columns(train_data_path, [SHIPPING_MODE_COLUMN])

    mode_counts = train_df[SHIPPING_MODE_COLUMN].value_counts()
    total = len(train_df)
    unknown_modes = sorted(set(mode_counts.index) - set(delay_stats))
    if unknown_modes:
        log.warning(
            "No delay statistics for shipping modes %s; treating their expected delay as 0.0",
            unknown_modes,
        )

    weighted_sum = sum(
        delay_stats.get(str(mode), 0.0) * (count / total) for mode, count in mode_counts.items()
    )
    return float(weighted_sum)


def compute_c_miss_from_train(
    train_data_path: Path = DEFAULT_TRAIN_SPLIT_PATH,
    delay_stats_path: Path = DEFAULT_DELAY_STATS_PATH,
    sla_penalty_rate_per_day: float | None = None,
) -> float:
    """Compute C_miss from TRAIN split data and delay statistics.

    This is the single source of truth for C_miss derivation.

    Args:
        train_data_path: Path to training data parquet file.
        delay_stats_path: Path to delay_stats.json.
        sla_penalty_rate_per_day: SLA penalty rate as fraction of order value per day.
            Defaults to SLA_PENALTY_RATE_PER_DAY.

    Returns:
        C_miss in USD.

    Raises:
        CostAssumptionError: If the TRAIN split or delay statistics are unavailable.
    """
    train_df = _load_train_columns(train_data_path, [ORDER_VALUE_COLUMN])
    avg_order_value = float(train_df[ORDER_VALUE_COLUMN].mean())
    if not math.isfinite(avg_order_value):
        raise CostAssumptionError("Average order value in the TRAIN split is not finite")

    avg_expected_delay = compute_average_expected_delay_days(train_data_path, delay_stats_path)

    c_miss = compute_c_miss(avg_order_value, avg_expected_delay, sla_penalty_rate_per_day)

    log.info(
        "Derived C_miss: %.2f (avg_order_value=%.2f, avg_expected_delay=%.2f, penalty_rate=%.2f)",
        c_miss,
        avg_order_value,
        avg_expected_delay,
        SLA_PENALTY_RATE_PER_DAY if sla_penalty_rate_per_day is None else sla_penalty_rate_per_day,
    )
    return c_miss


# =============================================================================
# SLA PENALTY MODEL
# =============================================================================

# Penalty per late day as a fraction of order value (per day).
# Rationale: Typical SLA contracts in electronics distribution penalize 5-15% of order
# value per day of delay. Default 10% is a mid-range assumption.
# This is multiplied by order_value_usd to get $/day.
SLA_PENALTY_RATE_PER_DAY: Final[float] = 0.10  # 10% of order value per late day


# =============================================================================
# MITIGATION ACTION COST MODELS
# =============================================================================
# All action costs follow: cost_usd = fixed_fee_usd + variable_rate * order_value_usd
# This ensures decisions vary with order value and risk.

# --- Expedite Shipping ---
# Rationale: Upgrading from ocean to air freight typically incurs a fixed handling fee
# ($50-200 for documentation, customs re-filing) plus a variable surcharge (15-35% of
# cargo value) due to higher air freight rates per kg.
EXPEDITE_FIXED_FEE_USD: Final[float] = 150.0
EXPEDITE_VARIABLE_RATE: Final[float] = 0.20  # 20% of order value

# Expected delay reduction (days) and confidence for expedite shipping.
# Rationale: Air freight vs ocean saves ~5-10 days transit, but last-mile and customs
# still apply. Net reduction typically 3-5 days. Confidence 0.85 reflects carrier reliability.
EXPEDITE_DELAY_REDUCTION_DAYS: Final[float] = 3.0
EXPEDITE_CONFIDENCE: Final[float] = 0.85

# --- Alternate Supplier ---
# Rationale: Switching suppliers involves fixed qualification/switching costs ($500-2000
# for quality audits, first-article inspection, contract setup) plus a variable cost
# premium (5-25% higher unit price from alternate source).
ALTERNATE_SUPPLIER_FIXED_FEE_USD: Final[float] = 1000.0
ALTERNATE_SUPPLIER_VARIABLE_RATE: Final[float] = 0.15  # 15% cost premium on order value

# Expected delay reduction and confidence for alternate supplier.
# Rationale: Local/regional alternate supplier can reduce lead time by 5-14 days vs
# overseas primary. Confidence 0.75 reflects qualification risk and capacity uncertainty.
ALTERNATE_SUPPLIER_DELAY_REDUCTION_DAYS: Final[float] = 7.0
ALTERNATE_SUPPLIER_CONFIDENCE: Final[float] = 0.75

# --- Alternate Route ---
# Rationale: Rerouting (e.g., via different port/hub) has fixed re-booking fees ($100-300)
# plus variable cost (10-20% of freight value) for additional handling/transshipment.
ALTERNATE_ROUTE_FIXED_FEE_USD: Final[float] = 200.0
ALTERNATE_ROUTE_VARIABLE_RATE: Final[float] = 0.12  # 12% of order value

# Expected delay reduction and confidence for alternate route.
# Rationale: Avoiding a congested port/region typically saves 3-7 days. Confidence 0.80
# reflects routing reliability but weather/port risks remain.
ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS: Final[float] = 5.0
ALTERNATE_ROUTE_CONFIDENCE: Final[float] = 0.80

# --- Inventory Reallocation ---
# Rationale: Moving from safety stock has minimal fixed cost (warehouse pick/pack ~$50)
# but zero variable cost (inventory already owned). Only available if stock exists.
INVENTORY_REALLOCATION_FIXED_FEE_USD: Final[float] = 50.0
INVENTORY_REALLOCATION_VARIABLE_RATE: Final[float] = 0.0  # No variable cost

# Expected delay reduction and confidence for inventory reallocation.
# Rationale: Immediate dispatch from regional DC saves 1-3 days vs factory lead time.
# Confidence 0.95 reflects high certainty of stock availability (if offered).
INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS: Final[float] = 2.0
INVENTORY_REALLOCATION_CONFIDENCE: Final[float] = 0.95

# =============================================================================
# ACTION TYPE TO PARAMETER MAPPING
# =============================================================================

from control_tower.schemas import MitigationActionType  # noqa: E402

_ACTION_PARAMS: Final[dict[MitigationActionType, dict[str, float]]] = {
    MitigationActionType.EXPEDITE_SHIPPING: {
        "fixed_fee": EXPEDITE_FIXED_FEE_USD,
        "variable_rate": EXPEDITE_VARIABLE_RATE,
        "delay_reduction": EXPEDITE_DELAY_REDUCTION_DAYS,
        "confidence": EXPEDITE_CONFIDENCE,
    },
    MitigationActionType.ALTERNATE_SUPPLIER: {
        "fixed_fee": ALTERNATE_SUPPLIER_FIXED_FEE_USD,
        "variable_rate": ALTERNATE_SUPPLIER_VARIABLE_RATE,
        "delay_reduction": ALTERNATE_SUPPLIER_DELAY_REDUCTION_DAYS,
        "confidence": ALTERNATE_SUPPLIER_CONFIDENCE,
    },
    MitigationActionType.ALTERNATE_ROUTE: {
        "fixed_fee": ALTERNATE_ROUTE_FIXED_FEE_USD,
        "variable_rate": ALTERNATE_ROUTE_VARIABLE_RATE,
        "delay_reduction": ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS,
        "confidence": ALTERNATE_ROUTE_CONFIDENCE,
    },
    MitigationActionType.INVENTORY_REALLOCATION: {
        "fixed_fee": INVENTORY_REALLOCATION_FIXED_FEE_USD,
        "variable_rate": INVENTORY_REALLOCATION_VARIABLE_RATE,
        "delay_reduction": INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS,
        "confidence": INVENTORY_REALLOCATION_CONFIDENCE,
    },
}


def get_action_params(action_type: MitigationActionType) -> dict[str, float]:
    """Get cost/delay/confidence parameters for a mitigation action type.

    Args:
        action_type: The mitigation action type.

    Returns:
        Dict with keys: fixed_fee, variable_rate, delay_reduction, confidence.

    Raises:
        KeyError: If action_type not configured.
    """
    if action_type not in _ACTION_PARAMS:
        raise KeyError(f"No parameters configured for action type: {action_type}")
    return _ACTION_PARAMS[action_type].copy()


def estimate_mitigation_cost(
    action_type: MitigationActionType,
    order_value_usd: float,
) -> dict[str, float]:
    """Estimate cost, delay reduction, and confidence for a mitigation action.

    This is the single source of truth for mitigation cost estimation, used by:
    - MCP tool estimate_mitigation_cost
    - Benchmark synthetic order generation
    - Planner node option creation

    Args:
        action_type: Type of mitigation action.
        order_value_usd: Order value in USD (sales amount).

    Returns:
        Dict with keys: cost_delta_usd, expected_delay_reduction_days, confidence.
    """
    params = get_action_params(action_type)

    cost_delta_usd = params["fixed_fee"] + params["variable_rate"] * order_value_usd

    delay_reduction = params["delay_reduction"]
    confidence = params["confidence"]

    return {
        "cost_delta_usd": round(cost_delta_usd, 2),
        "expected_delay_reduction_days": round(delay_reduction, 1),
        "confidence": round(confidence, 2),
    }


def estimate_sla_penalty_per_day(order_value_usd: float) -> float:
    """Estimate SLA penalty per day of delay as a fraction of order value.

    Args:
        order_value_usd: Order value in USD.

    Returns:
        Penalty per day in USD.
    """
    return SLA_PENALTY_RATE_PER_DAY * order_value_usd


def get_expected_delay_days_if_late(
    shipping_mode: str,
    delay_stats: dict[str, float] | None = None,
) -> float:
    """Get expected delay days for a late order given its shipping mode.

    Reads from delay_stats.json (computed from TRAIN split) with documented fallback.

    Args:
        shipping_mode: The shipping mode of the order.
        delay_stats: Pre-loaded delay stats dict. If None, loads from default path.

    Returns:
        Expected delay days if the order is late.
    """
    if delay_stats is None:
        delay_stats = load_expected_delay_by_mode()

    return delay_stats.get(shipping_mode, FALLBACK_EXPECTED_DELAY_BY_MODE.get(shipping_mode, 5.0))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    derived_c_miss = compute_c_miss_from_train()
    break_even = compute_cost_based_threshold(derived_c_miss, C_FALSE_DEFAULT)

    print(
        f"c_miss  = ${derived_c_miss:,.2f} (SLA penalty/day x avg expected delay x avg TRAIN sales)"
    )
    print(f"c_false = ${C_FALSE_DEFAULT:,.2f} (illustrative assumption, no source)")
    print(f"break-even probability = c_false / (c_false + c_miss) = {break_even:.4f}")
