"""Centralized cost-model assumptions for the Control Tower mitigation optimizer.

All parameters here are ASSUMPTIONS, not observed facts. They are grounded in stated
logistics rationale and should be calibrated with real operational data before production use.

IMPORTANT: Changing these values changes optimization behavior. Do not tune defaults to make
any particular policy look better.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final

# =============================================================================
# DELAY STATISTICS (loaded from models/delay_stats.json, computed from TRAIN split)
# =============================================================================

DEFAULT_DELAY_STATS_PATH: Final[Path] = Path("models/delay_stats.json")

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

# Cost of a missed late delivery (false negative).
# Rationale: Average SLA penalty exposure of a late order.
# Based on typical order value ($5000) * SLA penalty rate (10%/day) * expected delay (5 days)
# = $2500 per missed late order. This represents the cost of NOT flagging an order that ends up late.
C_MISS: Final[float] = 2500.0

# Cost of a false alarm (false positive).
# Rationale: Cost of an unnecessary investigation or mitigation attempt.
# Includes analyst time (~$200) + potential expedite shipping cost on non-late order (~$800)
# = $1000 per false alarm. This represents the cost of flagging an order that would have been on time.
C_FALSE: Final[float] = 1000.0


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

from schemas import MitigationActionType  # noqa: E402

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
