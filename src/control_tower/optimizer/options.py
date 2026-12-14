"""Single source of truth for building mitigation options.

All option generation logic (cost, delay reduction, confidence) lives here.
Called by: MCP tool estimate_mitigation_cost, planner node, and eval/benchmark.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import pandas as pd

from control_tower.optimizer.assumptions import (
    ALTERNATE_ROUTE_CONFIDENCE,
    ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS,
    ALTERNATE_ROUTE_FIXED_FEE_USD,
    ALTERNATE_ROUTE_VARIABLE_RATE,
    ALTERNATE_SUPPLIER_CONFIDENCE,
    ALTERNATE_SUPPLIER_FIXED_FEE_USD,
    EXPEDITE_CONFIDENCE,
    EXPEDITE_DELAY_REDUCTION_DAYS,
    EXPEDITE_FIXED_FEE_USD,
    EXPEDITE_VARIABLE_RATE,
    INVENTORY_REALLOCATION_CONFIDENCE,
    INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS,
    INVENTORY_REALLOCATION_FIXED_FEE_USD,
    INVENTORY_REALLOCATION_VARIABLE_RATE,
    get_expected_delay_days_if_late,
    load_expected_delay_by_mode,
)
from control_tower.schemas import MitigationActionType, MitigationOption

# Load delay stats once
_DELAY_STATS = load_expected_delay_by_mode()

# Path to supplier data
_SUPPLIERS_PARQUET_PATH: Final[str] = "data/processed/suppliers.parquet"


def _load_suppliers() -> pd.DataFrame:
    """Load supplier data with late_rate column (computed from on_time_rate)."""
    # Use function attribute as cache to avoid global statement
    if not hasattr(_load_suppliers, "_cache"):
        df = pd.read_parquet(_SUPPLIERS_PARQUET_PATH)
        # Compute late_rate = 1 - on_time_rate if not present
        if "late_rate" not in df.columns:
            df["late_rate"] = 1.0 - df["on_time_rate"]
        _load_suppliers._cache = df  # type: ignore[attr-defined]
    return _load_suppliers._cache  # type: ignore[attr-defined]


def _get_pool_late_rate() -> float:
    """Compute pool late rate from SCMS suppliers only (supplier_id starts with SUP-SCMS)."""
    # Use function attribute as cache to avoid global statement
    if not hasattr(_get_pool_late_rate, "_cache"):
        df = _load_suppliers()
        scms_suppliers = df[df["supplier_id"].str.startswith("SUP-SCMS", na=False)]
        if len(scms_suppliers) > 0:
            _get_pool_late_rate._cache = float(scms_suppliers["late_rate"].mean())  # type: ignore[attr-defined]
        else:
            # Fallback if no SCMS suppliers
            _get_pool_late_rate._cache = float(df["late_rate"].mean())  # type: ignore[attr-defined]
    return _get_pool_late_rate._cache  # type: ignore[attr-defined, no-any-return]


def _compute_alternate_supplier_delay_reduction(
    base_delay_days: float, vendor_late_rate: float
) -> float:
    """Compute delay reduction for alternate supplier based on relative improvement.

    Formula: delay_reduction = base_delay_days * relative_improvement
    where relative_improvement = max(0, (pool_late_rate - vendor_late_rate) / pool_late_rate) capped at 0.8

    Args:
        base_delay_days: Expected delay days if late (from shipping mode).
        vendor_late_rate: Vendor's late rate (1 - on_time_rate).

    Returns:
        Expected delay reduction in days.
    """
    pool_late_rate = _get_pool_late_rate()
    if pool_late_rate <= 0:
        return 0.0

    relative_improvement = max(0.0, (pool_late_rate - vendor_late_rate) / pool_late_rate)
    relative_improvement = min(relative_improvement, 0.8)  # Cap at 0.8

    return base_delay_days * relative_improvement


def _compute_alternate_supplier_cost(order_value_usd: float, unit_cost_multiplier: float) -> float:
    """Compute cost for alternate supplier.

    Formula: cost = fixed_fee + max(0, unit_cost_multiplier - 1) * order_value_usd

    Args:
        order_value_usd: Order value in USD.
        unit_cost_multiplier: Vendor's unit cost multiplier vs pool median.

    Returns:
        Estimated cost in USD.
    """
    variable_cost = max(0.0, unit_cost_multiplier - 1.0) * order_value_usd
    return ALTERNATE_SUPPLIER_FIXED_FEE_USD + variable_cost


@dataclass(frozen=True, slots=True)
class OrderContext:
    """Context needed to build mitigation options for an order."""

    order_id: str
    order_value_usd: float
    shipping_mode: str
    region: str
    category: str | None = None
    quantity: int = 1


def build_mitigation_options(
    ctx: OrderContext,
    supplier_id: str | None = None,
    supplier_lookup_fn: Any | None = None,
) -> list[MitigationOption]:
    """Build all mitigation options for an order using centralized assumptions.

    This is the SINGLE source of truth for option generation. All callers
    (MCP tool, planner node, benchmark) must use this function.

    Args:
        ctx: Order context with value, shipping mode, region, etc.
        supplier_id: Optional specific supplier for alternate_supplier option.
        supplier_lookup_fn: Optional function to look up supplier by ID (for testing).

    Returns:
        List of MitigationOption objects for all action types.
    """
    # Get base delay days from shipping mode
    base_delay_days = get_expected_delay_days_if_late(ctx.shipping_mode, _DELAY_STATS)

    options: list[MitigationOption] = []

    # 1. Expedite Shipping
    expedite_cost = EXPEDITE_FIXED_FEE_USD + EXPEDITE_VARIABLE_RATE * ctx.order_value_usd
    options.append(
        MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description=f"Expedite shipping from {ctx.region} (upgrade to Express)",
            estimated_cost_usd=round(expedite_cost, 2),
            estimated_delay_reduction_days=round(EXPEDITE_DELAY_REDUCTION_DAYS, 1),
            confidence=EXPEDITE_CONFIDENCE,
            affected_orders=[ctx.order_id],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
        )
    )

    # 2. Alternate Supplier
    # Get supplier data
    if supplier_lookup_fn and supplier_id:
        supplier = supplier_lookup_fn(supplier_id)
        vendor_late_rate = 1.0 - supplier["on_time_rate"]
        unit_cost_multiplier = supplier["unit_cost_multiplier"]
        supplier_name = supplier["supplier_name"]
        supplier_country = supplier.get("country", supplier.get("region", "Unknown"))
    else:
        suppliers_df = _load_suppliers()
        if supplier_id:
            # Use specific supplier
            supplier_row = suppliers_df[suppliers_df["supplier_id"] == supplier_id]
            if supplier_row.empty:
                raise ValueError(f"Supplier {supplier_id} not found")
            supplier_row = supplier_row.iloc[0]
            vendor_late_rate = float(supplier_row["late_rate"])
            unit_cost_multiplier = float(supplier_row["unit_cost_multiplier"])
            supplier_name = str(supplier_row["supplier_name"])
            supplier_country = str(supplier_row["country"])
        else:
            # Use best available supplier from SCMS pool (highest on_time_rate)
            scms_suppliers = suppliers_df[
                suppliers_df["supplier_id"].str.startswith("SUP-SCMS", na=False)
            ]
            if scms_suppliers.empty:
                # Fallback to any supplier
                scms_suppliers = suppliers_df
            # Pick supplier with best on_time_rate (lowest late_rate)
            best_supplier = scms_suppliers.loc[scms_suppliers["on_time_rate"].idxmax()]
            vendor_late_rate = float(best_supplier["late_rate"])
            unit_cost_multiplier = float(best_supplier["unit_cost_multiplier"])
            supplier_name = str(best_supplier["supplier_name"])
            supplier_country = str(best_supplier["country"])
            supplier_id = str(best_supplier["supplier_id"])

    # Compute delay reduction using relative improvement formula
    alt_supplier_delay_reduction = _compute_alternate_supplier_delay_reduction(
        base_delay_days, vendor_late_rate
    )

    # Compute cost using unit_cost_multiplier
    alt_supplier_cost = _compute_alternate_supplier_cost(ctx.order_value_usd, unit_cost_multiplier)

    options.append(
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_SUPPLIER,
            description=(
                f"Switch to proxy vendor (USAID SCMS) {supplier_name} ({supplier_country}) "
                f"for {ctx.category or 'components'}"
            ),
            estimated_cost_usd=round(alt_supplier_cost, 2),
            estimated_delay_reduction_days=round(alt_supplier_delay_reduction, 1),
            confidence=ALTERNATE_SUPPLIER_CONFIDENCE,
            affected_orders=[ctx.order_id],
            required_approvals=["Procurement", "Quality"],
            implementation_lead_time_days=2.0,
        )
    )

    # 3. Alternate Route
    alt_route_cost = (
        ALTERNATE_ROUTE_FIXED_FEE_USD + ALTERNATE_ROUTE_VARIABLE_RATE * ctx.order_value_usd
    )
    options.append(
        MitigationOption(
            action_type=MitigationActionType.ALTERNATE_ROUTE,
            description=f"Reroute shipment via alternate hub from {ctx.region}",
            estimated_cost_usd=round(alt_route_cost, 2),
            estimated_delay_reduction_days=round(ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS, 1),
            confidence=ALTERNATE_ROUTE_CONFIDENCE,
            affected_orders=[ctx.order_id],
            required_approvals=["Logistics Manager"],
            implementation_lead_time_days=1.0,
        )
    )

    # 4. Inventory Reallocation (only if we have quantity info suggesting stock might exist)
    # This is a generic option - actual availability would be checked separately
    inventory_cost = (
        INVENTORY_REALLOCATION_FIXED_FEE_USD
        + INVENTORY_REALLOCATION_VARIABLE_RATE * ctx.order_value_usd
    )
    options.append(
        MitigationOption(
            action_type=MitigationActionType.INVENTORY_REALLOCATION,
            description=f"Reallocate from regional safety stock for {ctx.category or 'components'}",
            estimated_cost_usd=round(inventory_cost, 2),
            estimated_delay_reduction_days=round(INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS, 1),
            confidence=INVENTORY_REALLOCATION_CONFIDENCE,
            affected_orders=[ctx.order_id],
            required_approvals=["Warehouse Manager"],
            implementation_lead_time_days=0.5,
        )
    )

    return options


# --- Helper functions for estimate_mitigation_cost ---


def _get_expedite_details(ctx: OrderContext) -> dict[str, Any]:
    """Get details for expedite shipping action."""
    mode_hierarchy = [
        "Standard",
        "Express",
        "Overnight",
        "Standard Class",
        "Express Class",
        "First Class",
        "Second Class",
    ]
    try:
        current_idx = mode_hierarchy.index(ctx.shipping_mode)
        target_idx = min(current_idx + 1, len(mode_hierarchy) - 1)
        target_mode = mode_hierarchy[target_idx]
    except ValueError:
        target_mode = "Express"

    return {
        "current_shipping_mode": ctx.shipping_mode,
        "target_shipping_mode": target_mode,
        "order_value_usd": ctx.order_value_usd,
        "fixed_fee_usd": EXPEDITE_FIXED_FEE_USD,
        "variable_rate": EXPEDITE_VARIABLE_RATE,
    }


def _get_alternate_supplier_details(
    ctx: OrderContext,
    supplier_id: str | None,
    supplier_lookup_fn: Any | None,
) -> dict[str, Any]:
    """Get details for alternate supplier action."""
    # Use supplier_lookup_fn if provided (for testing), otherwise load from parquet
    if supplier_lookup_fn and supplier_id:
        supplier = supplier_lookup_fn(supplier_id)
    else:
        suppliers_df = _load_suppliers()
        if supplier_id:
            supplier_row = suppliers_df[suppliers_df["supplier_id"] == supplier_id]
            if supplier_row.empty:
                raise ValueError(f"Supplier {supplier_id} not found")
            supplier_row = supplier_row.iloc[0]
            supplier = {
                "supplier_id": str(supplier_row["supplier_id"]),
                "supplier_name": str(supplier_row["supplier_name"]),
                "region": str(supplier_row["region"]),
                "category": str(supplier_row["category"]),
                "on_time_rate": float(supplier_row["on_time_rate"]),
                "avg_lead_time_days": int(supplier_row["avg_lead_time_days"]),
                "unit_cost_multiplier": float(supplier_row["unit_cost_multiplier"]),
                "capacity_score": float(supplier_row["capacity_score"]),
            }
        else:
            scms_suppliers = suppliers_df[
                suppliers_df["supplier_id"].str.startswith("SUP-SCMS", na=False)
            ]
            if scms_suppliers.empty:
                scms_suppliers = suppliers_df
            supplier_row = scms_suppliers.loc[scms_suppliers["on_time_rate"].idxmax()]
            supplier = {
                "supplier_id": str(supplier_row["supplier_id"]),
                "supplier_name": str(supplier_row["supplier_name"]),
                "region": str(supplier_row["region"]),
                "category": str(supplier_row["category"]),
                "on_time_rate": float(supplier_row["on_time_rate"]),
                "avg_lead_time_days": int(supplier_row["avg_lead_time_days"]),
                "unit_cost_multiplier": float(supplier_row["unit_cost_multiplier"]),
                "capacity_score": float(supplier_row["capacity_score"]),
            }

    return {
        "order_value_usd": ctx.order_value_usd,
        "fixed_fee_usd": ALTERNATE_SUPPLIER_FIXED_FEE_USD,
        "variable_rate": max(0.0, supplier["unit_cost_multiplier"] - 1.0),  # New formula
        "supplier_id": supplier["supplier_id"],
        "supplier_name": supplier["supplier_name"],
        "supplier_region": supplier["region"],
        "supplier_category": supplier["category"],
        "supplier_on_time_rate": supplier["on_time_rate"],
        "supplier_avg_lead_time_days": supplier["avg_lead_time_days"],
        "supplier_cost_multiplier": supplier["unit_cost_multiplier"],
    }


def _get_alternate_route_details(ctx: OrderContext) -> dict[str, Any]:
    """Get details for alternate route action."""
    return {
        "current_region": ctx.region,
        "order_value_usd": ctx.order_value_usd,
        "fixed_fee_usd": ALTERNATE_ROUTE_FIXED_FEE_USD,
        "variable_rate": ALTERNATE_ROUTE_VARIABLE_RATE,
    }


def _get_inventory_reallocation_details(ctx: OrderContext) -> dict[str, Any]:
    """Get details for inventory reallocation action."""
    return {
        "order_value_usd": ctx.order_value_usd,
        "fixed_fee_usd": INVENTORY_REALLOCATION_FIXED_FEE_USD,
        "variable_rate": INVENTORY_REALLOCATION_VARIABLE_RATE,
    }


def _build_mitigation_details(
    ctx: OrderContext,
    action_type: MitigationActionType,
    supplier_id: str | None,
    supplier_lookup_fn: Any | None,
    base_delay_days: float,
) -> dict[str, Any]:
    """Build details dict for a mitigation action."""
    if action_type == MitigationActionType.EXPEDITE_SHIPPING:
        details = _get_expedite_details(ctx)
    elif action_type == MitigationActionType.ALTERNATE_SUPPLIER:
        details = _get_alternate_supplier_details(ctx, supplier_id, supplier_lookup_fn)
    elif action_type == MitigationActionType.ALTERNATE_ROUTE:
        details = _get_alternate_route_details(ctx)
    elif action_type == MitigationActionType.INVENTORY_REALLOCATION:
        details = _get_inventory_reallocation_details(ctx)
    else:
        details = {"order_value_usd": ctx.order_value_usd}

    # Add common fields
    details["shipping_mode"] = ctx.shipping_mode
    details["region"] = ctx.region
    details["expected_delay_days_if_late"] = round(base_delay_days, 1)
    return details


def estimate_mitigation_cost(
    ctx: OrderContext,
    action_type: MitigationActionType,
    supplier_id: str | None = None,
    supplier_lookup_fn: Any | None = None,
) -> dict[str, Any]:
    """Estimate cost, delay reduction, and confidence for a specific mitigation action.

    This is the single source of truth for cost estimation, used by the MCP tool.

    Args:
        ctx: Order context.
        action_type: Type of mitigation action.
        supplier_id: Optional supplier ID for alternate_supplier.
        supplier_lookup_fn: Optional function to look up supplier by ID (for testing).

    Returns:
        Dict with keys: cost_delta_usd, expected_delay_reduction_days, confidence, details.
    """
    options = build_mitigation_options(
        ctx, supplier_id=supplier_id, supplier_lookup_fn=supplier_lookup_fn
    )
    option = next((o for o in options if o.action_type == action_type), None)
    if option is None:
        raise ValueError(f"Action type {action_type} not found in generated options")

    base_delay_days = get_expected_delay_days_if_late(ctx.shipping_mode, _DELAY_STATS)

    # Build details dict matching MCP tool expectations (backward compatible)
    details = _build_mitigation_details(
        ctx, action_type, supplier_id, supplier_lookup_fn, base_delay_days
    )

    return {
        "cost_delta_usd": option.estimated_cost_usd,
        "expected_delay_reduction_days": option.estimated_delay_reduction_days,
        "confidence": option.confidence,
        "details": details,
    }
