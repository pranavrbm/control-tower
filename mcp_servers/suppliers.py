"""Supplier reliability data processing module.

This module provides functionality to load/generate supplier reliability data
and query alternate suppliers based on region and category.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# Configuration
SUPPLIERS_PARQUET_PATH: Path = Path("data/processed/suppliers.parquet")
USAID_CSV_PATH: Path = Path("data/raw/SCMS_Delivery_History_Dataset.csv")

# Supplier regions and categories
SUPPLIER_REGIONS: list[str] = [
    "East Asia",
    "Southeast Asia",
    "Europe",
    "North America",
    "South Asia",
]

PRODUCT_CATEGORIES: list[str] = [
    "Semiconductors",
    "Passive Components",
    "Connectors",
    "Electromechanical",
    "Power Management",
    "Sensors",
    "Optoelectronics",
    "Memory",
    "Logistics & Freight",
    "PCB & Assembly",
]


def _generate_supplier_id(region: str, index: int) -> str:
    """Generate a deterministic supplier ID."""
    region_code = region[:3].upper().replace(" ", "")
    return f"SUP-{region_code}-{index:03d}"


def _deterministic_random(seed: int) -> np.random.Generator:
    """Create a deterministic random generator from a seed."""
    return np.random.default_rng(seed)


class RegionTemplate(TypedDict):
    """Type for region supplier template."""
    countries: list[str]
    base_on_time: float
    base_lead_time: int
    base_cost_mult: float
    base_capacity: float
    specialties: list[str]


def _generate_realistic_suppliers() -> pd.DataFrame:
    """Generate 30 deterministic realistic electronic-component & logistics suppliers."""
    rng = _deterministic_random(42)  # Fixed seed for reproducibility

    # Define supplier templates per region with realistic characteristics
    region_templates: dict[str, RegionTemplate] = {
        "East Asia": {
            "countries": ["China", "Taiwan", "South Korea", "Japan"],
            "base_on_time": 0.92,
            "base_lead_time": 14,
            "base_cost_mult": 1.0,
            "base_capacity": 0.88,
            "specialties": ["Semiconductors", "Passive Components", "Connectors", "PCB & Assembly", "Memory"],
        },
        "Southeast Asia": {
            "countries": ["Vietnam", "Malaysia", "Thailand", "Singapore"],
            "base_on_time": 0.88,
            "base_lead_time": 18,
            "base_cost_mult": 0.95,
            "base_capacity": 0.82,
            "specialties": ["Electromechanical", "Power Management", "PCB & Assembly", "Logistics & Freight"],
        },
        "Europe": {
            "countries": ["Germany", "Netherlands", "France", "Italy", "Poland"],
            "base_on_time": 0.94,
            "base_lead_time": 10,
            "base_cost_mult": 1.25,
            "base_capacity": 0.90,
            "specialties": ["Sensors", "Optoelectronics", "Power Management", "Connectors", "Logistics & Freight"],
        },
        "North America": {
            "countries": ["USA", "Mexico", "Canada"],
            "base_on_time": 0.93,
            "base_lead_time": 7,
            "base_cost_mult": 1.35,
            "base_capacity": 0.85,
            "specialties": ["Semiconductors", "Sensors", "Memory", "Logistics & Freight", "Electromechanical"],
        },
        "South Asia": {
            "countries": ["India", "Bangladesh", "Sri Lanka"],
            "base_on_time": 0.85,
            "base_lead_time": 21,
            "base_cost_mult": 0.85,
            "base_capacity": 0.75,
            "specialties": ["Passive Components", "PCB & Assembly", "Logistics & Freight", "Connectors"],
        },
    }

    suppliers = []
    supplier_counter = 0

    # Distribute 30 suppliers across regions (6 per region)
    suppliers_per_region = 6

    for _region_idx, (region, template) in enumerate(region_templates.items()):
        for i in range(suppliers_per_region):
            supplier_counter += 1
            country = template["countries"][i % len(template["countries"])]
            category = template["specialties"][i % len(template["specialties"])]

            # Add controlled variation
            var = rng.normal(0, 0.03)  # Small variation

            on_time_rate = max(0.70, min(0.99, template["base_on_time"] + var))
            avg_lead_time = max(3, int(template["base_lead_time"] * (1 + var * 0.5)))
            unit_cost_mult = max(0.70, min(2.0, template["base_cost_mult"] * (1 + var * 0.3)))
            capacity_score = max(0.50, min(0.99, template["base_capacity"] + var))

            supplier = {
                "supplier_id": _generate_supplier_id(region, supplier_counter),
                "supplier_name": f"{region.split()[0]} {category} Supplier {supplier_counter}",
                "region": region,
                "country": country,
                "category": category,
                "on_time_rate": round(on_time_rate, 3),
                "avg_lead_time_days": avg_lead_time,
                "unit_cost_multiplier": round(unit_cost_mult, 3),
                "capacity_score": round(capacity_score, 3),
            }
            suppliers.append(supplier)

    df = pd.DataFrame(suppliers)
    log.info("Generated %d deterministic suppliers across %d regions", len(df), len(SUPPLIER_REGIONS))
    return df


def _load_usaid_scms_data() -> pd.DataFrame | None:
    """Load and aggregate real vendor metrics from USAID SCMS CSV if it exists."""
    if not USAID_CSV_PATH.exists():
        log.info("USAID SCMS CSV not found at %s", USAID_CSV_PATH)
        return None

    try:
        log.info("Loading USAID SCMS data from %s", USAID_CSV_PATH)
        df = pd.read_csv(USAID_CSV_PATH, encoding="latin-1")
        log.info("Loaded USAID SCMS data: %d rows, %d columns", len(df), len(df.columns))

        # Expected columns in USAID SCMS dataset
        # Vendor, Region, Category, On-Time Delivery, Lead Time, Unit Cost, Capacity
        required_cols = ["Vendor", "Region", "Category", "On_Time_Delivery", "Lead_Time_Days", "Unit_Cost", "Capacity"]
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            log.warning("Missing expected columns in USAID SCMS data: %s", missing_cols)
            # Try to map common column names
            col_mapping = {
                "vendor": "Vendor",
                "supplier": "Vendor",
                "region": "Region",
                "category": "Category",
                "product_category": "Category",
                "on_time_rate": "On_Time_Delivery",
                "on_time_delivery": "On_Time_Delivery",
                "lead_time": "Lead_Time_Days",
                "avg_lead_time": "Lead_Time_Days",
                "unit_cost": "Unit_Cost",
                "cost_multiplier": "Unit_Cost",
                "capacity": "Capacity",
                "capacity_score": "Capacity",
            }
            # Apply mapping if possible
            df.columns = df.columns.str.strip()
            for old, new in col_mapping.items():
                if old in df.columns and new not in df.columns:
                    df = df.rename(columns={old: new})

        # Check again after mapping
        missing_cols = [c for c in required_cols if c not in df.columns]
        if missing_cols:
            log.warning("Still missing columns after mapping: %s. Cannot process USAID data.", missing_cols)
            return None

        # Aggregate by vendor
        agg_df = df.groupby(["Vendor", "Region", "Category"]).agg(
            on_time_rate=("On_Time_Delivery", "mean"),
            avg_lead_time_days=("Lead_Time_Days", "mean"),
            unit_cost_multiplier=("Unit_Cost", "mean"),
            capacity_score=("Capacity", "mean"),
        ).reset_index()

        # Rename columns to match our schema
        agg_df = agg_df.rename(columns={
            "Vendor": "supplier_name",
            "Region": "region",
            "Category": "category",
        })

        # Generate supplier IDs
        agg_df["supplier_id"] = [
            _generate_supplier_id(row["region"], idx)
            for idx, row in agg_df.iterrows()
        ]

        # Add country column (infer from region or use region)
        agg_df["country"] = agg_df["region"]

        # Ensure numeric columns are properly typed
        for col in ["on_time_rate", "avg_lead_time_days", "unit_cost_multiplier", "capacity_score"]:
            agg_df[col] = pd.to_numeric(agg_df[col], errors="coerce")

        # Drop rows with NaN in critical columns
        agg_df = agg_df.dropna(subset=["on_time_rate", "avg_lead_time_days", "unit_cost_multiplier", "capacity_score"])

        log.info("Aggregated USAID SCMS data into %d suppliers", len(agg_df))
        return agg_df[["supplier_id", "supplier_name", "region", "country", "category",
                       "on_time_rate", "avg_lead_time_days", "unit_cost_multiplier", "capacity_score"]]

    except Exception:
        log.exception("Failed to load/process USAID SCMS data")
        return None


def build_supplier_table(force_regenerate: bool = False) -> pd.DataFrame:
    """Build or load the supplier reliability table.

    Args:
        force_regenerate: If True, regenerate even if parquet exists.

    Returns:
        DataFrame with supplier reliability data.
    """
    # Check if parquet exists and we're not forcing regeneration
    if SUPPLIERS_PARQUET_PATH.exists() and not force_regenerate:
        log.info("Loading existing supplier table from %s", SUPPLIERS_PARQUET_PATH)
        return pd.read_parquet(SUPPLIERS_PARQUET_PATH)

    # Try to load USAID SCMS data first
    usaid_df = _load_usaid_scms_data()

    if usaid_df is not None and len(usaid_df) > 0:
        supplier_df = usaid_df
        log.info("Using USAID SCMS data for supplier table")
    else:
        # Generate deterministic synthetic data
        supplier_df = _generate_realistic_suppliers()
        log.info("Using generated synthetic supplier data")

    # Ensure output directory exists
    SUPPLIERS_PARQUET_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save to parquet
    supplier_df.to_parquet(SUPPLIERS_PARQUET_PATH, index=False)
    log.info("Saved supplier table to %s (%d suppliers)", SUPPLIERS_PARQUET_PATH, len(supplier_df))

    return supplier_df


def query_alternate_suppliers(
    region: str,
    category: str | None = None,
    limit: int = 5,
    supplier_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Query alternate suppliers ranked by reliability and lead time.

    Ranking criteria (weighted):
    - on_time_rate: 40% (higher is better)
    - capacity_score: 25% (higher is better)
    - avg_lead_time_days: 20% (lower is better, normalized)
    - unit_cost_multiplier: 15% (lower is better, normalized)

    Args:
        region: Region to filter suppliers (e.g., "East Asia", "Europe").
        category: Optional product category filter.
        limit: Maximum number of suppliers to return.
        supplier_df: Optional pre-loaded supplier DataFrame.

    Returns:
        List of supplier dictionaries ranked by composite score.
    """
    if supplier_df is None:
        supplier_df = build_supplier_table()

    # Filter by region (case-insensitive)
    region_lower = region.lower()
    filtered = supplier_df[supplier_df["region"].str.lower() == region_lower].copy()

    if filtered.empty:
        log.warning("No suppliers found for region: %s", region)
        return []

    # Filter by category if specified
    if category:
        category_lower = category.lower()
        filtered = filtered[filtered["category"].str.lower() == category_lower].copy()

        if filtered.empty:
            log.warning("No suppliers found for region=%s, category=%s", region, category)
            return []

    # Compute normalized scores for ranking
    # For lead time and cost: lower is better, so invert
    max_lead = filtered["avg_lead_time_days"].max()
    min_lead = filtered["avg_lead_time_days"].min()
    max_cost = filtered["unit_cost_multiplier"].max()
    min_cost = filtered["unit_cost_multiplier"].min()

    # Avoid division by zero
    lead_range = max_lead - min_lead if max_lead != min_lead else 1
    cost_range = max_cost - min_cost if max_cost != min_cost else 1

    filtered["lead_time_score"] = 1.0 - (filtered["avg_lead_time_days"] - min_lead) / lead_range
    filtered["cost_score"] = 1.0 - (filtered["unit_cost_multiplier"] - min_cost) / cost_range

    # Composite score
    filtered["composite_score"] = (
        0.40 * filtered["on_time_rate"] +
        0.25 * filtered["capacity_score"] +
        0.20 * filtered["lead_time_score"] +
        0.15 * filtered["cost_score"]
    )

    # Sort by composite score descending
    filtered = filtered.sort_values("composite_score", ascending=False)

    # Select top suppliers
    top_suppliers = filtered.head(limit)

    # Convert to list of dicts
    result = []
    for _, row in top_suppliers.iterrows():
        result.append({
            "supplier_id": row["supplier_id"],
            "supplier_name": row["supplier_name"],
            "region": row["region"],
            "country": row["country"],
            "category": row["category"],
            "on_time_rate": float(row["on_time_rate"]),
            "avg_lead_time_days": int(row["avg_lead_time_days"]),
            "unit_cost_multiplier": float(row["unit_cost_multiplier"]),
            "capacity_score": float(row["capacity_score"]),
            "composite_score": float(row["composite_score"]),
        })

    log.info("Found %d alternate suppliers for region=%s, category=%s", len(result), region, category)
    return result


def get_supplier_by_id(supplier_id: str, supplier_df: pd.DataFrame | None = None) -> dict[str, Any] | None:
    """Get supplier details by ID.

    Args:
        supplier_id: Supplier identifier.
        supplier_df: Optional pre-loaded supplier DataFrame.

    Returns:
        Supplier dictionary or None if not found.
    """
    if supplier_df is None:
        supplier_df = build_supplier_table()

    matches = supplier_df[supplier_df["supplier_id"] == supplier_id]
    if matches.empty:
        return None

    row = matches.iloc[0]
    return {
        "supplier_id": row["supplier_id"],
        "supplier_name": row["supplier_name"],
        "region": row["region"],
        "country": row["country"],
        "category": row["category"],
        "on_time_rate": float(row["on_time_rate"]),
        "avg_lead_time_days": int(row["avg_lead_time_days"]),
        "unit_cost_multiplier": float(row["unit_cost_multiplier"]),
        "capacity_score": float(row["capacity_score"]),
    }


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    # Build supplier table
    df = build_supplier_table()
    print(f"Built supplier table with {len(df)} suppliers")
    print(df[["supplier_id", "supplier_name", "region", "category", "on_time_rate", "avg_lead_time_days"]].to_string())

    # Test query
    print("\n--- Query: East Asia, Semiconductors ---")
    results = query_alternate_suppliers("East Asia", "Semiconductors", limit=3)
    for r in results:
        print(f"  {r['supplier_id']}: {r['supplier_name']} (score: {r['composite_score']:.3f})")
