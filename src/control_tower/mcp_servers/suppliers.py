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

from control_tower.core.config import DATA_PROCESSED_DIR, DATA_RAW_DIR

log = logging.getLogger(__name__)

# Configuration
SUPPLIERS_PARQUET_PATH: Path = DATA_PROCESSED_DIR / "suppliers.parquet"
USAID_CSV_PATH: Path = DATA_RAW_DIR / "SCMS_Delivery_History_Dataset.csv"

# Country to region mapping
COUNTRY_TO_REGION: dict[str, str] = {
    # Sub-Saharan Africa
    "angola": "Sub-Saharan Africa",
    "benin": "Sub-Saharan Africa",
    "botswana": "Sub-Saharan Africa",
    "burkina faso": "Sub-Saharan Africa",
    "burundi": "Sub-Saharan Africa",
    "cabo verde": "Sub-Saharan Africa",
    "cameroon": "Sub-Saharan Africa",
    "central african republic": "Sub-Saharan Africa",
    "chad": "Sub-Saharan Africa",
    "comoros": "Sub-Saharan Africa",
    "congo": "Sub-Saharan Africa",
    "democratic republic of the congo": "Sub-Saharan Africa",
    "djibouti": "Sub-Saharan Africa",
    "equatorial guinea": "Sub-Saharan Africa",
    "eritrea": "Sub-Saharan Africa",
    "eswatini": "Sub-Saharan Africa",
    "ethiopia": "Sub-Saharan Africa",
    "gabon": "Sub-Saharan Africa",
    "gambia": "Sub-Saharan Africa",
    "ghana": "Sub-Saharan Africa",
    "guinea": "Sub-Saharan Africa",
    "guinea-bissau": "Sub-Saharan Africa",
    "ivory coast": "Sub-Saharan Africa",
    "kenya": "Sub-Saharan Africa",
    "lesotho": "Sub-Saharan Africa",
    "liberia": "Sub-Saharan Africa",
    "madagascar": "Sub-Saharan Africa",
    "malawi": "Sub-Saharan Africa",
    "mali": "Sub-Saharan Africa",
    "mauritania": "Sub-Saharan Africa",
    "mauritius": "Sub-Saharan Africa",
    "mozambique": "Sub-Saharan Africa",
    "namibia": "Sub-Saharan Africa",
    "niger": "Sub-Saharan Africa",
    "nigeria": "Sub-Saharan Africa",
    "rwanda": "Sub-Saharan Africa",
    "sao tome and principe": "Sub-Saharan Africa",
    "senegal": "Sub-Saharan Africa",
    "seychelles": "Sub-Saharan Africa",
    "sierra leone": "Sub-Saharan Africa",
    "somalia": "Sub-Saharan Africa",
    "south africa": "Sub-Saharan Africa",
    "south sudan": "Sub-Saharan Africa",
    "sudan": "Sub-Saharan Africa",
    "tanzania": "Sub-Saharan Africa",
    "togo": "Sub-Saharan Africa",
    "uganda": "Sub-Saharan Africa",
    "zambia": "Sub-Saharan Africa",
    "zimbabwe": "Sub-Saharan Africa",
    # East Asia
    "china": "East Asia",
    "taiwan": "East Asia",
    "hong kong": "East Asia",
    "macau": "East Asia",
    "japan": "East Asia",
    "mongolia": "East Asia",
    "north korea": "East Asia",
    "south korea": "East Asia",
    # Southeast Asia
    "brunei": "Southeast Asia",
    "cambodia": "Southeast Asia",
    "indonesia": "Southeast Asia",
    "laos": "Southeast Asia",
    "malaysia": "Southeast Asia",
    "myanmar": "Southeast Asia",
    "philippines": "Southeast Asia",
    "singapore": "Southeast Asia",
    "thailand": "Southeast Asia",
    "timor-leste": "Southeast Asia",
    "vietnam": "Southeast Asia",
    # South Asia
    "afghanistan": "South Asia",
    "bangladesh": "South Asia",
    "bhutan": "South Asia",
    "india": "South Asia",
    "maldives": "South Asia",
    "nepal": "South Asia",
    "pakistan": "South Asia",
    "sri lanka": "South Asia",
    # Europe
    "albania": "Europe",
    "andorra": "Europe",
    "austria": "Europe",
    "belarus": "Europe",
    "belgium": "Europe",
    "bosnia and herzegovina": "Europe",
    "bulgaria": "Europe",
    "croatia": "Europe",
    "cyprus": "Europe",
    "czech republic": "Europe",
    "denmark": "Europe",
    "estonia": "Europe",
    "finland": "Europe",
    "france": "Europe",
    "germany": "Europe",
    "greece": "Europe",
    "hungary": "Europe",
    "ireland": "Europe",
    "italy": "Europe",
    "kosovo": "Europe",
    "latvia": "Europe",
    "liechtenstein": "Europe",
    "lithuania": "Europe",
    "luxembourg": "Europe",
    "malta": "Europe",
    "moldova": "Europe",
    "monaco": "Europe",
    "montenegro": "Europe",
    "netherlands": "Europe",
    "north macedonia": "Europe",
    "norway": "Europe",
    "poland": "Europe",
    "portugal": "Europe",
    "romania": "Europe",
    "russia": "Europe",
    "san marino": "Europe",
    "serbia": "Europe",
    "slovakia": "Europe",
    "slovenia": "Europe",
    "spain": "Europe",
    "sweden": "Europe",
    "switzerland": "Europe",
    "ukraine": "Europe",
    "united kingdom": "Europe",
    "vatican city": "Europe",
    # North America
    "canada": "North America",
    "mexico": "North America",
    "united states": "North America",
    "usa": "North America",
    # Latin America & Caribbean
    "antigua and barbuda": "Latin America & Caribbean",
    "argentina": "Latin America & Caribbean",
    "bahamas": "Latin America & Caribbean",
    "barbados": "Latin America & Caribbean",
    "belize": "Latin America & Caribbean",
    "bolivia": "Latin America & Caribbean",
    "brazil": "Latin America & Caribbean",
    "chile": "Latin America & Caribbean",
    "colombia": "Latin America & Caribbean",
    "costa rica": "Latin America & Caribbean",
    "cuba": "Latin America & Caribbean",
    "dominica": "Latin America & Caribbean",
    "dominican republic": "Latin America & Caribbean",
    "ecuador": "Latin America & Caribbean",
    "el salvador": "Latin America & Caribbean",
    "grenada": "Latin America & Caribbean",
    "guatemala": "Latin America & Caribbean",
    "guyana": "Latin America & Caribbean",
    "haiti": "Latin America & Caribbean",
    "honduras": "Latin America & Caribbean",
    "jamaica": "Latin America & Caribbean",
    "nicaragua": "Latin America & Caribbean",
    "panama": "Latin America & Caribbean",
    "paraguay": "Latin America & Caribbean",
    "peru": "Latin America & Caribbean",
    "st. kitts and nevis": "Latin America & Caribbean",
    "st. lucia": "Latin America & Caribbean",
    "st. vincent and the grenadines": "Latin America & Caribbean",
    "suriname": "Latin America & Caribbean",
    "trinidad and tobago": "Latin America & Caribbean",
    "uruguay": "Latin America & Caribbean",
    "venezuela": "Latin America & Caribbean",
}

# Default region if country not found
DEFAULT_REGION = "Global"

# Supplier regions and categories (legacy - kept for synthetic generation)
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
            "specialties": [
                "Semiconductors",
                "Passive Components",
                "Connectors",
                "PCB & Assembly",
                "Memory",
            ],
        },
        "Southeast Asia": {
            "countries": ["Vietnam", "Malaysia", "Thailand", "Singapore"],
            "base_on_time": 0.88,
            "base_lead_time": 18,
            "base_cost_mult": 0.95,
            "base_capacity": 0.82,
            "specialties": [
                "Electromechanical",
                "Power Management",
                "PCB & Assembly",
                "Logistics & Freight",
            ],
        },
        "Europe": {
            "countries": ["Germany", "Netherlands", "France", "Italy", "Poland"],
            "base_on_time": 0.94,
            "base_lead_time": 10,
            "base_cost_mult": 1.25,
            "base_capacity": 0.90,
            "specialties": [
                "Sensors",
                "Optoelectronics",
                "Power Management",
                "Connectors",
                "Logistics & Freight",
            ],
        },
        "North America": {
            "countries": ["USA", "Mexico", "Canada"],
            "base_on_time": 0.93,
            "base_lead_time": 7,
            "base_cost_mult": 1.35,
            "base_capacity": 0.85,
            "specialties": [
                "Semiconductors",
                "Sensors",
                "Memory",
                "Logistics & Freight",
                "Electromechanical",
            ],
        },
        "South Asia": {
            "countries": ["India", "Bangladesh", "Sri Lanka"],
            "base_on_time": 0.85,
            "base_lead_time": 21,
            "base_cost_mult": 0.85,
            "base_capacity": 0.75,
            "specialties": [
                "Passive Components",
                "PCB & Assembly",
                "Logistics & Freight",
                "Connectors",
            ],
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
                "late_rate": round(1.0 - on_time_rate, 3),
                "avg_lead_time_days": avg_lead_time,
                "unit_cost_multiplier": round(unit_cost_mult, 3),
                "capacity_score": round(capacity_score, 3),
            }
            suppliers.append(supplier)

    df = pd.DataFrame(suppliers)
    log.info(
        "Generated %d deterministic suppliers across %d regions", len(df), len(SUPPLIER_REGIONS)
    )
    return df


def _load_usaid_scms_data() -> pd.DataFrame | None:
    """Load and aggregate real vendor metrics from USAID SCMS CSV if it exists.

    The raw USAID SCMS dataset has columns (case-insensitive):
    - vendor, country, product group, sub classification
    - scheduled delivery date, delivered to client date, po sent to vendor date
    - unit price, line item quantity

    This function normalizes headers, filters valid vendors (>=5 shipments or all if
    fewer than 5 unique vendors in the dataset), and computes vendor-level metrics.
    """
    if not USAID_CSV_PATH.exists():
        log.info("USAID SCMS CSV not found at %s", USAID_CSV_PATH)
        return None

    try:
        df = _load_and_normalize_csv()
        if df is None:
            return None

        df = _filter_valid_vendors(df)
        if df is None or df.empty:
            return None

        df = _parse_dates_and_numeric(df)

        vendor_metrics = _compute_vendor_metrics(df)
        if vendor_metrics is None or vendor_metrics.empty:
            return None

        vendor_metrics = _add_region_and_ids(vendor_metrics)
        result = _apply_fallbacks_and_validate(vendor_metrics)

    except Exception:
        log.exception("Failed to load/process USAID SCMS data")
        return None
    else:
        log.info("Aggregated USAID SCMS data into %d suppliers", len(result))
        return result


def _load_and_normalize_csv() -> pd.DataFrame | None:
    """Load CSV and normalize column headers."""
    log.info("Loading USAID SCMS data from %s", USAID_CSV_PATH)
    df = pd.read_csv(USAID_CSV_PATH, encoding="latin-1")
    log.info("Loaded USAID SCMS data: %d rows, %d columns", len(df), len(df.columns))

    # 1. Normalize column headers
    df.columns = df.columns.str.strip().str.lower()

    # Required raw columns (after normalization)
    required_raw_cols = [
        "vendor",
        "country",
        "product group",
        "sub classification",
        "scheduled delivery date",
        "delivered to client date",
        "po sent to vendor date",
        "unit price",
        "line item quantity",
    ]
    missing_raw = [c for c in required_raw_cols if c not in df.columns]
    if missing_raw:
        log.warning("Missing expected raw columns in USAID SCMS data: %s", missing_raw)
        # Try to be lenient - if we have vendor and at least some date columns, proceed
        if "vendor" not in df.columns:
            log.error("Critical column 'vendor' missing. Cannot process USAID data.")
            return None

    return df


def _filter_valid_vendors(df: pd.DataFrame) -> pd.DataFrame | None:
    """Filter out rows with null vendor and keep vendors with >=5 shipments."""
    # 2. Filter out rows with null vendor
    df = df[df["vendor"].notna() & (df["vendor"].astype(str).str.strip() != "")].copy()
    if df.empty:
        log.warning("No rows with valid vendor after filtering")
        return None

    # 3. Determine vendor shipment counts and filter vendors
    vendor_counts = df["vendor"].value_counts()
    min_shipments = 5
    if len(vendor_counts) < min_shipments:
        # If fewer than 5 unique vendors total, keep all (for test fixtures)
        valid_vendors = vendor_counts.index.tolist()
        log.info(
            "Fewer than %d unique vendors (%d); keeping all", min_shipments, len(vendor_counts)
        )
    else:
        valid_vendors = vendor_counts[vendor_counts >= min_shipments].index.tolist()
        log.info(
            "Keeping %d vendors with >=%d shipments (out of %d unique)",
            len(valid_vendors),
            min_shipments,
            len(vendor_counts),
        )

    df = df[df["vendor"].isin(valid_vendors)].copy()
    if df.empty:
        log.warning("No rows remaining after vendor filtering")
        return None

    return df


def _parse_dates_and_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Parse date columns and numeric columns with error coercion."""
    # 4. Parse dates with mixed format, coercing errors
    date_cols = ["scheduled delivery date", "delivered to client date", "po sent to vendor date"]
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

    # 5. Parse unit price and line item quantity
    if "unit price" in df.columns:
        df["unit price"] = pd.to_numeric(df["unit price"], errors="coerce")
    if "line item quantity" in df.columns:
        df["line item quantity"] = pd.to_numeric(df["line item quantity"], errors="coerce")

    return df


def _compute_vendor_metrics(df: pd.DataFrame) -> pd.DataFrame | None:
    """Compute vendor-level aggregated metrics."""
    vendor_groups = df.groupby("vendor")

    # Country: most frequent per vendor
    country_mode = (
        vendor_groups["country"]
        .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
        .rename("country")
    )

    # Category: most frequent product group, fallback to sub classification, then "General"
    def get_category(group: pd.DataFrame) -> str:
        # Try product group first
        pg_mode = group["product group"].mode()
        if not pg_mode.empty and pd.notna(pg_mode.iloc[0]):
            return str(pg_mode.iloc[0])
        # Fallback to sub classification
        sc_mode = group["sub classification"].mode()
        if not sc_mode.empty and pd.notna(sc_mode.iloc[0]):
            return str(sc_mode.iloc[0])
        return "General"

    category_mode = vendor_groups.apply(get_category, include_groups=False).rename("category")

    # On-time rate: fraction where delivered <= scheduled (valid date pairs only)
    def compute_on_time_rate(group: pd.DataFrame) -> float:
        valid = group[
            group["scheduled delivery date"].notna() & group["delivered to client date"].notna()
        ]
        if valid.empty:
            return np.nan
        on_time = (valid["delivered to client date"] <= valid["scheduled delivery date"]).sum()
        total = len(valid)
        return float(on_time) / float(total) if total > 0 else np.nan

    on_time_rates = vendor_groups.apply(compute_on_time_rate, include_groups=False).rename(
        "on_time_rate"
    )

    # Avg lead time: median positive (delivered - po_sent).dt.days
    def compute_lead_time(group: pd.DataFrame) -> float:
        valid = group[
            group["po sent to vendor date"].notna() & group["delivered to client date"].notna()
        ].copy()
        if valid.empty:
            return np.nan
        # Handle dirty values in po_sent that may have been parsed as NaT
        lead_days = (valid["delivered to client date"] - valid["po sent to vendor date"]).dt.days
        positive_leads = lead_days[lead_days > 0]
        if positive_leads.empty:
            return np.nan
        return float(positive_leads.median())

    lead_times = vendor_groups.apply(compute_lead_time, include_groups=False).rename(
        "avg_lead_time_days"
    )

    # Unit cost multiplier: vendor median unit price / overall product-group median
    # First compute overall median per product group
    if "product group" in df.columns and "unit price" in df.columns:
        overall_median = df.groupby("product group")["unit price"].median()
    else:
        overall_median = pd.Series(dtype=float)

    def compute_cost_mult(group: pd.DataFrame) -> float:
        vendor_median = group["unit price"].median()
        if pd.isna(vendor_median):
            return np.nan
        # Find the product group for this vendor (most frequent)
        pg_mode = group["product group"].mode()
        if not pg_mode.empty and pg_mode.iloc[0] in overall_median.index:
            pg_median = overall_median[pg_mode.iloc[0]]
            if pd.notna(pg_median) and pg_median > 0:
                return float(vendor_median / pg_median)
        # Fallback to global median
        global_median = df["unit price"].median()
        if pd.notna(global_median) and global_median > 0:
            return float(vendor_median / global_median)
        return np.nan

    cost_multipliers = vendor_groups.apply(compute_cost_mult, include_groups=False).rename(
        "unit_cost_multiplier"
    )

    # Capacity score: scale log1p(total line item quantity) across vendors to [0.50, 0.99]
    total_qty = vendor_groups["line item quantity"].sum().rename("total_qty")
    log_qty = np.log1p(total_qty.clip(lower=0))
    if log_qty.max() > log_qty.min():
        capacity_scaled = 0.50 + 0.49 * (log_qty - log_qty.min()) / (log_qty.max() - log_qty.min())
    else:
        capacity_scaled = pd.Series(0.75, index=log_qty.index)  # midpoint if all same
    capacity_scaled = capacity_scaled.rename("capacity_score")

    # 7. Assemble vendor metrics DataFrame
    vendor_metrics = pd.concat(
        [country_mode, category_mode, on_time_rates, lead_times, cost_multipliers, capacity_scaled],
        axis=1,
    ).reset_index()

    vendor_metrics.rename(columns={"vendor": "supplier_name"}, inplace=True)
    return vendor_metrics


def _add_region_and_ids(vendor_metrics: pd.DataFrame) -> pd.DataFrame:
    """Add region mapping and generate supplier IDs."""

    # 8. Map country to standard region
    def map_region(country_val: str | None) -> str:
        if pd.isna(country_val) or not isinstance(country_val, str):
            return DEFAULT_REGION
        return COUNTRY_TO_REGION.get(country_val.strip().lower(), DEFAULT_REGION)

    vendor_metrics["region"] = vendor_metrics["country"].apply(map_region)
    vendor_metrics["country"] = vendor_metrics["country"].fillna("Unknown")

    # 9. Generate deterministic supplier IDs (SUP-SCMS-001, SUP-SCMS-002, ...)
    vendor_metrics["supplier_id"] = [
        f"SUP-SCMS-{idx + 1:03d}" for idx in range(len(vendor_metrics))
    ]

    return vendor_metrics


def _apply_fallbacks_and_validate(vendor_metrics: pd.DataFrame) -> pd.DataFrame:
    """Apply fallbacks for NaN values and validate output."""
    # 10. Apply fallbacks for NaN values using global medians
    # On-time rate: fallback to global median (clipped to [0.0, 1.0])
    global_on_time_median = vendor_metrics["on_time_rate"].median()
    if pd.isna(global_on_time_median):
        global_on_time_median = 0.85  # reasonable default
    vendor_metrics["on_time_rate"] = (
        vendor_metrics["on_time_rate"].fillna(global_on_time_median).clip(0.0, 1.0)
    )

    # Late rate: computed from on_time_rate
    vendor_metrics["late_rate"] = 1.0 - vendor_metrics["on_time_rate"]

    # Lead time: fallback to global median, clamped to >=1 integer days
    global_lead_median = vendor_metrics["avg_lead_time_days"].median()
    if pd.isna(global_lead_median):
        global_lead_median = 14.0
    vendor_metrics["avg_lead_time_days"] = vendor_metrics["avg_lead_time_days"].fillna(
        global_lead_median
    )
    vendor_metrics["avg_lead_time_days"] = (
        vendor_metrics["avg_lead_time_days"].clip(lower=1).round().astype(int)
    )

    # Cost multiplier: fallback 1.0, clipped to [0.5, 2.5]
    vendor_metrics["unit_cost_multiplier"] = (
        vendor_metrics["unit_cost_multiplier"].fillna(1.0).clip(0.5, 2.5)
    )

    # Capacity score: already scaled to [0.50, 0.99], but ensure no NaN
    vendor_metrics["capacity_score"] = (
        vendor_metrics["capacity_score"].fillna(0.75).clip(0.50, 0.99)
    )

    # 11. Select and order output columns to match expected schema
    output_cols = [
        "supplier_id",
        "supplier_name",
        "region",
        "country",
        "category",
        "on_time_rate",
        "late_rate",
        "avg_lead_time_days",
        "unit_cost_multiplier",
        "capacity_score",
    ]

    # Ensure zero NaNs
    result = vendor_metrics[output_cols].copy()
    assert not result.isna().any().any(), "Result DataFrame contains NaN values"

    return result


def build_supplier_table(force_regenerate: bool = False) -> pd.DataFrame:
    """Build or load the supplier reliability table.

    Args:
        force_regenerate: If True, regenerate even if parquet exists.

    Returns:
        DataFrame with supplier reliability data including late_rate column.
    """
    # Check if parquet exists and we're not forcing regeneration
    if SUPPLIERS_PARQUET_PATH.exists() and not force_regenerate:
        log.info("Loading existing supplier table from %s", SUPPLIERS_PARQUET_PATH)
        df = pd.read_parquet(SUPPLIERS_PARQUET_PATH)
        # Ensure late_rate column exists (computed from on_time_rate)
        if "late_rate" not in df.columns:
            df["late_rate"] = 1.0 - df["on_time_rate"]
            # Save back with the new column
            df.to_parquet(SUPPLIERS_PARQUET_PATH, index=False)
            log.info("Added late_rate column to supplier table")
        return df

    # Try to load USAID SCMS data first
    usaid_df = _load_usaid_scms_data()

    if usaid_df is not None and len(usaid_df) > 0:
        supplier_df = usaid_df
        log.info("Using USAID SCMS data for supplier table")
    else:
        # Generate deterministic synthetic data
        supplier_df = _generate_realistic_suppliers()
        log.info("Using generated synthetic supplier data")

    # Ensure late_rate column exists
    if "late_rate" not in supplier_df.columns:
        supplier_df["late_rate"] = 1.0 - supplier_df["on_time_rate"]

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
        0.40 * filtered["on_time_rate"]
        + 0.25 * filtered["capacity_score"]
        + 0.20 * filtered["lead_time_score"]
        + 0.15 * filtered["cost_score"]
    )

    # Sort by composite score descending
    filtered = filtered.sort_values("composite_score", ascending=False)

    # Select top suppliers
    top_suppliers = filtered.head(limit)

    # Convert to list of dicts
    result = []
    for _, row in top_suppliers.iterrows():
        result.append(
            {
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
            }
        )

    log.info(
        "Found %d alternate suppliers for region=%s, category=%s", len(result), region, category
    )
    return result


def get_supplier_by_id(
    supplier_id: str, supplier_df: pd.DataFrame | None = None
) -> dict[str, Any] | None:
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
    print(
        df[
            [
                "supplier_id",
                "supplier_name",
                "region",
                "category",
                "on_time_rate",
                "avg_lead_time_days",
            ]
        ].to_string()
    )

    # Test query
    print("\n--- Query: East Asia, Semiconductors ---")
    results = query_alternate_suppliers("East Asia", "Semiconductors", limit=3)
    for r in results:
        print(f"  {r['supplier_id']}: {r['supplier_name']} (score: {r['composite_score']:.3f})")
