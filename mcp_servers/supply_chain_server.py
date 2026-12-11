"""MCP Server for Supply Chain Control Tower.

Exposes 5 typed, documented MCP tools for supply chain operations:
1. get_order_details - Retrieve order attributes from processed/raw order records
2. get_order_risk - Predict late delivery risk using ML model
3. search_disruption_news - Search supply chain disruption news via hybrid RAG
4. get_alternate_suppliers - Query alternate suppliers from reliability table
5. estimate_mitigation_cost - Calculate deterministic cost estimates for mitigation actions
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from mcp.server.mcpserver import MCPServer

from mcp_servers.suppliers import (
    build_supplier_table,
    get_supplier_by_id,
    query_alternate_suppliers,
)
from ml.predict import predict_risk
from rag.retrieve import search_news
from schemas import NewsEvent, RiskResult

log = logging.getLogger(__name__)

# Initialize MCP server (mcp 2.x uses MCPServer instead of FastMCP)
mcp = MCPServer(
    name="Supply Chain Control Tower",
    version="0.1.0",
    description="MCP server for supply chain control tower operations",
)


# ============================================================================
# Tool 1: get_order_details
# ============================================================================

@mcp.tool()
def get_order_details(order_id: int | str) -> dict[str, Any]:
    """Retrieve order attributes from processed order records.

    Args:
        order_id: Order identifier (index in processed data or Order Id from raw data).

    Returns:
        Dictionary with order attributes: region, country, category, shipping_mode,
        scheduled_shipping_days, quantity, sales, and metadata.

    Raises:
        ValueError: If order_id not found in data.
    """
    log.info("Getting order details for order_id=%s", order_id)

    # Try to load from processed test data first (has all features)
    processed_paths = [
        Path("data/processed/test.parquet"),
        Path("data/processed/val.parquet"),
        Path("data/processed/train.parquet"),
    ]

    order_row = None
    source_file = None

    for path in processed_paths:
        if path.exists():
            df = pd.read_parquet(path)
            try:
                idx = int(order_id)
                if 0 <= idx < len(df):
                    order_row = df.iloc[idx]
                    source_file = str(path)
                    break
            except (ValueError, IndexError):
                continue

    # If not found in processed, try raw data
    if order_row is None:
        raw_path = Path("data/raw/DataCoSupplyChainDataset.csv")
        if raw_path.exists():
            df_raw = pd.read_csv(raw_path, encoding="latin-1")
            try:
                idx = int(order_id)
                if 0 <= idx < len(df_raw):
                    row = df_raw.iloc[idx]
                    # Map raw columns to standard names
                    order_row = pd.Series({
                        "order_region": row.get("Order Region", "Unknown"),
                        "order_country": row.get("Order Country", "Unknown"),
                        "category": row.get("Category Name", "Unknown"),
                        "shipping_mode": row.get("Shipping Mode", "Unknown"),
                        "scheduled_shipping_days": row.get("Days for shipment (scheduled)", 0),
                        "quantity": row.get("Order Item Quantity", 0),
                        "sales": row.get("Sales", 0.0),
                    })
                    source_file = str(raw_path)
            except (ValueError, IndexError):
                pass

    if order_row is None:
        raise ValueError(f"Order with id '{order_id}' not found in any data source")

    result = {
        "order_id": str(order_id),
        "region": str(order_row.get("order_region", order_row.get("Order Region", "Unknown"))),
        "country": str(order_row.get("order_country", order_row.get("Order Country", "Unknown"))),
        "category": str(order_row.get("category", order_row.get("Category Name", "Unknown"))),
        "shipping_mode": str(order_row.get("shipping_mode", order_row.get("Shipping Mode", "Unknown"))),
        "scheduled_shipping_days": int(order_row.get("scheduled_shipping_days", order_row.get("Days for shipment (scheduled)", 0))),
        "quantity": int(order_row.get("quantity", order_row.get("Order Item Quantity", 0))),
        "sales": float(order_row.get("sales", order_row.get("Sales", 0.0))),
        "source_file": source_file,
        "retrieved_at": datetime.now(UTC).isoformat(),
    }

    log.info("Retrieved order details for %s from %s", order_id, source_file)
    return result


# ============================================================================
# Tool 2: get_order_risk
# ============================================================================

@mcp.tool()
def get_order_risk(order_id: int | str) -> dict[str, Any]:
    """Predict late delivery risk for a given order using the trained ML model.

    Args:
        order_id: Order identifier.

    Returns:
        Serialized RiskResult with probability, anomaly_score, and top_3_shap_reasons.

    Raises:
        ValueError: If order_id not found or models not trained.
    """
    log.info("Predicting risk for order_id=%s", order_id)

    result: RiskResult = predict_risk(order_id)

    return {
        "order_id": result.order_id,
        "probability": result.probability,
        "anomaly_score": result.anomaly_score,
        "top_3_shap_reasons": result.top_3_shap_reasons,
        "predicted_at": datetime.now(UTC).isoformat(),
    }


# ============================================================================
# Tool 3: search_disruption_news
# ============================================================================

@mcp.tool()
def search_disruption_news(query: str, region: str | None = None, k: int = 5) -> list[dict[str, Any]]:
    """Search supply chain disruption news using hybrid RAG (vector + BM25 + reranker).

    Args:
        query: Search query text (e.g., "port congestion Shanghai", "semiconductor shortage").
        region: Optional region filter (matches affected_regions or affected_countries).
        k: Number of results to return (default: 5).

    Returns:
        List of NewsEvent dictionaries with relevance_score populated, sorted by relevance.
    """
    log.info("Searching disruption news: query='%s', region=%s, k=%d", query, region, k)

    results: list[NewsEvent] = search_news(query=query, region=region, k=k)

    return [
        {
            "event_id": str(event.event_id),
            "title": event.title,
            "summary": event.summary,
            "event_type": event.event_type.value,
            "severity": event.severity.value,
            "affected_countries": event.affected_countries,
            "affected_regions": event.affected_regions,
            "affected_ports": event.affected_ports,
            "published_at": event.published_at.isoformat() if event.published_at else None,
            "source_url": event.source_url,
            "source_name": event.source_name,
            "relevance_score": event.relevance_score,
            "extracted_at": event.extracted_at.isoformat() if event.extracted_at else None,
        }
        for event in results
    ]


# ============================================================================
# Tool 4: get_alternate_suppliers
# ============================================================================

@mcp.tool()
def get_alternate_suppliers(region: str, category: str | None = None, limit: int = 5) -> list[dict[str, Any]]:
    """Query alternate suppliers from the supplier reliability table.

    Suppliers are ranked by a composite score considering:
    - On-time delivery rate (40%)
    - Capacity score (25%)
    - Lead time (20%, lower is better)
    - Cost multiplier (15%, lower is better)

    Args:
        region: Region to filter suppliers (e.g., "East Asia", "Europe", "North America").
        category: Optional product category filter (e.g., "Semiconductors", "Connectors").
        limit: Maximum number of suppliers to return (default: 5).

    Returns:
        List of supplier dictionaries ranked by composite reliability score.
    """
    log.info("Getting alternate suppliers: region=%s, category=%s, limit=%d", region, category, limit)

    # Ensure supplier table exists
    build_supplier_table()

    results = query_alternate_suppliers(region=region, category=category, limit=limit)
    return results


# ============================================================================
# Tool 5: estimate_mitigation_cost
# ============================================================================

@mcp.tool()
def estimate_mitigation_cost(
    order_id: int | str,
    action_type: str,
    supplier_id: str | None = None,
) -> dict[str, Any]:
    """Calculate deterministic cost estimate for a mitigation action.

    Supports three action types:
    - expedite_shipping: Upgrade shipping mode (cost based on order value and distance)
    - alternate_supplier: Switch to alternate supplier (cost based on supplier cost multiplier)
    - alternate_route: Reroute shipment (cost based on distance and mode change)

    Args:
        order_id: Order identifier.
        action_type: Type of mitigation action ("expedite_shipping", "alternate_supplier", "alternate_route").
        supplier_id: Required for "alternate_supplier" action; the target supplier ID.

    Returns:
        Dictionary with cost_delta_usd, expected_delay_reduction_days, confidence, and details.

    Raises:
        ValueError: If action_type is invalid or required parameters missing.
    """
    log.info("Estimating mitigation cost: order_id=%s, action_type=%s, supplier_id=%s", order_id, action_type, supplier_id)

    # Get order details for context
    order_details = get_order_details(order_id)

    order_value = order_details.get("sales", 1000.0)
    order_details.get("quantity", 1)  # Available but not used in current implementation
    current_mode = order_details.get("shipping_mode", "Standard")
    region = order_details.get("region", "Unknown")

    # Base cost multipliers for different actions
    SHIPPING_UPGRADE_COST = {
        ("Standard", "Express"): 0.15,      # 15% of order value
        ("Standard", "Overnight"): 0.35,    # 35% of order value
        ("Express", "Overnight"): 0.25,     # 25% of order value
    }

    # Regional distance factors (affects shipping cost)
    REGION_DISTANCE_FACTOR = {
        "East Asia": 1.0,
        "Southeast Asia": 0.9,
        "Europe": 0.8,
        "North America": 0.6,
        "South Asia": 0.95,
    }

    distance_factor = REGION_DISTANCE_FACTOR.get(region, 1.0)

    # Threshold for considering a region as "long distance" for rerouting complexity
    LONG_DISTANCE_THRESHOLD = 0.9

    if action_type == "expedite_shipping":
        # Determine target mode (one level up)
        mode_hierarchy = ["Standard", "Express", "Overnight"]
        try:
            current_idx = mode_hierarchy.index(current_mode)
            target_idx = min(current_idx + 1, len(mode_hierarchy) - 1)
            target_mode = mode_hierarchy[target_idx]
        except ValueError:
            target_mode = "Express"

        cost_multiplier = SHIPPING_UPGRADE_COST.get((current_mode, target_mode), 0.20)
        cost_delta = order_value * cost_multiplier * distance_factor

        # Expected delay reduction: 2-5 days depending on upgrade
        delay_reduction = 3.0 if target_mode == "Express" else 5.0
        confidence = 0.85

        details = {
            "current_shipping_mode": current_mode,
            "target_shipping_mode": target_mode,
            "order_value_usd": order_value,
            "cost_multiplier": cost_multiplier,
            "distance_factor": distance_factor,
        }

    elif action_type == "alternate_supplier":
        if not supplier_id:
            raise ValueError("supplier_id is required for alternate_supplier action")

        # Get supplier details
        supplier = get_supplier_by_id(supplier_id)

        if not supplier:
            raise ValueError(f"Supplier {supplier_id} not found")

        # Cost based on supplier's unit cost multiplier vs baseline (1.0)
        cost_multiplier = supplier["unit_cost_multiplier"]
        baseline_cost = order_value
        new_cost = baseline_cost * cost_multiplier
        cost_delta = new_cost - baseline_cost

        # Delay reduction based on supplier's lead time vs typical (14 days)
        typical_lead_time = 14
        supplier_lead_time = supplier["avg_lead_time_days"]
        delay_reduction = max(0.0, typical_lead_time - supplier_lead_time)
        confidence = supplier["on_time_rate"] * supplier["capacity_score"]

        details = {
            "supplier_id": supplier_id,
            "supplier_name": supplier["supplier_name"],
            "supplier_region": supplier["region"],
            "supplier_category": supplier["category"],
            "supplier_on_time_rate": supplier["on_time_rate"],
            "supplier_avg_lead_time_days": supplier["avg_lead_time_days"],
            "supplier_cost_multiplier": supplier["unit_cost_multiplier"],
            "baseline_order_value_usd": baseline_cost,
            "estimated_new_cost_usd": new_cost,
        }

    elif action_type == "alternate_route":
        # Rerouting cost: typically 10-25% of order value depending on distance
        # and complexity
        route_complexity_factor = 1.2 if distance_factor > LONG_DISTANCE_THRESHOLD else 1.0
        cost_multiplier = 0.12 * route_complexity_factor
        cost_delta = order_value * cost_multiplier

        # Delay reduction: 3-7 days
        delay_reduction = 5.0 * distance_factor
        confidence = 0.75

        details = {
            "current_region": region,
            "cost_multiplier": cost_multiplier,
            "route_complexity_factor": route_complexity_factor,
            "order_value_usd": order_value,
        }

    else:
        raise ValueError(f"Unknown action_type: {action_type}. Supported: expedite_shipping, alternate_supplier, alternate_route")

    result = {
        "order_id": str(order_id),
        "action_type": action_type,
        "cost_delta_usd": round(cost_delta, 2),
        "expected_delay_reduction_days": round(delay_reduction, 1),
        "confidence": round(confidence, 2),
        "details": details,
        "estimated_at": datetime.now(UTC).isoformat(),
    }

    log.info("Mitigation cost estimate: %s", result)
    return result


# ============================================================================
# CLI Entrypoint
# ============================================================================

def list_tools() -> None:
    """List all registered MCP tools."""

    async def _list() -> None:
        tools = await mcp.list_tools()
        print("Registered MCP Tools:")
        print("=" * 60)
        for tool in tools:
            print(f"\n{tool.name}:")
            print(f"  Description: {tool.description or 'N/A'}")
            print(f"  Input Schema: {tool.input_schema}")

    asyncio.run(_list())


def main() -> int:
    """CLI entrypoint for the MCP server."""
    parser = argparse.ArgumentParser(description="Supply Chain Control Tower MCP Server")
    parser.add_argument(
        "--check",
        action="store_true",
        help="List registered tools and exit (for verification)",
    )
    parser.add_argument(
        "--build-suppliers",
        action="store_true",
        help="Build supplier reliability table and exit",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.build_suppliers:
        log.info("Building supplier reliability table...")
        df = build_supplier_table(force_regenerate=True)
        log.info("Built supplier table with %d suppliers", len(df))
        print(f"Built supplier table with {len(df)} suppliers at data/processed/suppliers.parquet")
        return 0

    if args.check:
        list_tools()
        return 0

    # Run the MCP server (stdio transport)
    log.info("Starting Supply Chain Control Tower MCP Server...")
    mcp.run()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
