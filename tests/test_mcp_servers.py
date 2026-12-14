"""Tests for MCP servers module."""

from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from control_tower.mcp_servers.suppliers import (
    _generate_realistic_suppliers,
    _load_usaid_scms_data,
    build_supplier_table,
    query_alternate_suppliers,
)
from control_tower.mcp_servers.supply_chain_server import (
    estimate_mitigation_cost,
    get_alternate_suppliers,
    get_order_details,
    get_order_risk,
    list_tools,
    main,
    mcp,
    search_disruption_news,
)
from control_tower.schemas import NewsEvent, NewsEventSeverity, NewsEventType, RiskResult

# Skip markers for tests that depend on gitignored data files
TEST_PARQUET_PATH = Path("data/processed/test.parquet")
skip_if_no_test_parquet = pytest.mark.skipif(
    not TEST_PARQUET_PATH.exists(),
    reason="data/processed/test.parquet not found",
)

SUPPLIERS_PARQUET_PATH = Path("data/processed/suppliers.parquet")
skip_if_no_suppliers_parquet = pytest.mark.skipif(
    not SUPPLIERS_PARQUET_PATH.exists(),
    reason="data/processed/suppliers.parquet not found",
)


class TestSupplierGeneration:
    """Tests for supplier table generation."""

    def test_generate_realistic_suppliers_count(self) -> None:
        """Test that generator produces exactly 30 suppliers."""
        df = _generate_realistic_suppliers()
        assert len(df) == 30

    def test_generate_realistic_suppliers_columns(self) -> None:
        """Test that generated suppliers have all required columns."""
        df = _generate_realistic_suppliers()
        expected_columns = {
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
        }
        assert set(df.columns) == expected_columns

    def test_generate_realistic_suppliers_regions(self) -> None:
        """Test that all 5 regions are represented."""
        df = _generate_realistic_suppliers()
        regions = set(df["region"].unique())
        expected_regions = {"East Asia", "Southeast Asia", "Europe", "North America", "South Asia"}
        assert regions == expected_regions

    def test_generate_realistic_suppliers_deterministic(self) -> None:
        """Test that generation is deterministic (same seed = same output)."""
        df1 = _generate_realistic_suppliers()
        df2 = _generate_realistic_suppliers()
        pd.testing.assert_frame_equal(df1, df2)

    def test_generate_realistic_suppliers_value_ranges(self) -> None:
        """Test that generated values are within realistic ranges."""
        df = _generate_realistic_suppliers()
        assert (df["on_time_rate"] >= 0.70).all()
        assert (df["on_time_rate"] <= 0.99).all()
        assert (df["avg_lead_time_days"] >= 3).all()
        assert (df["avg_lead_time_days"] <= 60).all()
        assert (df["unit_cost_multiplier"] >= 0.70).all()
        assert (df["unit_cost_multiplier"] <= 2.0).all()
        assert (df["capacity_score"] >= 0.50).all()
        assert (df["capacity_score"] <= 0.99).all()

    def test_build_supplier_table_creates_parquet(self, tmp_path: Path) -> None:
        """Test that build_supplier_table creates parquet file."""
        # Mock the path to use temp directory and ensure USAID CSV is not found
        with (
            patch(
                "control_tower.mcp_servers.suppliers.SUPPLIERS_PARQUET_PATH",
                tmp_path / "suppliers.parquet",
            ),
            patch(
                "control_tower.mcp_servers.suppliers.USAID_CSV_PATH", tmp_path / "nonexistent.csv"
            ),
        ):
            df = build_supplier_table(force_regenerate=True)
            assert len(df) == 30
            assert (tmp_path / "suppliers.parquet").exists()

    def test_build_supplier_table_cached(self, tmp_path: Path) -> None:
        """Test that build_supplier_table uses cached parquet when available."""
        parquet_path = tmp_path / "suppliers.parquet"
        with (
            patch("control_tower.mcp_servers.suppliers.SUPPLIERS_PARQUET_PATH", parquet_path),
            patch(
                "control_tower.mcp_servers.suppliers.USAID_CSV_PATH", tmp_path / "nonexistent.csv"
            ),
        ):
            # First call creates the file
            df1 = build_supplier_table(force_regenerate=True)
            # Second call should use cache
            df2 = build_supplier_table(force_regenerate=False)
            pd.testing.assert_frame_equal(df1, df2)


class TestQueryAlternateSuppliers:
    """Tests for query_alternate_suppliers function."""

    @pytest.fixture
    def sample_suppliers(self) -> pd.DataFrame:
        """Create a sample supplier DataFrame for testing."""
        return _generate_realistic_suppliers()

    def test_query_by_region(self, sample_suppliers: pd.DataFrame) -> None:
        """Test querying suppliers by region."""
        results = query_alternate_suppliers("East Asia", supplier_df=sample_suppliers, limit=5)
        assert len(results) == 5
        assert all(r["region"] == "East Asia" for r in results)

    def test_query_by_region_and_category(self, sample_suppliers: pd.DataFrame) -> None:
        """Test querying suppliers by region and category."""
        results = query_alternate_suppliers(
            "Europe", category="Sensors", supplier_df=sample_suppliers, limit=3
        )
        assert len(results) <= 3
        assert all(r["region"] == "Europe" for r in results)
        assert all(r["category"] == "Sensors" for r in results)

    def test_query_ranking_order(self, sample_suppliers: pd.DataFrame) -> None:
        """Test that results are ranked by composite score descending."""
        results = query_alternate_suppliers("North America", supplier_df=sample_suppliers, limit=5)
        scores = [r["composite_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_query_limit_respected(self, sample_suppliers: pd.DataFrame) -> None:
        """Test that limit parameter is respected."""
        results = query_alternate_suppliers("South Asia", supplier_df=sample_suppliers, limit=2)
        assert len(results) == 2

    def test_query_empty_region(self, sample_suppliers: pd.DataFrame) -> None:
        """Test querying non-existent region returns empty list."""
        results = query_alternate_suppliers("Antarctica", supplier_df=sample_suppliers, limit=5)
        assert results == []

    def test_query_empty_category(self, sample_suppliers: pd.DataFrame) -> None:
        """Test querying non-existent category returns empty list."""
        results = query_alternate_suppliers(
            "East Asia", category="NonExistent", supplier_df=sample_suppliers, limit=5
        )
        assert results == []

    def test_query_result_structure(self, sample_suppliers: pd.DataFrame) -> None:
        """Test that result dictionaries have all expected fields."""
        results = query_alternate_suppliers("Europe", supplier_df=sample_suppliers, limit=1)
        assert len(results) == 1
        result = results[0]
        expected_keys = {
            "supplier_id",
            "supplier_name",
            "region",
            "country",
            "category",
            "on_time_rate",
            "avg_lead_time_days",
            "unit_cost_multiplier",
            "capacity_score",
            "composite_score",
        }
        assert set(result.keys()) == expected_keys


class TestMCPToolsRegistration:
    """Tests for MCP tool registration."""

    def test_mcp_server_exists(self) -> None:
        """Test that MCP server is instantiated."""
        assert mcp is not None
        assert mcp.name == "Supply Chain Control Tower"

    def test_all_five_tools_registered(self) -> None:
        """Test that all 5 tools are registered."""

        async def _check():
            tools = await mcp.list_tools()
            tool_names = {tool.name for tool in tools}
            expected_tools = {
                "get_order_details",
                "get_order_risk",
                "search_disruption_news",
                "get_alternate_suppliers",
                "estimate_mitigation_cost",
            }
            assert tool_names == expected_tools

        asyncio.run(_check())

    def test_tool_descriptions_present(self) -> None:
        """Test that all tools have descriptions."""

        async def _check():
            tools = await mcp.list_tools()
            for tool in tools:
                assert tool.description is not None
                assert len(tool.description) > 0

        asyncio.run(_check())

    def test_list_tools_outputs(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Test that list_tools prints tool information."""
        list_tools()
        captured = capsys.readouterr()
        assert "Registered MCP Tools" in captured.out
        for tool_name in [
            "get_order_details",
            "get_order_risk",
            "search_disruption_news",
            "get_alternate_suppliers",
            "estimate_mitigation_cost",
        ]:
            assert tool_name in captured.out


class TestGetOrderDetails:
    """Tests for get_order_details tool."""

    @skip_if_no_test_parquet
    @patch("control_tower.mcp_servers.supply_chain_server.pd.read_parquet")
    def test_get_order_details_from_processed(self, mock_read_parquet: MagicMock) -> None:
        """Test getting order details from processed parquet."""
        # Mock processed data
        mock_df = pd.DataFrame(
            {
                "order_region": ["North America"],
                "order_country": ["USA"],
                "category": ["Electronics"],
                "shipping_mode": ["Express"],
                "scheduled_shipping_days": [5],
                "quantity": [100],
                "sales": [5000.0],
                "order_datetime": pd.date_range("2020-01-01", periods=1),
                "late_delivery_risk": [0],
            }
        )
        mock_read_parquet.return_value = mock_df

        result = get_order_details(0)

        assert result["order_id"] == "0"
        assert result["region"] == "North America"
        assert result["country"] == "USA"
        assert result["category"] == "Electronics"
        assert result["shipping_mode"] == "Express"
        assert result["scheduled_shipping_days"] == 5
        assert result["quantity"] == 100
        assert result["sales"] == 5000.0

    @patch("pathlib.Path.exists")
    @patch("control_tower.mcp_servers.supply_chain_server.pd.read_parquet")
    @patch("control_tower.mcp_servers.supply_chain_server.pd.read_csv")
    def test_get_order_details_from_raw_fallback(
        self, mock_read_csv: MagicMock, mock_read_parquet: MagicMock, mock_exists: MagicMock
    ) -> None:
        """Test fallback to raw CSV when processed data not found."""
        # Make processed paths not exist, raw path exists
        # Path.exists is called 4 times: 3 processed paths + 1 raw path
        mock_exists.side_effect = [False, False, False, True]

        # Mock raw data
        mock_raw_df = pd.DataFrame(
            {
                "Order Region": ["Europe"],
                "Order Country": ["Germany"],
                "Category Name": ["Semiconductors"],
                "Shipping Mode": ["Standard"],
                "Days for shipment (scheduled)": [10],
                "Order Item Quantity": [50],
                "Sales": [2500.0],
            }
        )
        mock_read_csv.return_value = mock_raw_df

        result = get_order_details(0)

        assert result["region"] == "Europe"
        assert result["country"] == "Germany"
        assert result["category"] == "Semiconductors"
        # Should not have called read_parquet since processed paths don't exist
        mock_read_parquet.assert_not_called()
        mock_read_csv.assert_called_once()

    @patch("control_tower.mcp_servers.supply_chain_server.pd.read_parquet")
    @patch("control_tower.mcp_servers.supply_chain_server.pd.read_csv")
    def test_get_order_details_not_found(
        self, mock_read_csv: MagicMock, mock_read_parquet: MagicMock
    ) -> None:
        """Test error when order not found in any data source."""
        mock_df = pd.DataFrame({"order_region": ["Test"]})  # Only 1 row
        mock_read_parquet.return_value = mock_df
        # Raw CSV also doesn't have the order
        mock_read_csv.return_value = pd.DataFrame({"Order Region": ["Test"]})

        with pytest.raises(ValueError, match="not found"):
            get_order_details(999)


class TestGetOrderRisk:
    """Tests for get_order_risk tool."""

    @patch("control_tower.mcp_servers.supply_chain_server.predict_risk")
    def test_get_order_risk_returns_risk_result(self, mock_predict_risk: MagicMock) -> None:
        """Test that get_order_risk returns serialized RiskResult."""
        mock_result = RiskResult(
            order_id=123,
            probability=0.75,
            anomaly_score=-0.1,
            top_3_shap_reasons=["Feature A increases risk", "Feature B decreases risk"],
        )
        mock_predict_risk.return_value = mock_result

        result = get_order_risk(123)

        assert result["order_id"] == 123
        assert result["probability"] == 0.75
        assert result["anomaly_score"] == -0.1
        assert len(result["top_3_shap_reasons"]) == 2
        assert "predicted_at" in result


class TestSearchDisruptionNews:
    """Tests for search_disruption_news tool."""

    @patch("control_tower.mcp_servers.supply_chain_server.search_news")
    def test_search_disruption_news_returns_events(self, mock_search_news: MagicMock) -> None:
        """Test that search_disruption_news returns serialized NewsEvents."""
        mock_events = [
            NewsEvent(
                title="Port Congestion in Shanghai",
                summary="Severe delays at Yangshan port",
                event_type=NewsEventType.PORT_CONGESTION,
                severity=NewsEventSeverity.HIGH,
                affected_countries=["China"],
                affected_regions=["East Asia"],
                affected_ports=["Shanghai", "Yangshan"],
                published_at=pd.Timestamp("2024-01-15"),
                source_url="https://example.com/news1",
                source_name="Supply Chain News",
                relevance_score=0.92,
            ),
        ]
        mock_search_news.return_value = mock_events

        results = search_disruption_news("port congestion", region="East Asia", k=3)

        assert len(results) == 1
        assert results[0]["title"] == "Port Congestion in Shanghai"
        assert results[0]["event_type"] == "port_congestion"
        assert results[0]["severity"] == "high"
        assert results[0]["relevance_score"] == 0.92
        assert results[0]["affected_regions"] == ["East Asia"]


class TestGetAlternateSuppliers:
    """Tests for get_alternate_suppliers tool."""

    @patch("control_tower.mcp_servers.supply_chain_server.build_supplier_table")
    @patch("control_tower.mcp_servers.supply_chain_server.query_alternate_suppliers")
    def test_get_alternate_suppliers_calls_underlying(
        self,
        mock_query: MagicMock,
        mock_build: MagicMock,
    ) -> None:
        """Test that get_alternate_suppliers calls underlying functions."""
        mock_df = _generate_realistic_suppliers()
        mock_build.return_value = mock_df
        mock_query.return_value = [
            {
                "supplier_id": "SUP-EAS-001",
                "supplier_name": "Test Supplier",
                "composite_score": 0.95,
            }
        ]

        results = get_alternate_suppliers("East Asia", category="Semiconductors", limit=3)

        mock_build.assert_called_once()
        # query_alternate_suppliers is called with keyword arguments (supplier_df is optional)
        mock_query.assert_called_once_with(region="East Asia", category="Semiconductors", limit=3)
        assert len(results) == 1


class TestEstimateMitigationCost:
    """Tests for estimate_mitigation_cost tool."""

    @skip_if_no_suppliers_parquet
    @patch("control_tower.mcp_servers.supply_chain_server.get_order_details")
    def test_estimate_expedite_shipping(self, mock_get_order: MagicMock) -> None:
        """Test expedite_shipping cost estimation."""
        mock_get_order.return_value = {
            "order_id": "123",
            "sales": 10000.0,
            "quantity": 100,
            "shipping_mode": "Standard",
            "region": "East Asia",
        }

        result = estimate_mitigation_cost("123", "expedite_shipping")

        assert result["action_type"] == "expedite_shipping"
        assert result["cost_delta_usd"] > 0
        assert result["expected_delay_reduction_days"] > 0
        assert 0 < result["confidence"] <= 1.0
        assert result["details"]["current_shipping_mode"] == "Standard"
        assert result["details"]["target_shipping_mode"] == "Express"

    @skip_if_no_suppliers_parquet
    @patch("control_tower.mcp_servers.supply_chain_server.get_order_details")
    @patch("control_tower.mcp_servers.supply_chain_server.get_supplier_by_id")
    def test_estimate_alternate_supplier(
        self, mock_get_supplier: MagicMock, mock_get_order: MagicMock
    ) -> None:
        """Test alternate_supplier cost estimation using centralized assumptions."""
        mock_get_order.return_value = {
            "order_id": "123",
            "sales": 10000.0,
            "quantity": 100,
            "shipping_mode": "Standard",
            "region": "East Asia",
        }
        # Use on_time_rate better than pool average (~0.966) to get positive delay reduction
        mock_get_supplier.return_value = {
            "supplier_id": "SUP-EAS-001",
            "supplier_name": "Taiwan Semi Co",
            "region": "East Asia",
            "category": "Semiconductors",
            "on_time_rate": 0.98,  # Better than pool average
            "avg_lead_time_days": 7,
            "unit_cost_multiplier": 1.1,
            "capacity_score": 0.9,
        }

        result = estimate_mitigation_cost("123", "alternate_supplier", supplier_id="SUP-EAS-001")

        assert result["action_type"] == "alternate_supplier"
        # New cost model: fixed_fee (1000) + max(0, unit_cost_multiplier - 1) * order_value
        # unit_cost_multiplier=1.1 -> variable_rate=0.1 -> cost=1000 + 0.1*10000 = 2000
        assert result["cost_delta_usd"] == 2000.0
        # Delay reduction based on relative improvement vs pool late rate
        # vendor late_rate = 0.02, pool late_rate ~0.034 -> improvement > 0
        assert result["expected_delay_reduction_days"] > 0
        assert result["details"]["supplier_id"] == "SUP-EAS-001"
        assert result["details"]["fixed_fee_usd"] == 1000.0
        assert abs(result["details"]["variable_rate"] - 0.1) < 1e-10  # max(0, 1.1 - 1)
        assert "supplier_on_time_rate" in result["details"]
        assert "supplier_cost_multiplier" in result["details"]

    @skip_if_no_suppliers_parquet
    @patch("control_tower.mcp_servers.supply_chain_server.get_order_details")
    def test_estimate_alternate_route(self, mock_get_order: MagicMock) -> None:
        """Test alternate_route cost estimation."""
        mock_get_order.return_value = {
            "order_id": "123",
            "sales": 10000.0,
            "quantity": 100,
            "shipping_mode": "Standard",
            "region": "Europe",
        }

        result = estimate_mitigation_cost("123", "alternate_route")

        assert result["action_type"] == "alternate_route"
        assert result["cost_delta_usd"] > 0
        assert result["expected_delay_reduction_days"] > 0
        assert result["details"]["current_region"] == "Europe"

    @patch("control_tower.mcp_servers.supply_chain_server.get_order_details")
    def test_estimate_invalid_action_type(self, mock_get_order: MagicMock) -> None:
        """Test error for invalid action type."""
        mock_get_order.return_value = {"sales": 1000.0, "region": "East Asia"}

        with pytest.raises(ValueError, match="Unknown action_type"):
            estimate_mitigation_cost("123", "invalid_action")

    @skip_if_no_suppliers_parquet
    @patch("control_tower.mcp_servers.supply_chain_server.get_order_details")
    def test_estimate_alternate_supplier_optional_id(self, mock_get_order: MagicMock) -> None:
        """Test alternate_supplier works without supplier_id (now optional)."""
        mock_get_order.return_value = {
            "order_id": "123",
            "sales": 10000.0,
            "quantity": 100,
            "shipping_mode": "Standard",
            "region": "East Asia",
        }

        # Should work without supplier_id - uses best SCMS supplier
        result = estimate_mitigation_cost("123", "alternate_supplier")

        assert result["action_type"] == "alternate_supplier"
        assert result["cost_delta_usd"] >= 1000.0  # At least fixed fee
        assert result["expected_delay_reduction_days"] > 0
        # Supplier details should be included even when no supplier_id provided (uses best SCMS)
        assert "supplier_id" in result["details"]
        assert result["details"]["supplier_id"].startswith("SUP-SCMS")


class TestCLIEntrypoint:
    """Tests for CLI entrypoint."""

    @patch("control_tower.mcp_servers.supply_chain_server.build_supplier_table")
    @patch(
        "control_tower.mcp_servers.suppliers.USAID_CSV_PATH",
        new_callable=lambda: Path("nonexistent.csv"),
    )
    def test_cli_build_suppliers(
        self, _mock_usaid_path: MagicMock, mock_build: MagicMock, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """Test --build-suppliers flag."""
        mock_build.return_value = _generate_realistic_suppliers()

        with patch("sys.argv", ["supply_chain_server.py", "--build-suppliers"]):
            exit_code = main()

        assert exit_code == 0
        mock_build.assert_called_once_with(force_regenerate=True)
        captured = capsys.readouterr()
        assert "Built supplier table with 30 suppliers" in captured.out

    @patch("control_tower.mcp_servers.supply_chain_server.list_tools")
    def test_cli_check_flag(self, mock_list_tools: MagicMock) -> None:
        """Test --check flag."""

        with patch("sys.argv", ["supply_chain_server.py", "--check"]):
            exit_code = main()

        assert exit_code == 0
        mock_list_tools.assert_called_once()


class TestUSAIDSCMSLoading:
    """Tests for USAID SCMS CSV loading and aggregation."""

    def test_load_usaid_scms_aggregates_correctly(self, tmp_path: Path) -> None:
        """Test that _load_usaid_scms_data correctly aggregates vendor metrics from raw CSV.

        Uses a synthetic fixture with lowercase USAID SCMS column headers including
        dirty values like "Date Not Captured" and "Freight Included in Commodity Cost".
        """
        # Create synthetic CSV with exact lowercase column names and dirty data
        csv_content = """vendor,country,product group,sub classification,scheduled delivery date,delivered to client date,po sent to vendor date,unit price,line item quantity
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-01-15,2023-01-10,2023-01-01,10.5,100
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-02-15,2023-02-20,2023-02-01,11.0,200
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-03-15,2023-03-14,2023-03-01,10.0,150
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-04-15,2023-04-10,2023-04-01,10.5,120
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-05-15,2023-05-16,2023-05-01,9.5,180
Vendor A,Kenya,Pharmaceuticals,ARVs,2023-06-15,2023-06-10,2023-06-01,10.0,160
Vendor B,India,Lab Supplies,Test Kits,2023-01-20,2023-01-25,2023-01-05,5.0,50
Vendor B,India,Lab Supplies,Test Kits,2023-02-20,2023-02-18,2023-02-05,5.5,60
Vendor B,India,Lab Supplies,Test Kits,2023-03-20,2023-03-22,2023-03-05,4.5,55
Vendor B,India,Lab Supplies,Test Kits,2023-04-20,2023-04-19,2023-04-05,5.0,65
Vendor B,India,Lab Supplies,Test Kits,2023-05-20,2023-05-21,2023-05-05,5.5,70
Vendor B,India,Lab Supplies,Test Kits,2023-06-20,2023-06-18,2023-06-05,5.0,75
Vendor C,Nigeria,Pharmaceuticals,ARVs,Date Not Captured,2023-01-12,Pre-PQ Process,Freight Included in Commodity Cost,200
Vendor C,Nigeria,Pharmaceuticals,ARVs,2023-02-10,2023-02-08,N/A - From RDC,12.0,180
Vendor C,Nigeria,Pharmaceuticals,ARVs,2023-03-10,2023-03-15,2023-03-01,11.5,220
Vendor C,Nigeria,Pharmaceuticals,ARVs,2023-04-10,2023-04-09,2023-04-01,12.5,210
Vendor C,Nigeria,Pharmaceuticals,ARVs,2023-05-10,2023-05-11,2023-05-01,11.0,190
Vendor C,Nigeria,Pharmaceuticals,ARVs,2023-06-10,2023-06-08,2023-06-01,12.0,200
"""
        csv_path = tmp_path / "test_scms.csv"
        csv_path.write_text(csv_content)

        # Patch USAID_CSV_PATH to our test fixture
        with patch("control_tower.mcp_servers.suppliers.USAID_CSV_PATH", csv_path):
            result = _load_usaid_scms_data()

        # Should have 3 vendors (A, B, C each with >=5 shipments)
        assert result is not None
        assert len(result) == 3
        assert set(result["supplier_name"].tolist()) == {"Vendor A", "Vendor B", "Vendor C"}

        # Check schema matches expected output
        expected_cols = {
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
        }
        assert set(result.columns) == expected_cols

        # Check deterministic supplier IDs
        assert result["supplier_id"].tolist() == ["SUP-SCMS-001", "SUP-SCMS-002", "SUP-SCMS-003"]

        # Check regions mapped correctly
        vendor_a = result[result["supplier_name"] == "Vendor A"].iloc[0]
        assert vendor_a["region"] == "Sub-Saharan Africa"
        assert vendor_a["country"] == "Kenya"

        vendor_b = result[result["supplier_name"] == "Vendor B"].iloc[0]
        assert vendor_b["region"] == "South Asia"
        assert vendor_b["country"] == "India"

        vendor_c = result[result["supplier_name"] == "Vendor C"].iloc[0]
        assert vendor_c["region"] == "Sub-Saharan Africa"
        assert vendor_c["country"] == "Nigeria"

        # Check categories (most frequent product group)
        assert vendor_a["category"] == "Pharmaceuticals"
        assert vendor_b["category"] == "Lab Supplies"
        assert vendor_c["category"] == "Pharmaceuticals"

        # Check no NaN values
        assert not result.isna().any().any()

        # Check value ranges
        assert (result["on_time_rate"] >= 0.0).all() and (result["on_time_rate"] <= 1.0).all()
        assert (result["avg_lead_time_days"] >= 1).all()
        assert (result["unit_cost_multiplier"] >= 0.5).all() and (
            result["unit_cost_multiplier"] <= 2.5
        ).all()
        assert (result["capacity_score"] >= 0.50).all() and (result["capacity_score"] <= 0.99).all()

        # Vendor A: 4/6 on-time (delivered <= scheduled) = 0.666...
        # Vendor B: 3/6 on-time = 0.5
        # Vendor C: 3/5 valid pairs on-time (one row has Date Not Captured) = 0.6
        vendor_a_ot = vendor_a["on_time_rate"]
        vendor_b_ot = vendor_b["on_time_rate"]
        vendor_c_ot = vendor_c["on_time_rate"]
        assert abs(vendor_a_ot - 4 / 6) < 0.01
        assert abs(vendor_b_ot - 3 / 6) < 0.01
        assert abs(vendor_c_ot - 3 / 5) < 0.01

        # Lead times should be positive integers
        assert isinstance(vendor_a["avg_lead_time_days"], (int, np.integer))
        assert isinstance(vendor_b["avg_lead_time_days"], (int, np.integer))
        assert isinstance(vendor_c["avg_lead_time_days"], (int, np.integer))

    def test_load_usaid_scms_handles_few_vendors(self, tmp_path: Path) -> None:
        """Test that vendors with <5 shipments are kept when total unique vendors <5."""
        # Only 2 vendors, each with 3 shipments (<5)
        csv_content = """vendor,country,product group,sub classification,scheduled delivery date,delivered to client date,po sent to vendor date,unit price,line item quantity
Vendor X,China,Electronics,Components,2023-01-15,2023-01-10,2023-01-01,10.0,100
Vendor X,China,Electronics,Components,2023-02-15,2023-02-20,2023-02-01,11.0,200
Vendor X,China,Electronics,Components,2023-03-15,2023-03-14,2023-03-01,10.5,150
Vendor Y,Germany,Electronics,Components,2023-01-20,2023-01-25,2023-01-05,20.0,50
Vendor Y,Germany,Electronics,Components,2023-02-20,2023-02-18,2023-02-05,21.0,60
Vendor Y,Germany,Electronics,Components,2023-03-20,2023-03-22,2023-03-05,19.5,55
"""
        csv_path = tmp_path / "test_scms_few.csv"
        csv_path.write_text(csv_content)

        with patch("control_tower.mcp_servers.suppliers.USAID_CSV_PATH", csv_path):
            result = _load_usaid_scms_data()

        # Should keep both vendors since total unique vendors (2) < 5
        assert result is not None
        assert len(result) == 2
        assert set(result["supplier_name"].tolist()) == {"Vendor X", "Vendor Y"}

    def test_load_usaid_scms_filters_low_shipment_vendors(self, tmp_path: Path) -> None:
        """Test that vendors with <5 shipments are filtered out when >=5 unique vendors exist."""
        # 5 vendors with 6 shipments each, 1 vendor with 3 shipments
        rows = []
        for i in range(5):
            vendor = f"Vendor{i}"
            for _j in range(6):
                rows.append(f"{vendor},Kenya,Pharma,ARVs,2023-01-15,2023-01-10,2023-01-01,10.0,100")
        # Low shipment vendor
        for _j in range(3):
            rows.append("SmallVendor,Kenya,Pharma,ARVs,2023-01-15,2023-01-10,2023-01-01,10.0,100")
        csv_content = (
            "vendor,country,product group,sub classification,scheduled delivery date,delivered to client date,po sent to vendor date,unit price,line item quantity\n"
            + "\n".join(rows)
        )

        csv_path = tmp_path / "test_scms_filter.csv"
        csv_path.write_text(csv_content)

        with patch("control_tower.mcp_servers.suppliers.USAID_CSV_PATH", csv_path):
            result = _load_usaid_scms_data()

        # Should have 5 vendors (SmallVendor filtered out)
        assert result is not None
        assert len(result) == 5
        assert "SmallVendor" not in result["supplier_name"].values

    def test_load_usaid_scms_missing_csv_returns_none(self, tmp_path: Path) -> None:
        """Test that missing CSV returns None without error."""
        nonexistent = tmp_path / "does_not_exist.csv"
        with patch("control_tower.mcp_servers.suppliers.USAID_CSV_PATH", nonexistent):
            result = _load_usaid_scms_data()
        assert result is None

    def test_load_usaid_scms_null_vendor_filtered(self, tmp_path: Path) -> None:
        """Test that rows with null/empty vendor are filtered out."""
        csv_content = """vendor,country,product group,sub classification,scheduled delivery date,delivered to client date,po sent to vendor date,unit price,line item quantity
Vendor A,Kenya,Pharma,ARVs,2023-01-15,2023-01-10,2023-01-01,10.0,100
,Kenya,Pharma,ARVs,2023-02-15,2023-02-10,2023-02-01,11.0,200
Vendor A,Kenya,Pharma,ARVs,2023-03-15,2023-03-10,2023-03-01,10.5,150
Vendor A,Kenya,Pharma,ARVs,2023-04-15,2023-04-10,2023-04-01,10.0,120
Vendor A,Kenya,Pharma,ARVs,2023-05-15,2023-05-10,2023-05-01,9.5,180
Vendor A,Kenya,Pharma,ARVs,2023-06-15,2023-06-10,2023-06-01,10.0,160
"""
        csv_path = tmp_path / "test_scms_null.csv"
        csv_path.write_text(csv_content)

        with patch("control_tower.mcp_servers.suppliers.USAID_CSV_PATH", csv_path):
            result = _load_usaid_scms_data()

        # Should only have Vendor A (null vendor row filtered out)
        assert result is not None
        assert len(result) == 1
        assert result["supplier_name"].iloc[0] == "Vendor A"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
