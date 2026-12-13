"""Tests for dashboard helper functions."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

from dashboard.app import (
    compute_kpi_metrics,
    compute_value_at_risk,
    read_backtest_net_cost_avoided,
    sort_by_value_at_risk,
)


class TestComputeValueAtRisk:
    """Tests for compute_value_at_risk helper."""

    def test_compute_var_basic(self) -> None:
        """Test VaR = probability * order_value."""
        workflow = {
            "risk_probability": 0.8,
            "order_value_usd": 50000.0,
        }
        var = compute_value_at_risk(workflow)
        assert var == 40000.0

    def test_compute_var_zero_probability(self) -> None:
        """Test VaR is 0 when probability is 0."""
        workflow = {
            "risk_probability": 0.0,
            "order_value_usd": 50000.0,
        }
        var = compute_value_at_risk(workflow)
        assert var == 0.0

    def test_compute_var_zero_order_value(self) -> None:
        """Test VaR is 0 when order value is 0."""
        workflow = {
            "risk_probability": 0.8,
            "order_value_usd": 0.0,
        }
        var = compute_value_at_risk(workflow)
        assert var == 0.0

    def test_compute_var_missing_keys(self) -> None:
        """Test VaR handles missing keys gracefully."""
        workflow = {}
        var = compute_value_at_risk(workflow)
        assert var == 0.0

    def test_compute_var_from_nested_detail(self) -> None:
        """Test VaR reads order value from nested detail when not at top level."""
        workflow = {
            "risk_probability": 0.5,
            "detail": {
                "order_details": {
                    "sales": 20000.0,
                }
            },
        }
        var = compute_value_at_risk(workflow)
        assert var == 10000.0


class TestSortByValueAtRisk:
    """Tests for sort_by_value_at_risk helper."""

    def test_sort_descending(self) -> None:
        """Test workflows sorted by VaR descending."""
        workflows = [
            {"risk_probability": 0.3, "order_value_usd": 10000.0},  # VaR = 3000
            {"risk_probability": 0.8, "order_value_usd": 50000.0},  # VaR = 40000
            {"risk_probability": 0.5, "order_value_usd": 20000.0},  # VaR = 10000
        ]
        sorted_wf = sort_by_value_at_risk(workflows)
        vars_ = [compute_value_at_risk(w) for w in sorted_wf]
        assert vars_ == [40000.0, 10000.0, 3000.0]

    def test_sort_preserves_original(self) -> None:
        """Test original list is not modified."""
        workflows = [
            {"risk_probability": 0.3, "order_value_usd": 10000.0},
            {"risk_probability": 0.8, "order_value_usd": 50000.0},
        ]
        original_order = [w["risk_probability"] for w in workflows]
        sort_by_value_at_risk(workflows)
        assert [w["risk_probability"] for w in workflows] == original_order

    def test_sort_empty_list(self) -> None:
        """Test sorting empty list returns empty list."""
        assert sort_by_value_at_risk([]) == []


class TestReadBacktestNetCostAvoided:
    """Tests for read_backtest_net_cost_avoided helper."""

    def test_file_missing(self) -> None:
        """Test returns None and note when file missing."""
        with patch("dashboard.app.Path.exists", return_value=False):
            result = read_backtest_net_cost_avoided()
            assert result["value"] is None
            assert "Run the backtest" in result["note"]

    def test_valid_file(self) -> None:
        """Test reads net benefit from valid JSON."""
        mock_data = {
            "config": {
                "weekly_budget_usd": 50000.0,
                "penalty_rate_base": 0.1,
                "effectiveness_base": 1.0,
                "bootstrap_iterations": 1000,
            },
            "policies": {
                "full_system": {
                    "net_benefit_vs_no_action": {
                        "mean": 125000.0,
                        "ci_lower": 80000.0,
                        "ci_upper": 170000.0,
                    }
                }
            },
        }
        # Write to a temp file, close it, then patch Path to point to it
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(mock_data, f)
            temp_path = Path(f.name)

        try:
            with (
                patch("dashboard.app.Path", return_value=temp_path),
                patch("dashboard.app.Path.exists", return_value=True),
            ):
                result = read_backtest_net_cost_avoided()
            assert result["value"] == 125000.0
            assert "Net benefit vs no action" in result["note"]
            assert "$125,000.00" in result["note"]
            assert "50,000" in result["note"]  # weekly budget
            assert "10%" in result["note"]  # penalty rate
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_file_missing_net_benefit(self) -> None:
        """Test handles missing net_benefit data."""
        mock_data = {
            "config": {"weekly_budget_usd": 50000.0},
            "policies": {"full_system": {}},
        }
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(mock_data, f)
            temp_path = Path(f.name)

        try:
            with (
                patch("dashboard.app.Path", return_value=temp_path),
                patch("dashboard.app.Path.exists", return_value=True),
            ):
                result = read_backtest_net_cost_avoided()
            assert result["value"] is None
            assert "missing net benefit data" in result["note"]
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def test_invalid_json(self) -> None:
        """Test handles invalid JSON gracefully."""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            f.write("not valid json")
            temp_path = Path(f.name)

        try:
            with (
                patch("dashboard.app.Path", return_value=temp_path),
                patch("dashboard.app.Path.exists", return_value=True),
            ):
                result = read_backtest_net_cost_avoided()
            assert result["value"] is None
            assert "Failed to read backtest summary" in result["note"]
        finally:
            if temp_path.exists():
                temp_path.unlink()


class TestComputeKpiMetrics:
    """Tests for compute_kpi_metrics with backtest integration."""

    def test_kpi_includes_net_cost_avoided(self) -> None:
        """Test KPI metrics includes net_cost_avoided fields."""
        workflows = [
            {"status": "awaiting_approval", "risk_probability": 0.5, "order_value_usd": 10000.0},
            {"status": "completed", "total_cost_usd": 5000.0},
        ]
        with patch(
            "dashboard.app.read_backtest_net_cost_avoided",
            return_value={"value": 125000.0, "note": "Test note"},
        ):
            metrics = compute_kpi_metrics(workflows)
        assert metrics["total_workflows"] == 2
        assert metrics["pending_approvals"] == 1
        assert metrics["executed_plans"] == 1
        assert metrics["total_mitigation_cost_usd"] == 5000.0
        assert metrics["net_cost_avoided_usd"] == 125000.0
        assert metrics["net_cost_avoided_note"] == "Test note"

    def test_kpi_no_backtest(self) -> None:
        """Test KPI metrics when backtest not run."""
        workflows = [{"status": "awaiting_approval"}]
        with patch(
            "dashboard.app.read_backtest_net_cost_avoided",
            return_value={"value": None, "note": "Run the backtest"},
        ):
            metrics = compute_kpi_metrics(workflows)
        assert metrics["net_cost_avoided_usd"] is None
        assert "Run the backtest" in metrics["net_cost_avoided_note"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
