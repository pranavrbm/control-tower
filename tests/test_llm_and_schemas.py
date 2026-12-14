"""Tests for core/llm.py and schemas."""

from __future__ import annotations

import tempfile
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest
from pydantic import ValidationError

from control_tower.core.llm import (
    FakeLLM,
    GeminiClient,
    GroqClient,
    LLMCache,
    LLMProviderError,
    LLMRateLimitError,
    LLMValidationError,
    complete_json,
    get_llm_client,
)
from control_tower.schemas import (
    AgentTrace,
    ApprovalDecision,
    MitigationActionType,
    MitigationOption,
    NewsEvent,
    NewsEventSeverity,
    NewsEventType,
    Order,
    Plan,
    RiskResult,
)


class TestSchemas:
    """Tests for all schema models."""

    def test_order_creation(self) -> None:
        """Test Order model creation and validation."""
        order = Order(
            order_id="ORD-001",
            customer_id="CUST-001",
            product_id="PROD-001",
            quantity=100,
            scheduled_ship_date=datetime(2024, 1, 15, tzinfo=UTC),
            promised_delivery_date=datetime(2024, 1, 25, tzinfo=UTC),
            shipping_mode="Express",
            origin_country="China",
            destination_country="USA",
            order_value_usd=5000.0,
        )
        assert order.order_id == "ORD-001"
        assert order.quantity == 100
        assert order.order_value_usd == 5000.0

    def test_order_validation_quantity_positive(self) -> None:
        """Test Order validates quantity > 0."""
        with pytest.raises(ValidationError):
            Order(
                order_id="ORD-001",
                customer_id="CUST-001",
                product_id="PROD-001",
                quantity=0,  # Invalid
                scheduled_ship_date=datetime(2024, 1, 15, tzinfo=UTC),
                promised_delivery_date=datetime(2024, 1, 25, tzinfo=UTC),
                shipping_mode="Express",
                origin_country="China",
                destination_country="USA",
                order_value_usd=5000.0,
            )

    def test_order_validation_value_non_negative(self) -> None:
        """Test Order validates order_value_usd >= 0."""
        with pytest.raises(ValidationError):
            Order(
                order_id="ORD-001",
                customer_id="CUST-001",
                product_id="PROD-001",
                quantity=100,
                scheduled_ship_date=datetime(2024, 1, 15, tzinfo=UTC),
                promised_delivery_date=datetime(2024, 1, 25, tzinfo=UTC),
                shipping_mode="Express",
                origin_country="China",
                destination_country="USA",
                order_value_usd=-100.0,  # Invalid
            )

    def test_risk_result_creation(self) -> None:
        """Test RiskResult model creation and validation."""
        risk = RiskResult(
            order_id="ORD-001",
            probability=0.75,
            anomaly_score=-0.5,
            top_3_shap_reasons=[
                "feature1 increases risk (SHAP: 0.15)",
                "feature2 decreases risk (SHAP: -0.10)",
                "feature3 increases risk (SHAP: 0.08)",
            ],
        )
        assert risk.order_id == "ORD-001"
        assert risk.probability == 0.75
        assert risk.anomaly_score == -0.5
        assert len(risk.top_3_shap_reasons) == 3

    def test_risk_result_probability_bounds(self) -> None:
        """Test RiskResult validates probability bounds."""
        with pytest.raises(ValidationError):
            RiskResult(
                order_id="ORD-001",
                probability=1.5,  # Invalid > 1
                anomaly_score=-0.5,
                top_3_shap_reasons=["reason"],
            )
        with pytest.raises(ValidationError):
            RiskResult(
                order_id="ORD-001",
                probability=-0.1,  # Invalid < 0
                anomaly_score=-0.5,
                top_3_shap_reasons=["reason"],
            )

    def test_risk_result_min_max_reasons(self) -> None:
        """Test RiskResult validates top_3_shap_reasons length."""
        with pytest.raises(ValidationError):
            RiskResult(
                order_id="ORD-001",
                probability=0.5,
                anomaly_score=-0.5,
                top_3_shap_reasons=[],  # Invalid: min_length=1
            )
        with pytest.raises(ValidationError):
            RiskResult(
                order_id="ORD-001",
                probability=0.5,
                anomaly_score=-0.5,
                top_3_shap_reasons=["r1", "r2", "r3", "r4"],  # Invalid: max_length=3
            )

    def test_news_event_creation(self) -> None:
        """Test NewsEvent model creation."""
        event = NewsEvent(
            title="Port Congestion in Shanghai",
            summary="Severe congestion at Shanghai port delaying shipments by 2 weeks.",
            event_type=NewsEventType.PORT_CONGESTION,
            severity=NewsEventSeverity.HIGH,
            affected_countries=["China"],
            affected_regions=["East China"],
            affected_ports=["Shanghai"],
            published_at=datetime(2024, 1, 15, tzinfo=UTC),
            source_url="https://example.com/news/1",
            source_name="Shipping News",
            relevance_score=0.9,
        )
        assert event.title == "Port Congestion in Shanghai"
        assert event.event_type == NewsEventType.PORT_CONGESTION
        assert event.severity == NewsEventSeverity.HIGH
        assert event.relevance_score == 0.9

    def test_news_event_relevance_bounds(self) -> None:
        """Test NewsEvent validates relevance_score bounds."""
        with pytest.raises(ValidationError):
            NewsEvent(
                title="Test",
                summary="Test",
                event_type=NewsEventType.OTHER,
                severity=NewsEventSeverity.LOW,
                published_at=datetime.now(UTC),
                relevance_score=1.5,  # Invalid > 1
            )

    def test_mitigation_option_creation(self) -> None:
        """Test MitigationOption model creation."""
        option = MitigationOption(
            action_type=MitigationActionType.ALTERNATE_SUPPLIER,
            description="Switch to supplier in Vietnam",
            estimated_cost_usd=15000.0,
            estimated_delay_reduction_days=7.0,
            confidence=0.85,
            affected_orders=["ORD-001", "ORD-002"],
            required_approvals=["Procurement Manager"],
            implementation_lead_time_days=3.0,
            valid_until=datetime(2024, 12, 31, tzinfo=UTC),
        )
        assert option.action_type == MitigationActionType.ALTERNATE_SUPPLIER
        assert option.estimated_cost_usd == 15000.0
        assert option.confidence == 0.85

    def test_mitigation_option_validation(self) -> None:
        """Test MitigationOption validates bounds."""
        with pytest.raises(ValidationError):
            MitigationOption(
                action_type=MitigationActionType.EXPEDITE_SHIPPING,
                description="Test",
                estimated_cost_usd=-100.0,  # Invalid
                estimated_delay_reduction_days=5.0,
                confidence=0.8,
            )
        with pytest.raises(ValidationError):
            MitigationOption(
                action_type=MitigationActionType.EXPEDITE_SHIPPING,
                description="Test",
                estimated_cost_usd=1000.0,
                estimated_delay_reduction_days=-1.0,  # Invalid
                confidence=0.8,
            )
        with pytest.raises(ValidationError):
            MitigationOption(
                action_type=MitigationActionType.EXPEDITE_SHIPPING,
                description="Test",
                estimated_cost_usd=1000.0,
                estimated_delay_reduction_days=5.0,
                confidence=1.5,  # Invalid > 1
            )

    def test_plan_creation(self) -> None:
        """Test Plan model creation."""
        option = MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description="Expedite via air freight",
            estimated_cost_usd=25000.0,
            estimated_delay_reduction_days=10.0,
            confidence=0.9,
        )
        plan = Plan(
            order_ids=["ORD-001", "ORD-002"],
            risk_score=0.8,
            options=[option],
            recommended_option_id=option.action_id,
            total_estimated_cost_usd=25000.0,
            total_estimated_delay_reduction_days=10.0,
            notes="Urgent expedite needed",
        )
        assert plan.order_ids == ["ORD-001", "ORD-002"]
        assert plan.risk_score == 0.8
        assert len(plan.options) == 1
        assert plan.recommended_option_id == option.action_id

    def test_plan_validation(self) -> None:
        """Test Plan validates bounds."""
        option = MitigationOption(
            action_type=MitigationActionType.EXPEDITE_SHIPPING,
            description="Test",
            estimated_cost_usd=1000.0,
            estimated_delay_reduction_days=5.0,
            confidence=0.8,
        )
        with pytest.raises(ValidationError):
            Plan(
                order_ids=["ORD-001"],
                risk_score=1.5,  # Invalid > 1
                options=[option],
            )
        with pytest.raises(ValidationError):
            Plan(
                order_ids=[],  # Invalid: min_length=1
                risk_score=0.5,
                options=[option],
            )

    def test_approval_decision_creation(self) -> None:
        """Test ApprovalDecision model creation."""
        plan_id = UUID("12345678-1234-5678-1234-567812345678")
        option_id = UUID("87654321-4321-8765-4321-876543218765")
        decision = ApprovalDecision(
            plan_id=plan_id,
            decision="approve",
            decided_by="VP Supply Chain",
            comments="Approved based on cost-benefit analysis",
            selected_option_id=option_id,
        )
        assert decision.plan_id == plan_id
        assert decision.decision == "approve"
        assert decision.decided_by == "VP Supply Chain"
        assert decision.selected_option_id == option_id

    def test_approval_decision_literal_validation(self) -> None:
        """Test ApprovalDecision validates decision literal."""
        plan_id = UUID("12345678-1234-5678-1234-567812345678")
        with pytest.raises(ValidationError):
            ApprovalDecision(
                plan_id=plan_id,
                decision="maybe",  # Invalid literal
                decided_by="Manager",
            )

    def test_agent_trace_creation(self) -> None:
        """Test AgentTrace model creation."""
        trace = AgentTrace(
            agent_name="risk_analyzer",
            run_id=UUID("11111111-2222-3333-4444-555555555555"),
            input_data={"order_id": "ORD-001"},
            output_data={"risk_score": 0.75},
            tools_used=["predict_risk", "fetch_news"],
            llm_calls=2,
            tokens_used=1500,
            duration_ms=2500.0,
            status="success",
        )
        assert trace.agent_name == "risk_analyzer"
        assert trace.llm_calls == 2
        assert trace.status == "success"

    def test_agent_trace_status_validation(self) -> None:
        """Test AgentTrace validates status literal."""
        with pytest.raises(ValidationError):
            AgentTrace(
                agent_name="test",
                run_id=UUID("11111111-2222-3333-4444-555555555555"),
                status="unknown",  # Invalid
            )


class TestFakeLLM:
    """Tests for FakeLLM deterministic behavior."""

    def test_fake_llm_order(self) -> None:
        """Test FakeLLM returns valid Order."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", Order)
        assert isinstance(result, Order)
        assert result.order_id.startswith("ORD-")
        assert result.quantity > 0

    def test_fake_llm_risk_result(self) -> None:
        """Test FakeLLM returns valid RiskResult."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", RiskResult)
        assert isinstance(result, RiskResult)
        assert 0.0 <= result.probability <= 1.0
        assert len(result.top_3_shap_reasons) >= 1

    def test_fake_llm_news_event(self) -> None:
        """Test FakeLLM returns valid NewsEvent."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", NewsEvent)
        assert isinstance(result, NewsEvent)
        assert result.title.startswith("Supply Chain Disruption Event")
        assert isinstance(result.event_type, NewsEventType)

    def test_fake_llm_mitigation_option(self) -> None:
        """Test FakeLLM returns valid MitigationOption."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", MitigationOption)
        assert isinstance(result, MitigationOption)
        assert isinstance(result.action_type, MitigationActionType)
        assert result.estimated_cost_usd >= 0

    def test_fake_llm_plan(self) -> None:
        """Test FakeLLM returns valid Plan."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", Plan)
        assert isinstance(result, Plan)
        assert len(result.order_ids) >= 1
        assert len(result.options) >= 1

    def test_fake_llm_approval_decision(self) -> None:
        """Test FakeLLM returns valid ApprovalDecision."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", ApprovalDecision)
        assert isinstance(result, ApprovalDecision)
        assert result.decision in ("approve", "reject", "request_changes")

    def test_fake_llm_agent_trace(self) -> None:
        """Test FakeLLM returns valid AgentTrace."""
        fake = FakeLLM(seed=42)
        result = fake.complete_json("test prompt", AgentTrace)
        assert isinstance(result, AgentTrace)
        assert result.agent_name.startswith("test_agent_")
        assert result.status in ("success", "error", "partial")

    def test_fake_llm_deterministic(self) -> None:
        """Test FakeLLM returns deterministic results for same seed."""
        fake1 = FakeLLM(seed=123)
        fake2 = FakeLLM(seed=123)

        result1 = fake1.complete_json("prompt", Order)
        result2 = fake2.complete_json("prompt", Order)

        assert result1.order_id == result2.order_id
        assert result1.customer_id == result2.customer_id

    def test_fake_llm_different_calls_different_results(self) -> None:
        """Test FakeLLM returns different results for sequential calls."""
        fake = FakeLLM(seed=42)

        result1 = fake.complete_json("prompt", Order)
        result2 = fake.complete_json("prompt", Order)

        # Should be different due to internal counter
        assert result1.order_id != result2.order_id


class TestLLMCache:
    """Tests for LLMCache disk caching."""

    def test_cache_set_and_get(self) -> None:
        """Test cache set and get operations."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(Path(tmpdir))
            prompt = "test prompt"
            schema = RiskResult
            response = '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason1"]}'

            cache.set(prompt, schema, response)
            cached = cache.get(prompt, schema)

            assert cached == response

    def test_cache_miss(self) -> None:
        """Test cache returns None for missing key."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(Path(tmpdir))
            result = cache.get("nonexistent prompt", RiskResult)
            assert result is None

    def test_cache_schema_mismatch(self) -> None:
        """Test cache returns None when schema differs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(Path(tmpdir))
            prompt = "test prompt"
            response = '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason1"]}'

            cache.set(prompt, RiskResult, response)
            # Try to get with different schema
            result = cache.get(prompt, Order)
            assert result is None

    def test_cache_system_prompt_included_in_key(self) -> None:
        """Test cache key includes system prompt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            cache = LLMCache(Path(tmpdir))
            prompt = "test prompt"
            response = '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason1"]}'

            cache.set(prompt, RiskResult, response, system_prompt="System 1")
            # Different system prompt should miss
            result = cache.get(prompt, RiskResult, system_prompt="System 2")
            assert result is None

            # Same system prompt should hit
            result = cache.get(prompt, RiskResult, system_prompt="System 1")
            assert result == response


class TestCompleteJson:
    """Tests for complete_json function with mocks."""

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_success(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test successful complete_json call."""
        # Setup mock client
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        mock_client.complete.return_value = (
            '{"order_id": "ORD-001", "probability": 0.75, "anomaly_score": -0.3, '
            '"top_3_shap_reasons": ["shipping_mode increases risk", "origin_country increases risk", "quantity decreases risk"]}'
        )
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 3
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            result = complete_json("Predict risk for ORD-001", RiskResult)

        assert isinstance(result, RiskResult)
        assert result.order_id == "ORD-001"
        assert result.probability == 0.75
        mock_client.complete.assert_called_once()

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_with_system_prompt(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test complete_json passes system prompt."""
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        mock_client.complete.return_value = '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason"]}'
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 3
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            result = complete_json("prompt", RiskResult, system_prompt="You are a risk analyst")

        assert isinstance(result, RiskResult)
        # Verify system prompt was passed
        call_args = mock_client.complete.call_args
        assert call_args.kwargs["system_prompt"] == "You are a risk analyst"

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_validation_error_retry(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test complete_json retries on validation error then succeeds."""
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        # First call returns invalid JSON, second returns valid
        mock_client.complete.side_effect = [
            '{"order_id": "ORD-001", "probability": 1.5}',  # Invalid probability
            '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason"]}',
        ]
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 3
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            result = complete_json("prompt", RiskResult)

            assert isinstance(result, RiskResult)
            assert result.probability == 0.5
            assert mock_client.complete.call_count == 2

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_rate_limit_retry(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test complete_json retries on rate limit then succeeds."""
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        # First call raises rate limit, second succeeds
        mock_client.complete.side_effect = [
            LLMRateLimitError("Rate limited", retry_after=0.01),
            '{"order_id": "ORD-001", "probability": 0.5, "anomaly_score": -0.1, "top_3_shap_reasons": ["reason"]}',
        ]
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 3
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            result = complete_json("prompt", RiskResult)

            assert isinstance(result, RiskResult)
            assert mock_client.complete.call_count == 2

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_max_retries_exceeded(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test complete_json raises after max retries exceeded."""
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        # Always return invalid JSON
        mock_client.complete.return_value = '{"order_id": "ORD-001", "probability": 1.5}'
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 2
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            with pytest.raises(LLMValidationError):
                complete_json("prompt", RiskResult)

            # Should have tried max_retries times
            assert mock_client.complete.call_count == 2

    @patch("control_tower.core.llm.get_llm_client")
    @patch("control_tower.core.llm._llm_cache", new_callable=MagicMock)
    def test_complete_json_provider_error_no_retry(
        self, mock_cache: MagicMock, mock_get_client: MagicMock, tmp_path: Path
    ) -> None:
        """Test complete_json doesn't retry on provider errors."""
        mock_client = MagicMock()
        mock_client.get_provider_name.return_value = "gemini"
        mock_client.complete.side_effect = LLMProviderError(
            "API Error", status_code=500, provider="gemini"
        )
        mock_get_client.return_value = mock_client
        # Cache miss
        mock_cache.get.return_value = None

        with patch("control_tower.core.llm.settings") as mock_settings:
            mock_settings.llm_max_retries = 3
            mock_settings.llm_timeout_seconds = 30
            mock_settings.llm_cache_dir = tmp_path / ".llm_cache"

            with pytest.raises(LLMProviderError):
                complete_json("prompt", RiskResult)

            # Should not retry on provider errors
            assert mock_client.complete.call_count == 1

    def test_complete_json_use_fake(self) -> None:
        """Test complete_json with use_fake=True."""
        result = complete_json("prompt", RiskResult, use_fake=True)

        assert isinstance(result, RiskResult)
        assert 0.0 <= result.probability <= 1.0

    def test_complete_json_fake_llm_instance(self) -> None:
        """Test complete_json with custom FakeLLM instance."""
        fake = FakeLLM(seed=999)
        result = complete_json("prompt", Order, use_fake=True, fake_llm=fake)

        assert isinstance(result, Order)
        assert result.order_id == "ORD-000001"  # Deterministic for seed 999


class TestGetLLMClient:
    """Tests for get_llm_client factory."""

    @patch("control_tower.core.llm.settings")
    def test_get_gemini_client(self, mock_settings: MagicMock) -> None:
        """Test get_llm_client returns GeminiClient."""
        mock_settings.llm_provider = "gemini"
        mock_settings.gemini_api_key = "test-key"
        mock_settings.llm_timeout_seconds = 30

        client = get_llm_client()

        assert isinstance(client, GeminiClient)

    @patch("control_tower.core.llm.settings")
    def test_get_groq_client(self, mock_settings: MagicMock) -> None:
        """Test get_llm_client returns GroqClient."""
        mock_settings.llm_provider = "groq"
        mock_settings.groq_api_key = "test-key"
        mock_settings.llm_timeout_seconds = 30

        client = get_llm_client()

        assert isinstance(client, GroqClient)

    @patch("control_tower.core.llm.settings")
    def test_get_unknown_provider(self, mock_settings: MagicMock) -> None:
        """Test get_llm_client raises for unknown provider."""
        mock_settings.llm_provider = "unknown"

        with pytest.raises(Exception) as exc_info:
            get_llm_client()
        assert "Unknown LLM provider" in str(exc_info.value)

    @patch("control_tower.core.llm.settings")
    def test_get_gemini_no_key(self, mock_settings: MagicMock) -> None:
        """Test get_llm_client raises when Gemini key missing."""
        mock_settings.llm_provider = "gemini"
        mock_settings.gemini_api_key = None

        with pytest.raises(Exception) as exc_info:
            get_llm_client()
        assert "GEMINI_API_KEY is required" in str(exc_info.value)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
