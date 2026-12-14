"""LLM abstraction layer with provider support, caching, retries, and validation."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from abc import ABC, abstractmethod
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, TypeVar, cast
from uuid import UUID

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter,
)

from control_tower.core.config import settings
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
    PlanStatus,
    RiskResult,
)

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# HTTP status code constants
HTTP_TOO_MANY_REQUESTS = 429
HTTP_BAD_REQUEST = 400


class LLMError(Exception):
    """Base exception for LLM-related errors."""

    pass


class LLMProviderError(LLMError):
    """Raised when the LLM provider returns an error."""

    def __init__(self, message: str, status_code: int | None = None, provider: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.provider = provider


class LLMValidationError(LLMError):
    """Raised when LLM response fails schema validation."""

    def __init__(self, message: str, validation_errors: list[dict[str, Any]] | None = None):
        super().__init__(message)
        self.validation_errors = validation_errors or []


class LLMRateLimitError(LLMError):
    """Raised when rate limited by the provider."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMTimeoutError(LLMError):
    """Raised when LLM request times out."""

    pass


class BaseLLMClient(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        """Complete a prompt and return raw text response."""
        pass

    @abstractmethod
    def get_provider_name(self) -> str:
        """Return the provider name."""
        pass


class GeminiClient(BaseLLMClient):
    """Google Gemini API client."""

    def __init__(self, api_key: str, timeout: float = 30.0):
        self.api_key = api_key
        self.timeout = timeout
        self.base_url = "https://generativelanguage.googleapis.com/v1beta/models"
        self.model = "gemini-2.5-flash"

    def get_provider_name(self) -> str:
        return "gemini"

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        url = f"{self.base_url}/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}

        # Build contents array
        contents = []
        if system_prompt:
            contents.append({"role": "user", "parts": [{"text": system_prompt}]})
            contents.append(
                {
                    "role": "model",
                    "parts": [{"text": "Understood. I'll follow those instructions."}],
                }
            )
        contents.append({"role": "user", "parts": [{"text": prompt}]})

        payload = {
            "contents": contents,
            "generationConfig": {
                "temperature": 0.1,
                "topP": 0.95,
                "topK": 40,
                "maxOutputTokens": 8192,
                "responseMimeType": "application/json",
            },
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Gemini request timed out after {self.timeout}s") from e
        except httpx.RequestError as e:
            raise LLMProviderError(f"Gemini request failed: {e}", provider="gemini") from e

        if response.status_code == HTTP_TOO_MANY_REQUESTS:
            retry_after = float(response.headers.get("Retry-After", 60))
            raise LLMRateLimitError("Gemini rate limit exceeded", retry_after=retry_after)
        if response.status_code >= HTTP_BAD_REQUEST:
            raise LLMProviderError(
                f"Gemini API error: {response.status_code} - {response.text}",
                status_code=response.status_code,
                provider="gemini",
            )

        try:
            data = response.json()
        except json.JSONDecodeError as e:
            raise LLMProviderError(
                f"Invalid JSON response from Gemini: {e}", provider="gemini"
            ) from e

        # Extract text from Gemini response
        try:
            candidates = data.get("candidates", [])
            if not candidates:
                raise LLMProviderError("No candidates in Gemini response", provider="gemini")
            content = candidates[0].get("content", {})
            parts = content.get("parts", [])
            if not parts:
                raise LLMProviderError("No parts in Gemini response", provider="gemini")
            return cast(str, parts[0].get("text", ""))
        except (KeyError, IndexError) as e:
            raise LLMProviderError(
                f"Unexpected Gemini response structure: {e}", provider="gemini"
            ) from e


class GroqClient(BaseLLMClient):
    """Groq API client."""

    def __init__(self, api_key: str, timeout: float = 30.0):
        self.api_key = api_key
        self.timeout = timeout
        self.base_url = "https://api.groq.com/openai/v1"
        self.model = "llama-3.3-70b-versatile"

    def get_provider_name(self) -> str:
        return "groq"

    def complete(self, prompt: str, system_prompt: str | None = None) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 8192,
            "response_format": {"type": "json_object"},
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as e:
            raise LLMTimeoutError(f"Groq request timed out after {self.timeout}s") from e
        except httpx.RequestError as e:
            raise LLMProviderError(f"Groq request failed: {e}", provider="groq") from e

        if response.status_code == HTTP_TOO_MANY_REQUESTS:
            retry_after = float(response.headers.get("Retry-After", 60))
            raise LLMRateLimitError("Groq rate limit exceeded", retry_after=retry_after)
        if response.status_code >= HTTP_BAD_REQUEST:
            raise LLMProviderError(
                f"Groq API error: {response.status_code} - {response.text}",
                status_code=response.status_code,
                provider="groq",
            )

        try:
            data = response.json()
        except json.JSONDecodeError as e:
            raise LLMProviderError(f"Invalid JSON response from Groq: {e}", provider="groq") from e

        try:
            choices = data.get("choices", [])
            if not choices:
                raise LLMProviderError("No choices in Groq response", provider="groq")
            message = choices[0].get("message", {})
            return cast(str, message.get("content", ""))
        except (KeyError, IndexError) as e:
            raise LLMProviderError(
                f"Unexpected Groq response structure: {e}", provider="groq"
            ) from e


def get_llm_client() -> BaseLLMClient:
    """Factory function to create the appropriate LLM client based on settings."""
    provider = settings.llm_provider.lower()

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise LLMError("GEMINI_API_KEY is required when LLM_PROVIDER=gemini")
        return GeminiClient(settings.gemini_api_key, timeout=settings.llm_timeout_seconds)
    elif provider == "groq":
        if not settings.groq_api_key:
            raise LLMError("GROQ_API_KEY is required when LLM_PROVIDER=groq")
        return GroqClient(settings.groq_api_key, timeout=settings.llm_timeout_seconds)
    else:
        raise LLMError(f"Unknown LLM provider: {provider}. Supported: gemini, groq")


class LLMCache:
    """Disk-based cache for LLM responses."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _make_key(
        self, prompt: str, schema: type[BaseModel], system_prompt: str | None = None
    ) -> str:
        """Generate a cache key from prompt, schema, and system prompt."""
        content = f"{system_prompt or ''}|{prompt}|{schema.__name__}"
        return hashlib.sha256(content.encode()).hexdigest()[:32]

    def get(
        self, prompt: str, schema: type[BaseModel], system_prompt: str | None = None
    ) -> str | None:
        """Retrieve cached response if available."""
        key = self._make_key(prompt, schema, system_prompt)
        cache_file = self.cache_dir / f"{key}.json"

        if not cache_file.exists():
            return None

        try:
            data = json.loads(cache_file.read_text())
            # Verify schema matches
            if data.get("schema") == schema.__name__:
                log.debug("Cache hit for key %s", key)
                return cast(str | None, data.get("response"))
        except (json.JSONDecodeError, OSError) as e:
            log.warning("Failed to read cache file %s: %s", cache_file, e)

        return None

    def set(
        self, prompt: str, schema: type[BaseModel], response: str, system_prompt: str | None = None
    ) -> None:
        """Store response in cache."""
        key = self._make_key(prompt, schema, system_prompt)
        cache_file = self.cache_dir / f"{key}.json"

        data = {
            "schema": schema.__name__,
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "response": response,
            "timestamp": time.time(),
        }

        try:
            cache_file.write_text(json.dumps(data))
            log.debug("Cached response for key %s", key)
        except OSError as e:
            log.warning("Failed to write cache file %s: %s", cache_file, e)


class FakeLLM:
    """Deterministic fake LLM for testing that returns valid schema instances."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self._counter = 0

    def complete_json(
        self,
        prompt: str,  # noqa: ARG002
        schema: type[T],
        system_prompt: str | None = None,  # noqa: ARG002
    ) -> T:
        """Return a deterministic valid instance of the requested schema."""
        self._counter += 1

        # Create deterministic instance based on schema type and counter
        return self._create_deterministic_instance(schema, self._counter)

    def _create_deterministic_instance(self, schema: type[T], counter: int) -> T:
        """Create a deterministic instance for the given schema."""
        # Schema-to-builder dispatch dictionary
        builders: dict[str, Any] = {
            "Order": self._build_order,
            "RiskResult": self._build_risk_result,
            "NewsEvent": self._build_news_event,
            "MitigationOption": self._build_mitigation_option,
            "Plan": self._build_plan,
            "ApprovalDecision": self._build_approval_decision,
            "AgentTrace": self._build_agent_trace,
        }

        builder = builders.get(schema.__name__)
        if builder is not None:
            return cast(T, builder(counter))

        # Fallback: try to create with defaults
        try:
            return schema()
        except Exception:
            # Last resort: return a minimal valid instance if possible
            raise ValueError(
                f"Cannot create deterministic instance for schema: {schema.__name__}"
            ) from None

    def _build_order(self, counter: int) -> Order:
        return Order(
            order_id=f"ORD-{counter:06d}",
            customer_id=f"CUST-{counter:04d}",
            product_id=f"PROD-{counter:04d}",
            quantity=100 + (counter * 7) % 500,
            scheduled_ship_date=datetime(2024, 1, 15, tzinfo=UTC) + timedelta(days=counter % 30),
            promised_delivery_date=datetime(2024, 1, 25, tzinfo=UTC) + timedelta(days=counter % 30),
            shipping_mode=["Standard", "Express", "Overnight"][counter % 3],
            origin_country=["China", "Taiwan", "Malaysia", "USA"][counter % 4],
            destination_country=["USA", "Germany", "Japan"][counter % 3],
            order_value_usd=1000.0 + (counter * 137) % 50000,
        )

    def _build_risk_result(self, counter: int) -> RiskResult:
        return RiskResult(
            order_id=f"ORD-{counter:06d}",
            probability=0.1 + (counter * 0.07) % 0.8,
            anomaly_score=-0.5 - (counter * 0.03) % 1.0,
            top_3_shap_reasons=[
                f"shipping_mode_Express increases late delivery risk (SHAP: {0.15 + counter * 0.01:.3f})",
                f"origin_country_China increases late delivery risk (SHAP: {0.12 + counter * 0.01:.3f})",
                f"quantity decreases late delivery risk (SHAP: {-0.08 - counter * 0.005:.3f})",
            ],
        )

    def _build_news_event(self, counter: int) -> NewsEvent:
        return NewsEvent(
            title=f"Supply Chain Disruption Event #{counter}",
            summary=f"Reported disruption affecting electronics supply chain in region {counter % 5}.",
            event_type=list(NewsEventType)[counter % len(NewsEventType)],
            severity=list(NewsEventSeverity)[counter % len(NewsEventSeverity)],
            affected_countries=["China", "Taiwan"] if counter % 2 == 0 else ["USA", "Germany"],
            affected_regions=["East Asia", "Southeast Asia"][counter % 2 :],
            affected_ports=["Shanghai", "Shenzhen"]
            if counter % 2 == 0
            else ["Los Angeles", "Rotterdam"],
            published_at=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=counter % 365),
            source_url=f"https://example.com/news/{counter}",
            source_name="Supply Chain News",
            relevance_score=0.5 + (counter * 0.1) % 0.5,
        )

    def _build_mitigation_option(self, counter: int) -> MitigationOption:
        return MitigationOption(
            action_type=list(MitigationActionType)[counter % len(MitigationActionType)],
            description=f"Mitigation action {counter}: Switch to alternate supplier in {['Vietnam', 'Mexico', 'India'][counter % 3]}",
            estimated_cost_usd=5000.0 + (counter * 1237) % 50000,
            estimated_delay_reduction_days=2.0 + (counter * 0.5) % 14.0,
            confidence=0.6 + (counter * 0.03) % 0.4,
            affected_orders=[f"ORD-{(counter + i) % 100:06d}" for i in range(1 + counter % 3)],
            required_approvals=["Procurement Manager", "VP Supply Chain"][: 1 + counter % 2],
            implementation_lead_time_days=1.0 + (counter * 0.3) % 7.0,
            valid_until=datetime(2024, 12, 31, tzinfo=UTC),
        )

    def _build_plan(self, counter: int) -> Plan:
        option = self._build_mitigation_option(counter)
        return Plan(
            order_ids=[f"ORD-{(counter + i) % 100:06d}" for i in range(1 + counter % 3)],
            risk_score=0.3 + (counter * 0.05) % 0.7,
            status=list(PlanStatus)[counter % len(PlanStatus)],
            options=[option],
            recommended_option_id=option.action_id,
            total_estimated_cost_usd=option.estimated_cost_usd,
            total_estimated_delay_reduction_days=option.estimated_delay_reduction_days,
            notes=f"Auto-generated plan #{counter} for testing",
        )

    def _build_approval_decision(self, counter: int) -> ApprovalDecision:
        decision_list: list[Literal["approve", "reject", "request_changes"]] = [
            "approve",
            "reject",
            "request_changes",
        ]
        decided_by_list: list[str] = [
            "Procurement Manager",
            "VP Supply Chain",
            "Director Operations",
        ]
        return ApprovalDecision(
            plan_id=UUID("12345678-1234-5678-1234-567812345678"),
            decision=decision_list[counter % 3],
            decided_by=decided_by_list[counter % 3],
            comments=f"Decision #{counter}: {'Approved' if counter % 3 == 0 else 'Rejected'} based on cost-benefit analysis.",
            selected_option_id=UUID("87654321-4321-8765-4321-876543218765")
            if counter % 3 == 0
            else None,
        )

    def _build_agent_trace(self, counter: int) -> AgentTrace:
        status_list: list[Literal["success", "error", "partial"]] = ["success", "error", "partial"]
        return AgentTrace(
            agent_name=f"test_agent_{counter % 5}",
            run_id=UUID("11111111-2222-3333-4444-555555555555"),
            input_data={"prompt": f"test prompt {counter}", "schema": "AgentTrace"},
            output_data={"result": f"test result {counter}"},
            tools_used=["tool_a", "tool_b"][: 1 + counter % 2],
            llm_calls=1 + counter % 3,
            tokens_used=100 + counter * 50,
            duration_ms=500.0 + counter * 100.0,
            status=status_list[counter % 3],
            error_message="Test error" if counter % 3 == 1 else None,
            completed_at=datetime.now(UTC) if counter % 3 != 1 else None,
        )


# Global cache instance
_llm_cache = LLMCache(settings.llm_cache_dir)


def _validate_response(response_text: str, schema: type[T]) -> T:
    """Validate and parse LLM response against schema."""
    try:
        data = json.loads(response_text)
    except json.JSONDecodeError as e:
        raise LLMValidationError(
            f"Response is not valid JSON: {e}", validation_errors=[{"msg": str(e)}]
        ) from e

    try:
        return schema.model_validate(data)
    except ValidationError as e:
        raise LLMValidationError(
            f"Response validation failed: {e}", validation_errors=[dict(err) for err in e.errors()]
        ) from e


def _call_with_retry(
    client: BaseLLMClient,
    prompt: str,
    schema: type[T],
    system_prompt: str | None,
    max_retries: int,
) -> T:
    """Call LLM with retry logic for validation errors and rate limits."""

    @retry(
        retry=retry_if_exception_type((LLMValidationError, LLMRateLimitError)),
        wait=wait_exponential_jitter(initial=1, max=10),
        stop=stop_after_attempt(max_retries),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    )
    def _do_call() -> T:
        # Check cache first
        cached = _llm_cache.get(prompt, schema, system_prompt)
        if cached is not None:
            log.info("Cache hit for %s (%s)", schema.__name__, client.get_provider_name())
            return _validate_response(cached, schema)

        log.info("Calling %s LLM for %s (attempt)", client.get_provider_name(), schema.__name__)
        response_text = client.complete(prompt, system_prompt=system_prompt)

        # Validate response BEFORE caching to avoid caching invalid responses
        validated = _validate_response(response_text, schema)

        # Cache the validated response (serialized to JSON)
        _llm_cache.set(prompt, schema, response_text, system_prompt)

        return validated

    return _do_call()


def complete_json(
    prompt: str,
    schema: type[T],
    system_prompt: str | None = None,
    *,
    use_fake: bool = False,
    fake_llm: FakeLLM | None = None,
) -> T:
    """
    Complete a prompt and return a validated Pydantic model instance.

    Args:
        prompt: The user prompt to send to the LLM.
        schema: Pydantic model class to validate the response against.
        system_prompt: Optional system prompt for context/instructions.
        use_fake: If True, use FakeLLM instead of real API (for testing).
        fake_llm: Optional FakeLLM instance to use (creates default if not provided).

    Returns:
        Validated instance of the requested schema.

    Raises:
        LLMError: On provider errors, validation failures after retries, or configuration issues.
    """
    if use_fake:
        fake = fake_llm or FakeLLM()
        return fake.complete_json(prompt, schema, system_prompt)

    client = get_llm_client()
    return _call_with_retry(client, prompt, schema, system_prompt, settings.llm_max_retries)


__all__ = [
    "LLMError",
    "LLMProviderError",
    "LLMValidationError",
    "LLMRateLimitError",
    "LLMTimeoutError",
    "BaseLLMClient",
    "GeminiClient",
    "GroqClient",
    "LLMCache",
    "FakeLLM",
    "complete_json",
    "get_llm_client",
]
