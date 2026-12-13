"""In-memory event bus for the Control Tower.

Provides publish/subscribe semantics with a bounded history buffer.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)


class ControlTowerEvent(BaseModel):
    """Event emitted by the Control Tower system."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(..., description="Unique event identifier")
    event_type: str = Field(
        ...,
        description="Type of event (e.g., 'order.disrupted', 'workflow.started', 'workflow.paused', 'workflow.resumed', 'workflow.completed')",
    )
    order_id: str = Field(..., description="Order identifier associated with the event")
    payload: dict[str, Any] = Field(default_factory=dict, description="Event-specific payload")
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(UTC), description="Event timestamp"
    )


# Type alias for async event handlers
EventHandler = Callable[[ControlTowerEvent], Awaitable[None]]


class InMemoryEventBus:
    """Async in-memory event bus with bounded history.

    Supports publish/subscribe pattern with a maximum history size.
    """

    def __init__(self, max_history: int = 200) -> None:
        """Initialize the event bus.

        Args:
            max_history: Maximum number of events to keep in history.
        """
        self._history: deque[ControlTowerEvent] = deque(maxlen=max_history)
        self._subscribers: list[EventHandler] = []
        self._max_history = max_history

    async def publish(self, event: ControlTowerEvent) -> None:
        """Publish an event to all subscribers and store in history.

        Args:
            event: The event to publish.
        """
        self._history.append(event)
        for handler in self._subscribers:
            try:
                await handler(event)
            except Exception:
                # Log but don't let one subscriber break others
                log.exception("Event handler failed for event %s", event.event_id)

    def subscribe(self, handler: EventHandler) -> None:
        """Subscribe a handler to receive all published events.

        Args:
            handler: Async callable that accepts a ControlTowerEvent.
        """
        self._subscribers.append(handler)

    def get_recent(self, limit: int = 50) -> list[ControlTowerEvent]:
        """Get the most recent events from history.

        Args:
            limit: Maximum number of events to return.

        Returns:
            List of recent events, most recent first.
        """
        # Return most recent first
        recent = list(self._history)[-limit:]
        return list(reversed(recent))

    def clear(self) -> None:
        """Clear all history and subscribers."""
        self._history.clear()
        self._subscribers.clear()

    @property
    def max_history(self) -> int:
        """Maximum history size."""
        return self._max_history

    @property
    def history_size(self) -> int:
        """Current number of events in history."""
        return len(self._history)


# Module-level default instance (lazy initialization)
_default_bus: InMemoryEventBus | None = None


def get_event_bus() -> InMemoryEventBus:
    """Get or create the default shared event bus instance.

    Returns:
        The default InMemoryEventBus instance.
    """
    global _default_bus  # noqa: PLW0603
    if _default_bus is None:
        _default_bus = InMemoryEventBus()
    return _default_bus


__all__ = [
    "ControlTowerEvent",
    "InMemoryEventBus",
    "get_event_bus",
]
