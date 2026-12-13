"""LangGraph workflow, checkpointer, and Langfuse tracing for the Control Tower."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from langfuse import Langfuse
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from agents.nodes import (
    approval_gate_node,
    executor_node,
    investigator_node,
    monitor_node,
    planner_node,
)
from agents.state import ControlTowerState, get_initial_state
from core.config import settings
from schemas import ApprovalDecision

# Type alias for the compiled graph

log = logging.getLogger(__name__)

# Default threshold fallback when metrics.json is missing
FALLBACK_THRESHOLD: float = 0.35
METRICS_JSON_PATH: Path = Path("models/metrics.json")


def load_optimal_threshold() -> float:
    """Load optimal threshold from models/metrics.json.

    Returns:
        Optimal threshold from calibration, or fallback (0.35) if file missing/invalid.
    """
    if METRICS_JSON_PATH.exists():
        try:
            with METRICS_JSON_PATH.open() as f:
                metrics = json.load(f)
            threshold = metrics.get("optimal_threshold")
            if threshold is not None:
                log.info("Loaded optimal threshold %.3f from %s", threshold, METRICS_JSON_PATH)
                return float(threshold)
        except (json.JSONDecodeError, OSError, KeyError, ValueError) as e:
            log.warning("Failed to load threshold from %s: %s", METRICS_JSON_PATH, e)

    log.info("Using fallback threshold %.2f", FALLBACK_THRESHOLD)
    return FALLBACK_THRESHOLD

# ============================================================================
# Langfuse Tracing Helper
# ============================================================================

_lf_client: Any | None = None  # noqa: PLW0603
_lf_initialized: bool = False  # noqa: PLW0603


def get_langfuse_client() -> Any | None:
    """Get or initialize Langfuse client.

    Only initializes when LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are set.
    Returns None (no-op) if keys are not configured, so CI/local runs never fail.
    """
    global _lf_client, _lf_initialized  # noqa: PLW0603

    if _lf_initialized:
        return _lf_client

    _lf_initialized = True  # noqa: PLW0603

    public_key = getattr(settings, "langfuse_public_key", None)
    secret_key = getattr(settings, "langfuse_secret_key", None)
    host = getattr(settings, "langfuse_host", "https://cloud.langfuse.com")

    if not public_key or not secret_key:
        log.info("Langfuse keys not configured; tracing disabled (no-op)")
        return None

    try:
        _lf_client = Langfuse(  # noqa: PLW0603
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
    except Exception as e:
        log.warning("Failed to initialize Langfuse client: %s", e)
        return None
    else:
        log.info("Langfuse client initialized successfully")
        return _lf_client  # noqa: TRY300


def trace_workflow(name: str, **metadata: Any) -> Any | None:
    """Create a Langfuse span for the workflow if client is available.

    Returns a span context manager or None if Langfuse is not configured.
    """
    client = get_langfuse_client()
    if client is None:
        return None

    try:
        return client.start_observation(name=name, metadata=metadata)
    except Exception as e:
        log.warning("Failed to create Langfuse span: %s", e)
        return None


# ============================================================================
# Graph Construction
# ============================================================================

def build_control_tower_graph(checkpointer: Any | None = None) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Build the Control Tower LangGraph workflow.

    Args:
        checkpointer: Optional checkpointer for state persistence. Defaults to MemorySaver.

    Returns:
        Compiled StateGraph ready for execution.
    """
    if checkpointer is None:
        checkpointer = MemorySaver()

    graph = StateGraph(ControlTowerState)

    # Add nodes
    graph.add_node("monitor", monitor_node)
    graph.add_node("investigator", investigator_node)
    graph.add_node("planner", planner_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("executor", executor_node)

    # Set entry point
    graph.set_entry_point("monitor")

    # Conditional edge: monitor -> investigator or END (based on risk threshold)
    def should_investigate(state: ControlTowerState) -> Literal["investigator", "end"]:
        risk_result = state.get("risk_result")
        risk_threshold = state.get("risk_threshold", 0.35)

        if risk_result and risk_result.probability >= risk_threshold:
            log.info(
                "Risk %.4f >= threshold %.2f -> routing to investigator",
                risk_result.probability,
                risk_threshold,
            )
            return "investigator"
        else:
            prob = risk_result.probability if risk_result else 0.0
            log.info(
                "Risk %.4f < threshold %.2f -> short-circuiting to END",
                prob,
                risk_threshold,
            )
            return "end"

    graph.add_conditional_edges(
        "monitor",
        should_investigate,
        {
            "investigator": "investigator",
            "end": END,
        },
    )

    # Linear flow: investigator -> planner -> approval_gate
    graph.add_edge("investigator", "planner")
    graph.add_edge("planner", "approval_gate")

    # Conditional edge: approval_gate -> executor / planner (revision) / END
    def approval_router(state: ControlTowerState) -> Literal["executor", "planner", "end"]:
        approval_decision = state.get("approval_decision")
        revision_count = state.get("revision_count", 0)
        max_revisions = state.get("max_revisions", 2)

        if not approval_decision:
            log.warning("No approval decision found, ending workflow")
            return "end"

        decision = approval_decision.decision

        if decision == "approve":
            log.info("Decision: approve -> routing to executor")
            return "executor"
        elif decision == "request_changes":
            if revision_count < max_revisions:
                log.info(
                    "Decision: request_changes (revision %d/%d) -> routing to planner",
                    revision_count + 1,
                    max_revisions,
                )
                return "planner"
            else:
                log.info(
                    "Decision: request_changes but max revisions (%d) reached -> ending",
                    max_revisions,
                )
                return "end"
        elif decision == "reject":
            log.info("Decision: reject -> ending workflow")
            return "end"
        else:
            log.warning("Unknown decision: %s -> ending workflow", decision)
            return "end"

    graph.add_conditional_edges(
        "approval_gate",
        approval_router,
        {
            "executor": "executor",
            "planner": "planner",
            "end": END,
        },
    )

    # Executor goes to END
    graph.add_edge("executor", END)

    # Compile with checkpointer
    compiled = graph.compile(checkpointer=checkpointer)
    log.info("Control Tower graph compiled successfully")
    return compiled


# Default graph instance (lazy initialization)
_default_graph: CompiledStateGraph[Any, Any, Any, Any] | None = None  # noqa: PLW0603


def get_default_graph() -> CompiledStateGraph[Any, Any, Any, Any]:
    """Get or create the default compiled graph."""
    global _default_graph  # noqa: PLW0603
    if _default_graph is None:
        _default_graph = build_control_tower_graph()
    return _default_graph


# ============================================================================
# Helper Functions for Running/Resuming Workflow
# ============================================================================

async def run_workflow(  # noqa: PLR0913, PLR0917
    order_id: int | str,
    thread_id: str,
    *,
    use_fake_llm: bool = False,
    max_budget_usd: float = 15000.0,
    risk_threshold: float | None = None,
    graph: CompiledStateGraph[Any, Any, Any, Any] | None = None,
) -> dict[str, Any]:
    """Run the Control Tower workflow for an order.

    Args:
        order_id: Order identifier to process.
        thread_id: Unique thread ID for checkpointing (human-in-the-loop).
        use_fake_llm: If True, use FakeLLM for testing (no API calls).
        max_budget_usd: Maximum mitigation budget in USD.
        risk_threshold: Probability threshold for high-risk classification.
            If None, loads optimal threshold from models/metrics.json (fallback 0.35).
        graph: Optional pre-compiled graph (uses default if not provided).

    Returns:
        Dictionary with final state including plan, approval_decision, execution_summary, and traces.
    """
    if graph is None:
        graph = get_default_graph()

    # Load optimal threshold if not explicitly provided
    if risk_threshold is None:
        risk_threshold = load_optimal_threshold()

    initial_state = get_initial_state(
        order_id=order_id,
        risk_threshold=risk_threshold,
        max_budget_usd=max_budget_usd,
        use_fake_llm=use_fake_llm,
    )

    config: Any = {"configurable": {"thread_id": thread_id}}

    # Add Langfuse tracing if available
    lf_trace = trace_workflow(
        "control_tower_workflow",
        order_id=str(order_id),
        thread_id=thread_id,
        risk_threshold=risk_threshold,
        max_budget_usd=max_budget_usd,
    )

    try:
        result = await graph.ainvoke(initial_state, config=config)
    finally:
        if lf_trace:
            with contextlib.suppress(Exception):
                lf_trace.end()
                if (lf_client := get_langfuse_client()) is not None:
                    lf_client.flush()

    return dict(result)


async def resume_workflow(
    thread_id: str,
    decision: ApprovalDecision,
    *,
    graph: CompiledStateGraph[Any, Any, Any, Any] | None = None,
) -> dict[str, Any]:
    """Resume a paused workflow with a human approval decision.

    Args:
        thread_id: Thread ID of the paused workflow.
        decision: ApprovalDecision from human reviewer.
        graph: Optional pre-compiled graph (uses default if not provided).

    Returns:
        Dictionary with final state after resuming.
    """
    if graph is None:
        graph = get_default_graph()

    config: Any = {"configurable": {"thread_id": thread_id}}

    # Add Langfuse tracing if available
    lf_trace = trace_workflow(
        "control_tower_resume",
        thread_id=thread_id,
        decision=decision.decision,
    )

    try:
        result = await graph.ainvoke(
            Command(resume=decision.model_dump()),
            config=config,
        )
    finally:
        if lf_trace:
            with contextlib.suppress(Exception):
                lf_trace.end()
                if (lf_client := get_langfuse_client()) is not None:
                    lf_client.flush()

    return dict(result)


# ============================================================================
# CLI Demo Entrypoint
# ============================================================================

async def _run_demo() -> None:  # noqa: PLR0915
    """Run a high-risk order end-to-end with FakeLLM for demonstration."""
    print("=" * 70)
    print("CONTROL TOWER - LANGGRAPH WORKFLOW DEMO")
    print("=" * 70)
    print()

    # Use a known high-risk order ID (index that will trigger high probability)
    # We'll use order_id=0 and FakeLLM will simulate high risk
    order_id = 0
    thread_id = "demo-thread-001"

    print(f"Starting workflow for order_id={order_id}, thread_id={thread_id}")
    print("Using FakeLLM (no API calls)")
    print()

    # Run workflow - this will pause at approval_gate
    # Use optimal threshold from metrics.json (or fallback)
    risk_threshold = load_optimal_threshold()
    print(f"Using risk threshold: {risk_threshold:.3f}")
    print()

    result = await run_workflow(
        order_id=order_id,
        thread_id=thread_id,
        use_fake_llm=True,
        max_budget_usd=15000.0,
        risk_threshold=risk_threshold,
    )

    # Check if workflow paused at interrupt
    if "__interrupt__" in result:
        interrupt_data = result["__interrupt__"][0].value
        print("\n" + "=" * 70)
        print("WORKFLOW PAUSED AT APPROVAL GATE - HUMAN REVIEW REQUIRED")
        print("=" * 70)
        print("\nInterrupt payload:")
        print(f"  Message: {interrupt_data.get('message', 'N/A')}")
        plan_data = interrupt_data.get("plan", {})
        print(f"  Plan ID: {plan_data.get('plan_id', 'N/A')}")
        print(f"  Order(s): {plan_data.get('order_ids', 'N/A')}")
        print(f"  Risk Score: {plan_data.get('risk_score', 0):.2%}")
        print(f"  Total Est. Cost: ${plan_data.get('total_estimated_cost_usd', 0):,.2f}")
        print(f"  Total Est. Delay Reduction: {plan_data.get('total_estimated_delay_reduction_days', 0):.1f} days")
        print(f"  Root Cause: {interrupt_data.get('plan', {}).get('root_cause_summary', 'N/A')[:200]}...")
        print()
        print("  Options:")
        for i, opt in enumerate(plan_data.get("options", [])):
            rec = " ★ RECOMMENDED" if opt.get("action_type") == plan_data.get("recommended_option_id") else ""
            print(
                f"    [{i}] {opt['action_type']}: {opt['description']}"
                f" (${opt['estimated_cost_usd']:,.0f}, {opt['estimated_delay_reduction_days']:.1f}d reduction, conf={opt['confidence']:.0%}){rec}"
            )
        print()

        # Simulate human approval
        print("Simulating human approval: 'approve' by 'Demo User'")
        print()

        approval_decision = ApprovalDecision(
            plan_id=uuid4(),  # In real use, this would be the actual plan_id
            decision="approve",
            decided_by="Demo User",
            decided_at=datetime.now(UTC),
            comments="Approved for demo - cost within budget, good delay reduction",
        )

        # Resume workflow
        print("Resuming workflow with approval decision...")
        print()

        final_result = await resume_workflow(
            thread_id=thread_id,
            decision=approval_decision,
        )

        # Print final results
        print("=" * 70)
        print("WORKFLOW COMPLETED")
        print("=" * 70)

        plan = final_result.get("plan")
        if plan:
            print(f"\nFinal Plan Status: {plan.status.value}")
            print(f"Plan ID: {plan.plan_id}")
            print(f"Execution Summary: {final_result.get('execution_summary', 'N/A')}")

        print("\nAgent Traces:")
        for trace in final_result.get("traces", []):
            print(
                f"  - {trace.agent_name}: {trace.status} "
                f"({trace.duration_ms:.1f}ms, {trace.llm_calls} LLM calls, {trace.tokens_used} tokens)"
            )
            if trace.error_message:
                print(f"    Error: {trace.error_message}")

    else:
        print("Workflow completed without interrupt (low-risk order)")
        print(f"Final state keys: {list(result.keys())}")

    print("\nDemo completed successfully!")


def main() -> int:
    """CLI entrypoint for the agents graph module."""
    # Pre-load threshold for help text
    default_threshold = load_optimal_threshold()

    parser = argparse.ArgumentParser(description="Control Tower LangGraph Workflow")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run end-to-end demo with FakeLLM",
    )
    parser.add_argument(
        "--order-id",
        type=str,
        default="0",
        help="Order ID to process (default: 0)",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        default="demo-thread",
        help="Thread ID for checkpointing (default: demo-thread)",
    )
    parser.add_argument(
        "--budget",
        type=float,
        default=15000.0,
        help="Max budget USD (default: 15000)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=default_threshold,
        help=f"Risk threshold (default: {default_threshold:.3f} from models/metrics.json, or 0.35 fallback)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    if args.demo:
        asyncio.run(_run_demo())
        return 0

    # If not demo, just show help
    parser.print_help()
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())


__all__ = [
    "build_control_tower_graph",
    "get_default_graph",
    "get_langfuse_client",
    "trace_workflow",
    "run_workflow",
    "resume_workflow",
]
