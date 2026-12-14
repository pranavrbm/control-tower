"""Streamlit Operator Dashboard for the Control Tower.

Provides a web UI for monitoring workflows, approving mitigation plans,
and viewing live event streams.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
from datetime import datetime
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go  # type: ignore[import-untyped]
import streamlit as st

from control_tower.core.config import REPORTS_DIR, get_risk_threshold

# Configuration
API_URL = os.getenv("CONTROL_TOWER_API_URL", "http://localhost:8000")
HTTP_OK = 200


# ============================================================================
# Helper Functions (Unit-testable, separated from Streamlit rendering)
# ============================================================================


def compute_value_at_risk(workflow: dict[str, Any]) -> float:
    """Compute Value at Risk (VaR) for a workflow.

    VaR = calibrated_probability * order_value_usd

    Args:
        workflow: Workflow summary dictionary with risk_probability and order details.

    Returns:
        Value at Risk in USD.
    """
    risk_prob = float(workflow.get("risk_probability", 0.0))
    # Order value may be in the workflow summary or need to be fetched from detail
    order_value = workflow.get("order_value_usd")
    if order_value is None:
        # Try to get from nested detail if available
        detail = workflow.get("detail", {})
        order_details = detail.get("order_details", {})
        order_value = float(order_details.get("sales", 0.0))

    return risk_prob * (order_value or 0.0)


def sort_by_value_at_risk(workflows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort workflows by Value at Risk (descending).

    Args:
        workflows: List of workflow summary dictionaries.

    Returns:
        New list sorted by VaR descending.
    """
    return sorted(workflows, key=compute_value_at_risk, reverse=True)


def compute_kpi_metrics(workflows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute KPI metrics from workflow list.

    Args:
        workflows: List of workflow summary dictionaries.

    Returns:
        Dictionary with KPI metrics.
    """
    total_workflows = len(workflows)
    pending_approvals = sum(1 for w in workflows if w.get("status") == "awaiting_approval")
    executed_plans = sum(1 for w in workflows if w.get("status") == "completed")

    total_mitigation_cost = 0.0
    total_delay_saved = 0.0

    for w in workflows:
        if w.get("status") == "completed" and w.get("total_cost_usd") is not None:
            total_mitigation_cost += w["total_cost_usd"]

    # Read backtest summary for net cost avoided
    net_cost_avoided = read_backtest_net_cost_avoided()

    return {
        "total_workflows": total_workflows,
        "pending_approvals": pending_approvals,
        "executed_plans": executed_plans,
        "total_mitigation_cost_usd": total_mitigation_cost,
        "total_delay_days_saved": total_delay_saved,
        "net_cost_avoided_usd": net_cost_avoided["value"],
        "net_cost_avoided_note": net_cost_avoided["note"],
    }


def read_backtest_net_cost_avoided() -> dict[str, Any]:
    """Read net cost avoided from backtest summary JSON.

    Returns:
        Dictionary with 'value' (float or None) and 'note' (str).
    """
    summary_path = REPORTS_DIR / "backtest_summary.json"
    if not summary_path.exists():
        return {"value": None, "note": "Run the backtest to compute net cost avoided vs no action."}

    try:
        with summary_path.open() as f:
            data = json.load(f)

        # Extract net benefit of full_system vs no_action
        policies = data.get("policies", {})
        full_system = policies.get("full_system", {})
        net_benefit = full_system.get("net_benefit_vs_no_action", {})

        mean_benefit = net_benefit.get("mean")
        ci_lower = net_benefit.get("ci_lower")
        ci_upper = net_benefit.get("ci_upper")

        if mean_benefit is not None:
            note = (
                f"Net benefit vs no action: ${mean_benefit:,.2f} "
                f"(95% CI: ${ci_lower:,.2f} – ${ci_upper:,.2f}). "
                f"Assumptions: weekly budget ${data.get('config', {}).get('weekly_budget_usd', 50000):,.0f}, "
                f"penalty rate {data.get('config', {}).get('penalty_rate_base', 0.1):.0%}/day, "
                f"effectiveness {data.get('config', {}).get('effectiveness_base', 1.0):.2f}, "
                f"bootstrap {data.get('config', {}).get('bootstrap_iterations', 1000)} iterations over weekly batches."
            )
            return {"value": mean_benefit, "note": note}
        else:
            return {"value": None, "note": "Backtest summary missing net benefit data."}

    except (json.JSONDecodeError, OSError, KeyError) as e:
        return {"value": None, "note": f"Failed to read backtest summary: {e}"}


async def api_get(endpoint: str) -> Any:
    """Make GET request to API."""
    async with httpx.AsyncClient(timeout=30.0) as req_client:
        try:
            response = await req_client.get(f"{API_URL}{endpoint}", timeout=30.0)
        except Exception as e:
            return {"error": str(e), "status_code": None}
        else:
            if response.status_code == HTTP_OK:
                return response.json()
            else:
                return {
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "status_code": response.status_code,
                }


async def api_post(endpoint: str, json_data: dict[str, Any]) -> dict[str, Any] | None:
    """Make POST request to API."""
    async with httpx.AsyncClient(timeout=120.0) as req_client:
        try:
            response = await req_client.post(f"{API_URL}{endpoint}", json=json_data, timeout=120.0)
        except Exception as e:
            return {"error": str(e), "status_code": None}
        else:
            if response.status_code == HTTP_OK:
                result = response.json()
                if isinstance(result, dict):
                    return result
                return {"error": "Invalid response format", "status_code": response.status_code}
            else:
                return {
                    "error": f"HTTP {response.status_code}: {response.text}",
                    "status_code": response.status_code,
                }


# ============================================================================
# Scenario Simulation Components
# ============================================================================


async def api_get_scenarios() -> list[dict[str, Any]]:
    """Fetch available scenarios from API."""
    result = await api_get("/scenarios")
    if isinstance(result, list):
        return result
    return []


async def api_run_scenario(
    scenario_name: str,
    weekly_budget_usd: float,
    risk_threshold: float | None,
    inject_events: bool,
) -> dict[str, Any] | None:
    """Run a scenario via API."""
    return await api_post(
        "/scenarios/run",
        {
            "scenario_name": scenario_name,
            "weekly_budget_usd": weekly_budget_usd,
            "risk_threshold": risk_threshold,
            "inject_events": inject_events,
        },
    )


def render_scenario_tab() -> None:
    """Render the Scenario What-If Analysis tab."""
    st.subheader("📊 Scenario What-If Analysis")
    st.caption(
        "Simulate disruption scenarios and analyze impact on order risk and mitigation plans"
    )

    # Fetch available scenarios
    scenarios = st.session_state.get("scenarios_cache")
    if not scenarios:
        with st.spinner("Loading scenarios..."):
            scenarios = asyncio.run(api_get_scenarios())
        if scenarios:
            st.session_state["scenarios_cache"] = scenarios

    if not scenarios:
        st.warning("No scenarios available. Check API connection.")
        return

    # Scenario selection
    scenario_options = {s["display_name"]: s["name"] for s in scenarios}
    selected_display = st.selectbox(
        "Select Scenario",
        options=list(scenario_options.keys()),
        index=0,
        help="Choose a disruption scenario to simulate",
    )
    selected_name = scenario_options[selected_display]

    # Show scenario details
    selected_scenario = next(s for s in scenarios if s["name"] == selected_name)
    with st.expander("Scenario Details", expanded=False):
        st.write(f"**Description:** {selected_scenario['description']}")
        st.write(
            f"**Affected Regions:** {', '.join(selected_scenario['affected_regions']) or 'N/A'}"
        )
        st.write(
            f"**Affected Countries:** {', '.join(selected_scenario['affected_countries']) or 'N/A'}"
        )
        st.write(f"**Duration:** {selected_scenario['duration_days']} days")
        st.write(f"**Severity:** {selected_scenario['severity'].upper()}")

    # Simulation parameters
    col1, col2, col3 = st.columns(3)
    with col1:
        weekly_budget = st.number_input(
            "Weekly Budget (USD)",
            min_value=0.0,
            value=50000.0,
            step=5000.0,
            help="Maximum mitigation budget for optimizer",
        )
    with col2:
        default_threshold = get_risk_threshold()
        risk_threshold = st.slider(
            "Risk Threshold",
            0.0,
            1.0,
            default_threshold,
            0.05,
            help="Probability threshold for high-risk classification",
        )
    with col3:
        inject_events = st.checkbox(
            "Inject Simulated Events",
            value=True,
            help="Add scenario events to retrieval index for RAG",
        )

    # Run button
    run_button = st.button("🚀 Run Scenario", type="primary", use_container_width=True)

    # Run scenario
    if run_button:
        with st.spinner(f"Running scenario '{selected_display}'... This may take a minute."):
            result = asyncio.run(
                api_run_scenario(
                    selected_name,
                    weekly_budget,
                    risk_threshold,
                    inject_events,
                )
            )

        if result and "error" not in result:
            st.session_state["last_scenario_result"] = result
            st.success("Scenario simulation completed!")
            st.rerun()
        else:
            error_msg = result.get("error", "Unknown error") if result else "Unknown error"
            st.error(f"Failed to run scenario: {error_msg}")

    # Display results
    result = st.session_state.get("last_scenario_result")
    if result and result.get("scenario_name") == selected_name:
        render_scenario_results(result)


def render_scenario_results(result: dict[str, Any]) -> None:
    """Render scenario simulation results."""
    st.divider()
    st.subheader("📈 Simulation Results")

    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Value at Risk (Before)",
            f"${result['value_at_risk_before_usd']:,.0f}",
        )
    with col2:
        st.metric(
            "Value at Risk (After)",
            f"${result['value_at_risk_after_usd']:,.0f}",
            delta=f"${result['value_at_risk_after_usd'] - result['value_at_risk_before_usd']:,.0f}",
            delta_color="inverse",
        )
    with col3:
        st.metric("Newly Flagged Orders", len(result["newly_flagged_order_ids"]))
    with col4:
        st.metric(
            "Plan Cost / Delay Avoided",
            f"${result['plan_cost_usd']:,.0f} / {result['delay_days_avoided']:.1f} days",
        )

    if result.get("simulated_events_injected", 0) > 0:
        st.info(
            f"📰 Injected {result['simulated_events_injected']} simulated events into retrieval index"
        )

    # Before/After comparison table
    st.write("### Order Risk Comparison")

    # Prepare data for table
    orders_before = result.get("orders_before", [])
    orders_after = result.get("orders_after", [])

    # Merge before/after for display
    comparison_rows = []
    for before, after in zip(orders_before, orders_after, strict=False):
        if before["order_id"] == after["order_id"]:
            prob_change = after["probability_after"] - before["probability_before"]
            delay_change = after["delay_days_after"] - before["delay_days_before"]
            comparison_rows.append(
                {
                    "Order ID": before["order_id"],
                    "Region": before["region"],
                    "Country": before["country"],
                    "Category": before["category"],
                    "Prob. Before": f"{before['probability_before']:.1%}",
                    "Prob. After": f"{after['probability_after']:.1%}",
                    "Δ Probability": f"{prob_change:+.1%}",
                    "Delay Before": f"{before['delay_days_before']:.1f}d",
                    "Delay After": f"{after['delay_days_after']:.1f}d",
                    "Δ Delay": f"{delay_change:+.1f}d",
                    "Flagged Before": "🔴" if before["flagged_before"] else "🟢",
                    "Flagged After": "🔴" if after["flagged_after"] else "🟢",
                    "Affected": "⚡" if after.get("affected", False) else "",
                    "Sales": f"${before['sales']:,.0f}",
                }
            )

    if comparison_rows:
        df = pd.DataFrame(comparison_rows)

        # Highlight affected rows
        def highlight_affected(row: pd.Series) -> list[str]:
            if row["Affected"] == "⚡":
                return ["background-color: #fff3cd"] * len(row)
            return [""] * len(row)

        st.dataframe(
            df.style.apply(highlight_affected, axis=1),
            use_container_width=True,
            hide_index=True,
            height=400,
        )

    # Chart: Probability distribution before vs after
    st.write("### Risk Probability Distribution")

    # Create histogram data
    probs_before = [o["probability_before"] for o in orders_before]
    probs_after = [o["probability_after"] for o in orders_after]

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=probs_before,
            name="Before Scenario",
            opacity=0.6,
            nbinsx=20,
            marker_color="#1f77b4",
        )
    )
    fig.add_trace(
        go.Histogram(
            x=probs_after,
            name="After Scenario",
            opacity=0.6,
            nbinsx=20,
            marker_color="#ff7f0e",
        )
    )

    # Add threshold line
    threshold = get_risk_threshold()
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color="red",
        annotation_text=f"Threshold ({threshold:.0%})",
        annotation_position="top",
    )

    fig.update_layout(
        barmode="overlay",
        title="Late Delivery Probability Distribution",
        xaxis_title="Probability of Late Delivery",
        yaxis_title="Number of Orders",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Optimization explanation
    if result.get("optimization_explanation"):
        with st.expander("🔧 Optimization Details", expanded=False):
            st.text(result["optimization_explanation"])

    # Newly flagged orders detail
    if result.get("newly_flagged_order_ids"):
        st.write("### ⚠️ Newly Flagged Orders (Crossed Threshold)")
        for order_id in result["newly_flagged_order_ids"]:
            # Find the after record
            after_rec = next((o for o in orders_after if o["order_id"] == order_id), None)
            if after_rec:
                st.write(
                    f"- **{order_id}**: {after_rec['probability_after']:.1%} probability, "
                    f"{after_rec['delay_days_after']:.1f}d delay, "
                    f"${after_rec['sales']:,.0f} value"
                )


# ============================================================================
# Streamlit UI Components
# ============================================================================


def render_sidebar() -> dict[str, Any]:
    """Render sidebar and return user selections."""
    st.sidebar.title("Control Tower")
    st.sidebar.caption("Supply Chain Control Tower")

    # API Health
    st.sidebar.subheader("API Status")
    health_placeholder = st.sidebar.empty()

    # Settings
    st.sidebar.subheader("Settings")
    use_fake_llm = st.sidebar.checkbox(
        "Use Fake LLM", value=False, help="Use deterministic fake LLM for testing (no API calls)"
    )
    default_threshold = get_risk_threshold()
    risk_threshold = st.sidebar.slider(
        "Risk Threshold",
        0.0,
        1.0,
        default_threshold,
        0.05,
        help="Probability threshold for high-risk classification",
    )
    max_budget = st.sidebar.number_input(
        "Max Budget (USD)",
        min_value=0.0,
        value=15000.0,
        step=1000.0,
        help="Maximum mitigation budget per workflow",
    )

    # Trigger Single Order
    st.sidebar.subheader("Trigger Single Order")
    with st.sidebar.form("single_order_form"):
        order_id = st.text_input("Order ID", value="0", help="Order identifier to process")
        submitted = st.form_submit_button("Run Workflow", type="primary")

    # Run Disruption Simulator
    st.sidebar.subheader("Disruption Simulator")
    sim_count = st.sidebar.number_input("Event Count", min_value=1, max_value=50, value=3)
    sim_trigger_workflows = st.sidebar.checkbox("Trigger Workflows", value=False)
    sim_button = st.sidebar.button("Run Simulator", type="secondary")

    return {
        "health_placeholder": health_placeholder,
        "use_fake_llm": use_fake_llm,
        "risk_threshold": risk_threshold,
        "max_budget": max_budget,
        "order_id": order_id,
        "submitted": submitted,
        "sim_count": sim_count,
        "sim_trigger_workflows": sim_trigger_workflows,
        "sim_button": sim_button,
    }


def render_kpi_strip(metrics: dict[str, Any]) -> None:
    """Render KPI metrics strip."""
    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.metric("Total Workflows", metrics["total_workflows"])
    with col2:
        st.metric("Pending Approvals", metrics["pending_approvals"])
    with col3:
        st.metric("Executed Plans", metrics["executed_plans"])
    with col4:
        st.metric("Total Mitigation Cost", f"${metrics['total_mitigation_cost_usd']:,.0f}")
    with col5:
        st.metric("Delay Days Saved", f"{metrics['total_delay_days_saved']:.1f}")
    with col6:
        net_avoided = metrics.get("net_cost_avoided_usd")
        if net_avoided is not None:
            st.metric("Net Cost Avoided vs No Action", f"${net_avoided:,.0f}")
        else:
            st.metric("Net Cost Avoided vs No Action", "N/A")
        # Show note as caption
        note = metrics.get("net_cost_avoided_note", "")
        if note:
            st.caption(note)


def _render_risk_details(risk_result: dict[str, Any]) -> None:
    """Render risk probability and SHAP drivers."""
    st.write(f"**Risk Probability:** {risk_result.get('probability', 0):.1%}")
    st.write(f"**Anomaly Score:** {risk_result.get('anomaly_score', 0):.3f}")

    # Display structured SHAP drivers if available
    if risk_result.get("shap_drivers"):
        st.write("**SHAP Drivers:**")
        for driver in risk_result["shap_drivers"]:
            direction_icon = "🔴" if driver.get("direction") == "increases" else "🟢"
            st.write(
                f"  {direction_icon} {driver.get('feature_name')}: {driver.get('shap_value', 0):.3f} ({driver.get('direction')})"
            )
    elif risk_result.get("top_3_shap_reasons"):
        st.write("**Top SHAP Drivers (legacy):**")
        for reason in risk_result["top_3_shap_reasons"]:
            st.write(f"  - {reason}")


def _render_root_cause_and_news(detail: dict[str, Any]) -> None:
    """Render root cause summary and retrieved news events."""
    if detail.get("root_cause_summary"):
        st.write("**Root Cause Summary:**")
        st.write(detail["root_cause_summary"])

    # Display retrieved news events
    if detail.get("news_events"):
        st.write("**Retrieved News Events:**")
        for event in detail["news_events"]:
            # Check if this is a simulated scenario event
            source_name = event.get("source_name", "")
            is_simulated = source_name == "Simulated scenario library"
            badge = " 🏷️ **Simulated scenario**" if is_simulated else ""
            st.write(
                f"  - **{event.get('title', 'N/A')}** ({event.get('event_type', 'N/A')}, {event.get('severity', 'N/A')}){badge}"
            )
            st.write(f"    {event.get('summary', 'N/A')[:200]}...")


def _render_plan_details(plan: dict[str, Any]) -> None:
    """Render plan details and mitigation options."""
    st.write(f"**Plan ID:** {plan.get('plan_id', 'N/A')}")
    st.write(f"**Status:** {plan.get('status', 'N/A')}")
    st.write(f"**Total Est. Cost:** ${plan.get('total_estimated_cost_usd', 0):,.2f}")
    st.write(
        f"**Total Est. Delay Reduction:** {plan.get('total_estimated_delay_reduction_days', 0):.1f} days"
    )

    if plan.get("options"):
        st.write("**Mitigation Options:**")
        options_df = []
        for opt in plan["options"]:
            options_df.append(
                {
                    "Action": opt.get("action_type", "N/A"),
                    "Description": opt.get("description", "N/A"),
                    "Cost (USD)": f"${opt.get('estimated_cost_usd', 0):,.0f}",
                    "Delay Reduction (days)": f"{opt.get('estimated_delay_reduction_days', 0):.1f}",
                    "Confidence": f"{opt.get('confidence', 0):.0%}",
                }
            )
        st.dataframe(options_df, use_container_width=True, hide_index=True)


def _render_approval_buttons(wf: dict[str, Any]) -> None:
    """Render approval action buttons."""
    st.write("**Operator Comments**")
    comments = st.text_area(
        "Comments",
        key=f"comments_{wf['thread_id']}",
        placeholder="Enter approval comments...",
        label_visibility="collapsed",
    )

    btn_col1, btn_col2, btn_col3 = st.columns(3)

    with btn_col1:
        if st.button(
            "Approve", key=f"approve_{wf['thread_id']}", type="primary", use_container_width=True
        ):
            asyncio.run(_handle_approval(wf["thread_id"], "approve", comments))

    with btn_col2:
        if st.button("Reject", key=f"reject_{wf['thread_id']}", use_container_width=True):
            asyncio.run(_handle_approval(wf["thread_id"], "reject", comments))

    with btn_col3:
        if st.button("Request Changes", key=f"changes_{wf['thread_id']}", use_container_width=True):
            asyncio.run(_handle_approval(wf["thread_id"], "request_changes", comments))


async def _handle_approval(thread_id: str, decision: str, comments: str) -> None:
    """Handle approval button click."""
    async with httpx.AsyncClient(timeout=60.0) as req_client:
        try:
            result = await req_client.post(
                f"{API_URL}/workflows/{thread_id}/approve",
                json={
                    "decision": decision,
                    "decided_by": "Control Tower Operator",
                    "comments": comments,
                },
                timeout=60.0,
            )
            if result.status_code == HTTP_OK:
                st.success(f"Workflow {decision}d successfully!")
                st.rerun()
            else:
                st.error(f"Failed: {result.text}")
        except Exception as e:
            st.error(f"Error: {e}")


def _fetch_workflow_detail(thread_id: str) -> Any:
    """Fetch workflow details (sync wrapper for async function)."""
    return asyncio.run(api_get(f"/workflows/{thread_id}"))


def _fetch_events() -> Any:
    """Fetch events (sync wrapper for async function)."""
    return asyncio.run(api_get("/events?limit=50"))


def _fetch_workflow_detail_async(thread_id: str) -> Any:
    """Fetch workflow details async."""
    return asyncio.run(api_get(f"/workflows/{thread_id}"))


def render_approval_queue(workflows: list[dict[str, Any]]) -> None:
    """Render HITL approval queue tab."""
    st.subheader("HITL Approval Queue")

    pending = [w for w in workflows if w.get("status") == "awaiting_approval"]

    if not pending:
        st.info("No workflows awaiting approval.")
        return

    # Sort by Value at Risk (descending)
    pending = sort_by_value_at_risk(pending)

    for wf in pending:
        var = compute_value_at_risk(wf)
        with st.expander(
            f"Workflow: {wf['thread_id']} | Order: {wf['order_id']} | "
            f"Risk: {wf.get('risk_probability', 0):.1%} | "
            f"Value at Risk: ${var:,.0f}"
        ):
            col1, col2 = st.columns([2, 1])

            with col1:
                # Fetch full workflow details
                detail = st.session_state.get(f"wf_detail_{wf['thread_id']}")
                if not detail:
                    detail = _fetch_workflow_detail_async(wf["thread_id"])
                    if detail:
                        st.session_state[f"wf_detail_{wf['thread_id']}"] = detail
                    else:
                        detail = {
                            "plan": None,
                            "risk_result": None,
                            "root_cause_summary": "Loading...",
                        }

                if detail.get("risk_result"):
                    _render_risk_details(detail["risk_result"])

                _render_root_cause_and_news(detail)

                if detail.get("plan"):
                    _render_plan_details(detail["plan"])

            with col2:
                _render_approval_buttons(wf)


def _render_workflow_basic_info(detail: dict[str, Any]) -> None:
    """Render basic workflow information."""
    st.write("**Workflow Status:**", detail.get("status", "N/A"))
    st.write("**Order ID:**", detail.get("order_id", "N/A"))
    st.write("**Created:**", detail.get("created_at", "N/A"))
    st.write("**Updated:**", detail.get("updated_at", "N/A"))


def _render_risk_and_shap(risk_result: dict[str, Any]) -> None:
    """Render risk probability and SHAP drivers."""
    st.write("**Risk Probability:**", f"{risk_result.get('probability', 0):.1%}")
    st.write("**Anomaly Score:**", f"{risk_result.get('anomaly_score', 0):.3f}")

    # Display structured SHAP drivers if available
    if risk_result.get("shap_drivers"):
        st.write("**SHAP Drivers:**")
        for driver in risk_result["shap_drivers"]:
            direction_icon = "🔴" if driver.get("direction") == "increases" else "🟢"
            st.write(
                f"  {direction_icon} {driver.get('feature_name')}: {driver.get('shap_value', 0):.3f} ({driver.get('direction')})"
            )
    elif risk_result.get("top_3_shap_reasons"):
        st.write("**Top SHAP Drivers (legacy):**")
        for reason in risk_result["top_3_shap_reasons"]:
            st.write(f"  - {reason}")


def _render_plan_info(plan: dict[str, Any]) -> None:
    """Render plan information and mitigation options."""
    st.write("**Plan Status:**", plan.get("status", "N/A"))
    st.write("**Total Cost:**", f"${plan.get('total_estimated_cost_usd', 0):,.2f}")
    st.write(
        "**Delay Reduction:**", f"{plan.get('total_estimated_delay_reduction_days', 0):.1f} days"
    )

    if plan.get("options"):
        st.write("**Mitigation Options:**")
        options_df = []
        for opt in plan["options"]:
            options_df.append(
                {
                    "Action": opt.get("action_type", "N/A"),
                    "Description": opt.get("description", "N/A"),
                    "Cost (USD)": f"${opt.get('estimated_cost_usd', 0):,.0f}",
                    "Delay Reduction (days)": f"{opt.get('estimated_delay_reduction_days', 0):.1f}",
                    "Confidence": f"{opt.get('confidence', 0):.0%}",
                }
            )
        st.dataframe(options_df, use_container_width=True, hide_index=True)


def _render_agent_traces(traces: list[dict[str, Any]]) -> None:
    """Render agent traces table."""
    if traces:
        trace_data = []
        for t in traces:
            trace_data.append(
                {
                    "Agent": t.get("agent_name", "N/A"),
                    "Status": t.get("status", "N/A"),
                    "Latency (ms)": f"{t.get('duration_ms', 0):.1f}",
                    "LLM Calls": t.get("llm_calls", 0),
                    "Tokens": t.get("tokens_used", 0),
                }
            )
        st.dataframe(trace_data, use_container_width=True, hide_index=True)
    else:
        st.info("No traces available")


def render_workflow_inspector(workflows: list[dict[str, Any]]) -> None:
    """Render workflow & trace inspector tab."""
    st.subheader("Workflow & Trace Inspector")

    if not workflows:
        st.info("No workflows available.")
        return

    # Select workflow
    options = {
        f"{w['thread_id']} ({w['order_id']}) - {w['status']}": w["thread_id"] for w in workflows
    }
    selected_label = st.selectbox("Select Workflow", list(options.keys()))
    thread_id = options[selected_label]

    # Fetch details
    detail = _fetch_workflow_detail(thread_id)

    if not detail or (isinstance(detail, dict) and "error" in detail):
        error_msg = (
            detail.get("error", "Unknown error") if isinstance(detail, dict) else "Unknown error"
        )
        st.error(f"Failed to load workflow details: {error_msg}")
        return

    # Display details
    col1, col2 = st.columns([1, 1])

    with col1:
        _render_workflow_basic_info(detail)

        if detail.get("risk_result"):
            _render_risk_and_shap(detail["risk_result"])

        if detail.get("root_cause_summary"):
            st.write("**Root Cause Summary:**")
            st.write(detail["root_cause_summary"])

        # Display retrieved news events
        if detail.get("news_events"):
            st.write("**Retrieved News Events:**")
            for event in detail["news_events"]:
                source_name = event.get("source_name", "")
                is_simulated = source_name == "Simulated scenario library"
                badge = " 🏷️ **Simulated scenario**" if is_simulated else ""
                st.write(
                    f"  - **{event.get('title', 'N/A')}** ({event.get('event_type', 'N/A')}, {event.get('severity', 'N/A')}){badge}"
                )
                st.write(f"    {event.get('summary', 'N/A')[:200]}...")

        if detail.get("plan"):
            _render_plan_info(detail["plan"])

        if detail.get("execution_summary"):
            st.write("**Execution Summary:**")
            st.write(detail["execution_summary"])

    with col2:
        st.write("**Agent Traces**")
        _render_agent_traces(detail.get("traces", []))


def render_event_stream() -> None:
    """Render live event stream tab."""
    st.subheader("Live Event Stream")

    col1, col2 = st.columns([4, 1])
    with col2:
        if st.button("Refresh", type="secondary"):
            st.rerun()

    events_data = _fetch_events()

    if events_data and events_data.get("events"):
        events = events_data["events"]
        st.write(f"Showing {len(events)} of {events_data.get('total', 0)} total events")

        for event in events:
            ts = event.get("timestamp", "")
            if ts:
                try:
                    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
                    ts_str = dt.strftime("%H:%M:%S")
                except Exception:
                    ts_str = ts
            else:
                ts_str = "N/A"

            with st.expander(
                f"[{ts_str}] {event.get('event_type', 'N/A')} - Order: {event.get('order_id', 'N/A')}"
            ):
                st.json(event)
    else:
        st.info("No events available")


# ============================================================================
# Main App
# ============================================================================


def main() -> None:
    """Main Streamlit application entrypoint."""
    st.set_page_config(
        page_title="Supply Chain Control Tower",
        page_icon="🏭",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("🏭 Supply Chain Control Tower")
    st.caption("Multi-agent, human-in-the-loop control tower for electronic component distribution")

    # Render sidebar and get settings
    sidebar = render_sidebar()

    # Check API health
    health = None
    with contextlib.suppress(Exception):
        health = asyncio.run(api_get("/health"))

    if health and not (isinstance(health, dict) and "error" in health):
        sidebar["health_placeholder"].success(
            f"✅ Healthy | Active: {health.get('active_workflows', 0)} | Pending: {health.get('pending_approvals', 0)}"
        )
    else:
        sidebar["health_placeholder"].error("❌ API Unavailable")

    # Handle single order workflow trigger
    if sidebar["submitted"]:
        try:
            result = asyncio.run(
                api_post(
                    "/workflows/run",
                    {
                        "order_id": sidebar["order_id"],
                        "risk_threshold": sidebar["risk_threshold"],
                        "max_budget_usd": sidebar["max_budget"],
                        "use_fake_llm": sidebar["use_fake_llm"],
                    },
                )
            )
            if result and "error" not in result:
                st.success(
                    f"Workflow started: {result.get('thread_id')} - Status: {result.get('status')}"
                )
                st.rerun()
            else:
                error_msg = result.get("error", "Unknown error") if result else "Unknown error"
                st.error(f"Failed to start workflow: {error_msg}")
        except Exception as e:
            st.error(f"Error: {e}")

    # Handle simulator trigger
    if sidebar["sim_button"]:
        try:
            result = asyncio.run(
                api_post(
                    "/sim/trigger",
                    {
                        "count": sidebar["sim_count"],
                        "trigger_workflows": sidebar["sim_trigger_workflows"],
                        "use_fake_llm": sidebar["use_fake_llm"],
                    },
                )
            )
            if result and "error" not in result:
                st.success(
                    f"Simulator completed: {result['events_generated']} events, {result['workflows_triggered']} workflows triggered"
                )
                st.rerun()
            else:
                error_msg = result.get("error", "Unknown error") if result else "Unknown error"
                st.error(f"Failed to run simulator: {error_msg}")
        except Exception as e:
            st.error(f"Error: {e}")

    # Fetch workflows for tabs
    workflows: list[dict[str, Any]] = []
    with contextlib.suppress(Exception):
        workflows_result = asyncio.run(api_get("/workflows"))
        if workflows_result and not (
            isinstance(workflows_result, dict) and "error" in workflows_result
        ):
            workflows = workflows_result or []

    # Compute and render KPIs
    metrics = compute_kpi_metrics(workflows)
    render_kpi_strip(metrics)

    # Tabs
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📋 HITL Approval Queue",
            "🔍 Workflow & Trace Inspector",
            "📡 Live Event Stream",
            "📊 Scenario What-If",
        ]
    )

    with tab1:
        render_approval_queue(workflows)

    with tab2:
        render_workflow_inspector(workflows)

    with tab3:
        render_event_stream()

    with tab4:
        render_scenario_tab()


if __name__ == "__main__":
    main()
