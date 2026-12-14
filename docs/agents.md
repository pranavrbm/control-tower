# Agents Documentation

> LangGraph-based multi-agent workflow for the Control Tower.

---

## Overview

The agent system uses **LangGraph** to orchestrate a 5-agent workflow for supply chain disruption response:

```
Monitor → Investigator → Planner → HITL Gate → Executor
```

Each agent is a **LangGraph node** with typed state and structured I/O.

---

## State Definition (`agents/state.py`)

### `ControlTowerState`
```python
class ControlTowerState(TypedDict):
    # Input
    order_id: str
    risk_threshold: float
    max_budget_usd: float
    use_fake_llm: bool
    max_revisions: int

    # Monitor output
    risk_result: RiskResult | None

    # Investigator output
    root_cause_summary: str | None
    news_events: list[NewsEvent]

    # Planner output
    plan: Plan | None

    # HITL Gate
    approval_decision: ApprovalDecision | None
    revision_count: int

    # Executor output
    execution_summary: str | None

    # Traces
    traces: list[AgentTrace]
```

### `get_initial_state()`
```python
def get_initial_state(
    order_id: int | str,
    risk_threshold: float,
    max_budget_usd: float,
    max_revisions: int = 2,
    use_fake_llm: bool = False,
) -> ControlTowerState:
    """Create initial state for a new workflow."""
```

---

## Agent Nodes

### 1. Monitor Agent (`agents/nodes.py::monitor_node`)

**Purpose**: Predict late delivery risk using ML model + SHAP explanations.

**Input**: `order_id`, `risk_threshold`, `use_fake_llm`
**Output**: `RiskResult` (probability, anomaly_score, SHAP drivers)

**Logic**:
```python
def monitor_node(state: ControlTowerState) -> ControlTowerState:
    risk_result = predict_risk(state["order_id"])
    state["risk_result"] = risk_result
    state["traces"].append(AgentTrace(
        agent_name="monitor",
        status="success",
        ...
    ))
    return state
```

**Risk Threshold Logic**:
- `probability >= threshold` → High risk → Continue to Investigator
- `probability < threshold` → Low risk → Auto-close (Complete)

---

### 2. Investigator Agent (`agents/nodes.py::investigator_node`)

**Purpose**: Root cause analysis via Hybrid RAG (ChromaDB + BM25 + Cross-Encoder)

**Input**: `RiskResult`, order context
**Output**: `root_cause_summary`, `news_events`

**Process**:
```python
def investigator_node(state: ControlTowerState) -> ControlTowerState:
    risk_result = state["risk_result"]
    
    # 1. Build news query from top SHAP drivers
    query = build_news_query(risk_result.shap_drivers)
    
    # 2. Hybrid RAG retrieval
    news_events = search_news(query, region=order_region, k=5)
    
    # 3. LLM synthesis
    root_cause = complete_json(
        system_prompt=INVESTIGATOR_PROMPT,
        user_prompt=f"Risk: {risk_result}, News: {news_events}",
        schema=RootCauseSummary,
    )
    
    state["root_cause_summary"] = root_cause.summary
    state["news_events"] = news_events
    return state
```

**Query Building**:
```python
def build_news_query(shap_drivers: list[ShapDriver]) -> str:
    """Build news query from top SHAP drivers."""
    positive_drivers = [d for d in shap_drivers if d.direction == "increases"]
    top_drivers = positive_drivers[:2]
    return " ".join([d.feature_name for d in top_drivers])
```

---

### 3. Planner Agent (`agents/nodes.py::planner_node`)

**Purpose**: Generate mitigation plan using MCP tools + OR-Tools CP-SAT optimizer

**Input**: RiskResult, root_cause_summary, news_events, order context
**Output**: `Plan` with `MitigationOption[]`

**Process**:
```python
def planner_node(state: ControlTowerState) -> ControlTowerState:
    # 1. Get order context
    order_details = get_order_details(state["order_id"])
    
    # 2. Get mitigation options via MCP
    options = get_mitigation_options(
        order_id=state["order_id"],
        order_context=OrderContext(
            order_id=state["order_id"],
            order_value_usd=order_details["sales"],
            quantity=order_details["quantity"],
            shipping_mode=order_details["shipping_mode"],
            region=order_details["region"],
            delay_days=order_details["delay_days"],
            probability=state["risk_result"].probability,
        ),
    )
    
    # 2. Build optimization problem
    problems = build_mitigation_problems(...)
    
    # 3. Solve with OR-Tools CP-SAT
    result = solve_mitigation_plan(problems, constraints)
    
    # 4. Build Plan
    plan = Plan(
        plan_id=uuid4(),
        order_ids=[order_id],
        risk_score=risk_result.probability,
        options=selected_options,
        ...
    )
    
    state["plan"] = plan
    return state
```

**MCP Tools Used**:
- `get_order_details` - Order attributes
- `get_order_risk` - Risk prediction
- `search_disruption_news` - RAG news search
- `get_alternate_suppliers` - Supplier options
- `estimate_mitigation_cost` - Cost estimation

---

### 4. HITL Approval Gate (`agents/nodes.py::approval_gate_node`)

**Mechanism**: LangGraph `interrupt()` pauses graph execution

```python
def approval_gate_node(state: ControlTowerState) -> ControlTowerState:
    plan = state["plan"]

    # Interrupt for human review
    decision = interrupt(
        {
            "plan": plan.model_dump(),
            "message": "Please review and approve/reject/request changes",
        }
    )

    decision = ApprovalDecision(**decision)
    state["approval_decision"] = decision
    state["revision_count"] += 1

    if decision.decision == "approve":
        # Continue to executor
        pass
    elif decision.decision == "reject":
        state["plan"].status = PlanStatus.REJECTED
    elif decision.decision == "request_changes":
        state["revision_count"] += 1
        if state["revision_count"] >= state["max_revisions"]:
            state["plan"].status = PlanStatus.REJECTED
        else:
            # Loop back to planner
            pass

    return state
```

**API Endpoint**: `POST /workflows/{thread_id}/approve`
```json
{
  "decision": "approve",
  "decided_by": "Jane Operator",
  "comments": "Cost-benefit favorable"
}
```

**Revision Logic**:
- `max_revisions = 2` (default)
- On `request_changes`: increment `revision_count`, loop to Planner
- If `revision_count >= max_revisions` → auto-reject

---

### 5. Executor Agent (`agents/nodes.py::executor_node`)

**Purpose**: Simulated execution of approved plan

```python
def executor_node(state: ControlTowerState) -> ControlTowerState:
    plan = state["plan"]
    
    if plan.status != PlanStatus.APPROVED:
        return state
    
    # Simulated execution
    total_cost = sum(opt.estimated_cost_usd for opt in plan.options)
    total_delay_reduction = sum(opt.estimated_delay_reduction_days for opt in plan.options)
    
    execution_summary = ExecutionSummary(
        plan_id=plan.plan_id,
        actions_executed=[opt.action_id for opt in plan.options],
        total_cost_usd=total_cost,
        total_delay_reduction_days=total_delay_reduction,
        status="completed",
    )
    
    state["execution_summary"] = execution_summary
    state["plan"].status = PlanStatus.EXECUTED
    
    return state
```

---

## Graph Construction (`agents/graph.py`)

### Graph Structure
```python
def build_control_tower_graph(
    checkpointer: BaseCheckpointSaver = None,
) -> CompiledStateGraph:
    
    graph = StateGraph(ControlTowerState)
    
    # Nodes
    graph.add_node("monitor", monitor_node)
    graph.add_node("investigator", investigator_node)
    graph.add_node("planner", planner_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("executor", executor_node)
    
    # Edges
    graph.add_edge(START, "monitor")
    graph.add_conditional_edges(
        "monitor",
        lambda s: "continue" if s["risk_result"].probability >= s["risk_threshold"] else "end",
        {"continue": "investigator", "end": END},
    )
    graph.add_edge("investigator", "planner")
    graph.add_edge("planner", "approval_gate")
    graph.add_conditional_edges(
        "approval_gate",
        lambda s: s["approval_decision"].decision if s.get("approval_decision") else "reject",
        {
            "approve": "executor",
            "reject": END,
            "request_changes": "planner",
        },
    )
    graph.add_edge("executor", END)
    
    return graph.compile(checkpointer=checkpointer)
```

### Checkpointing
- **MemorySaver**: In-memory (dev)
- **PostgreSQL**: Production (via `langgraph.checkpoint.postgres`)

### Resuming Workflows
```python
async def resume_workflow(
    thread_id: str,
    decision: ApprovalDecision,
    graph: CompiledStateGraph,
) -> dict:
    return await graph.ainvoke(
        Command(resume=decision.model_dump()),
        config={"configurable": {"thread_id": thread_id}},
    )
```

---

## State Management

### Traces
Each agent appends an `AgentTrace` to `state["traces"]`:
```python
@dataclass
class AgentTrace:
    trace_id: UUID
    agent_name: str
    run_id: UUID
    input_data: dict
    output_data: dict
    tools_used: list[str]
    llm_calls: int
    tokens_used: int
    duration_ms: float
    status: Literal["success", "error", "partial"]
    error_message: str | None
    started_at: datetime
    completed_at: datetime | None
```

### Trace Merging
```python
def _merge_traces(existing: list[AgentTrace], new: list[AgentTrace]) -> list[AgentTrace]:
    seen = {t.model_dump_json() for t in existing}
    merged = list(existing)
    for trace in new:
        if trace.model_dump_json() not in seen:
            seen.add(trace.model_dump_json())
            merged.append(trace)
    return merged
```

---

## Running Workflows

### `run_workflow()`
```python
async def run_workflow(
    order_id: int | str,
    thread_id: str,
    use_fake_llm: bool = False,
    max_budget_usd: float = 15000.0,
    risk_threshold: float | None = None,
    graph: CompiledStateGraph = None,
) -> dict:
    """Run a new workflow for an order."""
```

### Resume Workflow
```python
async def resume_workflow(
    thread_id: str,
    decision: ApprovalDecision,
    graph: CompiledStateGraph,
) -> dict:
    """Resume a paused workflow after HITL decision."""
```

### CLI Demo
```bash
uv run python -m control_tower.agents.graph
```

---

## Prompts

### Investigator Prompt
```python
INVESTIGATOR_PROMPT = """
You are a supply chain investigator. Given risk factors and news events,
provide a concise root cause summary for the disruption risk.

Focus on:
1. Primary disruption type (port, weather, geopolitical, supplier, etc.)
2. Affected regions/countries
3. Expected impact on shipments
4. Confidence level
"""
```

### Planner Prompt
```python
PLANNER_PROMPT = """
You are a supply chain planner. Given risk factors, news events, and mitigation options,
create a cost-optimal mitigation plan under budget constraints.

Available actions: expedite_shipping, alternate_supplier, alternate_route, inventory_reallocation

Return a structured Plan with selected options and justification.
"""
```

---

## Testing

```bash
# Run agent tests
uv run pytest tests/test_agents.py -v

# Specific tests
uv run pytest tests/test_agents.py::TestMonitorNode -v
uv run pytest tests/test_agents.py::TestGraphIntegration -v

# Run with coverage
make test
```

### Key Test Cases
| Test | Description |
|------|-------------|
| `test_low_risk_short_circuit` | Low risk → auto close |
| `test_high_risk_pauses_at_approval_gate` | High risk → HITL pause |
| `test_resume_approve_reaches_executor` | Approve → executor runs |
| `test_resume_reject_skips_executor` | Reject → skip executor |
| `test_resume_request_changes_first_revision` | Changes → planner revises |
| `test_resume_request_changes_max_revisions` | Max revisions → auto reject |

---

## Extending Agents

### Adding a New Node
1. Create node function in `agents/nodes.py`
2. Add to graph in `agents/graph.py`
3. Update state schema if needed
3. Add tests in `tests/test_agents.py`

### Custom Prompt
```python
CUSTOM_PROMPT = """
You are a {role}. Given {context}, provide {output_format}.
"""
```

### Adding Tools
```python
from control_tower.mcp_servers.supply_chain_server import get_order_details

# In node:
order_details = get_order_details(order_id)
```

---

## Related Documentation

- [Architecture](architecture.md) - System overview
- [ML Pipeline](ml-pipeline.md) - Risk prediction
- [RAG System](rag.md) - Hybrid retrieval
- [Optimizer](optimizer.md) - CP-SAT optimizer
- [API](api.md) - API endpoints
- [Configuration](config.md) - Environment setup