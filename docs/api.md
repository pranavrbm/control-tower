# API Reference

> FastAPI REST API for the Control Tower.

---

## Base URL

```
Local:  http://localhost:8000
Docker: http://localhost:8000 (API), http://localhost:8501 (Dashboard)
```

All endpoints are mounted at root `/` (no `/api/v1` prefix).

---

## Authentication

Currently no authentication required for development. Add authentication middleware for production.

---

## Endpoints

### Health Check

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "active_workflows": 0,
  "pending_approvals": 0,
  "langfuse_enabled": true
}
```

---

### Workflows

#### Start Workflow

```http
POST /workflows/run
Content-Type: application/json

{
  "order_id": "0",
  "thread_id": "optional-custom-id",
  "risk_threshold": 0.844,
  "max_budget_usd": 15000.0,
  "use_fake_llm": true
}
```

**Response:**
```json
{
  "thread_id": "wf-a1b2c3d4e5f6",
  "status": "awaiting_approval",
  "risk_result": {
    "order_id": "0",
    "probability": 0.85,
    "anomaly_score": -1.2,
    "top_3_shap_reasons": [...],
    "shap_drivers": [...]
  },
  "plan": { "plan_id": "...", "status": "pending_approval", ... },
  "root_cause_summary": "Port congestion in Shanghai...",
  "interrupt_payload": { "plan": { ... } },
  "traces": [...],
  "created_at": "2024-01-15T10:30:00Z"
}
```

**Status Values:**
- `completed` — Low risk, auto-closed
- `awaiting_approval` — High risk, paused for HITL
- `rejected` — Plan rejected
- `executing` — Plan execution in progress
- `completed` — Plan executed
- `error` — Workflow failed

---

#### List Workflows

```http
GET /workflows?status=awaiting_approval
```

**Query Parameters:**
- `status` (optional): Filter by status (`completed`, `awaiting_approval`, `rejected`, `executing`)

**Response:** `list[WorkflowSummary]`

---

#### Get Workflow Detail

```http
GET /workflows/{thread_id}
```

**Response:** `WorkflowDetailResponse` with full traces, plan, risk result, root cause.

---

#### Approve / Reject / Request Changes

```http
POST /workflows/{thread_id}/approve
Content-Type: application/json

{
  "decision": "approve",
  "decided_by": "Jane Operator",
  "comments": "Cost-benefit favorable"
}
```

**Decision Values:** `approve`, `reject`, `request_changes`

**Response:** `ApprovalResponse` with updated workflow status.

---

### Simulation

#### Trigger Disruption Simulator

```http
POST /sim/trigger
Content-Type: application/json

{
  "count": 3,
  "trigger_workflows": false,
  "use_fake_llm": true
}
```

**Response:**
```json
{
  "events_generated": 3,
  "workflows_triggered": 0,
  "results": [...]
}
```

---

### Events

#### Get Recent Events

```http
GET /events?limit=50
```

**Query Parameters:**
- `limit` (1-200, default 50)

**Response:** `EventResponse` with events list and total count.

---

### Scenarios

#### List Scenarios

```http
GET /scenarios
```

**Response:** `list[ScenarioSummary]`

#### Run Scenario

```http
POST /scenarios/run
Content-Type: application/json

{
  "scenario_name": "port_congestion_shanghai",
  "weekly_budget_usd": 50000.0,
  "risk_threshold": 0.844,
  "inject_events": true
}
```

**Response:** `ScenarioRunResponse` with before/after comparison, optimization details.

---

## Error Responses

All errors follow standard format:

```json
{
  "error": "http_error",
  "message": "Workflow wf-xyz not found",
  "details": {"status_code": 404}
}
```

| Status | Code | Meaning |
|--------|------|---------|
| 400 | `http_error` | Invalid request body |
| 404 | `http_error` | Resource not found |
| 409 | `http_error` | Conflict (e.g., workflow not awaiting approval) |
| 500 | `internal_error` | Server error |

---

## Error Handling

| Exception | HTTP Status | Error Code |
|-----------|-------------|------------|
| `HTTPException` | 4xx | `http_error` |
| `ValueError` (validation) | 400 | `http_error` |
| `KeyError` (not found) | 404 | `http_error` |
| `Exception` (unhandled) | 500 | `internal_error` |

---

## Request/Response Models

### WorkflowRunRequest
```json
{
  "order_id": "0",
  "thread_id": "optional",
  "risk_threshold": 0.844,
  "max_budget_usd": 15000.0,
  "use_fake_llm": true
}
```

### WorkflowRunResponse
```json
{
  "thread_id": "wf-...",
  "status": "awaiting_approval",
  "risk_result": { "order_id": "0", "probability": 0.85, ... },
  "plan": { "plan_id": "...", "status": "pending_approval" },
  "root_cause_summary": "...",
  "interrupt_payload": { "plan": {...} },
  "traces": [...],
  "created_at": "2024-01-15T10:30:00Z"
}
```

### WorkflowSummary
```json
{
  "thread_id": "wf-...",
  "order_id": "0",
  "status": "awaiting_approval",
  "risk_probability": 0.85,
  "total_cost_usd": 5000.0,
  "created_at": "2024-01-15T10:30:00Z",
  "updated_at": "2024-01-15T10:35:00Z"
}
```

### WorkflowDetailResponse
```json
{
  "thread_id": "wf-...",
  "order_id": "0",
  "status": "awaiting_approval",
  "risk_result": {...},
  "plan": {...},
  "root_cause_summary": "...",
  "execution_summary": "...",
  "traces": [...],
  "created_at": "...",
  "updated_at": "..."
}
```

### ApprovalRequest
```json
{
  "decision": "approve",
  "decided_by": "Jane Operator",
  "comments": "Cost-benefit favorable"
}
```

### ApprovalResponse
```json
{
  "thread_id": "wf-...",
  "status": "completed",
  "plan": {...},
  "execution_summary": "...",
  "traces": [...],
  "updated_at": "2024-01-15T10:35:00Z"
}
```

### ScenarioRunRequest
```json
{
  "scenario_name": "port_congestion_shanghai",
  "weekly_budget_usd": 50000.0,
  "risk_threshold": 0.844,
  "inject_events": true
}
```

### ScenarioRunResponse
```json
{
  "scenario_name": "port_congestion_shanghai",
  "scenario_display_name": "Shanghai Port Closure",
  "affected_order_ids": [...],
  "newly_flagged_order_ids": [...],
  "value_at_risk_before_usd": 1000000.0,
  "value_at_risk_after_usd": 800000.0,
  "plan_cost_usd": 50000.0,
  "delay_days_avoided": 42.5,
  "orders_before": [...],
  "orders_after": [...],
  "optimization_explanation": "...",
  "simulated_events_injected": 3,
  "run_timestamp": "2024-01-15T10:30:00Z"
}
```

### HealthResponse
```json
{
  "status": "healthy",
  "active_workflows": 2,
  "pending_approvals": 1,
  "langfuse_enabled": true
}
```

### EventResponse
```json
{
  "events": [...],
  "total": 150
}
```

### Event (ControlTowerEvent)
```json
{
  "event_id": "uuid",
  "event_type": "workflow.started",
  "order_id": "0",
  "payload": {...},
  "timestamp": "2024-01-15T10:30:00Z"
}
```

---

## Rate Limiting

Not implemented in development. Add rate limiting middleware for production.

---

## CORS

Enabled for all origins (`*`) in development. Configure for production.