# Optimizer Documentation

> OR-Tools CP-SAT mitigation optimizer for cost-optimal supply chain disruption mitigation.

---

## Overview

The optimizer uses **OR-Tools CP-SAT** to solve a constrained integer programming problem: select mitigation actions for flagged orders that minimize total expected cost (mitigation cost + expected residual penalty) under budget and capacity constraints.

---

## Problem Formulation

### Decision Variables
For each order `i` and mitigation action `a`:
```
x[i,a] ∈ {0, 1}  # 1 if action a selected for order i
```

### Objective
Minimize total expected cost:
```
minimize Σᵢ Σₐ x[i,a] * (cost[i,a] + expected_penalty[i,a])
```

Where:
- `cost[i,a]` = mitigation cost (fixed_fee + variable_rate * order_value)
- `expected_penalty[i,a] = late_prob[i] * max(0, delay - reduction[a]) * penalty_rate * order_value`

### Constraints

| Constraint | Formula | Description |
|------------|---------|-------------|
| **Budget** | Σᵢ Σₐ x[i,a] * cost[i,a] ≤ weekly_budget | Weekly mitigation budget |
| **Action per order** | Σₐ x[i,a] ≤ 1 | At most one action per order |
| **Supplier capacity** | Σᵢ x[i, alt_supplier=s] ≤ capacity[s] | Supplier capacity limit |
| **Min delay reduction** | Σᵢ Σₐ x[i,a] * reduction[a] ≥ min_reduction | Minimum total delay reduction |
| **Require action** | x[i,a] = 1 for required actions | If `require_action=True` |

---

## Mitigation Actions

| Action | Cost Model | Delay Reduction | Confidence |
|--------|------------|-----------------|------------|
| **Expedite Shipping** | fixed + variable_rate × order_value | 3.0 days | 0.85 |
| **Alternate Supplier** | fixed + max(0, cost_mult - 1) × order_value | Computed from vendor late rate | 0.75 |
| **Alternate Route** | fixed + 0.12 × order_value | 5.0 days | 0.80 |
| **Inventory Reallocation** | $50 fixed | 2.0 days | 0.95 |

### Cost Formulas

```python
# Expedite Shipping
cost = EXPEDITE_FIXED_FEE_USD + EXPEDITE_VARIABLE_RATE * order_value_usd
delay_reduction = EXPEDITE_DELAY_REDUCTION_DAYS

# Alternate Supplier
cost = ALTERNATE_SUPPLIER_FIXED_FEE_USD + max(0, cost_multiplier - 1) * order_value_usd
delay_reduction = base_delay * max(0, (pool_late_rate - vendor_late_rate) / pool_late_rate)

# Alternate Route
cost = ALTERNATE_ROUTE_FIXED_FEE_USD + ALTERNATE_ROUTE_VARIABLE_RATE * order_value_usd
delay_reduction = ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS

# Inventory Reallocation
cost = INVENTORY_REALLOCATION_FIXED_FEE_USD
delay_reduction = INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS
```

---

## CP-SAT Formulation

### Integer Scaling
| Constant | Value | Purpose |
|----------|-------|---------|
| `COST_SCALE` | 100 | USD → cents (integer) |
| `DELAY_SCALE` | 100 | Days → hundredths (integer) |

### CP-SAT Model Building
```python
from ortools.sat.python import cp_model

model = cp_model.CpModel()

# Decision variables
x = {}
for order_id, options in problems:
    for opt in options:
        x[(order_id, opt.action_id)] = model.NewBoolVar(f"x_{order_id}_{opt.action_id}")

# Budget constraint
model.Add(sum(x[k] * cost for k, cost in costs.items()) <= BUDGET * COST_SCALE)

# One action per order
for order_id in order_ids:
    model.Add(sum(x[(oid, a)] for a in actions[order_id]) <= 1)

# Objective
model.Minimize(sum(x[k] * (cost + expected_penalty) for k in x))
```

---

## Cost Model Assumptions

### SLA Penalty
```python
SLA_PENALTY_RATE_PER_DAY = 0.10  # 10% of order value per day
```
- Based on typical SLA contracts in electronics distribution
- Penalty = `order_value_usd * SLA_PENALTY_RATE_PER_DAY * delay_days`

### Delay Reduction
- **Expedite**: Fixed 3 days reduction
- **Alternate Supplier**: Based on vendor late rate improvement
- **Alternate Route**: Fixed 5 days
- **Inventory**: 2 days (immediate dispatch)

### Cost Components

| Component | Formula |
|-----------|---------|
| **Action Cost** | `fixed_fee + variable_rate * order_value_usd` |
| **Expected Penalty (No Mitigation)** | `late_prob * expected_delay * penalty_rate * order_value` |
| **Expected Penalty (Mitigated)** | `late_prob * max(0, delay - reduction) * penalty_rate * order_value` |
| **Total Objective** | `action_cost + expected_penalty_mitigated` |

---

## Solver Configuration

### CP-SAT Parameters
```python
solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 30.0
solver.parameters.num_search_workers = 8
solver.parameters.log_search_progress = False
solver.parameters.cp_model_probing_level = 2
```

### Solver Status
| Status | Meaning |
|--------|---------|
| `OPTIMAL` | Proven optimal solution |
| `FEASIBLE` | Feasible solution found (not proven optimal) |
| `INFEASIBLE` | No solution satisfies constraints |
| `MODEL_INVALID` | Model error |

---

## Mitigation Options (`optimizer/options.py`)

### `build_mitigation_options()`
Central function to build all mitigation options for an order.

```python
def build_mitigation_options(
    order_context: OrderContext,
    delay_stats: dict[str, float],
    supplier_pool: pd.DataFrame,
) -> list[MitigationOption]:
    """Build all available mitigation options for an order."""
```

### Action Availability
| Condition | Available Actions |
|-----------|-------------------|
| Always | Expedite Shipping |
| Supplier pool has better vendor | Alternate Supplier |
| Order has routing alternative | Alternate Route |
| Inventory available in region | Inventory Reallocation |

### Supplier Selection (Alternate Supplier)
```python
def get_best_supplier(supplier_pool, region, category):
    # Filter by region & category
    candidates = pool[(pool.region == region) & (pool.category == category)]
    # Select best on-time rate
    return candidates.loc[candidates["on_time_rate"].idxmax()]
```

### Cost Calculation (Alternate Supplier)
```python
# Variable rate = max(0, supplier_cost_multiplier - 1)
variable_rate = max(0, supplier.unit_cost_multiplier - 1)
cost = FIXED_FEE + variable_rate * order_value_usd
```

---

## Cost Model Assumptions (`optimizer/assumptions.py`)

| Parameter | Default | Description |
|-----------|---------|-------------|
| `SLA_PENALTY_RATE_PER_DAY` | 0.10 | 10% of order value/day |
| `C_FALSE_DEFAULT` | 10.0 | False alarm cost ($) |
| `REVIEW_CAPACITY_SHARE` | 0.20 | Max 20% orders flagged |
| `EXPEDITE_FIXED_FEE_USD` | 150.0 | Expedite fixed cost |
| `EXPEDITE_VARIABLE_RATE` | 0.20 | 20% of order value |
| `EXPEDITE_DELAY_REDUCTION_DAYS` | 3.0 | Days saved by expedite |
| `ALTERNATE_SUPPLIER_FIXED_FEE_USD` | 1000.0 | Supplier switch cost |
| `ALTERNATE_ROUTE_FIXED_FEE_USD` | 200.0 | Route change cost |
| `ALTERNATE_ROUTE_VARIABLE_RATE` | 0.12 | 12% of order value |
| `INVENTORY_REALLOCATION_FIXED_FEE_USD` | 50.0 | Warehouse pick/pack |

### Delay Statistics
Loaded from `models/delay_stats.json` (computed from TRAIN split):
```json
{
  "Standard": 5.0,
  "Express": 3.0,
  "Overnight": 1.0,
  "Standard Class": 5.0,
  "Express Class": 3.0,
  "First Class": 2.0,
  "Second Class": 4.0
}
```

---

## CP-SAT Solver

### Solver Configuration
```python
from ortools.sat.python import cp_model

solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 30.0
solver.parameters.num_search_workers = 8
solver.parameters.log_search_progress = False
```

### Solver Status Codes
| Status | Description |
|--------|-------------|
| `OPTIMAL` | Proven optimal |
| `FEASIBLE` | Feasible (not proven optimal) |
| `INFEASIBLE` | No solution |
| `MODEL_INVALID` | Model error |

### Solver Wrapper
```python
def solve_mitigation_plan(
    problems: list[OrderMitigationProblem],
    constraints: OptimizationConstraints,
) -> MitigationPlanResult:
    """Solve mitigation plan with CP-SAT."""
```

---

## Cost Calculation Details

### Total Objective
```
Total Cost = Mitigation Cost + Expected Residual Penalty

Expected Penalty (No Mitigation) = P(late) × E[delay|late] × Penalty Rate × Order Value

Expected Penalty (With Mitigation) = P(late) × max(0, Delay - Reduction) × Penalty Rate × Order Value

Total Cost = Mitigation Cost + P(late) × max(0, Delay - Reduction) × Penalty Rate × Order Value
```

### Decision Logic
For each action, the optimizer computes:
```
Net Benefit = (Expected Penalty No Mitigation) - (Action Cost + Expected Penalty With Mitigation)
```

Select action with **minimum total cost** (or maximum net benefit).

---

## Integer Scaling

| Constant | Value | Purpose |
|----------|-------|---------|
| `COST_SCALE` | 100 | USD → cents |
| `DELAY_SCALE` | 100 | Days → hundredths |

### Rounding
```python
# USD → cents
cost_cents = round(cost_usd * COST_SCALE)

# Days → hundredths
delay_hundredths = round(delay_days * DELAY_SCALE)
```

### Tolerance
- Cost: ±0.5 cents per order
- Delay: ±0.005 days per order
- Total objective tolerance: N × (0.005 × max_penalty + 0.005)

---

## Testing

```bash
# Run optimizer tests
uv run pytest tests/test_optimizer.py -v

# Brute-force validation
uv run pytest tests/test_optimizer_bruteforce.py -v
```

### Brute-Force Validation
Compares CP-SAT results with exhaustive enumeration on small instances (≤6 orders × 3 options):
```python
# test_optimizer_bruteforce.py
for _ in range(50):
    cp_sat_result = solve_mitigation_plan(...)
    brute_force_result = brute_force_solve(...)
    assert abs(cp_sat_obj - brute_obj) < TOLERANCE
```

---

## Extending the Optimizer

### Adding a New Action
1. Add constants to `optimizer/assumptions.py`
2. Add option builder in `optimizer/options.py::build_mitigation_options()`
3. Add MCP tool in `mcp_servers/supply_chain_server.py`
4. Add Pydantic model in `schemas/__init__.py` if needed
4. Run tests: `make test`

### Custom Constraints
```python
class OptimizationConstraints:
    weekly_budget_usd: float = 50000.0
    min_delay_reduction_days: float = 0.0
    require_action: bool = False
    action_limits: dict[str, int] = {}  # max per action type
```

---

## Related Documentation

- [Assumptions](assumptions.md) - Cost model assumptions
- [ML Pipeline](ml-pipeline.md) - Risk prediction
- [Architecture](architecture.md) - System overview
- [Agents](agents.md) - Agent workflow