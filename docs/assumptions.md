# Cost Model Assumptions

> **IMPORTANT**: All parameters documented below are **assumptions, not observed facts**. They are grounded in stated logistics rationale and should be calibrated with real operational data before production use. Do not tune defaults to make any particular policy look better.

This document describes the centralized cost-model assumptions used by the Control Tower mitigation optimizer. All constants are defined in `optimizer/assumptions.py` and imported by:
- `mcp_servers/supply_chain_server.py` (MCP tool `estimate_mitigation_cost`)
- `eval/benchmark.py` (offline evaluation policies)
- `agents/nodes.py` (planner node)

---

## SLA Penalty Model

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `SLA_PENALTY_RATE_PER_DAY` | 0.10 (10% of order value per day) | Typical SLA contracts in electronics distribution penalize 5–15% of order value per day of delay. Default 10% is a mid-range assumption. Multiplied by `order_value_usd` to get $/day. |

---

## Mitigation Action Cost Models

All action costs follow: **`cost_usd = fixed_fee_usd + variable_rate * order_value_usd`**

This ensures decisions vary with order value and risk.

### Expedite Shipping

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `EXPEDITE_FIXED_FEE_USD` | $150.00 | Fixed handling fee for documentation, customs re-filing, carrier change paperwork. |
| `EXPEDITE_VARIABLE_RATE` | 0.20 (20% of order value) | Air freight vs ocean premium: typically 15–35% of cargo value due to higher $/kg rates. |
| `EXPEDITE_DELAY_REDUCTION_DAYS` | 3.0 days | Air freight vs ocean saves ~5–10 days transit, but last-mile and customs still apply. Net reduction typically 3–5 days. |
| `EXPEDITE_CONFIDENCE` | 0.85 | Carrier reliability for air freight is high but not guaranteed (weather, capacity). |

### Alternate Supplier

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `ALTERNATE_SUPPLIER_FIXED_FEE_USD` | $1,000.00 | Qualification/switching costs: quality audits, first-article inspection, contract setup. |
| `ALTERNATE_SUPPLIER_VARIABLE_RATE` | 0.15 (15% cost premium) | Alternate source typically charges 5–25% higher unit price. |
| `ALTERNATE_SUPPLIER_DELAY_REDUCTION_DAYS` | 7.0 days | Local/regional alternate can reduce lead time by 5–14 days vs overseas primary. |
| `ALTERNATE_SUPPLIER_CONFIDENCE` | 0.75 | Qualification risk and capacity uncertainty lower confidence vs expedite. |

### Alternate Route

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `ALTERNATE_ROUTE_FIXED_FEE_USD` | $200.00 | Re-booking fees, additional documentation for transshipment. |
| `ALTERNATE_ROUTE_VARIABLE_RATE` | 0.12 (12% of order value) | Additional handling/transshipment costs typically 10–20% of freight value. |
| `ALTERNATE_ROUTE_DELAY_REDUCTION_DAYS` | 5.0 days | Avoiding a congested port/region typically saves 3–7 days. |
| `ALTERNATE_ROUTE_CONFIDENCE` | 0.80 | Routing reliability is good but weather/port risks remain. |

### Inventory Reallocation

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| `INVENTORY_REALLOCATION_FIXED_FEE_USD` | $50.00 | Warehouse pick/pack labor only; inventory already owned. |
| `INVENTORY_REALLOCATION_VARIABLE_RATE` | 0.0 | No variable cost — inventory already owned. |
| `INVENTORY_REALLOCATION_DELAY_REDUCTION_DAYS` | 2.0 days | Immediate dispatch from regional DC saves 1–3 days vs factory lead time. |
| `INVENTORY_REALLOCATION_CONFIDENCE` | 0.95 | High certainty if stock is confirmed available (only offered when available). |

---

## Expected Delay Days (from Training Data)

The expected delay days for late orders by shipping mode are loaded from `models/delay_stats.json`, which is computed from the **TRAIN split only** by `ml/data.py::compute_delay_stats()`.

### Fallback Values (if delay_stats.json missing or mode not present)

| Shipping Mode | Fallback Expected Delay Days | Rationale |
|---------------|------------------------------|-----------|
| Standard / Standard Class | 5.0 | Typical ocean freight variance when late |
| Express / Express Class | 3.0 | Air freight variance when late |
| Overnight | 1.0 | Minimal variance for overnight |
| First Class | 2.0 | Premium service, lower variance |
| Second Class | 4.0 | Between Standard and Express |

**Source**: Computed from `delay_days = actual_shipping_days - scheduled_shipping_days` for late orders (`Late_delivery_risk == 1`) in the training split, grouped by `Shipping Mode`.

---

## Cost Calculation Formulas

### Action Cost
```python
action_cost_usd = fixed_fee_usd + variable_rate * order_value_usd
```

### SLA Penalty Per Day
```python
sla_penalty_per_day_usd = SLA_PENALTY_RATE_PER_DAY * order_value_usd
```

### Expected Penalty (No Mitigation)
```python
expected_penalty_usd = late_probability * expected_delay_days_if_late * sla_penalty_per_day_usd
```

### Expected Penalty (With Mitigation)
```python
residual_delay = max(0, expected_delay_days_if_late - delay_reduction_days)
expected_penalty_usd = late_probability * residual_delay * sla_penalty_per_day_usd
```

### Total Objective (Minimized by Optimizer)
```python
total_objective_usd = action_cost_usd + expected_penalty_usd
```

---

## Decision Logic

The optimizer chooses the action (or no action) that minimizes **total expected cost = mitigation cost + expected residual penalty**.

Because costs scale with order value (`variable_rate * order_value_usd`) and penalties scale with order value (`SLA_PENALTY_RATE_PER_DAY * order_value_usd`), the **optimal decision naturally varies with order value and risk**:

- **Low-value orders**: Mitigation cost (fixed fee dominates) may exceed expected penalty → no mitigation chosen
- **High-value orders**: Expected penalty dominates → mitigation justified even with fixed fees
- **High-risk orders (high `late_probability`)**: Expected penalty scales with probability → mitigation more likely

---

## Calibration Guidance

Before production use, calibrate these assumptions with real data:

1. **SLA_PENALTY_RATE_PER_DAY**: Review actual SLA contracts with key customers
2. **Fixed fees**: Obtain actual quotes from logistics providers for expedite/reroute
3. **Variable rates**: Analyze historical cost premiums for air vs ocean, alternate suppliers
4. **Delay reductions**: Measure actual delay reduction achieved by each action type
5. **Confidence**: Track success rates of each mitigation action in production
6. **Expected delay days**: Recompute `delay_stats.json` periodically with fresh training data

---

## File Reference

- **Source of truth**: `optimizer/assumptions.py`
- **Delay stats**: `models/delay_stats.json` (generated by `ml/data.py::run_pipeline()`)
- **MCP tool**: `mcp_servers/supply_chain_server.py::estimate_mitigation_cost()`
- **Benchmark**: `eval/benchmark.py::_create_mitigation_options()`
- **Planner**: `agents/nodes.py::planner_node()`