# Cost Model Assumptions

> **IMPORTANT**: All parameters documented below are **assumptions, not observed facts**. They are grounded in stated logistics rationale and should be calibrated with real operational data before production use. Do not tune defaults to make any particular policy look better.

This document describes the centralized cost-model assumptions used by the Control Tower mitigation optimizer. All constants are defined in `optimizer/assumptions.py` and `optimizer/options.py` (single source of truth for option generation) and imported by:
- `mcp_servers/supply_chain_server.py` (MCP tool `estimate_mitigation_cost`)
- `eval/benchmark.py` (offline evaluation policies)
- `agents/nodes.py` (planner node)

---

## Single Source of Truth for Option Generation

All mitigation option generation (cost, delay reduction, confidence) is centralized in `optimizer/options.py::build_mitigation_options()`. This function is the **single source of truth** called by:
- MCP tool `estimate_mitigation_cost` (`mcp_servers/supply_chain_server.py`)
- Planner node (`agents/nodes.py::planner_node()`)
- Offline benchmark (`eval/benchmark.py::_create_mitigation_options()`)

This eliminates duplicated formulas and ensures consistency across all callers.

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
| `ALTERNATE_SUPPLIER_VARIABLE_RATE` | N/A (computed per supplier) | **New formula**: Variable cost = `max(0, unit_cost_multiplier - 1) * order_value_usd`. Only the cost premium above the pool median is charged. |
| `ALTERNATE_SUPPLIER_DELAY_REDUCTION_DAYS` | N/A (computed per supplier) | **New formula**: Delay reduction = `expected_delay_days_if_late * relative_improvement`, where `relative_improvement = max(0, (pool_late_rate - vendor_late_rate) / pool_late_rate)` capped at 0.8. Computed from USAID SCMS vendor data only. |
| `ALTERNATE_SUPPLIER_CONFIDENCE` | 0.75 | Qualification risk and capacity uncertainty lower confidence vs expedite. |
| `ALTERNATE_SUPPLIER_FIXED_FEE_USD` | $1,000.00 | Qualification/switching costs: quality audits, first-article inspection, contract setup. |

**Key Changes from Legacy Model:**
- **Cost**: Legacy used fixed `variable_rate * order_value_usd` (15%). New model uses supplier-specific `unit_cost_multiplier` from USAID SCMS data: cost = `fixed_fee + max(0, unit_cost_multiplier - 1) * order_value_usd`. If a supplier's cost multiplier ≤ 1.0 (at or below pool median), variable cost is $0.
- **Delay Reduction**: Legacy used fixed 7 days. New model computes delay reduction from **relative late-rate improvement** within the USAID SCMS vendor pool only. Pool late rate = mean late rate across all SCMS vendors. Vendor late rate = `1 - on_time_rate`. Relative improvement = `max(0, (pool_late_rate - vendor_late_rate) / pool_late_rate)` capped at 0.8. Delay reduction = `base_delay_days * relative_improvement`.
- **Supplier Labeling**: All SCMS vendors are labeled as "proxy vendor (USAID SCMS)" in option descriptions. No filtering by category or region — the best available SCMS vendor (highest on-time rate) is used when no specific supplier is requested.
- **No Cross-Dataset Comparison**: SCMS late rates are never compared with DataCo late rates. The pool is strictly USAID SCMS vendors.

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

## CP-SAT Integer Scaling

The OR-Tools CP-SAT solver requires integer coefficients. All monetary values are scaled to **cents** (1/100 USD) and all delay values are scaled to **hundredths of a day** (1/100 day).

| Constant | Name | Value | Purpose |
|----------|------|-------|---------|
| `COST_SCALE` | cents per dollar | 100 | Converts USD → integer cents for exact arithmetic |
| `DELAY_SCALE` | hundredths per day | 100 | Converts days → integer hundredths for exact arithmetic |

**Rounding**: Values are rounded to nearest integer during scaling (e.g., `$123.456` → `12346` cents, `3.14159` days → `314` hundredths).

**Tolerance**: Due to rounding, the solver's integer objective may differ from the true continuous objective by at most:
- Cost: ±0.5 cents per order
- Delay: ±0.005 days per order

For N orders, total objective tolerance = N × (0.005 × max_penalty_per_day + 0.005). In practice with typical values, tolerance is < $0.01 per order.

The brute-force validation test (`tests/test_optimizer_bruteforce.py`) compares CP-SAT with exhaustive enumeration on 50 random instances (≤6 orders × 3 options) and verifies objectives agree within this scaling tolerance.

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

- **Source of truth (constants)**: `optimizer/assumptions.py`
- **Source of truth (option generation)**: `optimizer/options.py::build_mitigation_options()`
- **Delay stats**: `models/delay_stats.json` (generated by `ml/data.py::run_pipeline()`)
- **MCP tool**: `mcp_servers/supply_chain_server.py::estimate_mitigation_cost()`
- **Benchmark**: `eval/benchmark.py::_create_mitigation_options()`
- **Planner**: `agents/nodes.py::planner_node()`
- **CP-SAT solver**: `optimizer/mitigation_solver.py` (constants: `COST_SCALE`, `DELAY_SCALE`)
- **Brute-force validation**: `tests/test_optimizer_bruteforce.py`