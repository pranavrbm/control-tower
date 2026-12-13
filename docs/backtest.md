# Backtest Assumptions & Caveats

Generated: 2026-12-13T13:46:07.752153+00:00

## Core Assumptions (from `optimizer/assumptions.py`)

- All mitigation cost, delay reduction, and confidence parameters are sourced from `optimizer/assumptions.py`.
- These are **assumptions, not observed facts**. They should be calibrated with real operational data before production use.
- **No assumptions were tuned to favor any policy**, including the full system.

### AUC Comparison

- **Model AUC (test)**: 0.7621

- **Shipping-Mode Lookup AUC (test)**: 0.7092

- **TRAIN Late Rates by Shipping Mode**:

  - First Class: 95.6%

  - Second Class: 77.0%

  - Same Day: 43.8%

  - Standard Class: 38.1%


- **Lookup Threshold**: 50% (modes above: First Class, Second Class)

### Mitigation Action Parameters (Base Values)

- Average order value (test): **$238.62**

| Action | Fixed Fee (base) | Variable Rate | Base Delay Reduction | Confidence |

|--------|------------------|---------------|---------------------|------------|

| Expedite Shipping | $150 | 20% | 3.0 days | 0.85 |

| Alternate Supplier | $1000 | 15% | 7.0 days | 0.75 |

| Alternate Route | $200 | 12% | 5.0 days | 0.80 |

| Inventory Reallocation | $50 | 0% | 2.0 days | 0.95 |



### Realized Penalty Model

- Realized penalty = `penalty_rate_per_day` × `remaining_delay_days` × `order_value_usd`.

- Base `penalty_rate_per_day` = 10% of order value per day (from `SLA_PENALTY_RATE_PER_DAY`).

- `remaining_delay_days` = max(0, actual_delay_days - mitigation_delay_reduction × confidence × effectiveness_multiplier).

### Weekly Budget

- Fixed weekly mitigation budget: **$50,000** (applies to full_system policy only).

### Model Threshold

- Uses optimal threshold from `models/metrics.json` (higher of cost-based and review-capacity thresholds).

- Cost-based threshold (c_false / (c_false + c_miss)): **0.241**.

- Review-capacity threshold (80th percentile of validation probabilities): **0.844**.

- **Binding threshold: 0.844 (review-capacity)**, because it is higher than the cost-based threshold.

- Current value: **0.844**.

## Evaluation Methodology

- **Test data**: Chronological split (last 15% of data by order date), no leakage.

- **Weekly batches**: Orders grouped by Monday-start week of `order_datetime`.

- **Realized outcomes**: Actual `late_delivery_risk` (0/1) and `delay_days` from test data.

- **Model predictions**: Calibrated XGBoost probabilities (isotonic regression on validation).

- **Bootstrap CI**: 1000 resamples over weekly batches, 95% percentile CI for net benefit vs no_action.

- **Decision code uses ONLY feature columns + calibrated probability; never reads late_delivery_risk or delay_days.**

## Policies Evaluated

1. **no_action**: No mitigation, full realized penalty for late orders.

2. **always_expedite_flagged**: Expedite every order flagged by model (prob ≥ threshold).

3. **lookup_flagging**: Flag orders whose shipping_mode has TRAIN late rate > 50%, apply fixed expedite.

4. **model_flagging_fixed**: Flag by model, apply fixed expedite (no optimization).

5. **full_system**: Flag by model, run optimizer (CP-SAT) under weekly budget to select best mix of actions.

6. **optimizer_all_orders**: Run optimizer (CP-SAT) on ALL orders (no flag gate) under weekly budget.

7. **oracle**: Knows true labels - **upper bound, NOT DEPLOYABLE**.

## Dominance Check Results

- full_system BEATS all other deployable policies (lower net total cost)

> **Note**: `oracle` is an **UPPER BOUND** (knows true labels) - **NOT DEPLOYABLE**

## Action Usage: Full System (optimizer) vs Oracle

### Full System (optimizer)
| Action Type | Count | Total Cost (USD) | Total Delay Reduction (days) |
|-------------|-------|------------------|------------------------------|
| Inventory Reallocation | 134 | $6,700.00 | 254.6 |
| **TOTAL** | **134** | **$6,700.00** | **254.6** |

### Oracle (Upper Bound)
| Action Type | Count | Total Cost (USD) | Total Delay Reduction (days) |
|-------------|-------|------------------|------------------------------|
| Inventory Reallocation | 1,000 | $50,000.00 | 1,900.0 |
| **TOTAL** | **1,000** | **$50,000.00** | **1,900.0** |

## Equal Flag Volume Comparison (Top 35% of Orders)
**model_top_35pct (Model Top 35%) vs lookup_flagging (Lookup Flagging)**

| Metric | Model Top 35% | Lookup Flagging |
|--------|---------------|-----------------|
| Total Mitigation Cost (USD) | $1,869,849.83 | $1,876,549.94 |
| Total Realized Penalty (USD) | $292,400.50 | $279,859.34 |
| Total Net Cost (USD) | $2,162,250.33 | $2,156,409.27 |
| Orders Flagged | 9,477 | 9,511 |
| Orders Mitigated | 9,477 | 9,511 |
| Recall on Truly Late | 0.547 | 0.539 |
| False Alert Rate | 0.109 | 0.121 |
| True Positives | 8,151 | 8,036 |
| False Positives | 1,326 | 1,475 |
| True Negatives | 10,855 | 10,706 |
| False Negatives | 6,747 | 6,862 |

**Net benefit of Model Top 35% vs Lookup Flagging: $-5,841.06**

## Inventory Reallocation Comparison (With vs Without)

### Full System (optimizer)
| Metric | With Inventory Reallocation | Without Inventory Reallocation | Difference |
|--------|-----------------------------|--------------------------------|------------|
| Total Mitigation Cost (USD) | $6,700.00 | $0.00 | $6,700.00 |
| Total Realized Penalty (USD) | $557,463.73 | $570,023.62 | $-12,559.89 |
| Total Net Cost (USD) | $564,163.73 | $570,023.62 | $-5,859.89 |
| Orders Mitigated | 134 | 0 | +134 |
| Recall on Truly Late | 0.318 | 0.318 | +0.000 |
| False Alert Rate | 0.024 | 0.024 | +0.000 |

### Oracle (Upper Bound)
| Metric | With Inventory Reallocation | Without Inventory Reallocation | Difference |
|--------|-----------------------------|--------------------------------|------------|
| Total Mitigation Cost (USD) | $50,000.00 | $0.00 | $50,000.00 |
| Total Realized Penalty (USD) | $466,063.53 | $570,023.62 | $-103,960.09 |
| Total Net Cost (USD) | $516,063.53 | $570,023.62 | $-53,960.09 |
| Orders Mitigated | 1,000 | 0 | +1,000 |
| Recall on Truly Late | 1.000 | 1.000 | +0.000 |
| False Alert Rate | 0.000 | 0.000 | +0.000 |

## Key Caveats

1. **Assumptions are not validated**: Delay reductions, costs, and confidences are illustrative assumptions with no source.

2. **Single action per order**: Full system optimizer selects at most one action per order (or none).

3. **No capacity constraints**: Supplier/inventory capacity limits not modeled in backtest.

4. **Perfect execution assumed**: Mitigation actions assumed to execute with estimated cost/delay reduction.

5. **No demand shaping**: Only supply-side mitigations considered.

6. **Weekly budget is fixed**: Does not adapt to batch size or risk level.

7. **Model threshold fixed**: Uses single threshold from validation; not re-optimized per batch.

8. **Bootstrap limitations**: Weekly batches may not be independent (serial correlation possible).

9. **No implementation lag**: Mitigations assumed to take effect immediately.

10. **Sensitivity grid is coarse**: Only 6×3×3 grid; real optima may lie between points.

11. **Oracle is not deployable**: It knows true labels and represents a theoretical ceiling.

12. **Expedite shipping** is modeled as faster freight handling (e.g., ocean→air upgrade) with an assumed delay reduction of 3 days × 0.85 confidence = 2.55 effective days. It is NOT a DataCo shipping-class change.

## Reproducibility

- Run: `python -m eval.benchmark --output reports/backtest_summary.json`

- Requires: trained models in `models/`, test data in `data/processed/test.parquet`.
