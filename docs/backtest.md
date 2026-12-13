# Backtest Assumptions & Caveats

Generated: 2026-12-13T04:35:18.362703+00:00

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

| Action | Fixed Fee (base) | Variable Rate | Base Delay Reduction | Confidence | Status |
|--------|------------------|---------------|---------------------|------------|--------|
| Expedite Shipping | $150 | 20% | 3.0 days | 0.85 | [BUILT] |
| Alternate Supplier | $1000 | 15% (legacy) / supplier-specific (new) | 7.0 days (legacy) / relative improvement (new) | 0.75 | [BUILT] |
| Alternate Route | $200 | 12% | 5.0 days | 0.80 | [BUILT] |
| Inventory Reallocation | $50 | 0% | 2.0 days | 0.95 | [BUILT] |

**Note**: The "Alternate Supplier" cost and delay reduction formulas were updated to use USAID SCMS vendor data (relative late-rate improvement, supplier-specific cost multiplier). The legacy fixed values above are retained in `assumptions.py` for backward compatibility but the new formulas in `optimizer/options.py` take precedence at runtime.

### Realized Penalty Model

- Realized penalty = `penalty_rate_per_day` × `remaining_delay_days` × `order_value_usd`.
- Base `penalty_rate_per_day` = 10% of order value per day (from `SLA_PENALTY_RATE_PER_DAY`).
- `remaining_delay_days` = max(0, actual_delay_days - mitigation_delay_reduction × confidence × effectiveness_multiplier).

### Weekly Budget

- Fixed weekly mitigation budget: **$50,000** (applies to full_system policy only).

### Model Threshold

- Uses optimal threshold from `models/metrics.json` (cost-minimizing on validation).
- Current value: **0.8444**.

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
5. **full_system**: Flag by model, run MILP optimizer (OR-Tools CP-SAT) under weekly budget to select best mix of actions.
6. **oracle**: Knows true labels - **upper bound, NOT DEPLOYABLE**.

## Dominance Check Results

- full_system BEATS all other deployable policies (lower net total cost)

> **Note**: `oracle` is an **UPPER BOUND** (knows true labels) - **NOT DEPLOYABLE**

## Key Caveats

1. **Assumptions are not validated**: Delay reductions, costs, and confidences are literature-based estimates.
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
13. **Alternate Supplier** uses USAID SCMS pharmaceutical vendor data as a proxy for electronics vendor reliability. No cross-dataset comparison is made between SCMS late rates and DataCo late rates.
14. **Inventory Reallocation** is offered for every order but only executes if stock is confirmed available (assumed available in backtest).

## Reproducibility

- Run: `python -m eval.benchmark --output reports/backtest_summary.json`
- Requires: trained models in `models/`, test data in `data/processed/test.parquet`.

## Results Summary (from `reports/backtest_summary.json`)

| Policy | Net Cost (USD) | Net Benefit vs No Action (USD) | 95% CI |
|--------|----------------|--------------------------------|--------|
| no_action | 570,023.62 | — | — |
| always_expedite_flagged | 5,400,246.25 | -142,088.09 | [-162,635.31, -119,331.94] |
| lookup_flagging | 2,156,409.27 | -46,731.96 | [-53,539.72, -38,963.26] |
| model_flagging_fixed | 1,445,936.95 | -25,816.25 | [-29,727.96, -21,395.37] |
| **full_system (MILP)** | **564,163.73** | **+166.23** | **[9.95, 457.96]** |
| oracle (upper bound) | 515,814.04 | +1,556.45 | [503.01, 3,431.59] |

**Headline**: At base assumptions (10% penalty rate, 1.0 effectiveness, 1.0 fixed-fee multiplier), the full MILP system achieves a statistically significant net benefit of **$166.23** (95% CI: $9.95–$457.96) over no action, while mitigating only 134 of 5,025 flagged orders.

See `docs/results/backtest_table.md` for the full comparison table and `docs/results/backtest_summary.json` for complete weekly breakdowns, sensitivity analysis, and break-even analysis.