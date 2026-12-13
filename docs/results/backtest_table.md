# Control Tower Backtest Evaluation Report (Realized Outcomes)
Generated: 2026-12-13T13:30:36.451810+00:00
## AUC Comparison
- **Model AUC (test)**: 0.7621
- **Shipping-Mode Lookup AUC (test)**: 0.7092
- **TRAIN Late Rates by Shipping Mode**:
  - First Class: 95.6%
  - Second Class: 77.0%
  - Same Day: 43.8%
  - Standard Class: 38.1%

- **Lookup Threshold**: 50% (modes above: First Class, Second Class)
## Policy Comparison
| Metric | No Action | Always Expedite | Lookup Flag | Model Flag + Fixed | Full System (optimizer) | Optimizer All Orders | Oracle (Upper Bound) |
|--------|-----------|-----------------|-------------|--------------------|-------------------------|----------------------|----------------------|
| Total Mitigation Cost (USD) | $0.00 | $5,354,186.81 | $1,876,549.94 | $987,439.55 | $6,700.00 | $75,250.00 | $52,800.00 |
| Total Realized Penalty (USD) | $570,023.62 | $46,059.44 | $279,859.34 | $458,497.41 | $557,463.73 | $463,014.04 | $463,014.04 |
| Total Net Cost (USD) | $570,023.62 | $5,400,246.25 | $2,156,409.27 | $1,445,936.95 | $564,163.73 | $538,264.04 | $515,814.04 |
| Orders Flagged | 0 | 27,079 | 9,511 | 5,025 | 5,025 | 27,079 | 14,898 |
| Orders Mitigated | 0 | 27,079 | 9,511 | 5,025 | 134 | 1,505 | 1,056 |
| Recall on Truly Late | 0.000 | 1.000 | 0.539 | 0.318 | 0.318 | 1.000 | 1.000 |
| False Alert Rate | 0.000 | 1.000 | 0.121 | 0.024 | 0.024 | 1.000 | 0.000 |
| Mean weekly net benefit vs no action (USD) | — | $-142,088.09 | $-46,731.96 | $-25,816.25 | $166.23 | $906.66 | $1,556.45 |
| 95% CI Lower | — | $-162,635.31 | $-53,539.72 | $-29,727.96 | $9.95 | $167.30 | $503.01 |
| 95% CI Upper | — | $-119,331.94 | $-38,963.26 | $-21,395.37 | $457.96 | $2,230.76 | $3,431.59 |
| Total net benefit over test period (USD) | — | $-4,830,222.63 | $-1,586,385.66 | $-875,913.34 | $5,859.89 | $31,759.58 | $54,209.58 |
| Change vs no action (%) | — | -847.37% | -278.30% | -153.66% | 1.03% | 5.57% | 9.51% |
## Dominance Checks (full_system vs other DEPLOYABLE policies)
- full_system BEATS all other deployable policies (lower net total cost)

> **Note**: `oracle` is an **UPPER BOUND** (knows true labels) - **NOT DEPLOYABLE**
## Break-Even Analysis
| Effectiveness | Fixed-Fee Multiplier | Break-Even Penalty Rate | Full System Beats No Action |
|---------------|---------------------|------------------------|-----------------------------|
| 0.50 | 0.10 | 0.01 | Yes |
| 0.50 | 0.25 | 0.02 | Yes |
| 0.50 | 1.00 | 0.10 | Yes |
| 1.00 | 0.10 | 0.01 | Yes |
| 1.00 | 0.25 | 0.02 | Yes |
| 1.00 | 1.00 | 0.10 | Yes |
| 1.50 | 0.10 | 0.01 | Yes |
| 1.50 | 0.25 | 0.02 | Yes |
| 1.50 | 1.00 | 0.10 | Yes |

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

## Sensitivity Analysis
| Penalty Rate | Effectiveness | Fixed-Fee Mult | Best Policy | No Action | Always Expedite | Lookup Flag | Model Fixed | Full System | Optimizer All Orders | Oracle |
|--------------|---------------|----------------|-------------|-----------|-----------------|-------------|-------------|-------------|----------------------|--------|
| 0.01 | 0.50 | 0.10 | oracle | $57,002 | $1,716,295 | $628,496 | $355,023 | $56,757 | $56,689 | $55,606 |
| 0.01 | 0.50 | 0.25 | no_action | $57,002 | $2,325,572 | $842,493 | $468,086 | $57,786 | $57,786 | $57,786 |
| 0.01 | 0.50 | 1.00 | no_action | $57,002 | $5,371,960 | $1,912,481 | $1,033,398 | $57,908 | $57,908 | $57,908 |
| 0.01 | 1.00 | 0.10 | oracle | $57,002 | $1,703,128 | $620,551 | $354,914 | $56,485 | $54,037 | $51,397 |
| 0.01 | 1.00 | 0.25 | oracle | $57,002 | $2,312,405 | $834,548 | $467,977 | $57,569 | $56,838 | $56,669 |
| 0.01 | 1.00 | 1.00 | no_action | $57,002 | $5,358,793 | $1,904,536 | $1,033,289 | $57,908 | $57,908 | $57,908 |
| 0.01 | 1.50 | 0.10 | oracle | $57,002 | $1,698,944 | $616,367 | $354,859 | $56,478 | $52,922 | $49,267 |
| 0.01 | 1.50 | 0.25 | oracle | $57,002 | $2,308,221 | $830,365 | $467,922 | $57,569 | $56,432 | $56,263 |
| 0.01 | 1.50 | 1.00 | no_action | $57,002 | $5,354,609 | $1,900,352 | $1,033,234 | $57,908 | $57,908 | $57,908 |
| 0.02 | 0.50 | 0.10 | oracle | $114,005 | $1,734,067 | $664,427 | $400,982 | $109,891 | $106,818 | $104,110 |
| 0.02 | 0.50 | 0.25 | oracle | $114,005 | $2,343,345 | $878,424 | $514,045 | $113,852 | $113,209 | $112,871 |
| 0.02 | 0.50 | 1.00 | no_action | $114,005 | $5,389,732 | $1,948,412 | $1,079,357 | $115,815 | $115,815 | $115,815 |
| 0.02 | 1.00 | 0.10 | oracle | $114,005 | $1,707,734 | $648,537 | $400,764 | $108,007 | $93,078 | $84,887 |
| 0.02 | 1.00 | 0.25 | oracle | $114,005 | $2,317,011 | $862,534 | $513,827 | $113,464 | $110,757 | $105,849 |
| 0.02 | 1.00 | 1.00 | no_action | $114,005 | $5,363,399 | $1,932,522 | $1,079,139 | $115,815 | $115,815 | $115,815 |
| 0.02 | 1.50 | 0.10 | oracle | $114,005 | $1,699,366 | $640,169 | $400,654 | $107,649 | $85,731 | $77,133 |
| 0.02 | 1.50 | 0.25 | oracle | $114,005 | $2,308,643 | $854,167 | $513,717 | $113,401 | $108,411 | $101,642 |
| 0.02 | 1.50 | 1.00 | no_action | $114,005 | $5,355,031 | $1,924,154 | $1,079,029 | $115,815 | $115,572 | $114,895 |
| 0.05 | 0.50 | 0.10 | oracle | $285,012 | $1,787,386 | $772,219 | $538,859 | $255,675 | $220,904 | $199,145 |
| 0.05 | 0.50 | 0.25 | oracle | $285,012 | $2,396,663 | $986,216 | $651,921 | $274,690 | $267,007 | $260,237 |
| 0.05 | 0.50 | 1.00 | no_action | $285,012 | $5,443,051 | $2,056,204 | $1,217,234 | $287,169 | $286,661 | $285,984 |
| 0.05 | 1.00 | 0.10 | oracle | $285,012 | $1,721,552 | $732,495 | $538,313 | $248,704 | $163,012 | $119,303 |
| 0.05 | 1.00 | 0.25 | oracle | $285,012 | $2,330,829 | $946,492 | $651,376 | $270,018 | $237,867 | $218,500 |
| 0.05 | 1.00 | 1.00 | oracle | $285,012 | $5,377,217 | $2,016,480 | $1,216,688 | $286,154 | $282,160 | $280,806 |
| 0.05 | 1.50 | 0.10 | oracle | $285,012 | $1,700,632 | $711,575 | $538,039 | $247,808 | $142,615 | $97,356 |
| 0.05 | 1.50 | 0.25 | oracle | $285,012 | $2,309,910 | $925,573 | $651,101 | $269,122 | $224,991 | $202,383 |
| 0.05 | 1.50 | 1.00 | oracle | $285,012 | $5,356,297 | $1,995,560 | $1,216,414 | $285,703 | $280,355 | $278,324 |
| 0.10 | 0.50 | 0.10 | oracle | $570,024 | $1,876,250 | $951,873 | $768,653 | $490,142 | $392,247 | $338,756 |
| 0.10 | 0.50 | 0.25 | oracle | $570,024 | $2,485,527 | $1,165,870 | $881,715 | $520,300 | $487,822 | $466,397 |
| 0.10 | 0.50 | 1.00 | oracle | $570,024 | $5,531,915 | $2,235,858 | $1,447,028 | $567,569 | $566,892 | $556,060 |
| 0.10 | 1.00 | 0.10 | oracle | $570,024 | $1,744,581 | $872,424 | $767,562 | $475,894 | $276,063 | $188,157 |
| 0.10 | 1.00 | 0.25 | oracle | $570,024 | $2,353,859 | $1,086,422 | $880,624 | $507,238 | $425,808 | $387,506 |
| 0.10 | 1.00 | 1.00 | oracle | $570,024 | $5,400,246 | $2,156,409 | $1,445,937 | $564,855 | $541,246 | $514,475 |
| 0.10 | 1.50 | 0.10 | oracle | $570,024 | $1,702,743 | $830,586 | $767,013 | $473,878 | $235,713 | $144,210 |
| 0.10 | 1.50 | 0.25 | oracle | $570,024 | $2,312,020 | $1,044,583 | $880,075 | $505,310 | $400,597 | $354,840 |
| 0.10 | 1.50 | 1.00 | oracle | $570,024 | $5,358,408 | $2,114,571 | $1,445,388 | $564,778 | $530,291 | $497,342 |
| 0.25 | 0.50 | 0.10 | oracle | $1,425,059 | $2,142,842 | $1,490,835 | $1,458,035 | $1,190,984 | $904,677 | $771,949 |
| 0.25 | 0.50 | 0.25 | oracle | $1,425,059 | $2,752,119 | $1,704,832 | $1,571,097 | $1,228,365 | $1,147,407 | $1,091,103 |
| 0.25 | 0.50 | 1.00 | oracle | $1,425,059 | $5,798,507 | $2,774,820 | $2,136,410 | $1,366,367 | $1,352,231 | $1,321,903 |
| 0.25 | 1.00 | 0.10 | oracle | $1,425,059 | $1,813,670 | $1,292,213 | $1,455,308 | $1,153,866 | $615,217 | $394,842 |
| 0.25 | 1.00 | 0.25 | oracle | $1,425,059 | $2,422,948 | $1,506,211 | $1,568,371 | $1,193,629 | $989,629 | $893,467 |
| 0.25 | 1.00 | 1.00 | oracle | $1,425,059 | $5,469,335 | $2,576,198 | $2,133,683 | $1,352,748 | $1,278,985 | $1,212,060 |
| 0.25 | 1.50 | 0.10 | oracle | $1,425,059 | $1,709,074 | $1,187,617 | $1,453,935 | $1,149,022 | $514,341 | $286,259 |
| 0.25 | 1.50 | 0.25 | oracle | $1,425,059 | $2,318,352 | $1,401,614 | $1,566,997 | $1,189,250 | $925,249 | $812,209 |
| 0.25 | 1.50 | 1.00 | oracle | $1,425,059 | $5,364,739 | $2,471,602 | $2,132,310 | $1,349,546 | $1,257,015 | $1,169,227 |
| 0.50 | 0.50 | 0.10 | oracle | $2,850,118 | $2,587,162 | $2,389,104 | $2,607,005 | $2,351,028 | $1,757,396 | $1,493,937 |
| 0.50 | 0.50 | 0.25 | oracle | $2,850,118 | $3,196,440 | $2,603,102 | $2,720,068 | $2,406,804 | $2,241,231 | $2,132,278 |
| 0.50 | 0.50 | 1.00 | oracle | $2,850,118 | $6,242,827 | $3,673,089 | $3,285,380 | $2,683,315 | $2,655,042 | $2,594,386 |
| 0.50 | 1.00 | 0.10 | oracle | $2,850,118 | $1,928,819 | $1,991,862 | $2,601,552 | $2,276,793 | $1,180,472 | $740,943 |
| 0.50 | 1.00 | 0.25 | oracle | $2,850,118 | $2,538,097 | $2,205,859 | $2,714,614 | $2,337,331 | $1,925,725 | $1,735,385 |
| 0.50 | 1.00 | 1.00 | oracle | $2,850,118 | $5,584,484 | $3,275,847 | $3,279,927 | $2,656,076 | $2,510,988 | $2,374,701 |
| 0.50 | 1.50 | 0.10 | oracle | $2,850,118 | $1,719,626 | $1,782,669 | $2,598,805 | $2,273,192 | $976,503 | $525,265 |
| 0.50 | 1.50 | 0.25 | oracle | $2,850,118 | $2,328,904 | $1,996,667 | $2,711,868 | $2,328,572 | $1,800,570 | $1,574,490 |
| 0.50 | 1.50 | 1.00 | oracle | $2,850,118 | $5,375,291 | $3,066,654 | $3,277,180 | $2,649,673 | $2,453,780 | $2,289,035 |
| 1.00 | 0.50 | 0.10 | oracle | $5,700,236 | $3,475,803 | $4,185,643 | $4,904,946 | $4,669,125 | $3,464,831 | $2,937,914 |
| 1.00 | 0.50 | 0.25 | always_expedite_flagged | $5,700,236 | $4,085,080 | $4,399,641 | $5,018,008 | $4,763,680 | $4,439,846 | $4,214,630 |
| 1.00 | 0.50 | 1.00 | oracle | $5,700,236 | $7,131,468 | $5,469,628 | $5,583,321 | $5,317,210 | $5,260,665 | $5,139,352 |
| 1.00 | 1.00 | 0.10 | oracle | $5,700,236 | $2,159,116 | $3,391,158 | $4,894,039 | $4,521,381 | $2,310,984 | $1,429,487 |
| 1.00 | 1.00 | 0.25 | always_expedite_flagged | $5,700,236 | $2,768,394 | $3,605,156 | $5,007,101 | $4,624,735 | $3,801,523 | $3,421,924 |
| 1.00 | 1.00 | 1.00 | lookup_flagging | $5,700,236 | $5,814,781 | $4,675,143 | $5,572,414 | $5,262,732 | $4,977,972 | $4,699,982 |
| 1.00 | 1.50 | 0.10 | oracle | $5,700,236 | $1,740,731 | $2,972,773 | $4,888,546 | $4,520,660 | $1,903,046 | $1,000,569 |
| 1.00 | 1.50 | 0.25 | always_expedite_flagged | $5,700,236 | $2,350,009 | $3,186,771 | $5,001,608 | $4,607,218 | $3,551,214 | $3,099,054 |
| 1.00 | 1.50 | 1.00 | lookup_flagging | $5,700,236 | $5,396,396 | $4,256,758 | $5,566,921 | $5,249,927 | $4,858,140 | $4,528,651 |
| 2.00 | 0.50 | 0.10 | always_expedite_flagged | $11,400,472 | $5,253,083 | $7,778,722 | $9,500,826 | $9,297,120 | $6,887,689 | $5,825,868 |
| 2.00 | 0.50 | 0.25 | always_expedite_flagged | $11,400,472 | $5,862,361 | $7,992,719 | $9,613,889 | $9,477,434 | $8,837,077 | $8,379,333 |
| 2.00 | 0.50 | 1.00 | always_expedite_flagged | $11,400,472 | $8,908,748 | $9,062,707 | $10,179,201 | $10,585,002 | $10,471,910 | $10,229,285 |
| 2.00 | 1.00 | 0.10 | always_expedite_flagged | $11,400,472 | $2,619,711 | $6,189,752 | $9,479,013 | $9,009,544 | $4,572,007 | $2,813,888 |
| 2.00 | 1.00 | 0.25 | always_expedite_flagged | $11,400,472 | $3,228,988 | $6,403,749 | $9,592,075 | $9,199,542 | $7,566,099 | $6,793,920 |
| 2.00 | 1.00 | 1.00 | always_expedite_flagged | $11,400,472 | $6,275,376 | $7,473,737 | $10,157,388 | $10,476,045 | $9,906,525 | $9,350,546 |
| 2.00 | 1.50 | 0.10 | always_expedite_flagged | $11,400,472 | $1,782,940 | $5,352,981 | $9,468,027 | $9,015,594 | $3,756,130 | $1,951,178 |
| 2.00 | 1.50 | 0.25 | always_expedite_flagged | $11,400,472 | $2,392,218 | $5,566,979 | $9,581,090 | $9,164,508 | $7,052,501 | $6,148,180 |
| 2.00 | 1.50 | 1.00 | always_expedite_flagged | $11,400,472 | $5,438,605 | $6,636,966 | $10,146,402 | $10,450,434 | $9,666,861 | $9,007,883 |

## Assumptions & Caveats
- All cost and delay reduction parameters from `optimizer/assumptions.py` (not tuned for any policy).
- These are **assumptions, not observed facts**. They should be calibrated with real operational data before production use.
- **No assumptions were tuned to favor any policy**, including the full system.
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
2. **always_expedite_flagged**: Expedite EVERY order (naive baseline).
3. **lookup_flagging**: Flag orders whose shipping_mode has TRAIN late rate > 50%, apply fixed expedite.
4. **model_flagging_fixed**: Flag by model, apply fixed expedite (no optimization).
5. **full_system**: Flag by model, run optimizer (CP-SAT) under weekly budget to select best mix of actions.
6. **optimizer_all_orders**: Run optimizer (CP-SAT) on ALL orders (no flag gate) under weekly budget.
7. **oracle**: Knows true labels - **upper bound, NOT DEPLOYABLE**.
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