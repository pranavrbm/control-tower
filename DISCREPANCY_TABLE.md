# Discrepancy Table: Documentation vs. Code

| # | Location | Documentation Claimed | Code Reality | Fix Applied |
|---|----------|----------------------|--------------|-------------|
| 1 | README.md: Architecture diagram | "MCP Tools + OR-Tools" | Uses OR-Tools **CP-SAT** specifically | Updated to "OR-Tools CP-SAT" |
| 2 | README.md: Architecture diagram | "Executor Agent: Execute Mitigation" | Executor is **simulated** (marks plan EXECUTED, writes summary) | Added "(simulated)" label |
| 3 | README.md: Pipeline Overview | "ChromaDB + BM25 + Cross-Encoder Reranker" | Cross-encoder reranker is **not implemented** (only BM25 + vector search + RRF) | Marked as "[PLANNED]" |
| 4 | README.md: Pipeline Overview | No status indicators | All stages are [BUILT] except cross-encoder | Added [BUILT]/[PLANNED] column |
| 5 | README.md: Offline Benchmark | Synthetic 10-order test (eval_summary.json) showing $157.99 baseline, $0 CT cost, 0 mitigated | **Production backtest**: 27,079 orders, 28 weekly batches, full_system $6,700 cost, 134 mitigated, net benefit $166.23 | Replaced with actual backtest results table |
| 6 | README.md: Key Finding | "MILP optimizer correctly identifies no mitigation is optimal" | Full system **does mitigate 134 orders** and beats all baselines | Updated to reflect actual result (optimizer (CP-SAT)) |
| 7 | README.md: Model Threshold | "Current value: 0.844" | Actual threshold from models/metrics.json: **0.8444** | Corrected to 0.8444 |
| 8 | README.md: API Endpoints | "All endpoints under `/api/v1` (currently mounted at root `/` for simplicity)" | Endpoints mounted at **root `/`**, no `/api/v1` prefix exists | Corrected; marked [PLANNED] for future versioning |
| 9 | README.md: API Endpoints | Missing `/scenarios` and `/scenarios/run` endpoints | These endpoints **exist** in api/main.py | Added to table |
| 10 | README.md: CLI Demo | "uv run python -m eval.benchmark" (no output flag) | Benchmark supports `--output` flag | Added `--output reports/backtest_summary.json` |
| 11 | README.md: Dev Commands | Missing `make data-check`, `make prepare`, `make train`, `make index`, `make up`, `make down` | These exist in Makefile | Added to dev commands table |
| 12 | README.md: Test Command | Only listed scaffold, api, sim_events_eval | Full CI subset includes test_llm_and_schemas, test_optimizer, test_agents | Updated CI subset command |
| 13 | README.md: Data Sources | No explicit disclosure table | Required: DataCo=proxy, USAID SCMS=proxy, news=simulated, costs=assumptions, executor=simulated, state=in-memory | Added Data Sources & Assumptions table |
| 14 | README.md: Headline Result | Not stated | Full system net benefit **$166.23** (95% CI: $9.95–$457.96) at 10% penalty rate | Added headline result with penalty-rate assumption |
| 15 | README.md: Break-even Penalty Rate | Not stated | **0.05–0.10** depending on effectiveness/fixed-fee | Added break-even analysis |
| 16 | README.md: Solver Name | "OR-Tools MILP" or "OR-Tools" | **OR-Tools CP-SAT** (exact class: `ortools.sat.python.cp_model`) | Standardized to "OR-Tools CP-SAT" throughout |
| 17 | docs/backtest.md: Threshold | "Current value: 0.844" | Actual: **0.8444** | Corrected |
| 18 | docs/backtest.md: Mitigation Action Table | Legacy fixed values for Alternate Supplier ($1000, 15%, 7 days) | **New formulas** in optimizer/options.py use USAID SCMS vendor data (relative improvement, supplier-specific cost multiplier) | Updated table with legacy vs new note |
| 19 | docs/backtest.md: Policy 5 | "run MILP optimizer" | **OR-Tools CP-SAT optimizer** | Specified solver |
| 20 | docs/backtest.md: Caveats | 12 caveats | **14 caveats** (added USAID SCMS proxy disclosure, inventory reallocation assumption) | Added caveats 13-14 |
| 21 | docs/backtest.md: Results Summary | Not present | Net cost and net benefit for all 6 policies | Added results summary table |
| 22 | docs/assumptions.md: Alternate Supplier Table | Duplicate row for `ALTERNATE_SUPPLIER_FIXED_FEE_USD` | Single definition in code | Removed duplicate |
| 23 | docs/assumptions.md: Cross-Encoder | Not mentioned | Not implemented | No change needed (already absent) |
| 24 | .gitignore | Missing `.llm_cache` | **Already present** at line 65 | No change needed |
| 25 | docs/results/ | Directory didn't exist | 10 result files needed copying | Created `docs/results/` and copied all artifacts |

## Summary of Changes

**Files Modified:**
- `README.md` — Complete rewrite of benchmark section, architecture, pipeline overview, API endpoints, dev commands, added data sources table
- `docs/backtest.md` — Updated with actual results, corrected threshold, added caveats, added results summary
- `docs/assumptions.md` — Removed duplicate row, clarified alternate supplier formula status

**Files Added (to `docs/results/`):**
- `backtest_table.md` — Full policy comparison table
- `backtest_summary.json` — Complete JSON with all metrics, CIs, sensitivity, weekly breakdown
- `calibration.png` — Isotonic calibration curve
- `cost_curve.png` — Cost vs. threshold trade-off
- `break_even.png` — Break-even penalty rate heatmap
- `cost_breakdown.png` — Stacked cost vs. penalty by policy
- `net_cost_comparison.png` — Net cost comparison
- `recall_vs_far.png` — Recall vs. False Alert Rate
- `sensitivity_heatmap.png` — Best policy by parameter grid
- `weekly_cost_trend.png` — Weekly net cost trends

**Commits:**
1. `f225d20` — docs: reconcile documentation with code and add backtest results
2. `019ae27` — docs: add remaining result files to docs/results/