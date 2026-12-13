# Audit Notes for Control Tower Project

**Date:** 2026-12-12  
**Auditor:** AI Assistant  
**Scope:** Read-only audit per AGENTS.md instructions

---

## 1. Contents and Sizes of `data/raw` and `data/processed`

### `data/raw` (Total: ~189.8 MB)

| File | Size (bytes) | Size (MB) |
|------|-------------|-----------|
| DataCoSupplyChainDataset.csv | 95,910,149 | 91.47 |
| DescriptionDataCoSupplyChain.csv | 3,444 | 0.00 |
| SCMS_Delivery_History_Dataset.csv | 3,831,321 | 3.65 |
| Supply_Chain_Shipment_Pricing_Data.csv | 3,820,996 | 3.64 |
| tokenized_access_logs.csv | 95,446,364 | 91.02 |

### `data/processed` (Total: ~1.6 MB)

| File | Size (bytes) | Size (MB) |
|------|-------------|-----------|
| suppliers.parquet | 8,267 | 0.01 |
| train.parquet | 1,147,142 | 1.09 |
| val.parquet | 260,527 | 0.25 |
| test.parquet | 264,836 | 0.25 |
| bm25_index.pkl | 32,531 | 0.03 |
| news.csv | 25,366 | 0.02 |
| chroma_db/ (directory) | ~4 files | ~0.01 |

---

## 2. `suppliers.parquet` Analysis

**Row count:** 37 suppliers  
**Columns (9):** `supplier_id`, `supplier_name`, `region`, `country`, `category`, `on_time_rate`, `avg_lead_time_days`, `unit_cost_multiplier`, `capacity_score`

**10 Sample Rows:**

| supplier_id | supplier_name | region | country | category | on_time_rate | avg_lead_time_days | unit_cost_multiplier | capacity_score |
|-------------|---------------|--------|---------|----------|--------------|-------------------|---------------------|----------------|
| SUP-SCMS-001 | ABBVIE LOGISTICS (FORMERLY ABBOTT LOGISTICS BV) | Southeast Asia | Vietnam | ARV | 0.988 | 117 | 0.929 | 0.785 |
| SUP-SCMS-002 | AMSTELFARMA B.V. | Global | Congo, DRC | ANTM | 1.000 | 53 | 1.000 | 0.577 |
| SUP-SCMS-003 | ASPEN PHARMACARE | Sub-Saharan Africa | Uganda | ARV | 0.976 | 68 | 2.500 | 0.727 |
| SUP-SCMS-004 | Abbott GmbH & Co. KG | Sub-Saharan Africa | Nigeria | HRDT | 0.952 | 34 | 0.899 | 0.646 |
| SUP-SCMS-005 | Aurobindo Pharma Limited | Sub-Saharan Africa | South Africa | ARV | 0.859 | 123 | 0.857 | 0.906 |
| SUP-SCMS-006 | BIO-RAD LABORATORIES (FRANCE) | Global | Côte d'Ivoire | HRDT | 0.857 | 73 | 2.135 | 0.610 |
| SUP-SCMS-007 | BIOLYTICAL LABORATORIES INC. | Sub-Saharan Africa | Zimbabwe | HRDT | 1.000 | 91 | 2.500 | 0.646 |
| SUP-SCMS-008 | BRISTOL-MYERS SQUIBB | Southeast Asia | Vietnam | ARV | 1.000 | 81 | 1.143 | 0.702 |
| SUP-SCMS-009 | CHEMBIO DIAGNOSTIC SYSTEMS, INC. | Sub-Saharan Africa | Nigeria | HRDT | 0.991 | 76 | 1.517 | 0.742 |
| SUP-SCMS-010 | CIPLA LIMITED | Sub-Saharan Africa | South Africa | ARV | 0.869 | 134 | 0.857 | 0.865 |

**Data Source & Condition:**

The file is produced by `mcp_servers/suppliers.py::build_supplier_table()` (line 589). The logic at lines 599-612:

```python
if SUPPLIERS_PARQUET_PATH.exists() and not force_regenerate:
    return pd.read_parquet(SUPPLIERS_PARQUET_PATH)

usaid_df = _load_usaid_scms_data()

if usaid_df is not None and len(usaid_df) > 0:
    supplier_df = usaid_df
    log.info("Using USAID SCMS data for supplier table")
else:
    supplier_df = _generate_realistic_suppliers()
    log.info("Using generated synthetic supplier data")
```

**Condition that chooses the path:** The USAID SCMS CSV (`data/raw/SCMS_Delivery_History_Dataset.csv`) exists and contains valid vendor data (73 unique vendors, 43 countries). The `_load_usaid_scms_data()` function successfully processes it (filters vendors with ≥5 shipments, computes metrics, maps countries to regions). Since the USAID data loads successfully and produces 37 supplier records, **the real USAID file is used**, not the synthetic fallback.

Note: The USAID data is pharmaceutical/medical supply chain data, not electronic components. Categories like "ARV", "HRDT", "ANTM" refer to HIV test kits and antiretrovirals.

---

## 3. `news.csv` Analysis

**Row count:** 50 events  
**Columns (13):** `event_id`, `title`, `summary`, `event_type`, `severity`, `affected_countries`, `affected_regions`, `affected_ports`, `published_at`, `source_url`, `source_name`, `relevance_score`, `extracted_at`

**10 Sample Titles:**

1. Shanghai Port Closure Halts Semiconductor Exports
2. Taiwan Imposes Export Restrictions on Advanced Chips
3. Typhoon Haikui Batters Southeast Asia Manufacturing Hubs
4. Suez Canal Transit Delays Impact Europe-Asia Electronics Trade
5. Dresden Fab Power Outage Disrupts European Auto Chip Supply
6. North American Rail Strike Threatens Component Distribution
7. Malaysia Penang Floods Submerge Semiconductor Assembly Plants
8. Japan Restricts Photoresist Exports to China
9. South Korea Truckers Strike Disrupts Chip Logistics
10. Texas Winter Storm Freezes Analog Semiconductor Production

**Source:** The file is **produced by `generate_synthetic_news()`** in `rag/ingest.py` (lines 577-614). The function uses a hardcoded `SYNTHETIC_NEWS` list (50 predefined events, lines 38-569) and generates UUIDs, timestamps, and URLs. The CSV is created on first load via `load_news_from_csv()` (line 672-675) which calls `generate_synthetic_news()` if the file doesn't exist.

**Git Tracking:** **NOT tracked in git** — `data/processed/` is listed in `.gitignore` (line 39). A fresh clone would need to run the ingestion pipeline (`python -m rag.ingest`) to generate `news.csv`, `bm25_index.pkl`, and the ChromaDB embeddings.

---

## 4. Formulas and Constants for Mitigation Costs, Delay Reduction, Confidence, SLA Penalty

### A. Optimizer (OR-Tools) — `optimizer/mitigation_solver.py`

**Base Expected Penalty (SLA Penalty *P_i*):**
```python
# Line 157-159, 386-388
base_penalty_usd = late_probability * base_delay_days * sla_penalty_per_day_usd
```
Where:
- `p_i` = `late_probability` (from ML model prediction, 0–1)
- `base_delay_days` = expected delay without mitigation (estimated from schedule or disruption)
- `sla_penalty_per_day_usd` = contractual penalty per day of delay

**Delta_P (Penalty Reduction from Mitigation):**
```python
# Line 170-173
residual_delay = max(0.0, base_delay_days - option.estimated_delay_reduction_days)
expected_penalty_usd = late_probability * residual_delay * sla_penalty_per_day_usd
```
So `ΔP_i = p_i * (base_delay - reduction) * sla_penalty_per_day_usd`

**Objective (minimized):** `Total Cost = Σ (mitigation_cost + expected_residual_penalty)`

---

### B. Benchmark Synthetic Options — `eval/benchmark.py::_create_mitigation_options()` (lines 234-289)

| Mitigation Type | Cost Formula | Delay Reduction Formula | Confidence |
|-----------------|--------------|------------------------|------------|
| **Expedite Shipping** | `order_value * 0.20` | `min(3.0, base_delay * 0.6)` | 0.85 |
| **Alternate Supplier** | `order_value * 0.30` | `min(5.0, base_delay * 0.8)` | 0.75 |
| **Alternate Route** | `order_value * 0.15` | `min(4.0, base_delay * 0.7)` | 0.80 |

**SLA Penalty per Day:** `order_value * SLA_PENALTY_RATE` where `SLA_PENALTY_RATE = 0.1` (line 38)

---

### C. Planner Node (MCP Tool Estimates) — `mcp_servers/supply_chain_server.py::estimate_mitigation_cost()` (lines 233-378)

| Mitigation Type | Cost Formula | Delay Reduction | Confidence |
|-----------------|--------------|----------------|------------|
| **Expedite Shipping** | `order_value * cost_multiplier * distance_factor`<br>`cost_multiplier` from `SHIPPING_UPGRADE_COST`:<br>• Standard→Express: 0.15<br>• Standard→Overnight: 0.35<br>• Express→Overnight: 0.25<br>`distance_factor` from `REGION_DISTANCE_FACTOR` | 3.0 days (Express)<br>5.0 days (Overnight) | 0.85 |
| **Alternate Supplier** | `(supplier.unit_cost_multiplier - 1.0) * order_value` | `max(0, 14 - supplier.avg_lead_time_days)` | `supplier.on_time_rate * supplier.capacity_score` |
| **Alternate Route** | `order_value * 0.12 * route_complexity_factor`<br>`route_complexity_factor = 1.2` if `distance_factor > 0.9` else `1.0` | `5.0 * distance_factor` | 0.75 |

---

### D. Simulator Disruption Events — `sim/simulator.py::_generate_disruption_event()` (lines 192-265)

| Scenario | Delay Days (Uniform) | Severity |
|----------|---------------------|----------|
| Port Congestion | 5–10 | high |
| Supplier Outage | 7–14 | critical |
| Carrier Delay | 3–7 | medium |
| Customs Hold | 4–8 | medium |

---

## 5. Benchmark Evaluation (`eval/benchmark.py`)

### How Orders Are Sampled and Expected Penalty Computed

**Sampling (lines 226-231, 527-528):**
```python
def _get_orders():
    orders = _load_orders_from_parquet()  # Loads from data/processed/test.parquet
    if orders is not None:
        return orders
    return SYNTHETIC_ORDERS


orders = all_orders[:samples]  # First N rows (default 10)
```

**Expected Penalty Calculation (lines 306, 342, 386, 416):**
```python
expected_penalty = late_probability * base_delay_days * sla_penalty_per_day_usd
```
Where:
- `late_probability` = from parquet `late_delivery_risk` column (0 or 1 in current data)
- `base_delay_days` = heuristic: 5.0 if scheduled>14, 3.0 if scheduled>7, else 2.0
- `sla_penalty_per_day_usd` = `sales * 0.1`

### Why Control Tower Policy Mitigated 0 of 10 Orders

**Root Cause:** The first 10 rows of `test.parquet` have `scheduled_shipping_days = 4` → `base_delay = 2.0`. For orders with `late_probability = 1.0`:

- **No-action penalty:** `1.0 * 2.0 * (sales * 0.1) = sales * 0.20`
- **Expedite cost:** `sales * 0.20` (20% of order value)
- **Expedite residual penalty:** `1.0 * max(0, 2.0 - 1.2) * (sales * 0.1) = sales * 0.08`
- **Expedite total:** `sales * 0.28` > `sales * 0.20` (no-action)

The optimizer correctly finds **no mitigation option is cost-effective** — the cost of expediting (20% of order value) exceeds the penalty reduction it provides. The `always_expedite` policy blindly expedites 4 high-risk orders (indices 3,4,5,6 with `late_prob=1.0`), resulting in a **worse total objective ($221.19 vs $157.99)**.

**Are `always_expedite` mitigation cost and `no_action` penalty computed from the same quantity?**  
**No.**  
- `no_mitigation` penalty: `late_prob * base_delay * sla_penalty_per_day` (depends on `base_delay` heuristic and `sla_penalty_rate=0.1`)
- `always_expedite` cost: `order_value * 0.20` (20% of sales, independent of delay/penalty)

They share `order_value` (sales) but use different formulas and constants. The expedite cost is a fixed 20% markup, while the penalty scales with `base_delay * 0.1`.

---

## 6. `risk_threshold = 0.35` — All Definitions and Usages

| File | Line | Context |
|------|------|---------|
| `agents/state.py` | 38, 57, 78 | State definition & `get_initial_state()` default |
| `agents/graph.py` | 124, 126, 130, 138, 232, 242, 253, 265, 350, 455-456 | Workflow routing (`should_investigate`), CLI default |
| `eval/benchmark.py` | 37, 336, 384 | `HIGH_RISK_THRESHOLD` constant for policy evaluation |
| `sim/simulator.py` | 367 | `run_workflow()` call default |
| `api/schemas.py` | 30 | API request model default |
| `api/main.py` | 181, 195 | API endpoint passing to workflow |
| `dashboard/app.py` | 118, 137, 643 | Streamlit sidebar slider default |
| `tests/test_agents.py` | 63, 69, 96, 587, 1020, 1077, 1110, 1121, 1127 | Test fixtures and assertions |
| `tests/test_api.py` | 166, 193 | API test payloads |
| `README.md` | 34, 239 | Documentation & example curl |

**Single Source of Truth:** There is **no central constant** — the value `0.35` is hardcoded in 11+ locations. The `agents/state.py` default and `eval/benchmark.py::HIGH_RISK_THRESHOLD` are the primary definitions, but they are not shared.

---

## 7. Order ID Generation in Simulator & Mapping to `test.parquet`

### Simulator (`sim/simulator.py`)

**Two Sources (lines 147-189, 33-144):**

1. **Parquet-based (real data):** `_load_orders_from_parquet()` reads `data/processed/test.parquet`, takes `head(20)`, uses **integer row index** as `order_id` (line 165: `"order_id": idx`).

2. **Synthetic Fallback:** `SYNTHETIC_ORDERS` list with string IDs `"ORD-1001"` through `"ORD-1010"`.

**Selection Logic (`_get_orders`, line 182-189):**
```python
def _get_orders(force_synthetic: bool = False):
    if force_synthetic:
        return SYNTHETIC_ORDERS
    orders = _load_orders_from_parquet()
    if orders is not None:
        return orders
    return SYNTHETIC_ORDERS
```

**Mapping to `test.parquet`:** When parquet is used, `order_id` = **integer row index (0–19)**. These map directly to `df.iloc[idx]` in `mcp_servers/supply_chain_server.py::get_order_details()` (lines 76-78), which reads the same parquet files and uses `int(order_id)` as the iloc index.

**CLI Default:** `force_synthetic=False` (line 462), so real parquet data is used when available.

---

## 8. Investigator Node Search Query Construction

**File:** `agents/nodes.py::investigator_node()` (lines 174-319)

**Query Building (lines 205-208):**
```python
query_parts = [f"supply chain disruption {region} {category}"]
query_parts.extend(shap_reasons[:2])  # Top 2 SHAP reasons
query = " ".join(query_parts)
```

**Example:** If `region="East Asia"`, `category="Semiconductors"`, `shap_reasons=["high scheduled_shipping_days", "Standard shipping mode"]`, the query becomes:
```
"supply chain disruption East Asia Semiconductors high scheduled_shipping_days Standard shipping mode"
```

**Search Call (line 211):**
```python
news_events = search_news(query=query, region=region, k=5)
```

**Region Filter:** Passed separately to `search_news()` for metadata filtering in both vector and BM25 search.

---

## 9. Gitignored Directories & Fresh Clone Requirements

### `.gitignore` Coverage (lines 37-44, 64-65)

| Pattern | Tracked? | Notes |
|---------|----------|-------|
| `data/raw/` | ❌ Ignored | 189 MB of raw CSV files |
| `data/processed/` | ❌ Ignored | All parquet, CSV, pickle, ChromaDB |
| `models/*.joblib` | ❌ Ignored | ML model artifacts |
| `models/*.json` | ❌ Ignored | Model metadata |
| `models/*.pkl` | ❌ Ignored | Pickled models |
| `.llm_cache` | ❌ Not listed | **Not explicitly ignored** (but likely empty/untracked) |

### What a Fresh Clone Would Be Missing

1. **Raw Data (5 files, 190 MB):** Must be manually downloaded or provided:
   - `DataCoSupplyChainDataset.csv` (91 MB) — main training data
   - `SCMS_Delivery_History_Dataset.csv` (3.6 MB) — USAID supplier data
   - `Supply_Chain_Shipment_Pricing_Data.csv` (3.6 MB)
   - `tokenized_access_logs.csv` (91 MB)
   - `DescriptionDataCoSupplyChain.csv` (3 KB)

2. **Processed Data (generated by pipelines):**
   - Run `python -m ml.data` → creates `train/val/test.parquet`
   - Run `python -m mcp_servers.suppliers` → creates `suppliers.parquet`
   - Run `python -m rag.ingest` → creates `news.csv`, `bm25_index.pkl`, `chroma_db/`
   - Run `python -m ml.train` → creates `models/*.joblib`, `models/*.json`

3. **Model Artifacts:** `models/` directory (ignored) — XGBoost model, SHAP explainer, IsolationForest, feature encoders.

4. **MLflow Tracking:** `mlruns/` (ignored) — experiment logs.

5. **Reports:** `reports/*.png`, `reports/*.html` (ignored) — SHAP plots, eval summaries.

6. **Environment:** `.env` file with API keys (OpenAI, Langfuse, etc.) — ignored.

**Minimal Commands to Bootstrap:**
```bash
# 1. Place raw CSVs in data/raw/
# 2. Generate processed data
uv run python -m ml.data
uv run python -m mcp_servers.suppliers --build-suppliers
uv run python -m rag.ingest
# 3. Train models
uv run python -m ml.train
# 4. Run app
uv run python main.py
```

---

## Follow-up: Answers to 7 Read-Only Audit Questions

### 1. Which library does `optimizer/mitigation_solver.py` actually import and use (PuLP or OR-Tools)?

**OR-Tools.** The file imports `from ortools.sat.python import cp_model` (line 11) and uses the CP-SAT solver throughout. No PuLP imports or usage found.

---

### 2. How is `capacity_score` in `suppliers.parquet` computed, and how are `region` and `country` derived from the SCMS file (is country the delivery destination or the vendor location)?

**`capacity_score` computation:**
- **From USAID SCMS data (real path, lines 517-524 in `suppliers.py`):** Scales `log1p(total_line_item_quantity)` across vendors to `[0.50, 0.99]` range. Vendors with higher total shipment quantities get higher capacity scores.
- **From synthetic fallback (lines 298-303):** Uses region template `base_capacity` (0.75–0.90) plus small Gaussian noise, clipped to `[0.50, 0.99]`.

**`country` and `region` derivation from SCMS:**
- **`country`** = the `country` column from the USAID SCMS CSV (line 376). **This is the vendor/supplier location**, not the delivery destination. The SCMS dataset columns include `vendor`, `country`, `product group`, `scheduled delivery date`, `delivered to client date`, `po sent to vendor date` — the country refers to where the vendor is based.
- **`region`** = derived from `country` via the `COUNTRY_TO_REGION` mapping dictionary (lines 23-188, 535-543). If country not found, falls back to `"Global"`.

---

### 3. Print 5 rows of `news.csv` showing `source_name` and `source_url`. Are they real-looking outlets or placeholders?

| `source_name` | `source_url` |
|---------------|--------------|
| Reuters Supply Chain | https://example.com/synthetic-news/1 |
| Nikkei Asia | https://example.com/synthetic-news/2 |
| Bloomberg Supply Chain | https://example.com/synthetic-news/3 |
| Financial Times | https://example.com/synthetic-news/4 |
| EE Times Europe | https://example.com/synthetic-news/5 |

**Assessment:** `source_name` values **look like real outlets** (Reuters, Nikkei, Bloomberg, FT, EE Times, WSJ, etc.). However, `source_url` values are **all placeholders** pointing to `https://example.com/synthetic-news/N`. The news data is entirely synthetic, generated by `rag/ingest.py::generate_synthetic_news()`.

---

### 4. Does the live planner (`mcp_servers/supply_chain_server.py::estimate_mitigation_cost`) share any code or constants with `eval/benchmark.py`? List the differences.

**No shared code or constants.** They are completely independent implementations with different formulas:

| Aspect | `estimate_mitigation_cost` (MCP) | `benchmark.py::_create_mitigation_options` |
|--------|----------------------------------|--------------------------------------------|
| **Expedite Cost** | `order_value * cost_multiplier * distance_factor`<br>Multipliers: Std→Exp 0.15, Std→Overnight 0.35, Exp→Overnight 0.25 | `order_value * 0.20` (fixed) |
| **Expedite Delay Reduction** | 3.0 days (Express), 5.0 days (Overnight) | `min(3.0, base_delay * 0.6)` |
| **Alternate Supplier Cost** | `(supplier.unit_cost_multiplier - 1.0) * order_value` | `order_value * 0.30` (fixed) |
| **Alternate Supplier Delay Reduction** | `max(0, 14 - supplier.avg_lead_time_days)` | `min(5.0, base_delay * 0.8)` |
| **Alternate Route Cost** | `order_value * 0.12 * route_complexity_factor` | `order_value * 0.15` (fixed) |
| **Alternate Route Delay Reduction** | `5.0 * distance_factor` | `min(4.0, base_delay * 0.7)` |
| **Confidence (Expedite)** | 0.85 | 0.85 |
| **Confidence (Alt Supplier)** | `supplier.on_time_rate * supplier.capacity_score` | 0.75 |
| **Confidence (Alt Route)** | 0.75 | 0.80 |
| **Region Factors** | Uses `REGION_DISTANCE_FACTOR` dict | None (uniform) |
| **Supplier-specific** | Yes, queries supplier table | No (generic) |

---

### 5. Does the API route `POST /sim/trigger` use real `test.parquet` orders or the synthetic fallback? Show the code path and the argument that decides it.

**Uses real `test.parquet` orders by default** (synthetic only as fallback).

**Code path:**
1. `api/main.py:522-540` → `trigger_simulation()` calls `run_simulation()` from `sim.simulator`
2. `sim/simulator.py:403-429` → `run_simulation()` creates `OrderDisruptionSimulator(force_synthetic=force_synthetic)` 
3. `sim/simulator.py:296-311` → `OrderDisruptionSimulator.__init__` defaults `force_synthetic=False`
4. `sim/simulator.py:182-189` → `_get_orders(force_synthetic)` tries `_load_orders_from_parquet()` first, falls back to `SYNTHETIC_ORDERS` only if parquet missing or load fails
5. `sim/simulator.py:147-179` → `_load_orders_from_parquet()` reads `data/processed/test.parquet`, uses first 20 rows with integer row index as `order_id`

**The deciding argument:** `force_synthetic` parameter (default `False`). The API schema `SimTriggerRequest` (in `api/schemas.py`) does **not** expose `force_synthetic` — it only has `count`, `trigger_workflows`, `use_fake_llm`. So the API always uses real parquet data when available.

---

### 6. Does a simulated disruption event change any order's risk score, the news index or a plan? Show the code path.

**No.** A simulated disruption event **does not persist changes** to order risk scores, the news index, or plans. It only triggers a transient workflow run.

**Code path (`sim/simulator.py`):**
1. `run_simulation()` → `OrderDisruptionSimulator.run_simulation()` (line 324-400)
2. Generates `ControlTowerEvent` with `event_type="order.disrupted"` (line 261)
3. Publishes event to in-memory `InMemoryEventBus` (line 348)
4. If `trigger_workflows=True`: calls `run_workflow()` for the order (lines 362-368)
5. `run_workflow()` (in `agents/graph.py`) executes the LangGraph workflow:
   - Predicts risk using **current** ML model (reads existing features, doesn't update them)
   - Searches news via RAG (queries **existing** ChromaDB/BM25 index, doesn't add to it)
   - Runs optimizer to create a **new** plan (stored in workflow state, not persisted to parquet)
6. Workflow result stored in in-memory `_workflows` dict (API) and event bus

**No code path writes back to:** `test.parquet` (order features/risk), `news.csv`/ChromaDB/BM25 (news index), or any persistent plan store. The disruption is ephemeral — only the event bus history and in-memory workflow state capture it.

---

### 7. Do the files `main.py` and the flag `--build-suppliers` exist? Show the actual entry points for data prep, supplier build, indexing, training, API and dashboard.

**`main.py` exists** but is a trivial stub (`print("Hello from control-tower!")`), not a real entry point.

**`--build-suppliers` flag exists** in `mcp_servers/supply_chain_server.py` (lines 409-425), **not** in `main.py`.

**Actual entry points:**

| Task | Command | Module / File |
|------|---------|---------------|
| **Data Prep** (train/val/test splits) | `uv run python -m ml.data` | `ml/data.py::run_pipeline()` |
| **Supplier Build** | `uv run python -m mcp_servers.suppliers --build-suppliers`<br>or<br>`uv run python -m mcp_servers.supply_chain_server --build-suppliers` | `mcp_servers/suppliers.py::build_supplier_table()`<br>`mcp_servers/supply_chain_server.py::main()` |
| **Indexing** (news → ChromaDB + BM25) | `uv run python -m rag.ingest` | `rag/ingest.py::main()` |
| **Training** (XGBoost + SHAP + IsolationForest) | `uv run python -m ml.train` | `ml/train.py::main()` |
| **API Server** | `uv run uvicorn api.main:app`<br>or `make run-api` | `api/main.py` |
| **Dashboard** (Streamlit) | `uv run streamlit run dashboard/app.py`<br>or `make run-ui` | `dashboard/app.py` |
| **MCP Server** | `uv run python -m mcp_servers.supply_chain_server` | `mcp_servers/supply_chain_server.py::main()` |
| **Benchmark** | `uv run python -m eval.benchmark` | `eval/benchmark.py::main()` |
| **Simulator** | `uv run python -m sim.simulator` | `sim/simulator.py::main()` |

---

## SCMS Columns: Read-Only Analysis of `data/raw/SCMS_Delivery_History_Dataset.csv` and `data/raw/Supply_Chain_Shipment_Pricing_Data.csv`

**Important finding:** Both files are **identical** (10,324 rows × 33 columns, same data).

### File Overview

| Metric | Value |
|--------|-------|
| Shape | (10324, 33) |
| Date range (scheduled) | 2006-05-02 to 2015-12-31 |
| Date range (delivered) | 2006-05-02 to 2015-09-14 |
| Rows with both scheduled & delivered date | 10,324 (100%) |
| Delay range (delivered - scheduled) | -372 to +192 days (negative = early delivery) |

### Column Schema (33 columns)

| Column | Dtype | Missing |
|--------|-------|---------|
| id | int64 | 0 |
| project code | str | 0 |
| pq # | str | 0 |
| po / so # | str | 0 |
| asn/dn # | str | 0 |
| country | str | 0 |
| managed by | str | 0 |
| fulfill via | str | 0 |
| vendor inco term | str | 0 |
| **shipment mode** | str | **360 (3.5%)** |
| pq first sent to client date | str | 0 |
| po sent to vendor date | str | 0 |
| scheduled delivery date | str | 0 |
| delivered to client date | str | 0 |
| delivery recorded date | str | 0 |
| product group | str | 0 |
| sub classification | str | 0 |
| vendor | str | 0 |
| item description | str | 0 |
| molecule/test type | str | 0 |
| brand | str | 0 |
| dosage | str | 1,736 |
| dosage form | str | 0 |
| unit of measure (per pack) | int64 | 0 |
| line item quantity | int64 | 0 |
| line item value | float64 | 0 |
| pack price | float64 | 0 |
| unit price | float64 | 0 |
| manufacturing site | str | 0 |
| first line designation | bool | 0 |
| weight (kilograms) | str | 0 |
| **freight cost (usd)** | str | 0 |
| line item insurance (usd) | float64 | 287 |

### Shipment Mode Distribution

| Mode | Count | % |
|------|-------|---|
| Air | 6,113 | 59.2% |
| Truck | 2,830 | 27.4% |
| Air Charter | 650 | 6.3% |
| Ocean | 371 | 3.6% |
| NaN | 360 | 3.5% |

### Freight Cost Analysis

- **Numeric freight cost rows:** 6,198 / 10,324 (**60.0%**)
- **Non-numeric values** (4,126 rows): "Freight Included in Commodity Cost", "See ASN-XX (ID#:XXXX)", "Invoiced Separately"
- **Freight cost as share of line item value** (6,186 rows with both numeric):
  - Mean: **25.48×** (heavily skewed by outliers)
  - Median: **0.106** (10.6% of line item value)
  - Min: 0.01%, Max: 134,494×
  - Std: 1,711.7

### Delivery Delay by Shipment Mode

| Mode | N | Mean Delay (days) | Median | Min | Max |
|------|---|-------------------|--------|-----|-----|
| Air | 6,113 | -3.8 (early) | 0 | -169 | 192 |
| Truck | 2,830 | -9.9 (early) | 0 | -372 | 113 |
| Air Charter | 650 | -19.0 (early) | -13 | -155 | 105 |
| Ocean | 371 | +5.9 (late) | 0 | -80 | 127 |

*Negative = delivered early; Positive = delivered late*

### Vendor On-Time Rate (delivered ≤ scheduled)

- **Overall:** 9,138 / 10,324 = **88.5%**
- Top vendors (≥5 shipments): range from 85.7% to 100%

---

### Coverage Comparison for Key Metrics

| Metric | Better File | Reason |
|--------|-------------|--------|
| **Freight cost as share of line item value** | **Both equal** | Both files identical; 60% numeric freight cost, line item value 100% present |
| **Delivery delay by shipment mode** | **Both equal** | Both files identical; 100% have both scheduled & delivered dates, 4 shipment modes |
| **Vendor on-time rate** | **Both equal** | Both files identical; 100% have both dates, 73 unique vendors with ≥5 shipments each |

**Note:** Since both CSV files contain identical data, neither has better coverage. The dataset provides good coverage for all three metrics (60% freight cost numeric, 100% date pairs, 88.5% overall on-time rate).