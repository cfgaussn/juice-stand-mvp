# Juice Stand MVP — Local-First Analytics, Optimization & Grounded LLM Stack (Bogotá, COP)

A parsimonious, end-to-end portfolio project modeled on a juice stand in Bogotá, Colombia (`4.7110, -74.0721`) operating in `COP`. Built with **zero paid APIs** and only **9 Python dependencies** (`duckdb`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `requests`, `pyyaml`, `pytest`, `ruff`).

## Architecture

```mermaid
flowchart LR
    A["Open-Meteo + POS"] --> B["DuckDB Medallion (raw -> silver -> gold)"]
    B --> C["Walk-Forward Forecast (P10/P50/P90)"]
    C --> D["Newsvendor Perishable PO Optimizer"]
    D --> E["12-Week Cashflow Scenarios"]
    E --> F["Read-Only Grounded Ollama Agent"]
    F --> G["SHA-256 SQLite Audit Ledger"]
    G --> H["Fail-Closed HITL CLI"]
    B --> I["Offline Inline SVG/HTML BI Dashboard"]
    G --> I
```

## Verified Production Results (`as_of_date = 2026-12-20`)

| Layer | Key Metric | Verified Result |
| --- | --- | --- |
| Weather & POS Ingest | Real Bogotá history (365 days) | `-24.78%` cup drop on rainy days (`>= 5mm`) vs dry (`< 1mm`) |
| Demand Forecast | `weather_ridge` (8-fold walk-forward) | `23.14%` MAPE (`-29.95%` vs lag-7 `33.04%`), `78.57%` OOF `[P10, P90]` coverage, `739.83` P50 cups / `COP 7,356,745` |
| Perishable Inventory | Shelf-life Newsvendor POs | `24` POs (`COP 2,344,935.50`, `31.87%` of rev); e.g. spinach `CR = 0.9309` split into 4 two-day cycles |
| Daily FEFO Simulation | Monte Carlo (`n=500`, CRN) | Newsvendor `99.57%` fill / `COP 287,627` mismatch vs Naive P50 `97.32%` / `COP 665,363` (**`COP 377,736`** weekly net savings) |
| 12-Week Cashflow (v2) | Demand COGS + Variable Waste | Opening `COP 4.0M`, breakeven `COP 1.76M`; W12 ending cash: `COP 37.93M` (downside) / `COP 51.59M` (base) / `COP 61.74M` (upside) |
| Grounded Local LLM | Live `qwen2.5-coder:7b` | `100%` numeric grounding (`PASS`, ~6.2s), SHA-256 chained in `logs/audit.sqlite` |
| Governance & BI | HITL + Offline HTML Dashboard | `24` pending POs verified via `po_payload_sha256`; 4 inline SVG charts, zero external CDN dependencies |

### Why Deterministic Grounding + HITL Are Mandatory (Prompt `v1.0` -> `v2.0` & `7b` vs `14b` Benchmark)
During `v1.0` execution, `qwen2.5-coder:7b` passed numeric grounding (`PASS`) yet proposed generic prose advice (*"Reduce pending POs"*) that violates 2-day perishability and Newsvendor buffer constraints. Upgrading to **Prompt `v2.0`** (`src/agent/memo_agent.py`) adds read-only perishability/MOQ constraints to the grounding packet plus a fail-closed domain guardrail verifier (`validate_domain_rules`). An isolated head-to-head benchmark (`python src/agent/benchmark_models.py`, deterministic 0–100 rubric) on the Bogotá dataset shows the latency-vs-depth tradeoff:

| Local Ollama Model | Prompt `v2.0` Status | Latency | Numeric | Domain | Specificity | Depth | Total Score |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: |
| `qwen2.5-coder:7b` | `PASS` | `10.0 s` | `True` | `True` | `10 / 25` | `16 / 25` | **`76 / 100`** |
| `qwen2.5-coder:14b` | `PASS` | `50.6 s` | `True` | `True` | `25 / 25` | `25 / 25` | **`100 / 100`** |

Both models eliminate naive PO-reduction advice under `v2.0`; `14b` cites concrete top-spend ingredients (`Cup Lid Straw Pack`, `Mango Tommy`, `Lulo`) and 2-day perishables (`Blackberry`, `Spinach`, `Strawberry`) at ~5× the latency of `7b`. Deterministic verification, SHA-256 audit chaining, and explicit HITL approval (`hitl_cli.py`) still gate all operational writes.

## Quickstart

### Primary Workflow: Dedicated Mamba Environment

```bash
mamba env list | awk '{print $1}' | grep -qx "juice-stand-mvp" || mamba create -n juice-stand-mvp python=3.12 pip -y
mamba run -n juice-stand-mvp python -m pip install -r requirements.txt
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
```

### Run End-to-End Pipeline

```bash
# Live (Open-Meteo + local Ollama qwen2.5-coder:7b)
mamba run -n juice-stand-mvp python src/run_all.py

# Offline / CI mode (cached weather + deterministic mock LLM)
mamba run -n juice-stand-mvp python src/run_all.py --offline --mock-llm
```

Open `reports/dashboard.html` directly in any browser (100% offline, self-contained, zero CDN links). Interactive capabilities include:
- Bilingual **`ES / EN`** toggle (defaults to Colombian Spanish `es`, switches instantly via `textContent` with zero `innerHTML`).
- **5 inline `<svg>` charts** with hover/focus tooltips, including the **FEFO Economic Benchmark** (Newsvendor vs Naive P50 stacked mismatch cost) and an interactive **SKU Forecast Filter** (`ALL` + all 6 SKUs).
- Exploratory **12-Week Cashflow What-If Simulator** (demand, perishable waste, and OPEX sliders matching Cashflow v2 math with a live dashed What-If curve; read-only).
- **Filterable PO Schedule** (delivery date, perishability tier, status) with 1-click UTF-8 BOM **CSV export**, optional local LLM benchmark card (`7b` vs `14b`), and **print-to-PDF** CSS (`@media print`).

### HITL Purchase Order Approval

```bash
# Read-only pre-flight check (chain + memo hash + live DuckDB TOCTOU lock)
mamba run -n juice-stand-mvp python src/agent/hitl_cli.py --dry-run

# Apply explicit human decision (approve | reject)
mamba run -n juice-stand-mvp python src/agent/hitl_cli.py --draft-id <draft_id> --decision approve --reviewer <name>
```

### Lint & Tests

```bash
mamba run -n juice-stand-mvp ruff check src tests
mamba run -n juice-stand-mvp pytest -vv
```

### Portable Fallback: Standard `venv`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/run_all.py --offline --mock-llm
```

## Continuous Integration

Every push and pull request to `main` runs the GitHub Actions workflow in `.github/workflows/ci.yml` (`ubuntu-latest`, Python `3.12`) with 3 gates:
1. `ruff check src tests` — static lint verification.
2. `pytest -vv` — full offline adversarial and contract test suite (Phases 0–7).
3. Isolated E2E smoke test — generates a deterministic 150-day weather fixture under `/tmp/ci_smoke`, executes `python src/run_all.py --offline --mock-llm`, and asserts the generated `dashboard.html` contains `>= 4` inline `<svg>` charts and `0` external CDN tags.

## Phase 2 Extensibility Note
Tools such as FastAPI, LangGraph, n8n, Docker, Prometheus, and Grafana were intentionally deferred to Phase 2 so `v1.0.0-mvp` proves the core data contracts, forecasting zero-leakage guarantees, Newsvendor optimization math, cashflow conservation, and audit governance with minimal operational complexity.

See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the Dual-Speed Maker-Checker protocol and MVP delivery log.
