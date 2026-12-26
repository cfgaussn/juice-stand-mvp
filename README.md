# Juice Stand MVP (Bogotá, COP)

A parsimonious, local-first analytics, perishable inventory optimization, and grounded LLM decision-support portfolio project modeled on a juice stand in Bogotá, Colombia (`4.7110, -74.0721`) operating in `COP`.

## Execution Sequence

1. **Phase 0 — Bootstrap (current):** Mamba Python 3.12 environment, DuckDB Medallion schema (`raw` / `silver` / `gold`), Bogotá/COP assumptions, idempotent DB bootstrap, audit SQLite database, and Maker-Checker workflow docs.
2. **Phase 1A — Demand & Weather Ingestion (ORD-02):** Synthetic POS sales + Open-Meteo Bogotá weather ingestion into `raw` and validated daily facts in `silver`.
3. **Phase 1B — Demand Forecasting (ORD-03):** Quantile demand forecasts (`p10` / `p50` / `p90`) into `silver.fct_demand_forecast`.
4. **Phase 1C — Perishable Inventory Optimization (ORD-04):** Yield-adjusted BOM explosion and Newsvendor purchase order planning into `silver.fct_planned_po`.
5. **Phase 1D — 12-Week Cashflow Model (ORD-05):** Weekly cashflow scenarios (`base`, `upside`, `downside`) into `silver.fct_cashflow_weekly`.
6. **Phase 1E — Grounded Ollama Agent:** Fail-closed executive memo drafting with hash-chained audit logging in `logs/audit.sqlite`.
7. **Phase 1F — Local BI & Packaging:** Reporting views, documentation, and final portfolio packaging.

## Why Phase 2 Tools Are Deferred

Tools such as Docker, FastAPI, LangGraph, n8n, Prometheus, Grafana, and Streamlit are intentionally deferred to Phase 2 so Phase 0–1 validates the core data contracts, unit economics, optimization math, and audit invariants with minimal operational overhead.

## Setup & Quickstart

### Primary Workflow: Dedicated Mamba Environment

```bash
mamba env list | awk '{print $1}' | grep -qx "juice-stand-mvp" || mamba create -n juice-stand-mvp python=3.12 pip -y
mamba run -n juice-stand-mvp python -m pip install -r requirements.txt
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
```

Initialize DuckDB and the audit SQLite database:

```bash
mamba run -n juice-stand-mvp python src/init_db.py
```

Run lint and tests:

```bash
mamba run -n juice-stand-mvp ruff check src tests
mamba run -n juice-stand-mvp pytest -vv
```

### Portable Fallback: Standard `venv`

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/init_db.py
ruff check src tests && pytest -vv
```

## Development Workflow

See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the Dual-Speed Maker-Checker protocol and mandatory Chat-to-`agy` order rules.
