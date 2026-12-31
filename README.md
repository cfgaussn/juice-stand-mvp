# Juice Stand MVP — Local-First Analytics, Optimization & Grounded LLM Stack

[![CI](https://github.com/cfgaussn/juice-stand-mvp/actions/workflows/ci.yml/badge.svg)](https://github.com/cfgaussn/juice-stand-mvp/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Interactive%20BI%20Dashboard-00897B?logo=githubpages&logoColor=white)](https://cfgaussn.github.io/juice-stand-mvp/)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Dependencies: 9](https://img.shields.io/badge/Dependencies-9%20(zero--bloat)-2E7D32)
![Offline-First BI](https://img.shields.io/badge/BI-Offline--First%20Inline%20SVG-00695C)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Executive Summary (30-Second Read)

- **Business Problem:** Perishable retail (a juice stand in Bogotá, Colombia, `4.7110, -74.0721`, operating in `COP`) faces sharp weather-driven demand swings, 2-day ingredient shelf-life constraints, MOQ/yield losses, and weekly cashflow risk.
- **Engineering Solution:** A local-first, 9-stage analytics, optimization, Monte Carlo simulation, and fail-closed LLM governance pipeline running on **DuckDB + SQLite + Ollama** with **only 9 Python dependencies** (`duckdb`, `pandas`, `numpy`, `scipy`, `scikit-learn`, `requests`, `pyyaml`, `pytest`, `ruff`) and **zero paid APIs**.
- **Verified Impact (`as_of_date = 2026-12-20`):**
  - **`-29.95%` MAPE reduction** vs `lag-7` baseline (`23.14%` vs `33.04%`) using zero-leakage walk-forward Ridge regression with Bogotá weather features.
  - **`COP 377,736.45/wk` (`-56.8%`) mismatch-cost savings** vs Naive P50 ordering under Daily FEFO Monte Carlo simulation (`n_sims=500`, Common Random Numbers).
  - **`100%` numeric + domain grounding** on local `qwen2.5-coder:7b` (`76/100`, `9.81 s`) and `qwen2.5-coder:14b` (`100/100`, `50.35 s`), gated by a SHA-256 append-only SQLite audit ledger and anti-TOCTOU HITL CLI approval.
- **Live Interactive Dashboard:** Explore the live demo at [cfgaussn.github.io/juice-stand-mvp](https://cfgaussn.github.io/juice-stand-mvp/), auto-built from `main` via `.github/workflows/pages.yml` in `--offline --mock-llm` mode (zero tracked HTML in Git, zero external CDNs; includes bilingual `ES/EN` toggle, interactive SKU filter, 5 inline SVGs, 12-week Cashflow v2 What-If simulator, and CSV export).

## System Architecture

```mermaid
flowchart LR
    A["Open-Meteo + POS"] --> B["DuckDB Medallion (raw -> silver -> gold)"]
    B --> C["Walk-Forward Forecast (P10/P50/P90)"]
    C --> D["Newsvendor Perishable PO Optimizer"]
    D --> E["Daily FEFO Monte Carlo Simulator (simulate_fefo.py)"]
    E --> F["12-Week Cashflow v2 Scenarios"]
    F --> G["Read-Only Grounded Ollama Agent (Prompt v2.0)"]
    G --> H["SHA-256 SQLite Audit Ledger"]
    H --> I["Fail-Closed HITL CLI (anti-TOCTOU)"]
    B --> J["Interactive Bilingual Offline BI (5 inline SVGs)"]
    E --> J
    H --> J
```

## Verified Production Results (`as_of_date = 2026-12-20`)

| Layer | Key Metric | Verified Result |
| --- | --- | --- |
| Weather & POS Ingest | Real Bogotá history (365 days) | `-24.78%` cup drop on rainy days (`>= 5mm`) vs dry (`< 1mm`) |
| Demand Forecast | `weather_ridge` (8-fold walk-forward) | `23.14%` MAPE (`-29.95%` vs `lag-7` `33.04%`), `78.57%` OOF `[P10, P90]` coverage, `739.83` P50 cups / `COP 7,356,745.00` |
| Perishable Inventory | Shelf-life Newsvendor POs + MOQ | `24` POs (`COP 2,344,935.50`, `31.87%` of rev); e.g. spinach `CR = 0.9309` split into 4 two-day cycles |
| Daily FEFO Simulation | Monte Carlo (`n_sims=500`, CRN) | Newsvendor `99.57%` fill / `COP 287,626.87` mismatch (`COP 167,850.12` spoil) vs Naive P50 `97.32%` / `COP 665,363.32` (**`COP 377,736.45/wk` (`-56.8%`) net savings**) |
| 12-Week Cashflow (v2) | Demand COGS + Variable Perishable Buffer | Opening `COP 4.0M`, breakeven `COP 1.76M/wk`; COGS `COP 2,117,655` + buffer `COP 227,280.50`; W12 ending cash: `COP 37.93M` (downside) / `COP 51.59M` (base) / `COP 61.74M` (upside) |
| Grounded Local LLM | Live `qwen2.5-coder:7b` / `14b` (Prompt `v2.0`) | `100%` numeric + domain grounding (`PASS`: `9.81 s` for `7b`, `50.35 s` for `14b` on isolated benchmark), SHA-256 chained in `logs/audit.sqlite` |
| Governance & BI | HITL CLI + Offline HTML Dashboard | `24` POs verified via `po_payload_sha256` (`approved` post-HITL in local production state); **5 inline SVG charts**, default Colombian Spanish (`es`) with `ES/EN` toggle, zero `innerHTML`, zero external CDN tags |

### Why Deterministic Grounding + HITL Are Mandatory (Prompt `v1.0` -> `v2.0` & `7b` vs `14b` Benchmark)

During `v1.0` execution, `qwen2.5-coder:7b` passed numeric grounding (`PASS`) yet proposed generic prose advice (*"Reduce pending POs"*) that violates 2-day perishability and Newsvendor buffer constraints. Upgrading to **Prompt `v2.0`** (`src/agent/memo_agent.py`) adds read-only perishability/MOQ constraints to the grounding packet plus a fail-closed domain guardrail verifier (`validate_domain_rules`). An isolated head-to-head temp-clone benchmark (`python src/agent/benchmark_models.py`, deterministic 0–100 rubric) on the Bogotá dataset quantifies the latency-vs-depth tradeoff:

| Local Ollama Model | Prompt `v2.0` Status | Latency | Numeric | Domain | Total Score |
| --- | --- | ---: | --- | --- | ---: |
| `qwen2.5-coder:7b` | `PASS` | `9.81 s` | `True` | `True` | **`76 / 100`** |
| `qwen2.5-coder:14b` | `PASS` | `50.35 s` | `True` | `True` | **`100 / 100`** |

Both models eliminate naive PO-reduction advice under Prompt `v2.0`; `14b` achieves deeper specificity on top-spend and 2-day perishable ingredients at ~5× the latency of `7b`. Deterministic verification, SHA-256 audit chaining, and explicit HITL CLI approval (`hitl_cli.py`) still gate all operational writes.

## Engineering & Statistical Guarantees

| Technical Discipline | Concrete Implementation | Adversarial Coverage |
| --- | --- | --- |
| **Zero-Leakage Time-Series & Uncertainty** | Walk-forward CV (`lags >= 7`), Ridge regression with Bogotá weather features, conformal `[P10, P90]` prediction intervals | `tests/test_phase2_forecast.py` |
| **Perishable Operations Research** | Yield-adjusted BOM explosion, shelf-life split Newsvendor (`CR`), MOQ enforcement, and Daily FEFO lot carry-over Monte Carlo (`n_sims=500`, CRN) | `tests/test_phase3_inventory.py`, `tests/test_phase10_fefo_cashflow_v2.py` |
| **Financial Conservation** | 12-week Cashflow v2 separating demand-driven COGS from variable perishable buffer, strict accounting identities, and inter-week cash chaining | `tests/test_phase4_cashflow.py`, `tests/test_phase10_fefo_cashflow_v2.py` |
| **Fail-Closed Local AI Governance** | Read-only DuckDB access for agents, Prompt `v2.0` perishability/MOQ constraints, deterministic numeric allowlist + `validate_domain_rules`, SHA-256 append-only SQLite audit chain, and atomic CLI-only HITL (`po_payload_sha256` anti-TOCTOU lock) | `tests/test_phase5_agent_hitl.py`, `tests/test_phase9_llm_benchmark.py` |
| **Offline-First BI & Software Hygiene** | Single-file HTML with 5 inline SVG charts, single `<script>`, `0` `innerHTML`, `0` external CDNs, safe JSON escaping, `@media print`, `ES/EN` key parity, and 9-dependency parsimony | `tests/test_phase6_e2e_dashboard.py`, `tests/test_phase7_ci_contract.py`, `tests/test_phase8_dashboard_i18n.py`, `tests/test_phase11_dashboard_interactive.py` |

## Repository Map

| Path | Role |
| --- | --- |
| `src/init_db.py` | Idempotent DuckDB Medallion (`raw` / `silver` / `gold`) and SQLite audit ledger initialization |
| `src/ingest/load_weather.py` | Open-Meteo Bogotá historical & forecast weather ingestion with offline cache support |
| `src/ingest/load_pos.py` | Deterministic weather-linked synthetic POS generator and DuckDB loader |
| `src/pipeline/forecast_demand.py` | Zero-leakage walk-forward demand forecasting (`weather_ridge`, conformal `P10/P50/P90`) |
| `src/pipeline/optimize_inventory.py` | Yield-adjusted BOM explosion, shelf-life split Newsvendor (`CR`), and MOQ PO optimizer |
| `src/pipeline/simulate_fefo.py` | Daily FEFO lot carry-over and Monte Carlo benchmark (`n_sims=500`, CRN) |
| `src/pipeline/cashflow_model.py` | 12-week Cashflow v2 scenarios separating demand COGS from variable perishable buffer |
| `src/pipeline/build_dashboard.py` | Self-contained bilingual (`es`/`en`) interactive HTML dashboard with 5 inline SVGs |
| `src/agent/memo_agent.py` | Read-only grounded Ollama memo agent (Prompt `v2.0`, numeric allowlist, domain guardrails) |
| `src/agent/hitl_cli.py` | Fail-closed HITL approval CLI with SHA-256 chain check and `po_payload_sha256` anti-TOCTOU lock |
| `src/agent/benchmark_models.py` | Isolated temp-clone local Ollama benchmark (`qwen2.5-coder:7b` vs `14b`, 0–100 rubric) |
| `src/run_all.py` | 9-stage end-to-end pipeline orchestrator (`--offline`, `--mock-llm`, path overrides) |
| `config/assumptions.yaml` | Single source of truth for SKUs, BOM yields, shelf life, MOQs, costs, and cashflow assumptions |
| `tests/` | Offline adversarial and contract test suite (`Phases 0–11`, 54 tests) |
| `docs/WORKFLOW.md` | Dual-Speed Maker-Checker protocol and MVP delivery log |
| `.github/workflows/ci.yml` | GitHub Actions workflow (`ruff`, `pytest -vv`, isolated offline E2E smoke test) |
| `.github/workflows/pages.yml` | Automated GitHub Pages deployment for the offline interactive BI demo (`--offline --mock-llm`) |
| `LICENSE` | MIT License (`Copyright (c) 2026 cfgaussn`) |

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

### Optional Local Ollama Benchmark

```bash
# Requires local Ollama with qwen2.5-coder:7b / 14b pulled; runs on an isolated temp clone
mamba run -n juice-stand-mvp python src/agent/benchmark_models.py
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
2. `pytest -vv` — full offline adversarial and contract test suite (`Phases 0–11`).
3. Isolated E2E smoke test — generates a deterministic 150-day weather fixture, executes `python src/run_all.py --offline --mock-llm`, and asserts the generated offline `dashboard.html` contains inline `<svg>` charts and `0` external CDN tags.

On pushes to `main` (or manual dispatch), `.github/workflows/pages.yml` builds the deterministic 365-day `--offline --mock-llm` dashboard into `_site/index.html`, runs fail-closed HTML security/rendering checks (`5` inline SVGs, single `<script>`, `0` `innerHTML`, `0` external CDNs, default `lang="es"`), and deploys it to [GitHub Pages](https://cfgaussn.github.io/juice-stand-mvp/) without committing generated HTML to Git.

## Roadmap (`v1.1.0` -> `v2.0`)

- Replace synthetic POS with real Bogotá POS CSV/API ingestion.
- Add dynamic Corabastos wholesale fruit pricing feeds.
- Split Colombian payroll benefits and taxes (IVA / INC / ReteFuente) in `config/assumptions.yaml`.
- Replace independent SKU variance summation with an empirical SKU covariance matrix.

## Documentation & License

- See [docs/WORKFLOW.md](docs/WORKFLOW.md) for the Dual-Speed Maker-Checker protocol and MVP delivery log.
- Released under the [MIT License](LICENSE).
