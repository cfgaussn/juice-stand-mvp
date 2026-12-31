# Project Handoff — `juice-stand-mvp` (`v1.1.0` + Published Portfolio)

## 0. LLM Boot Instructions (Read First)
- **Role:** Act as **Principal Architect & Independent Checker** under a strict **Maker-Checker** workflow. You design atomic orders (`ORD-XX`), define fail-closed invariants, and audit literal execution reports. You do **not** trust summaries without raw verification output.
- **Languages:** Converse with the user in **Spanish** (concise, pragmatic, peer-level). Write all repository code, docstrings, tests, documentation, prompts, and commit messages in **English**.
- **Repository Root:** Use relative paths or `<repo-root>` in all tracked files (CI enforces zero hardcoded `/home/<user>/` or `/Users/<user>/` paths via `tests/test_phase7_ci_contract.py`).
- **Terminal Command Preference:** Whenever Chat provides copy-paste Bash commands for local terminal execution, include the initial `cd <repo-root>` step (or the user's known project directory in chat prose, never hardcoded in tracked files).
- **Next Order Number:** `ORD-17`.

---

## 1. Current Repository Anchor
- **Branch / Latest Feature & CI Anchor:** `main` @ `48bc5e6` (followed by this `ORD-16` handoff sync commit).
- **Annotated Tags (pushed to `origin`):**
  - `v1.0.0-mvp` (`7387de1`) — Full E2E MVP (Phases 0–6, 31 tests).
  - `v1.1.0` (`96ffa37`) — CI workflow, bilingual interactive offline BI dashboard, Prompt `v2.0` + `7b` vs `14b` benchmark, daily FEFO simulation, Cashflow v2 waste decomposition, and UI/governance polish (52 tests).
- **Post-`v1.1.0` Portfolio & Publication Commits on `main`:**
  - `266b849` — Added `docs/HANDOFF.md`.
  - `20d6b17` (`ORD-14`) — Added MIT `LICENSE`, upgraded `README.md` to interview/portfolio grade with live badges & reconciled metrics, and added `ADV-4` portfolio contract test (`53` tests).
  - `48bc5e6` (`ORD-15`) — Added `.github/workflows/pages.yml` for automated GitHub Pages offline BI deployment (`--offline --mock-llm`, fail-closed HTML checks) and `ADV-5` contract test (`54` tests).
- **GitHub Publication & Live Demo (Published):**
  - Public repository: `https://github.com/cfgaussn/juice-stand-mvp` (`origin` via SSH: `git@github.com:cfgaussn/juice-stand-mvp.git`, author `reyfen <cfgaussn@gmail.com>`).
  - Live interactive BI demo (GitHub Pages): `https://cfgaussn.github.io/juice-stand-mvp/` (auto-deployed from `main` via `.github/workflows/pages.yml`, zero HTML tracked in Git).
  - GitHub Actions CI (`.github/workflows/ci.yml`): verified green on `main`.
- **Environment:** Dedicated Mamba env `juice-stand-mvp` (`Python 3.12.16`, `DuckDB 2.0.1`, `pytest 9.2.0`). Always invoke tools via `mamba run -n juice-stand-mvp ...`.
- **Quality Gates:** `ruff check src tests` (`exit 0`), `pytest -vv` (`54 passed`, Phases 0–11).
- **Dependencies:** Strictly **9 lines** in `requirements.txt`.
- **Local Production Runtime State (gitignored, do NOT mutate without explicit order):**
  - `data/processed/juice_stand.duckdb`: 24 POs in `silver.fct_planned_po` with `approval_status = 'approved'` (`gold.v_pending_purchase_orders == 0`), 3 `pipeline_runs` (`fcst-2026-12-20`, `inv-2026-12-20`, `cf-2026-12-20`).
  - `logs/audit.sqlite`: `hitl_decisions == 1` (`hitl-7adbaaa5e0ab`, reviewer `reyfen`), `ollama_draft_audit` SHA-256 chain `valid=True` (`row_count=4`, latest `draft-3096c2880e8f`, locked PO payload hash `3e8f93afa1853a20a49045df576b0dd0483f8a42fbe3cf26f27476ad05452925`).
  - `reports/dashboard.html`: `91,170` bytes, default `es`, 5 inline SVGs, interactive offline BI.

---

## 2. Maker-Checker Protocol: How Chat Must Deliver Orders to `agy`

Every implementation task is delivered by Chat (*Checker*) as a single atomic order (`ORD-XX`) pasted directly into the `agy` CLI (*Maker*) — no intermediate `/tmp/order.md` file is required.

### 2.1 Mandatory Pre-Paste Execution Header (Always State Explicitly)
Before the copy-paste code block, Chat MUST specify these 4 `agy` parameters:
- **Model (`Modelo`):**
  - `helium` — deterministic/structural work (schemas, CI, docs, straightforward refactors, visual polish).
  - `neon` — high-risk statistical modeling, financial math, LLM guardrails, Monte Carlo simulation, or complex dynamic DOM/SVG logic.
- **Reasoning (`Nivel de razonamiento`):**
  - `medium` (paired with `helium`) or `high` (paired with `neon`).
- **Mode (`Modo`):** Always `Planning`.
- **Mandatory Report File (`Reporte obligatorio para Chat`):** Always `/tmp/agy_report.md` (must be deleted/overwritten from scratch on every order; user copies it back to Chat via `wl-copy < /tmp/agy_report.md`).

### 2.2 Mandatory Structure Inside Every `ORD-XX` Prompt
1. **Top Execution Directive:** Target `<repo-root>`, expected starting branch/commit, `mamba run -n juice-stand-mvp ...` requirement, strict parsimony/whitelist rules, and instruction to overwrite `/tmp/agy_report.md` with literal unedited outputs.
2. **Section 1 — Atomic Objective & Explicit Out of Scope:** Single focused deliverable; list untouched files/DBs explicitly.
3. **Section 2 — File Scope (Strict Whitelist):** Exact lists of `Create`, `Modify`, and `Read-Only Reference` files.
4. **Section 3 — Technical Specifications:** Exact function signatures, math formulas, backward-compatibility contracts, and adversarial test specs (`ADV-1..N`) running 100% offline in `tmp_path`.
5. **Section 4 — Mandatory Invariants (`INV-1..N`):** Zero-violation checks (`wc -l requirements.txt == 9`, production DB read-only integrity, conservation laws, HTML/XSS/i18n checks).
6. **Section 5 — Verification & Mandatory `/tmp/agy_report.md` Contents:**
   - Header: Timestamp UTC, `Status` (`PASS` | `FAIL` | `BLOCKED`), short Commit hash, Mamba env, Python version.
   - Literal stdout + exit code of production/smoke commands, `ruff check src tests`, and `pytest -vv`.
   - Raw evidence for `INV-1..N`.
   - Literal `git status --short`, `git show --stat HEAD`, `git log --oneline --decorate -n N`, `config/` diff.
   - **FULL untruncated contents** of every newly created or modified test file (and any generated benchmark/simulation Markdown report).
   - Explicit Compliance Declaration: `Files touched outside whitelist`, `Extra assumptions introduced`, `Tests weakened` (all must be `NONE`).
7. **Section 6 — Conditional Commit Policy:** Commit locally ONLY if `ruff`, `pytest -vv`, and all `INV-*` pass 100%. Never push or move existing tags unless explicitly ordered.

### 2.3 Checker Audit Rules
When the user pastes `/tmp/agy_report.md`, Chat must independently verify: whitelist compliance, zero weakened tests, math/conservation consistency, `requirements.txt == 9`, untouched production DBs, and clean `git status`, then declare `APROBADA (PASS)` or `RECHAZADA (FAIL)` before moving to the next order.

---

## 3. Ironclad Invariants (Never Violate)
1. **Zero-Bloat Parsimony:** Keep `requirements.txt` at **9 dependencies**. No Streamlit, Plotly, LangChain, FastAPI, or external JS CDNs unless the user explicitly opens a `v2.0` platform track.
2. **Read-Only Separation:** `memo_agent.py`, `simulate_fefo.py`, and `build_dashboard.py` open DuckDB strictly with `read_only=True`. Only `hitl_cli.py` mutates `silver.fct_planned_po.approval_status` after verifying SHA-256 chain integrity and anti-TOCTOU payload hash.
3. **Fail-Closed LLM Governance:** Local Ollama (`qwen2.5-coder:7b` / `14b`) must pass schema, exact `key_metrics`, numeric allowlist, and `v2.0` domain rules (`validate_domain_rules`); any violation logs a chained `FAIL` row in `logs/audit.sqlite` and writes no memo.
4. **Offline Interactive BI Contract (`reports/dashboard.html`):**
   - Defaults to Colombian Spanish (`<html lang="es">`) with 100% `ES / EN` key parity (`DASHBOARD_I18N`).
   - Exactly **5 inline `<svg>`** charts, **1 `<script>`** / **1 `</script>`** tag, **0 `innerHTML`** occurrences anywhere, **0 external `http(s)://`** tags, `@media print` CSS, and safe JSON escaping (`\u003c`, `\u003e`, `\u0026`).
   - No HITL approve/reject buttons in HTML (approvals stay CLI-only).
5. **CI, Portfolio & Pages Contracts (`tests/test_phase7_ci_contract.py` — `ADV-1..5`):**
   - `ADV-1`: `.github/workflows/ci.yml` valid triggers and mandatory gates (`ruff`, `pytest -vv`, offline E2E smoke test).
   - `ADV-2`: Zero hardcoded local user home paths in any tracked file.
   - `ADV-3`: Zero tracked secrets, runtime DBs, caches, memos, or `reports/dashboard.html`.
   - `ADV-4`: Root MIT `LICENSE`, reconciled `README.md` (`5 inline` SVGs, `Phases 0–11`, CI badge, zero stale strings), and verified Repository Map paths.
   - `ADV-5`: Least-privilege `.github/workflows/pages.yml` (`contents: read`, `pages: write`, `id-token: write`, `concurrency: pages`, fail-closed HTML checks, `.nojekyll`) and `README.md` live demo link.

---

## 4. Module Map & Verified Quantitative Ground Truth (`as_of_date = 2026-12-20`)

| Module / File | Role |
| :--- | :--- |
| `src/init_db.py` | Idempotent DuckDB Medallion (`raw`/`silver`/`gold`) & SQLite audit ledger init. |
| `src/ingest/load_weather.py` & `load_pos.py` | Open-Meteo Bogotá weather (365d) + weather-linked synthetic POS (`-24.78%` rain drop). |
| `src/pipeline/forecast_demand.py` | Zero-leakage walk-forward (`lags >= 7`), `weather_ridge` (`23.14%` MAPE, `-29.95%` vs `lag-7`), conformal `P10/P50/P90`. |
| `src/pipeline/optimize_inventory.py` | Shelf-life split Newsvendor + MOQ (`24` POs, `COP 2,344,935.50` = `31.87%` of `COP 7,356,745.00` P50 revenue). |
| `src/pipeline/simulate_fefo.py` | Daily FEFO lot carry-over + Monte Carlo (`n_sims=500`, CRN): Newsvendor mismatch `COP 287,626.87` (`99.57%` fill, `COP 167,850.12` spoil) vs Naive P50 `COP 665,363.32` → **net savings `COP 377,736.45/wk` (-56.8%)**. |
| `src/pipeline/cashflow_model.py` | 12-week v2 cashflow separating demand-driven COGS (`COP 2,117,655`) from variable perishable buffer (`COP 227,280.50`). W12 cash: `base 51.59M`, `upside 61.74M`, `downside 37.93M`; breakeven `COP 1.76M/wk`. |
| `src/agent/memo_agent.py` & `hitl_cli.py` | Prompt `v2.0`, fail-closed numeric + domain guardrails, SHA-256 chain, atomic HITL CLI. |
| `src/agent/benchmark_models.py` | Isolated temp-clone Ollama benchmark: `7b` = `76/100` (`9.81 s`) vs `14b` = `100/100` (`50.35 s`). |
| `src/pipeline/build_dashboard.py` & `src/run_all.py` | 9-stage E2E orchestrator + bilingual interactive offline HTML/SVG BI dashboard. |
| `.github/workflows/ci.yml` | GitHub Actions CI (`ruff`, `pytest -vv`, isolated offline E2E smoke test). |
| `.github/workflows/pages.yml` | Automated GitHub Pages deployment for the offline interactive BI demo (`--offline --mock-llm`). |
| `LICENSE` | MIT License (`Copyright (c) 2026 cfgaussn`). |

---

## 5. Roadmap (`v1.1.0` → `v2.0`)
- **Completed (Post-`v1.1.0` Publication Track):** GitHub public release (`main` + tags), CI verification, MIT `LICENSE` + portfolio `README.md` (`ORD-14`), and automated GitHub Pages live BI demo (`ORD-15`).
- **Next (`v2.0` Real Operations Track):**
  1. Replace synthetic POS with real Bogotá POS CSV/API ingestion.
  2. Add dynamic Corabastos wholesale fruit pricing feeds.
  3. Split Colombian payroll benefits & taxes (`IVA` / `INC` / `ReteFuente`) in `config/assumptions.yaml`.
  4. Replace independent SKU variance sum with empirical SKU covariance matrix.
