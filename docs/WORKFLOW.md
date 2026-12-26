# Dual-Speed Maker-Checker & Chat-to-`agy` Workflow

This document defines the mandatory protocol for planning, executing, auditing, and committing work in `juice-stand-mvp`.

## 1. Role Split

- **Chat (Gemini Web) — Architect & Checker:** Designs schemas and contracts, sets business assumptions, specifies mandatory invariants (`INV-1..N`) and adversarial tests (`ADV-1..N`), emits `/tmp/order.md`, and audits raw evidence in `/tmp/agy_report.md`.
- **`agy` CLI (in `tmux`) — Builder & Maker:** Executes `/tmp/order.md` strictly inside the file whitelist, runs commands via `mamba run -n juice-stand-mvp`, executes `ruff` and `pytest`, writes literal evidence to `/tmp/agy_report.md`, and commits only when all gates pass.
- **Manual Edit:** Reserved for trivial (<10-line) tweaks that do not alter schema contracts, business logic, or tests.

## 2. Mandatory Order Header

Every `/tmp/order.md` emitted by Chat must specify the following execution configuration in its header:

- **Model Selection:** Explicit model (`helium`, `neon`, or specified alternative):
  - `helium` for deterministic scaffolding, SQL/DDL, YAML, routine ETL, and standard tests.
  - `neon` for statistical/time-series modeling, Newsvendor optimization, subtle debugging, and fail-closed agent contracts.
- **Reasoning Level:** Explicit level (`low`, `medium`, or `high`) matched to task ambiguity and mathematical/architectural risk.
- **Execution Mode:** Explicit mode:
  - `Fast` for isolated single-file or mechanical edits.
  - `Planning` for multi-file modules, schema changes, pipelines, or adversarial testing.
- **Mandatory Report File for Chat:** Explicit requirement to write `/tmp/agy_report.md` containing raw, unedited evidence:
  - `git status --short` and `git diff --stat` (or `git show --stat HEAD` after commit)
  - Sensitive diffs in `config/` or `tests/` when modified
  - Literal `ruff` and `pytest -vv` outputs with exit codes
  - Raw DuckDB and SQLite row counts
  - Invariant query outputs (`INV-1..N`)
  - 3–5 sample rows (or full view output for small dimension/economics views)
  - Explicit declaration of whitelist adherence, extra assumptions, and tests weakened

## 3. Phase-by-Phase Execution Matrix

| Phase | Scope | Recommended Model | Reasoning Level | Execution Mode |
| --- | --- | --- | --- | --- |
| Phase 0 | Bootstrap (Mamba, DDL, YAML, audit SQLite, docs) | `helium` | `medium` | `Planning` |
| Phase 1A | Weather & POS ingestion (`raw` -> `silver`) | `helium` | `medium` | `Planning` |
| Phase 1B | Demand forecasting (`p10`/`p50`/`p90`) | `neon` | `high` | `Planning` |
| Phase 1C | Perishable inventory / Newsvendor optimization | `neon` | `high` | `Planning` |
| Phase 1D | 12-week cashflow scenarios | `helium` | `medium` | `Planning` |
| Phase 1E | Grounded Ollama agent & hash-chained audit | `neon` | `high` | `Planning` |
| Phase 1F | Local BI views & final packaging | `helium` | `low` | `Fast` |
| Closure | Final QA, docs polish, release checklist | `helium` | `low` | `Fast` |

## 4. Closed Loop & Fail-Closed Rules

1. **Closed Loop:** `/tmp/order.md` -> `tmux` + `agy` -> `/tmp/agy_report.md` -> Chat audit.
2. **Strict File Whitelist:** Only create or modify files explicitly listed in the order. Any out-of-scope file must be reported and blocks commit approval.
3. **Zero Silent Exception Swallowing:** Never swallow exceptions with bare `except:` or silent fallbacks. Surface errors clearly and fail closed.
4. **No Weakened Tests:** Never delete, skip, loosen, or mock away adversarial tests (`ADV-1..N`) or invariants (`INV-1..N`) to make checks pass.
5. **Commit Gate:** Commit locally **only** when 100% of gates (`ruff`, `pytest`, `INV`, `ADV`) pass. If any gate fails or is blocked, do **not** commit and report `Status: FAIL` or `Status: BLOCKED` in `/tmp/agy_report.md`.
