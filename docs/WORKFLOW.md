# Dual-Speed Maker-Checker & Direct-Order `agy` Workflow

This document defines the mandatory protocol for planning, executing, auditing, and committing work in `juice-stand-mvp`.

## 1. Role Split

- **Chat (Gemini Web) — Architect & Checker:** Designs schemas and contracts, sets business assumptions, specifies mandatory invariants (`INV-1..N`) and adversarial tests (`ADV-1..N`), emits structured orders pasted directly into `agy`, and audits literal evidence in `/tmp/agy_report.md`.
- **`agy` CLI (in `tmux`) — Builder & Maker:** Executes orders strictly inside the file whitelist, runs commands via `mamba run -n juice-stand-mvp`, executes `ruff` and `pytest`, writes literal evidence to `/tmp/agy_report.md`, and commits only when all gates pass.
- **Manual Edit:** Reserved for trivial (<10-line) tweaks that do not alter schema contracts, business logic, or tests.

## 2. Mandatory Order Header

Every order emitted by Chat must specify the following execution configuration in its header:

- **Model Selection:** Explicit model (`helium`, `neon`, or specified alternative):
  - `helium` for deterministic scaffolding, SQL/DDL, YAML, routine ETL, orchestrators, docs, and standard tests.
  - `neon` for statistical/time-series modeling, Newsvendor optimization, subtle debugging, and fail-closed agent contracts.
- **Reasoning Level:** Explicit level (`low`, `medium`, or `high`) matched to task ambiguity and mathematical/architectural risk.
- **Execution Mode:** Explicit mode:
  - `Fast` for isolated single-file or mechanical edits.
  - `Planning` for multi-file modules, schema changes, pipelines, or adversarial testing.
- **Mandatory Report File for Chat:** Explicit requirement to overwrite `/tmp/agy_report.md` with raw, unedited evidence (`git status --short`, `git show --stat HEAD`, `ruff`, `pytest -vv`, DuckDB/SQLite invariants, sample outputs, full untruncated adversarial test file, and whitelist/assumptions declaration).

## 3. Closed Loop & Fail-Closed Rules

1. **Closed Loop:** Direct Order Paste into `agy` -> execute & verify -> overwrite `/tmp/agy_report.md` -> Chat audit.
2. **Strict File Whitelist:** Only create or modify files explicitly listed in the order. Any out-of-scope file blocks commit approval.
3. **Zero Silent Exception Swallowing:** Never swallow exceptions or silently fall back to mocks. Fail closed clearly.
4. **No Weakened Tests:** Never delete, skip, loosen, or mock away adversarial tests (`ADV-1..N`) or invariants (`INV-1..N`).
5. **Commit Gate:** Commit locally **only** when 100% of gates (`ruff`, `pytest`, `INV`, `ADV`) pass. Otherwise do **not** commit and report `Status: FAIL` or `BLOCKED` in `/tmp/agy_report.md`.

## 4. Completed MVP Delivery Log (`v1.0.0-mvp`)

| Order | Scope | Model | Reasoning | Mode | Commit |
| --- | --- | --- | --- | --- | --- |
| `ORD-01` | Phase 0 Bootstrap (Mamba, DDL, YAML, audit SQLite, docs) | `helium` | `medium` | `Planning` | `b50959b` |
| `ORD-02` | Open-Meteo Bogotá weather & deterministic POS ingestion | `helium` | `medium` | `Planning` | `6684d81` |
| `ORD-03` | Zero-leakage demand forecasting (7-day P10/P50/P90) | `neon` | `high` | `Planning` | `78afca3` |
| `ORD-04` | Shelf-life constrained Newsvendor perishable PO optimizer | `neon` | `high` | `Planning` | `e741eaf` |
| `ORD-05` | 12-week weekly cashflow & liquidity scenario engine | `helium` | `medium` | `Planning` | `9165426` |
| `ORD-06` | Grounded local Ollama memo agent, SHA-256 chain & HITL CLI | `neon` | `high` | `Planning` | `d81845e` |
| `ORD-07` | End-to-end orchestrator, offline SVG/HTML BI & `v1.0.0-mvp` | `helium` | `medium` | `Planning` | HEAD (`v1.0.0-mvp`) |
