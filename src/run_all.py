"""Single-command end-to-end orchestrator for Juice Stand MVP (fail-closed)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.hitl_cli import preflight_hitl_check
from src.agent.memo_agent import DEFAULT_MEMO_DIR, run_memo_agent
from src.ingest.load_pos import DEFAULT_OUTPUT_CSV, run_pos_ingestion
from src.ingest.load_weather import DEFAULT_CACHE_PATH, run_weather_ingestion
from src.init_db import init_db
from src.pipeline.build_dashboard import DEFAULT_OUTPUT_PATH, build_dashboard
from src.pipeline.cashflow_model import run_cashflow_model
from src.pipeline.forecast_demand import (
    DEFAULT_FORECAST_CACHE_PATH,
    run_forecast_pipeline,
)
from src.pipeline.optimize_inventory import run_inventory_optimization


def _offline_cache_bounds(cache_path: Path) -> tuple[date | None, date | None]:
    if not cache_path.is_file():
        return None, None
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    times = payload.get("daily", {}).get("time") or []
    if not times:
        return None, None
    parsed = sorted(date.fromisoformat(str(t)) for t in times)
    return parsed[0], parsed[-1]

DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_AUDIT_DB_PATH = REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite")


def run_all(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    audit_db_path: Path | str = DEFAULT_AUDIT_DB_PATH,
    weather_cache_path: Path | str = DEFAULT_CACHE_PATH,
    forecast_cache_path: Path | str = DEFAULT_FORECAST_CACHE_PATH,
    pos_csv_path: Path | str = DEFAULT_OUTPUT_CSV,
    memo_dir: Path | str = DEFAULT_MEMO_DIR,
    dashboard_path: Path | str = DEFAULT_OUTPUT_PATH,
    offline: bool = False,
    mock_llm: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute all 9 Juice Stand MVP stages sequentially and fail closed on any error."""
    duck_p = Path(duckdb_path)
    audit_p = Path(audit_db_path)
    results: list[dict[str, Any]] = []
    artifacts: dict[str, Any] = {}

    w_start, w_end = (
        _offline_cache_bounds(Path(weather_cache_path)) if offline else (None, None)
    )
    use_forecast_offline = offline and not Path(forecast_cache_path).is_file()
    stages: list[tuple[str, Callable[[], Any]]] = [
        ("init_db", lambda: init_db(duckdb_path=duck_p, audit_db_path=audit_p)),
        (
            "load_weather",
            lambda: run_weather_ingestion(
                start_date=w_start,
                end_date=w_end,
                duckdb_path=duck_p,
                cache_path=weather_cache_path,
                offline=offline,
            ),
        ),
        (
            "load_pos",
            lambda: run_pos_ingestion(
                duckdb_path=duck_p,
                output_csv=pos_csv_path,
                seed=seed,
            ),
        ),
        (
            "forecast_demand",
            lambda: run_forecast_pipeline(
                duckdb_path=duck_p,
                forecast_cache_path=forecast_cache_path,
                offline=use_forecast_offline,
            ),
        ),
        ("optimize_inventory", lambda: run_inventory_optimization(duckdb_path=duck_p)),
        ("cashflow_model", lambda: run_cashflow_model(duckdb_path=duck_p)),
        (
            "memo_agent",
            lambda: run_memo_agent(
                duckdb_path=duck_p,
                audit_db_path=audit_p,
                memo_dir=memo_dir,
                mock_llm=mock_llm,
            ),
        ),
        (
            "hitl_preflight",
            lambda: preflight_hitl_check(
                duckdb_path=duck_p,
                audit_db_path=audit_p,
                dry_run=True,
            ),
        ),
        (
            "build_dashboard",
            lambda: build_dashboard(
                duckdb_path=duck_p,
                audit_db_path=audit_p,
                output_path=dashboard_path,
            ),
        ),
    ]

    for stage_name, fn in stages:
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            print(f"[FAIL] {stage_name} ({elapsed_ms} ms): {exc}", file=sys.stderr)
            raise
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        results.append({"stage": stage_name, "status": "PASS", "elapsed_ms": elapsed_ms})
        artifacts[stage_name] = out

    return {"status": "PASS", "stages": results, "artifacts": artifacts}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full Juice Stand MVP pipeline end-to-end.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--audit-db-path", type=Path, default=DEFAULT_AUDIT_DB_PATH)
    parser.add_argument("--weather-cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--forecast-cache-path", type=Path, default=DEFAULT_FORECAST_CACHE_PATH)
    parser.add_argument("--pos-csv-path", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--memo-dir", type=Path, default=DEFAULT_MEMO_DIR)
    parser.add_argument("--dashboard-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--mock-llm", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        summary = run_all(
            duckdb_path=args.duckdb_path,
            audit_db_path=args.audit_db_path,
            weather_cache_path=args.weather_cache_path,
            forecast_cache_path=args.forecast_cache_path,
            pos_csv_path=args.pos_csv_path,
            memo_dir=args.memo_dir,
            dashboard_path=args.dashboard_path,
            offline=args.offline,
            mock_llm=args.mock_llm,
            seed=args.seed,
        )
    except (FileNotFoundError, OSError, RuntimeError, TypeError, ValueError):
        sys.exit(1)

    total_ms = sum(s["elapsed_ms"] for s in summary["stages"])
    print("stage | status | elapsed_ms")
    for s in summary["stages"]:
        print(f"{s['stage']} | {s['status']} | {s['elapsed_ms']}")
    memo_art = summary["artifacts"]["memo_agent"]
    dash_art = summary["artifacts"]["build_dashboard"]
    print(f"Total Elapsed: {total_ms} ms")
    print(f"Memo: {memo_art['memo_path']}")
    print(f"Dashboard: {dash_art['output_path']} ({dash_art['bytes_written']} bytes)")
    print(f"PO Payload SHA-256: {memo_art['po_payload_sha256']}")


if __name__ == "__main__":
    main()
