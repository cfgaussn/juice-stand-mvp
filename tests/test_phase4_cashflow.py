"""Phase 4 12-week cashflow & liquidity scenario adversarial tests (offline, tmp_path)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.load_pos import run_pos_ingestion
from src.ingest.load_weather import run_weather_ingestion
from src.init_db import init_db
from src.pipeline.cashflow_model import (
    compute_liquidity_summary,
    persist_cashflow,
    project_scenario_cashflow,
    run_cashflow_model,
    validate_cashflow_records,
)
from src.pipeline.forecast_demand import run_forecast_pipeline
from src.pipeline.optimize_inventory import run_inventory_optimization


def _build_valid_36_rows(opening_cash: float = 4_000_000.0) -> list[dict]:
    start = date(2026, 12, 21)
    week_starts = [start + timedelta(weeks=w) for w in range(12)]
    records: list[dict] = []
    for scenario, inflow, cogs in (
        ("downside", 5_000_000.0, 2_200_000.0),
        ("base", 7_000_000.0, 2_300_000.0),
        ("upside", 8_500_000.0, 2_400_000.0),
    ):
        records.extend(
            project_scenario_cashflow(
                opening_cash=opening_cash,
                weekly_inflows=[inflow] * 12,
                weekly_cogs=[cogs] * 12,
                weekly_opex=[1_200_000.0] * 12,
                week_starts=week_starts,
                run_id="cf-test",
                scenario=scenario,
            )
        )
    return records


def _bootstrap_full_tmp_db(tmp_path: Path, n_days: int = 150) -> Path:
    duckdb_path = tmp_path / "cf_test.duckdb"
    audit_path = tmp_path / "cf_audit.sqlite"
    weather_cache = tmp_path / "weather_fixture.json"
    pos_csv = tmp_path / "pos_fixture.csv"

    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    end_date = date.today() - timedelta(days=5)
    start_date = end_date - timedelta(days=n_days - 1)
    rng = np.random.default_rng(7)
    dates = [(start_date + timedelta(days=i)).isoformat() for i in range(n_days)]
    temp_max = [
        round(float(19.0 + 3.0 * np.sin(i / 6.0) + rng.normal(0.0, 1.2)), 2)
        for i in range(n_days)
    ]
    temp_min = [round(t - float(rng.uniform(7.5, 10.5)), 2) for t in temp_max]
    precip = [
        round(
            float(
                rng.choice(
                    [0.0, 0.2, 0.8, 2.5, 6.5, 11.0],
                    p=[0.3, 0.15, 0.1, 0.15, 0.18, 0.12],
                )
            ),
            2,
        )
        for _ in range(n_days)
    ]
    weather_cache.write_text(
        json.dumps(
            {
                "daily": {
                    "time": dates,
                    "temperature_2m_max": temp_max,
                    "temperature_2m_min": temp_min,
                    "precipitation_sum": precip,
                }
            }
        ),
        encoding="utf-8",
    )
    run_weather_ingestion(
        start_date=start_date,
        end_date=end_date,
        duckdb_path=duckdb_path,
        cache_path=weather_cache,
        offline=True,
    )
    run_pos_ingestion(duckdb_path=duckdb_path, output_csv=pos_csv, seed=42)
    run_forecast_pipeline(duckdb_path=duckdb_path, offline=True)
    run_inventory_optimization(duckdb_path=duckdb_path)
    return duckdb_path


def test_reject_accounting_identity_tampering(tmp_path: Path) -> None:
    """ADV-1: Tampering net_cashflow or ending_cash by 0.05 COP fails closed."""
    duckdb_path = tmp_path / "adv1.duckdb"
    init_db(duckdb_path=duckdb_path, audit_db_path=tmp_path / "adv1.sqlite")
    started_at = datetime.now(UTC).replace(tzinfo=None)

    for field in ("net_cashflow", "ending_cash"):
        tampered = _build_valid_36_rows()
        tampered[0][field] = round(tampered[0][field] + 0.05, 2)
        with pytest.raises(ValueError, match="Accounting identity"):
            validate_cashflow_records(tampered, opening_cash_cop=4_000_000.0, weeks=12)
        with pytest.raises(ValueError, match="Accounting identity"):
            persist_cashflow(duckdb_path, tampered, 4_000_000.0, "cf-test", started_at, weeks=12)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_cashflow_weekly").fetchone()[0]
    assert cnt == 0


def test_reject_broken_interweek_cash_chain(tmp_path: Path) -> None:
    """ADV-2: Discontinuity between Week 1 ending_cash and Week 2 opening_cash aborts."""
    duckdb_path = tmp_path / "adv2.duckdb"
    init_db(duckdb_path=duckdb_path, audit_db_path=tmp_path / "adv2.sqlite")
    started_at = datetime.now(UTC).replace(tzinfo=None)

    broken = _build_valid_36_rows()
    # Adjust Week 2 opening_cash and cascade ending_cash so single-row identity still holds
    broken[1]["opening_cash"] = round(broken[1]["opening_cash"] + 100.0, 2)
    broken[1]["ending_cash"] = round(broken[1]["opening_cash"] + broken[1]["net_cashflow"], 2)

    with pytest.raises(ValueError, match="Broken inter-week cash chain"):
        validate_cashflow_records(broken, opening_cash_cop=4_000_000.0, weeks=12)
    with pytest.raises(ValueError, match="Broken inter-week cash chain"):
        persist_cashflow(duckdb_path, broken, 4_000_000.0, "cf-test", started_at, weeks=12)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_cashflow_weekly").fetchone()[0]
    assert cnt == 0


def test_reject_inverted_scenario_ordering() -> None:
    """ADV-3: Week 12 downside >= base or base >= upside MUST raise ValueError."""
    start = date(2026, 12, 21)
    week_starts = [start + timedelta(weeks=w) for w in range(12)]
    inverted: list[dict] = []
    for scenario, inflow in (("downside", 9_000_000.0), ("base", 7_000_000.0), ("upside", 8_000_000.0)):
        inverted.extend(
            project_scenario_cashflow(
                opening_cash=4_000_000.0,
                weekly_inflows=[inflow] * 12,
                weekly_cogs=[2_000_000.0] * 12,
                weekly_opex=[1_200_000.0] * 12,
                week_starts=week_starts,
                run_id="cf-inv",
                scenario=scenario,
            )
        )
    with pytest.raises(ValueError, match="Scenario ordering violated"):
        validate_cashflow_records(inverted, opening_cash_cop=4_000_000.0, weeks=12)


def test_negative_cash_stress_triggers_runway_alert() -> None:
    """ADV-4: Severe revenue shock produces unclamped negative ending cash and runway alerts."""
    week_starts = [date(2026, 12, 21) + timedelta(weeks=w) for w in range(6)]
    stressed = project_scenario_cashflow(
        opening_cash=2_000_000.0,
        weekly_inflows=[1_000_000.0] * 6,
        weekly_cogs=[800_000.0] * 6,
        weekly_opex=[1_200_000.0] * 6,
        week_starts=week_starts,
        run_id="cf-stress",
        scenario="downside",
    )
    summary = compute_liquidity_summary(stressed)

    assert summary["ending_cash_w12"] == pytest.approx(-4_000_000.0)
    assert summary["min_ending_cash"] == pytest.approx(-4_000_000.0)
    assert summary["weeks_negative_cash"] == 4
    assert summary["first_negative_week"] == (date(2026, 12, 21) + timedelta(weeks=2)).isoformat()


def test_cashflow_pipeline_is_idempotent_and_preserves_lineage(tmp_path: Path) -> None:
    """ADV-5: Two runs yield identical sha256, 36 rows, and keep fcst-*/inv-*/cf-* lineage."""
    duckdb_path = _bootstrap_full_tmp_db(tmp_path, n_days=150)

    res1 = run_cashflow_model(duckdb_path=duckdb_path)
    res2 = run_cashflow_model(duckdb_path=duckdb_path)

    assert res1["payload_sha256"] == res2["payload_sha256"]
    assert len(res1["payload_sha256"]) == 64
    assert res1["rows_processed"] == 36
    assert res2["rows_processed"] == 36

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        cf_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_cashflow_weekly").fetchone()[0]
        run_ids = [
            r[0]
            for r in conn.execute("SELECT run_id FROM silver.pipeline_runs ORDER BY run_id").fetchall()
        ]

    assert cf_cnt == 36
    assert len(run_ids) == 3
    assert any(r.startswith("cf-") for r in run_ids)
    assert any(r.startswith("fcst-") for r in run_ids)
    assert any(r.startswith("inv-") for r in run_ids)
