"""Phase 10 daily FEFO perishable inventory & cashflow v2 adversarial tests."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.hitl_cli import apply_hitl_decision
from src.pipeline.cashflow_model import decompose_scenario_cogs
from src.pipeline.simulate_fefo import run_fefo_simulation, simulate_fefo_path
from src.run_all import run_all


def _write_weather_fixture(cache_path: Path, n_days: int = 150) -> None:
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
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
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


def _tmp_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "duckdb_path": tmp_path / "p10.duckdb",
        "audit_db_path": tmp_path / "audit.sqlite",
        "weather_cache_path": tmp_path / "weather.json",
        "forecast_cache_path": tmp_path / "forecast_weather.json",
        "pos_csv_path": tmp_path / "pos.csv",
        "memo_dir": tmp_path / "memos",
        "dashboard_path": tmp_path / "dashboard.html",
    }


def test_fefo_mass_and_demand_conservation_and_lot_ordering() -> None:
    """ADV-1: Strict FEFO consumes expiring lot first with zero waste and exact conservation."""
    res = simulate_fefo_path(
        daily_demand=[6.0, 5.0],
        deliveries_by_day={0: 10.0, 1: 10.0},
        shelf_life_days=2,
    )
    assert res["total_expired_kg"] == pytest.approx(0.0)
    assert res["ending_carryover_kg"] == pytest.approx(9.0)
    assert res["total_consumed_kg"] == pytest.approx(11.0)
    assert res["total_stockout_kg"] == pytest.approx(0.0)
    assert res["total_delivered_kg"] == pytest.approx(
        res["total_consumed_kg"] + res["total_expired_kg"] + res["ending_carryover_kg"]
    )
    assert res["total_demand_kg"] == pytest.approx(
        res["total_consumed_kg"] + res["total_stockout_kg"]
    )


def test_fefo_zero_spoilage_non_perishable_and_full_expiry_unused_perishable() -> None:
    """ADV-2: 365-day item has 0 spoilage; unused 2-day perishable expires 100%."""
    dry = simulate_fefo_path(
        daily_demand=[100.0] * 7,
        deliveries_by_day={0: 800.0},
        shelf_life_days=365,
    )
    assert dry["total_expired_kg"] == pytest.approx(0.0)
    assert dry["ending_carryover_kg"] == pytest.approx(100.0)

    unused = simulate_fefo_path(
        daily_demand=[0.0] * 7,
        deliveries_by_day={0: 5.0},
        shelf_life_days=2,
    )
    assert unused["total_expired_kg"] == pytest.approx(5.0)
    assert unused["ending_carryover_kg"] == pytest.approx(0.0)


def test_fefo_newsvendor_reduces_total_mismatch_cost_vs_naive_p50(tmp_path: Path) -> None:
    """ADV-3: Newsvendor beats Naive P50 on fill rate & total mismatch cost reproducibly."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    sim_dir = tmp_path / "sim"
    r1 = run_fefo_simulation(
        duckdb_path=paths["duckdb_path"], n_sims=300, seed=42, output_dir=sim_dir
    )
    r2 = run_fefo_simulation(
        duckdb_path=paths["duckdb_path"], n_sims=300, seed=42, output_dir=sim_dir
    )

    assert r1["portfolio"] == r2["portfolio"]
    assert r1["ingredients"] == r2["ingredients"]
    nv = r1["portfolio"]["newsvendor"]
    na = r1["portfolio"]["naive_p50"]
    assert nv["mc_fill_rate_pct"] > na["mc_fill_rate_pct"]
    assert nv["mc_total_mismatch_cost_cop"] < na["mc_total_mismatch_cost_cop"]
    assert r1["portfolio"]["net_economic_savings_cop"] > 0.0
    assert Path(r1["md_path"]).is_file()
    assert Path(r1["json_path"]).is_file()


def test_cashflow_v2_separates_demand_cogs_from_variable_waste(tmp_path: Path) -> None:
    """ADV-4: demand_mult scales demand COGS; waste_mult scales waste; COGS ordered D<B<U."""
    assert decompose_scenario_cogs(2000.0, 200.0, 1.15, 0.85) == pytest.approx(2470.0)
    assert decompose_scenario_cogs(2000.0, 200.0, 0.80, 1.25) == pytest.approx(1850.0)
    with pytest.raises(ValueError):
        decompose_scenario_cogs(-1.0, 200.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        decompose_scenario_cogs(2000.0, 200.0, 0.0, 1.0)

    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    with duckdb.connect(str(paths["duckdb_path"]), read_only=True) as dconn:
        w1_po = float(
            dconn.execute("SELECT ROUND(SUM(estimated_cost), 2) FROM silver.fct_planned_po").fetchone()[0]
        )
        w1_cogs = dict(
            dconn.execute(
                """
                SELECT scenario, CAST(outflow_cogs AS DOUBLE)
                FROM silver.fct_cashflow_weekly
                WHERE week_start = (SELECT MIN(week_start) FROM silver.fct_cashflow_weekly)
                """
            ).fetchall()
        )
        w12_cash = dict(
            dconn.execute(
                """
                SELECT scenario, CAST(ending_cash AS DOUBLE)
                FROM silver.fct_cashflow_weekly
                WHERE week_start = (SELECT MAX(week_start) FROM silver.fct_cashflow_weekly)
                """
            ).fetchall()
        )

    assert w1_cogs["downside"] < w1_cogs["base"] < w1_cogs["upside"]
    assert w1_cogs["base"] == pytest.approx(w1_po)
    assert w12_cash["downside"] < w12_cash["base"] < w12_cash["upside"]


def test_fefo_fails_closed_on_invalid_inputs_and_preserves_approved_db(tmp_path: Path) -> None:
    """ADV-5: Invalid FEFO args fail closed; approved DB runs cleanly without mutation."""
    with pytest.raises(ValueError):
        simulate_fefo_path([1.0], {0: 1.0}, shelf_life_days=0)
    with pytest.raises(ValueError):
        simulate_fefo_path([-1.0], {0: 1.0}, shelf_life_days=2)
    with pytest.raises(ValueError):
        simulate_fefo_path([1.0], {5: 1.0}, shelf_life_days=2)

    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    res = run_all(**paths, offline=True, mock_llm=True)
    draft_id = res["artifacts"]["memo_agent"]["draft_id"]

    apply_hitl_decision(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        draft_id=draft_id,
        decision="approve",
        reviewer="reyfen",
    )

    sim = run_fefo_simulation(
        duckdb_path=paths["duckdb_path"], n_sims=100, seed=42, write_reports=False
    )
    assert len(sim["ingredients"]) == 9

    with duckdb.connect(str(paths["duckdb_path"]), read_only=True) as dconn:
        approved = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'approved'"
        ).fetchone()[0]
    with sqlite3.connect(str(paths["audit_db_path"])) as sconn:
        hitl_cnt = sconn.execute("SELECT COUNT(*) FROM hitl_decisions").fetchone()[0]
    assert approved == 24
    assert hitl_cnt == 1
