"""Phase 3 perishable inventory & Newsvendor adversarial tests (offline, tmp_path)."""

from __future__ import annotations

import json
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.load_pos import run_pos_ingestion
from src.ingest.load_weather import run_weather_ingestion
from src.init_db import init_db
from src.pipeline.forecast_demand import run_forecast_pipeline
from src.pipeline.optimize_inventory import (
    build_planned_po_records,
    compute_newsvendor_order,
    explode_daily_gross_demand,
    persist_planned_po,
    run_inventory_optimization,
    validate_po_records,
)


def _bootstrap_tmp_db_with_forecast(tmp_path: Path, n_days: int = 150) -> Path:
    duckdb_path = tmp_path / "inv_test.duckdb"
    audit_path = tmp_path / "inv_audit.sqlite"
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
    return duckdb_path


def test_yield_loss_inflates_gross_requirement() -> None:
    """ADV-1: Halving yield_factor (1.0 -> 0.5) strictly doubles gross required_kg."""
    forecast_df = pd.DataFrame(
        [
            {
                "forecast_date": date(2026, 12, 21),
                "sku_id": "SKU_MANGO",
                "yhat_p10": 15.0,
                "yhat_p50": 20.0,
                "yhat_p90": 25.0,
            }
        ]
    )
    bom_df = pd.DataFrame(
        [{"sku_id": "SKU_MANGO", "ingredient_id": "ING_MANGO", "net_qty_per_cup": 0.2}]
    )
    ing_full = pd.DataFrame([{"ingredient_id": "ING_MANGO", "yield_factor": 1.0}])
    ing_half = pd.DataFrame([{"ingredient_id": "ING_MANGO", "yield_factor": 0.5}])

    full_req = float(
        explode_daily_gross_demand(forecast_df, bom_df, ing_full)["mu_day"].iloc[0]
    )
    half_req = float(
        explode_daily_gross_demand(forecast_df, bom_df, ing_half)["mu_day"].iloc[0]
    )

    assert full_req == pytest.approx(4.0)
    assert half_req == pytest.approx(8.0)
    assert half_req == pytest.approx(2.0 * full_req)


def test_newsvendor_monotone_in_costs_and_handles_low_cr() -> None:
    """ADV-2: Monotonicity in c_u / c_o and negative-z clamping when c_o > c_u."""
    base = compute_newsvendor_order(
        required_qty=10.0, demand_std=2.0, underage_cost=10000.0, overage_cost=5000.0, moq=1.0
    )
    higher_co = compute_newsvendor_order(
        required_qty=10.0, demand_std=2.0, underage_cost=10000.0, overage_cost=9000.0, moq=1.0
    )
    higher_cu = compute_newsvendor_order(
        required_qty=10.0, demand_std=2.0, underage_cost=20000.0, overage_cost=5000.0, moq=1.0
    )

    assert higher_co["critical_ratio"] < base["critical_ratio"]
    assert higher_co["suggested_buy_kg"] < base["suggested_buy_kg"]
    assert higher_cu["critical_ratio"] > base["critical_ratio"]
    assert higher_cu["suggested_buy_kg"] > base["suggested_buy_kg"]

    low_cr = compute_newsvendor_order(
        required_qty=10.0, demand_std=2.0, underage_cost=2000.0, overage_cost=8000.0, moq=0.5
    )
    assert low_cr["critical_ratio"] < 0.5
    assert low_cr["safety_stock_kg"] == 0.0
    assert low_cr["suggested_buy_kg"] < 10.0


def test_shelf_life_splits_cycles_and_enforces_moq() -> None:
    """ADV-3: 2-day item -> 4 cycles, 365-day item -> 1 cycle, MOQ & integer unit enforced."""
    dates = [date(2026, 12, 21) + timedelta(days=i) for i in range(7)]
    daily_df = pd.DataFrame(
        [
            {"forecast_date": d, "ingredient_id": "ING_BERRY", "mu_day": 0.4, "sigma_day": 0.1}
            for d in dates
        ]
        + [
            {"forecast_date": d, "ingredient_id": "ING_PACK", "mu_day": 10.3, "sigma_day": 1.0}
            for d in dates
        ]
    )
    ingredients_df = pd.DataFrame(
        [
            {
                "ingredient_id": "ING_BERRY",
                "ingredient_name": "Berry",
                "unit": "kg",
                "yield_factor": 0.85,
                "shelf_life_days": 2,
                "unit_cost": 8000.0,
                "supplier_moq_kg": 3.0,
                "lead_time_days": 1,
            },
            {
                "ingredient_id": "ING_PACK",
                "ingredient_name": "Pack",
                "unit": "unit",
                "yield_factor": 1.0,
                "shelf_life_days": 365,
                "unit_cost": 650.0,
                "supplier_moq_kg": 100.0,
                "lead_time_days": 3,
            },
        ]
    )
    costs = {"ING_BERRY": (25000.0, 8000.0), "ING_PACK": (7000.0, 32.5)}

    records, _summaries = build_planned_po_records("inv-test", daily_df, ingredients_df, costs)
    berry_rows = [r for r in records if r["ingredient_id"] == "ING_BERRY"]
    pack_rows = [r for r in records if r["ingredient_id"] == "ING_PACK"]

    assert len(berry_rows) == 4
    assert len(pack_rows) == 1
    assert all(r["suggested_buy_kg"] >= 3.0 for r in berry_rows)
    assert pack_rows[0]["suggested_buy_kg"] >= 100.0
    assert float(pack_rows[0]["suggested_buy_kg"]).is_integer()


def test_validator_rejects_moq_unknown_ingredient_or_cost_mismatch(tmp_path: Path) -> None:
    """ADV-4: Invalid PO records raise ValueError and leave silver.fct_planned_po empty."""
    duckdb_path = tmp_path / "adv4.duckdb"
    audit_path = tmp_path / "adv4_audit.sqlite"
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    ing_map = {"ING_MANGO": {"supplier_moq_kg": 5.0, "unit_cost": 6000.0}}
    base = {
        "run_id": "inv-test",
        "order_date": date(2026, 12, 20),
        "ingredient_id": "ING_MANGO",
        "required_kg": 4.0,
        "safety_stock_kg": 1.0,
        "suggested_buy_kg": 5.0,
        "estimated_cost": 30000.0,
        "approval_status": "pending",
    }
    bad_cases = [
        {**base, "suggested_buy_kg": 2.0, "estimated_cost": 12000.0},  # below MOQ
        {**base, "ingredient_id": "ING_UNKNOWN"},  # unknown ingredient
        {**base, "required_kg": -1.0},  # negative required_kg
        {**base, "estimated_cost": 29000.0},  # altered cost
    ]
    started_at = datetime.now(UTC).replace(tzinfo=None)

    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_po_records([bad], ing_map)
        with pytest.raises(ValueError):
            persist_planned_po(duckdb_path, [bad], ing_map, "inv-test", started_at)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        po_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_planned_po").fetchone()[0]
    assert po_cnt == 0


def test_inventory_pipeline_is_idempotent_and_feeds_gold_view(tmp_path: Path) -> None:
    """ADV-5: Two consecutive runs give identical sha256, 24 POs, and keep fcst-* lineage."""
    duckdb_path = _bootstrap_tmp_db_with_forecast(tmp_path, n_days=150)

    res1 = run_inventory_optimization(duckdb_path=duckdb_path)
    res2 = run_inventory_optimization(duckdb_path=duckdb_path)

    assert res1["payload_sha256"] == res2["payload_sha256"]
    assert len(res1["payload_sha256"]) == 64
    assert res1["rows_processed"] == 24
    assert res2["rows_processed"] == 24

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        po_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_planned_po").fetchone()[0]
        gold_cnt = conn.execute(
            "SELECT COUNT(*) FROM gold.v_pending_purchase_orders"
        ).fetchone()[0]
        run_ids = [
            row[0]
            for row in conn.execute(
                "SELECT run_id FROM silver.pipeline_runs ORDER BY run_id"
            ).fetchall()
        ]

    assert po_cnt == 24
    assert gold_cnt == 24
    assert len(run_ids) == 2
    assert any(r.startswith("fcst-") for r in run_ids)
    assert any(r.startswith("inv-") for r in run_ids)
