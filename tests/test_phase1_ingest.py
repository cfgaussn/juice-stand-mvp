"""Phase 1 ingestion validation and adversarial tests (offline, tmp_path isolated)."""

from __future__ import annotations

import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ingest.load_pos import load_pos_to_duckdb, run_pos_ingestion
from src.ingest.load_weather import load_weather_to_duckdb, run_weather_ingestion
from src.init_db import init_db


def _bootstrap_tmp_db(tmp_path: Path) -> tuple[Path, Path]:
    duckdb_path = tmp_path / "test_ingest.duckdb"
    audit_path = tmp_path / "test_audit.sqlite"
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)
    return duckdb_path, audit_path


def test_weather_rejects_future_date_and_nulls(tmp_path: Path) -> None:
    """ADV-1: Future dates or null weather values raise ValueError and leave raw empty."""
    duckdb_path, _ = _bootstrap_tmp_db(tmp_path)
    future_date = date.today() + timedelta(days=2)
    valid_date = date.today() - timedelta(days=10)

    future_batch = [
        {
            "weather_date": future_date.isoformat(),
            "temp_max_c": 20.0,
            "temp_min_c": 10.0,
            "precip_mm": 0.0,
        }
    ]
    with pytest.raises(ValueError, match="Future weather_date"):
        load_weather_to_duckdb(duckdb_path, future_batch)

    null_batch = [
        {
            "weather_date": valid_date.isoformat(),
            "temp_max_c": None,
            "temp_min_c": 10.0,
            "precip_mm": 0.0,
        }
    ]
    with pytest.raises(ValueError, match="Null weather measurement"):
        load_weather_to_duckdb(duckdb_path, null_batch)

    null_precip_batch = [
        {
            "weather_date": valid_date.isoformat(),
            "temp_max_c": 19.5,
            "temp_min_c": 9.5,
            "precip_mm": None,
        }
    ]
    with pytest.raises(ValueError, match="Null weather measurement"):
        load_weather_to_duckdb(duckdb_path, null_precip_batch)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        count = conn.execute("SELECT COUNT(*) FROM raw.weather_daily").fetchone()[0]
    assert count == 0


def test_pos_rejects_unknown_sku_and_nonpositive_qty(tmp_path: Path) -> None:
    """ADV-2: Unknown sku_id or qty_cups <= 0 raises ValueError with zero writes."""
    duckdb_path, _ = _bootstrap_tmp_db(tmp_path)
    valid_skus = {"SKU_MANGO", "SKU_LULO"}
    sale_ts = datetime.combine(date.today() - timedelta(days=10), datetime.min.time()).replace(
        hour=10
    )

    unknown_sku_batch = [
        {
            "sale_id": "SALE-TEST-0001",
            "sale_ts": sale_ts,
            "sku_id": "SKU_UNKNOWN",
            "qty_cups": 2,
            "unit_price": 9000.0,
            "payment_method": "cash",
        }
    ]
    with pytest.raises(ValueError, match="Unknown sku_id"):
        load_pos_to_duckdb(duckdb_path, unknown_sku_batch, valid_skus=valid_skus)

    bad_qty_batch = [
        {
            "sale_id": "SALE-TEST-0002",
            "sale_ts": sale_ts,
            "sku_id": "SKU_MANGO",
            "qty_cups": 0,
            "unit_price": 9000.0,
            "payment_method": "cash",
        }
    ]
    with pytest.raises(ValueError, match="Non-positive qty_cups"):
        load_pos_to_duckdb(duckdb_path, bad_qty_batch, valid_skus=valid_skus)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        raw_cnt = conn.execute("SELECT COUNT(*) FROM raw.pos_sales").fetchone()[0]
        silver_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_sales_daily").fetchone()[0]
    assert raw_cnt == 0
    assert silver_cnt == 0


def test_pos_rejects_duplicate_sale_id(tmp_path: Path) -> None:
    """ADV-3: Duplicate sale_id raises ValueError and aborts with zero partial writes."""
    duckdb_path, _ = _bootstrap_tmp_db(tmp_path)
    valid_skus = {"SKU_MANGO"}
    sale_ts = datetime.combine(date.today() - timedelta(days=10), datetime.min.time()).replace(
        hour=11
    )

    dup_batch = [
        {
            "sale_id": "SALE-DUP-0001",
            "sale_ts": sale_ts,
            "sku_id": "SKU_MANGO",
            "qty_cups": 1,
            "unit_price": 9000.0,
            "payment_method": "cash",
        },
        {
            "sale_id": "SALE-DUP-0001",
            "sale_ts": sale_ts + timedelta(minutes=5),
            "sku_id": "SKU_MANGO",
            "qty_cups": 2,
            "unit_price": 9000.0,
            "payment_method": "nequi",
        },
    ]
    with pytest.raises(ValueError, match="Duplicate sale_id"):
        load_pos_to_duckdb(duckdb_path, dup_batch, valid_skus=valid_skus)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        raw_cnt = conn.execute("SELECT COUNT(*) FROM raw.pos_sales").fetchone()[0]
        silver_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_sales_daily").fetchone()[0]
    assert raw_cnt == 0
    assert silver_cnt == 0


def test_ingest_pipeline_is_idempotent(tmp_path: Path) -> None:
    """ADV-4: Repeated weather + POS ingestion with same seed keeps identical counts."""
    duckdb_path, _ = _bootstrap_tmp_db(tmp_path)
    cache_path = tmp_path / "weather_fixture.json"
    pos_csv = tmp_path / "pos_fixture.csv"

    end_date = date.today() - timedelta(days=5)
    start_date = end_date - timedelta(days=9)
    dates = [
        (start_date + timedelta(days=offset)).isoformat()
        for offset in range(10)
    ]
    payload = {
        "daily": {
            "time": dates,
            "temperature_2m_max": [20.0, 21.5, 18.0, 17.5, 22.0, 19.0, 16.5, 20.5, 19.5, 21.0],
            "temperature_2m_min": [10.0, 10.5, 9.5, 9.0, 11.0, 10.0, 8.5, 9.5, 10.0, 10.5],
            "precipitation_sum": [0.0, 0.2, 6.5, 8.0, 0.0, 1.5, 12.0, 0.0, 0.4, 2.0],
        }
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")

    # Run 1
    w1, m1 = run_weather_ingestion(
        start_date=start_date,
        end_date=end_date,
        duckdb_path=duckdb_path,
        cache_path=cache_path,
        offline=True,
    )
    r1, s1 = run_pos_ingestion(duckdb_path=duckdb_path, output_csv=pos_csv, seed=42)

    # Run 2
    w2, m2 = run_weather_ingestion(
        start_date=start_date,
        end_date=end_date,
        duckdb_path=duckdb_path,
        cache_path=cache_path,
        offline=True,
    )
    r2, s2 = run_pos_ingestion(duckdb_path=duckdb_path, output_csv=pos_csv, seed=42)

    assert (w1, m1) == (10, "cache")
    assert (w2, m2) == (10, "cache")
    assert r1 == r2
    assert s1 == s2

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        weather_cnt = conn.execute("SELECT COUNT(*) FROM raw.weather_daily").fetchone()[0]
        pos_cnt = conn.execute("SELECT COUNT(*) FROM raw.pos_sales").fetchone()[0]
        silver_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_sales_daily").fetchone()[0]
        gold_cnt = conn.execute("SELECT COUNT(*) FROM gold.v_daily_margin_kpi").fetchone()[0]

    assert weather_cnt == 10
    assert pos_cnt == r1
    assert silver_cnt == s1
    assert gold_cnt == silver_cnt
