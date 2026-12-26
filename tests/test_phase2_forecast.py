"""Phase 2 zero-leakage demand forecasting adversarial tests (offline, tmp_path isolated)."""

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
from src.pipeline.forecast_demand import (
    ALL_FEATURE_COLUMNS,
    assert_no_temporal_leakage,
    build_feature_frame,
    persist_forecast,
    run_forecast_pipeline,
    validate_forecast_records,
)


def _make_synthetic_panel(n_days: int = 120, start: date = date(2026, 1, 1)) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    skus = ["SKU_MANGO", "SKU_LULO"]
    for day_offset in range(n_days):
        d = start + timedelta(days=day_offset)
        t_max = round(19.0 + 2.5 * np.sin(day_offset / 7.0), 2)
        t_min = round(t_max - 9.0, 2)
        precip = round(float(rng.choice([0.0, 0.5, 2.0, 7.5])), 2)
        for sku_id in skus:
            qty = float(max(1, int(rng.poisson(18.0))))
            rows.append(
                {
                    "sale_date": d,
                    "sku_id": sku_id,
                    "qty_cups": qty,
                    "temp_max_c": t_max,
                    "temp_min_c": t_min,
                    "precip_mm": precip,
                }
            )
    return pd.DataFrame(rows)


def _bootstrap_seeded_tmp_db(tmp_path: Path, n_days: int = 150) -> tuple[Path, date]:
    duckdb_path = tmp_path / "forecast_test.duckdb"
    audit_path = tmp_path / "forecast_audit.sqlite"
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
        round(float(rng.choice([0.0, 0.2, 0.8, 2.5, 6.5, 11.0], p=[0.3, 0.15, 0.1, 0.15, 0.18, 0.12])), 2)
        for _ in range(n_days)
    ]
    payload = {
        "daily": {
            "time": dates,
            "temperature_2m_max": temp_max,
            "temperature_2m_min": temp_min,
            "precipitation_sum": precip,
        }
    }
    weather_cache.write_text(json.dumps(payload), encoding="utf-8")

    run_weather_ingestion(
        start_date=start_date,
        end_date=end_date,
        duckdb_path=duckdb_path,
        cache_path=weather_cache,
        offline=True,
    )
    run_pos_ingestion(duckdb_path=duckdb_path, output_csv=pos_csv, seed=42)
    return duckdb_path, end_date


def test_reject_temporal_leakage() -> None:
    """ADV-1: Overlapping or reversed train/test date boundaries MUST raise ValueError."""
    train_dates = [date(2026, 5, 1), date(2026, 5, 10)]

    # Exact boundary overlap: max(train) == min(test)
    with pytest.raises(ValueError, match="Temporal leakage"):
        assert_no_temporal_leakage(train_dates, [date(2026, 5, 10), date(2026, 5, 11)])

    # Reversed boundary: max(train) > min(test)
    with pytest.raises(ValueError, match="Temporal leakage"):
        assert_no_temporal_leakage(train_dates, [date(2026, 5, 8), date(2026, 5, 12)])

    # Empty date sequence
    with pytest.raises(ValueError, match="empty"):
        assert_no_temporal_leakage([], [date(2026, 5, 11)])

    # Strictly valid split passes cleanly
    assert_no_temporal_leakage(train_dates, [date(2026, 5, 11), date(2026, 5, 12)])


def test_feature_lags_do_not_leak_future_sales() -> None:
    """ADV-2: Mutating qty_cups for dates >= T leaves all features for dates <= T identical."""
    panel = _make_synthetic_panel(n_days=120, start=date(2026, 1, 1))
    cutoff_date = date(2026, 4, 15)

    features_original = build_feature_frame(panel, horizon_days=7)

    mutated_panel = panel.copy()
    mutated_panel.loc[mutated_panel["sale_date"] >= cutoff_date, "qty_cups"] *= 1000.0
    features_mutated = build_feature_frame(mutated_panel, horizon_days=7)

    orig_up_to_t = (
        features_original[features_original["sale_date"] <= cutoff_date][ALL_FEATURE_COLUMNS]
        .reset_index(drop=True)
    )
    mut_up_to_t = (
        features_mutated[features_mutated["sale_date"] <= cutoff_date][ALL_FEATURE_COLUMNS]
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(orig_up_to_t, mut_up_to_t, check_exact=True)

    # Specifically verify the forecast row at date == T has non-null lags and exact equality
    orig_at_t = (
        features_original[features_original["sale_date"] == cutoff_date][ALL_FEATURE_COLUMNS]
        .reset_index(drop=True)
    )
    mut_at_t = (
        features_mutated[features_mutated["sale_date"] == cutoff_date][ALL_FEATURE_COLUMNS]
        .reset_index(drop=True)
    )
    assert not orig_at_t.isna().any().any()
    pd.testing.assert_frame_equal(orig_at_t, mut_at_t, check_exact=True)


def test_reject_invalid_quantile_ordering_or_negative_forecast(tmp_path: Path) -> None:
    """ADV-3: Invalid quantile ordering, negative values, or non-future dates fail closed."""
    duckdb_path = tmp_path / "adv3.duckdb"
    audit_path = tmp_path / "adv3_audit.sqlite"
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    as_of = date(2026, 12, 20)
    valid_skus = {"SKU_MANGO"}
    started_at = datetime.now(UTC).replace(tzinfo=None)

    base_record = {
        "run_id": "fcst-test",
        "forecast_date": date(2026, 12, 21),
        "sku_id": "SKU_MANGO",
        "model_name": "weather_ridge",
        "yhat_p10": 15.0,
        "yhat_p50": 20.0,
        "yhat_p90": 25.0,
    }

    bad_cases = [
        {**base_record, "yhat_p10": 22.0, "yhat_p50": 20.0, "yhat_p90": 25.0},  # p10 > p50
        {**base_record, "yhat_p10": 15.0, "yhat_p50": 28.0, "yhat_p90": 25.0},  # p50 > p90
        {**base_record, "yhat_p10": -1.0, "yhat_p50": 20.0, "yhat_p90": 25.0},  # negative
        {**base_record, "forecast_date": as_of},  # not strictly future
    ]

    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_forecast_records(
                [bad], as_of_date=as_of, valid_skus=valid_skus, horizon_days=1
            )
        with pytest.raises(ValueError):
            persist_forecast(
                duckdb_path=duckdb_path,
                records=[bad],
                as_of_date=as_of,
                valid_skus=valid_skus,
                horizon_days=1,
                run_id="fcst-test",
                mape_score=0.15,
                started_at=started_at,
            )

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        fcst_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_demand_forecast").fetchone()[0]
        run_cnt = conn.execute("SELECT COUNT(*) FROM silver.pipeline_runs").fetchone()[0]
    assert fcst_cnt == 0
    assert run_cnt == 0


def test_forecast_beats_baseline_and_is_idempotent(tmp_path: Path) -> None:
    """ADV-4: Offline pipeline beats lag-7 baseline and produces identical sha256 across 2 runs."""
    duckdb_path, _end_date = _bootstrap_seeded_tmp_db(tmp_path, n_days=150)

    res1 = run_forecast_pipeline(duckdb_path=duckdb_path, offline=True)
    res2 = run_forecast_pipeline(duckdb_path=duckdb_path, offline=True)

    assert res1["payload_sha256"] == res2["payload_sha256"]
    assert len(res1["payload_sha256"]) == 64
    assert res1["winning_mape"] < res1["baseline_mape"]
    assert res1["rows_processed"] == 42
    assert res2["rows_processed"] == 42

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        fcst_cnt = conn.execute("SELECT COUNT(*) FROM silver.fct_demand_forecast").fetchone()[0]
        run_cnt = conn.execute("SELECT COUNT(*) FROM silver.pipeline_runs").fetchone()[0]
        bad_quantiles = conn.execute(
            """
            SELECT COUNT(*) FROM silver.fct_demand_forecast
            WHERE yhat_p10 < 0 OR yhat_p50 < 0 OR yhat_p90 < 0
               OR yhat_p10 > yhat_p50 OR yhat_p50 > yhat_p90
            """
        ).fetchone()[0]
        non_future = conn.execute(
            """
            SELECT COUNT(*) FROM silver.fct_demand_forecast
            WHERE forecast_date <= (SELECT MAX(sale_date) FROM silver.fct_sales_daily)
            """
        ).fetchone()[0]

    assert fcst_cnt == 42
    assert run_cnt == 1
    assert bad_quantiles == 0
    assert non_future == 0
