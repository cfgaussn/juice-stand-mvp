"""Zero-leakage weather-aware 7-day demand forecasting with P10/P50/P90 calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import requests
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_FORECAST_CACHE_PATH = (
    REPO_ROOT / "data" / "raw" / "weather_forecast_bogota.json"
)
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DEFAULT_TIMEZONE = "America/Bogota"
DEFAULT_HORIZON_DAYS = 7
DEFAULT_N_FOLDS = 8
MIN_HISTORY_DAYS = 90
QUINCENA_DAYS = frozenset({1, 2, 15, 16, 17, 28, 29, 30, 31})

NUMERIC_FEATURES: list[str] = [
    "lag_7",
    "lag_14",
    "lag_21",
    "roll_mean_7_lag7",
    "roll_std_7_lag7",
    "roll_mean_28_lag7",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "is_quincena",
    "month",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "temp_max_c",
    "temp_min_c",
    "temp_range_c",
    "precip_mm",
    "is_rainy",
    "log1p_precip",
]
CATEGORICAL_FEATURES: list[str] = ["sku_id"]
ALL_FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def _to_date(value: Any, field_name: str = "date") -> date:
    if isinstance(value, pd.Timestamp):
        return value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip())
    raise ValueError(f"Invalid or missing {field_name}: {value!r}")


def _load_coordinates(assumptions_path: Path) -> tuple[float, float]:
    with assumptions_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {assumptions_path}")
    location = data.get("location")
    if not isinstance(location, dict):
        raise TypeError(f"Missing 'location' mapping in {assumptions_path}")
    return float(location["latitude"]), float(location["longitude"])


def assert_no_temporal_leakage(
    train_dates: Iterable[Any], test_dates: Iterable[Any]
) -> None:
    """Fail closed if training and test date ranges are empty, overlap, or reverse."""
    train_list = [_to_date(d, "train_date") for d in train_dates]
    test_list = [_to_date(d, "test_date") for d in test_dates]
    if not train_list:
        raise ValueError("Temporal leakage check failed: train_dates is empty")
    if not test_list:
        raise ValueError("Temporal leakage check failed: test_dates is empty")
    max_train = max(train_list)
    min_test = min(test_list)
    if max_train >= min_test:
        raise ValueError(
            "Temporal leakage detected: "
            f"max(train_dates)={max_train.isoformat()} >= "
            f"min(test_dates)={min_test.isoformat()}"
        )


def load_historical_panel(
    duckdb_path: Path | str,
) -> tuple[pd.DataFrame, list[str], date]:
    """Load daily historical SKU sales joined with weather and validate preconditions."""
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        active_skus = [
            str(row[0])
            for row in conn.execute(
                """
                SELECT sku_id
                FROM silver.dim_products
                WHERE is_active = TRUE
                ORDER BY sku_id
                """
            ).fetchall()
        ]
        if not active_skus:
            raise ValueError("silver.dim_products has no active SKUs")

        df = conn.execute(
            """
            SELECT
                s.sale_date,
                s.sku_id,
                CAST(s.qty_cups AS DOUBLE) AS qty_cups,
                CAST(w.temp_max_c AS DOUBLE) AS temp_max_c,
                CAST(w.temp_min_c AS DOUBLE) AS temp_min_c,
                CAST(w.precip_mm AS DOUBLE) AS precip_mm
            FROM silver.fct_sales_daily AS s
            INNER JOIN silver.dim_products AS p
                ON s.sku_id = p.sku_id AND p.is_active = TRUE
            LEFT JOIN raw.weather_daily AS w
                ON s.sale_date = w.weather_date
            ORDER BY s.sku_id ASC, s.sale_date ASC
            """
        ).df()

    if df.empty:
        raise ValueError("Historical sales panel is empty")

    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date
    distinct_dates = sorted(df["sale_date"].unique())
    if len(distinct_dates) < MIN_HISTORY_DAYS:
        raise ValueError(
            f"Insufficient history: {len(distinct_dates)} distinct days "
            f"(minimum required: {MIN_HISTORY_DAYS})"
        )

    min_date = distinct_dates[0]
    max_date = distinct_dates[-1]
    expected_span_days = (max_date - min_date).days + 1
    if len(distinct_dates) != expected_span_days:
        raise ValueError(
            f"Historical calendar has gaps: found {len(distinct_dates)} distinct days "
            f"between {min_date.isoformat()} and {max_date.isoformat()} "
            f"(expected {expected_span_days})"
        )

    weather_cols = ["temp_max_c", "temp_min_c", "precip_mm"]
    if df[weather_cols].isna().any().any():
        raise ValueError("Missing weather values detected in historical panel")

    expected_rows = expected_span_days * len(active_skus)
    if len(df) != expected_rows:
        raise ValueError(
            f"Incomplete SKU panel: found {len(df)} rows, expected {expected_rows} "
            f"({expected_span_days} days * {len(active_skus)} active SKUs)"
        )

    counts_per_sku = df.groupby("sku_id")["sale_date"].nunique()
    if set(counts_per_sku.index) != set(active_skus) or (
        counts_per_sku != expected_span_days
    ).any():
        raise ValueError("One or more active SKUs are missing dates in historical span")

    return df, active_skus, max_date


def build_feature_frame(
    panel_df: pd.DataFrame, horizon_days: int = DEFAULT_HORIZON_DAYS
) -> pd.DataFrame:
    """Build strictly horizon-safe autoregressive, calendar, and weather features.

    All target-derived features use lags >= max(7, horizon_days) per sku_id so that
    multi-step forecasts across h = 1..horizon_days never access future sales.
    """
    if horizon_days < 1:
        raise ValueError(f"horizon_days must be >= 1, got {horizon_days}")

    base_lag = max(7, horizon_days)
    df = panel_df.copy()
    df["sale_date"] = pd.to_datetime(df["sale_date"]).dt.date
    df = df.sort_values(["sku_id", "sale_date"], kind="mergesort").reset_index(
        drop=True
    )

    grouped_qty = df.groupby("sku_id", sort=False)["qty_cups"]
    shifted_base = grouped_qty.shift(base_lag)

    df["lag_7"] = shifted_base
    df["lag_14"] = grouped_qty.shift(base_lag + 7)
    df["lag_21"] = grouped_qty.shift(base_lag + 14)

    df["roll_mean_7_lag7"] = (
        shifted_base.groupby(df["sku_id"], sort=False)
        .rolling(window=7, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["roll_std_7_lag7"] = (
        shifted_base.groupby(df["sku_id"], sort=False)
        .rolling(window=7, min_periods=7)
        .std(ddof=0)
        .reset_index(level=0, drop=True)
    )
    df["roll_mean_28_lag7"] = (
        shifted_base.groupby(df["sku_id"], sort=False)
        .rolling(window=28, min_periods=28)
        .mean()
        .reset_index(level=0, drop=True)
    )

    dt = pd.to_datetime(df["sale_date"])
    dow = dt.dt.day_of_week.astype(float)
    dom = dt.dt.day.astype(float)
    doy = dt.dt.day_of_year.astype(float)

    df["day_of_week"] = dow
    df["is_weekend"] = (dow >= 5).astype(float)
    df["day_of_month"] = dom
    df["is_quincena"] = dt.dt.day.isin(QUINCENA_DAYS).astype(float)
    df["month"] = dt.dt.month.astype(float)
    df["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    df["temp_max_c"] = df["temp_max_c"].astype(float)
    df["temp_min_c"] = df["temp_min_c"].astype(float)
    df["temp_range_c"] = df["temp_max_c"] - df["temp_min_c"]
    df["precip_mm"] = df["precip_mm"].astype(float)
    df["is_rainy"] = (df["precip_mm"] >= 5.0).astype(float)
    df["log1p_precip"] = np.log1p(np.maximum(df["precip_mm"], 0.0))

    return df


def _build_ridge_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            ("sku", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            ("model", Ridge(alpha=10.0)),
        ]
    )


def _build_hgb_pipeline() -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "sku",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_depth=4,
                    learning_rate=0.05,
                    max_iter=200,
                    min_samples_leaf=10,
                    random_state=42,
                ),
            ),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    abs_err = np.abs(y_true - y_pred)
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)))
    wape = float(np.sum(abs_err) / np.maximum(np.sum(np.abs(y_true)), 1.0))
    mae = float(np.mean(abs_err))
    return {"mape": mape, "wape": wape, "mae": mae}


def run_walk_forward_backtest(
    feature_df: pd.DataFrame,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    n_folds: int = DEFAULT_N_FOLDS,
) -> tuple[dict[str, dict[str, float]], str, pd.DataFrame]:
    """Run expanding-window walk-forward backtest across n_folds * horizon_days."""
    if n_folds < 1:
        raise ValueError(f"n_folds must be >= 1, got {n_folds}")

    valid_df = feature_df.dropna(subset=[*NUMERIC_FEATURES, "qty_cups"]).copy()
    distinct_dates = sorted(valid_df["sale_date"].unique())
    backtest_days = n_folds * horizon_days
    if len(distinct_dates) <= backtest_days:
        raise ValueError(
            f"Not enough valid post-lag history ({len(distinct_dates)} days) "
            f"for {n_folds} folds of {horizon_days} days"
        )

    as_of_date = distinct_dates[-1]
    oof_chunks: list[pd.DataFrame] = []

    for fold_idx in range(n_folds):
        days_from_end = (n_folds - fold_idx) * horizon_days - 1
        fold_start = as_of_date - timedelta(days=days_from_end)
        fold_end = fold_start + timedelta(days=horizon_days - 1)

        train_df = valid_df[valid_df["sale_date"] < fold_start]
        test_df = valid_df[
            (valid_df["sale_date"] >= fold_start) & (valid_df["sale_date"] <= fold_end)
        ]
        assert_no_temporal_leakage(train_df["sale_date"], test_df["sale_date"])

        x_train = train_df[ALL_FEATURE_COLUMNS]
        y_train = train_df["qty_cups"].to_numpy(dtype=float)
        x_test = test_df[ALL_FEATURE_COLUMNS]

        ridge_model = _build_ridge_pipeline()
        ridge_model.fit(x_train, y_train)
        pred_ridge = np.maximum(0.0, ridge_model.predict(x_test))

        hgb_model = _build_hgb_pipeline()
        hgb_model.fit(x_train, y_train)
        pred_hgb = np.maximum(0.0, hgb_model.predict(x_test))

        pred_naive = np.maximum(0.0, test_df["lag_7"].to_numpy(dtype=float))

        fold_oof = test_df[["sale_date", "sku_id", "qty_cups"]].copy()
        fold_oof["fold"] = fold_idx + 1
        fold_oof["seasonal_naive_lag7"] = pred_naive
        fold_oof["weather_ridge"] = pred_ridge
        fold_oof["weather_hgb"] = pred_hgb
        oof_chunks.append(fold_oof)

    oof_df = pd.concat(oof_chunks, ignore_index=True)
    y_true = oof_df["qty_cups"].to_numpy(dtype=float)

    metrics: dict[str, dict[str, float]] = {
        model_name: _compute_metrics(y_true, oof_df[model_name].to_numpy(dtype=float))
        for model_name in ("seasonal_naive_lag7", "weather_ridge", "weather_hgb")
    }

    winning_model = (
        "weather_ridge"
        if metrics["weather_ridge"]["mape"] <= metrics["weather_hgb"]["mape"]
        else "weather_hgb"
    )
    baseline_mape = metrics["seasonal_naive_lag7"]["mape"]
    winning_mape = metrics[winning_model]["mape"]
    if winning_mape >= baseline_mape:
        raise RuntimeError(
            "Fail-closed quality gate triggered: winning weather model "
            f"{winning_model} (MAPE={winning_mape:.4f}) did not beat "
            f"seasonal_naive_lag7 (MAPE={baseline_mape:.4f})"
        )

    return metrics, winning_model, oof_df


def _calibrate_residual_quantiles(
    oof_df: pd.DataFrame, winning_model: str
) -> tuple[dict[str, tuple[float, float, float]], float]:
    residuals = oof_df["qty_cups"].to_numpy(dtype=float) - oof_df[
        winning_model
    ].to_numpy(dtype=float)
    work = oof_df[["sku_id", "qty_cups", winning_model]].copy()
    work["residual"] = residuals

    quantiles_by_sku: dict[str, tuple[float, float, float]] = {}
    for sku_id, grp in work.groupby("sku_id", sort=True):
        q10, q50, q90 = np.quantile(
            grp["residual"].to_numpy(dtype=float), [0.10, 0.50, 0.90]
        )
        quantiles_by_sku[str(sku_id)] = (float(q10), float(q50), float(q90))

    covered = 0
    for row in work.itertuples(index=False):
        q10, _q50, q90 = quantiles_by_sku[str(row.sku_id)]
        yhat = float(getattr(row, winning_model))
        p10 = max(0.0, round(yhat + q10, 2))
        p90 = max(0.0, round(yhat + q90, 2))
        if p10 <= float(row.qty_cups) <= p90:
            covered += 1

    coverage_rate = covered / len(work) if len(work) > 0 else 0.0
    return quantiles_by_sku, coverage_rate


def _parse_forecast_weather_payload(payload: dict[str, Any]) -> pd.DataFrame:
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise TypeError("Open-Meteo forecast payload missing 'daily' object")

    dates = daily.get("time")
    temp_max = daily.get("temperature_2m_max")
    temp_min = daily.get("temperature_2m_min")
    precip = daily.get("precipitation_sum")
    if not all(isinstance(col, list) for col in (dates, temp_max, temp_min, precip)):
        raise ValueError("Open-Meteo forecast payload missing required daily arrays")
    if len({len(dates), len(temp_max), len(temp_min), len(precip)}) != 1:
        raise ValueError("Open-Meteo forecast daily arrays have mismatched lengths")

    rows = [
        {
            "weather_date": _to_date(dates[i], f"time[{i}]"),
            "temp_max_c": temp_max[i],
            "temp_min_c": temp_min[i],
            "precip_mm": precip[i],
        }
        for i in range(len(dates))
    ]
    return pd.DataFrame(rows)


def _extract_required_weather(
    weather_df: pd.DataFrame, target_dates: list[date]
) -> pd.DataFrame:
    if weather_df.empty:
        raise ValueError("Future weather DataFrame is empty")
    df = weather_df.copy()
    df["weather_date"] = pd.to_datetime(df["weather_date"]).dt.date
    scoped = df[df["weather_date"].isin(target_dates)].drop_duplicates(
        subset=["weather_date"], keep="last"
    )
    missing_dates = sorted(set(target_dates) - set(scoped["weather_date"]))
    if missing_dates:
        missing_str = ", ".join(d.isoformat() for d in missing_dates)
        raise ValueError(f"Future weather missing required forecast dates: {missing_str}")

    for col in ("temp_max_c", "temp_min_c", "precip_mm"):
        if scoped[col].isna().any():
            raise ValueError(f"Future weather contains null values in column '{col}'")
        scoped[col] = scoped[col].astype(float)

    if (scoped["temp_max_c"] < scoped["temp_min_c"]).any():
        raise ValueError("Future weather has temp_max_c < temp_min_c")
    if (scoped["precip_mm"] < 0).any():
        raise ValueError("Future weather has negative precip_mm")

    return scoped.sort_values("weather_date").reset_index(drop=True)


def fetch_future_weather_payload(
    latitude: float,
    longitude: float,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Fetch daily forecast weather from Open-Meteo Forecast API."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": DEFAULT_TIMEZONE,
        "past_days": 7,
        "forecast_days": 14,
    }
    response = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout_s)
    if response.status_code != 200:
        raise RuntimeError(
            f"Open-Meteo Forecast API failed with HTTP {response.status_code}: "
            f"{response.text[:300]}"
        )
    payload = response.json()
    if not isinstance(payload, dict):
        raise TypeError("Open-Meteo Forecast API returned non-object JSON payload")
    return payload


def get_future_weather(
    duckdb_path: Path | str,
    as_of_date: date,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
    forecast_cache_path: Path | str = DEFAULT_FORECAST_CACHE_PATH,
    refresh_weather: bool = False,
    offline: bool = False,
    future_weather_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, str]:
    """Acquire validated daily weather for [as_of_date + 1, as_of_date + horizon_days]."""
    target_dates = [as_of_date + timedelta(days=h) for h in range(1, horizon_days + 1)]

    if future_weather_df is not None:
        return _extract_required_weather(future_weather_df, target_dates), "provided-df"

    if offline:
        with duckdb.connect(str(duckdb_path), read_only=True) as conn:
            trailing = conn.execute(
                """
                SELECT
                    CAST(temp_max_c AS DOUBLE) AS temp_max_c,
                    CAST(temp_min_c AS DOUBLE) AS temp_min_c,
                    CAST(precip_mm AS DOUBLE) AS precip_mm
                FROM raw.weather_daily
                WHERE weather_date <= ?
                ORDER BY weather_date DESC
                LIMIT 14
                """,
                [as_of_date],
            ).df()
        if trailing.empty:
            raise ValueError("Cannot build offline future weather: raw.weather_daily is empty")

        med_max = round(float(trailing["temp_max_c"].median()), 2)
        med_min = round(float(trailing["temp_min_c"].median()), 2)
        med_precip = round(float(trailing["precip_mm"].median()), 2)
        offline_df = pd.DataFrame(
            [
                {
                    "weather_date": d,
                    "temp_max_c": med_max,
                    "temp_min_c": med_min,
                    "precip_mm": med_precip,
                }
                for d in target_dates
            ]
        )
        return _extract_required_weather(offline_df, target_dates), "offline-trailing-14d-median"

    cache_file = Path(forecast_cache_path)
    if not refresh_weather and cache_file.exists():
        cached_payload = json.loads(cache_file.read_text(encoding="utf-8"))
        cached_df = _parse_forecast_weather_payload(cached_payload)
        cached_dates = set(pd.to_datetime(cached_df["weather_date"]).dt.date)
        if set(target_dates).issubset(cached_dates):
            return _extract_required_weather(cached_df, target_dates), "cache"

    lat, lon = _load_coordinates(Path(assumptions_path))
    payload = fetch_future_weather_payload(lat, lon)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    parsed_df = _parse_forecast_weather_payload(payload)
    return _extract_required_weather(parsed_df, target_dates), "open-meteo-forecast-api"


def validate_forecast_records(
    records: list[dict[str, Any]],
    as_of_date: date,
    valid_skus: set[str],
    horizon_days: int = DEFAULT_HORIZON_DAYS,
) -> list[dict[str, Any]]:
    """Fail-closed validation of calibrated probabilistic forecast rows."""
    if not valid_skus:
        raise ValueError("valid_skus set is empty")
    expected_rows = horizon_days * len(valid_skus)
    if len(records) != expected_rows:
        raise ValueError(
            f"Forecast row count mismatch: got {len(records)}, expected {expected_rows} "
            f"({horizon_days} days * {len(valid_skus)} SKUs)"
        )

    seen_keys: set[tuple[str, date, str]] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        run_id = rec.get("run_id")
        sku_id = rec.get("sku_id")
        model_name = rec.get("model_name")
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"Invalid run_id at index {idx}")
        if not isinstance(sku_id, str) or sku_id.strip() not in valid_skus:
            raise ValueError(f"Unknown or invalid sku_id at index {idx}: {sku_id!r}")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"Invalid model_name at index {idx}")

        f_date = _to_date(rec.get("forecast_date"), f"forecast_date[{idx}]")
        if f_date <= as_of_date:
            raise ValueError(
                f"Forecast date must be strictly after as_of_date ({as_of_date.isoformat()}): "
                f"got {f_date.isoformat()}"
            )

        key = (run_id.strip(), f_date, sku_id.strip())
        if key in seen_keys:
            raise ValueError(f"Duplicate forecast key detected: {key}")
        seen_keys.add(key)

        raw_quantiles = [rec.get("yhat_p10"), rec.get("yhat_p50"), rec.get("yhat_p90")]
        if any(val is None for val in raw_quantiles):
            raise ValueError(f"Null quantile detected for key {key}")

        p10, p50, p90 = (float(val) for val in raw_quantiles)
        if any(math.isnan(val) or math.isinf(val) for val in (p10, p50, p90)):
            raise ValueError(f"NaN/Inf quantile detected for key {key}")
        if p10 < 0.0 or p50 < 0.0 or p90 < 0.0:
            raise ValueError(
                f"Negative forecast quantile rejected for key {key}: "
                f"({p10}, {p50}, {p90})"
            )
        if not (p10 <= p50 <= p90):
            raise ValueError(
                f"Quantile monotonicity violated for key {key}: "
                f"p10={p10}, p50={p50}, p90={p90}"
            )

        validated.append(
            {
                "run_id": run_id.strip(),
                "forecast_date": f_date,
                "sku_id": sku_id.strip(),
                "model_name": model_name.strip(),
                "yhat_p10": round(p10, 2),
                "yhat_p50": round(p50, 2),
                "yhat_p90": round(p90, 2),
            }
        )

    validated.sort(key=lambda item: (item["forecast_date"], item["sku_id"]))
    return validated


def compute_payload_sha256(validated_records: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest over sorted forecast rows."""
    sorted_rows = sorted(
        validated_records,
        key=lambda item: (item["forecast_date"].isoformat(), item["sku_id"]),
    )
    canonical_rows = [
        {
            "run_id": item["run_id"],
            "forecast_date": item["forecast_date"].isoformat(),
            "sku_id": item["sku_id"],
            "model_name": item["model_name"],
            "yhat_p10": round(float(item["yhat_p10"]), 2),
            "yhat_p50": round(float(item["yhat_p50"]), 2),
            "yhat_p90": round(float(item["yhat_p90"]), 2),
        }
        for item in sorted_rows
    ]
    payload_bytes = json.dumps(
        canonical_rows, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload_bytes).hexdigest()


def persist_forecast(
    duckdb_path: Path | str,
    records: list[dict[str, Any]],
    as_of_date: date,
    valid_skus: set[str],
    horizon_days: int,
    run_id: str,
    mape_score: float,
    started_at: datetime,
) -> tuple[int, str]:
    """Validate and atomically persist forecasts and pipeline lineage to DuckDB."""
    validated = validate_forecast_records(
        records=records,
        as_of_date=as_of_date,
        valid_skus=valid_skus,
        horizon_days=horizon_days,
    )
    payload_sha256 = compute_payload_sha256(validated)
    finished_at = datetime.now(UTC).replace(tzinfo=None)

    rows = [
        (
            item["run_id"],
            item["forecast_date"],
            item["sku_id"],
            item["model_name"],
            item["yhat_p10"],
            item["yhat_p50"],
            item["yhat_p90"],
        )
        for item in validated
    ]

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                "DELETE FROM silver.fct_demand_forecast WHERE run_id = ?",
                [run_id],
            )
            conn.executemany(
                """
                INSERT INTO silver.fct_demand_forecast (
                    run_id,
                    forecast_date,
                    sku_id,
                    model_name,
                    yhat_p10,
                    yhat_p50,
                    yhat_p90
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute(
                """
                INSERT INTO silver.pipeline_runs (
                    run_id,
                    started_at,
                    finished_at,
                    status,
                    rows_processed,
                    mape_score,
                    payload_sha256
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (run_id) DO UPDATE SET
                    started_at = excluded.started_at,
                    finished_at = excluded.finished_at,
                    status = excluded.status,
                    rows_processed = excluded.rows_processed,
                    mape_score = excluded.mape_score,
                    payload_sha256 = excluded.payload_sha256
                """,
                [
                    run_id,
                    started_at,
                    finished_at,
                    "PASS",
                    len(rows),
                    round(float(mape_score), 4),
                    payload_sha256,
                ],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return len(rows), payload_sha256


def run_forecast_pipeline(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
    forecast_cache_path: Path | str = DEFAULT_FORECAST_CACHE_PATH,
    horizon_days: int = DEFAULT_HORIZON_DAYS,
    n_folds: int = DEFAULT_N_FOLDS,
    run_id: str | None = None,
    refresh_weather: bool = False,
    offline: bool = False,
    future_weather_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Run end-to-end zero-leakage demand forecasting and persist to DuckDB."""
    started_at = datetime.now(UTC).replace(tzinfo=None)
    hist_df, active_skus, as_of_date = load_historical_panel(duckdb_path)
    resolved_run_id = run_id if run_id is not None else f"fcst-{as_of_date.isoformat()}"

    hist_features = build_feature_frame(hist_df, horizon_days=horizon_days)
    metrics, winning_model, oof_df = run_walk_forward_backtest(
        hist_features, horizon_days=horizon_days, n_folds=n_folds
    )
    quantiles_by_sku, oof_coverage = _calibrate_residual_quantiles(oof_df, winning_model)

    future_weather, weather_source = get_future_weather(
        duckdb_path=duckdb_path,
        as_of_date=as_of_date,
        horizon_days=horizon_days,
        assumptions_path=assumptions_path,
        forecast_cache_path=forecast_cache_path,
        refresh_weather=refresh_weather,
        offline=offline,
        future_weather_df=future_weather_df,
    )

    future_rows = []
    for sku_id in active_skus:
        for w_row in future_weather.itertuples(index=False):
            future_rows.append(
                {
                    "sale_date": w_row.weather_date,
                    "sku_id": sku_id,
                    "qty_cups": np.nan,
                    "temp_max_c": float(w_row.temp_max_c),
                    "temp_min_c": float(w_row.temp_min_c),
                    "precip_mm": float(w_row.precip_mm),
                }
            )
    future_panel = pd.DataFrame(future_rows)

    combined_panel = pd.concat([hist_df, future_panel], ignore_index=True)
    combined_features = build_feature_frame(combined_panel, horizon_days=horizon_days)

    train_full = combined_features[
        combined_features["sale_date"] <= as_of_date
    ].dropna(subset=[*NUMERIC_FEATURES, "qty_cups"])
    score_future = combined_features[combined_features["sale_date"] > as_of_date].copy()
    assert_no_temporal_leakage(train_full["sale_date"], score_future["sale_date"])

    if score_future[NUMERIC_FEATURES].isna().any().any():
        raise ValueError("Future forecast feature matrix contains unexpected NaN values")

    final_model = (
        _build_ridge_pipeline()
        if winning_model == "weather_ridge"
        else _build_hgb_pipeline()
    )
    final_model.fit(
        train_full[ALL_FEATURE_COLUMNS],
        train_full["qty_cups"].to_numpy(dtype=float),
    )
    raw_preds = np.maximum(0.0, final_model.predict(score_future[ALL_FEATURE_COLUMNS]))

    forecast_records: list[dict[str, Any]] = []
    for idx, row in enumerate(score_future.itertuples(index=False)):
        sku_id = str(row.sku_id)
        q10, q50, q90 = quantiles_by_sku[sku_id]
        yhat_raw = float(raw_preds[idx])
        p10 = max(0.0, round(yhat_raw + q10, 2))
        p50 = max(0.0, round(yhat_raw + q50, 2))
        p90 = max(0.0, round(yhat_raw + q90, 2))
        forecast_records.append(
            {
                "run_id": resolved_run_id,
                "forecast_date": row.sale_date,
                "sku_id": sku_id,
                "model_name": winning_model,
                "yhat_p10": p10,
                "yhat_p50": p50,
                "yhat_p90": p90,
            }
        )

    winning_mape = metrics[winning_model]["mape"]
    baseline_mape = metrics["seasonal_naive_lag7"]["mape"]
    rel_improvement_pct = ((baseline_mape - winning_mape) / baseline_mape) * 100.0

    rows_written, payload_sha256 = persist_forecast(
        duckdb_path=duckdb_path,
        records=forecast_records,
        as_of_date=as_of_date,
        valid_skus=set(active_skus),
        horizon_days=horizon_days,
        run_id=resolved_run_id,
        mape_score=winning_mape,
        started_at=started_at,
    )

    return {
        "run_id": resolved_run_id,
        "as_of_date": as_of_date,
        "weather_source": weather_source,
        "metrics": metrics,
        "winning_model": winning_model,
        "baseline_mape": baseline_mape,
        "winning_mape": winning_mape,
        "relative_mape_improvement_pct": rel_improvement_pct,
        "oof_coverage_p10_p90": oof_coverage,
        "rows_processed": rows_written,
        "payload_sha256": payload_sha256,
        "forecast_records": forecast_records,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run zero-leakage 7-day demand forecasting and persist to DuckDB."
    )
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--assumptions-path", type=Path, default=DEFAULT_ASSUMPTIONS_PATH)
    parser.add_argument(
        "--forecast-cache-path", type=Path, default=DEFAULT_FORECAST_CACHE_PATH
    )
    parser.add_argument("--horizon-days", type=int, default=DEFAULT_HORIZON_DAYS)
    parser.add_argument("--n-folds", type=int, default=DEFAULT_N_FOLDS)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--refresh-weather", action="store_true")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    result = run_forecast_pipeline(
        duckdb_path=args.duckdb_path,
        assumptions_path=args.assumptions_path,
        forecast_cache_path=args.forecast_cache_path,
        horizon_days=args.horizon_days,
        n_folds=args.n_folds,
        run_id=args.run_id,
        refresh_weather=args.refresh_weather,
        offline=args.offline,
    )
    print(
        f"Run ID: {result['run_id']} | as_of_date={result['as_of_date']} | "
        f"weather_source={result['weather_source']}"
    )
    print("Walk-Forward Backtest Metrics (8 folds x 7 days):")
    print("model_name | mape | wape | mae")
    for model_name in ("seasonal_naive_lag7", "weather_ridge", "weather_hgb"):
        m = result["metrics"][model_name]
        print(f"{model_name} | {m['mape']:.4f} | {m['wape']:.4f} | {m['mae']:.4f}")
    print(
        f"Selected Model: {result['winning_model']} | "
        f"Relative MAPE Improvement vs Baseline: "
        f"{result['relative_mape_improvement_pct']:.2f}% | "
        f"OOF [p10, p90] Coverage: {result['oof_coverage_p10_p90']:.4f}"
    )
    print(
        f"Persisted {result['rows_processed']} rows | "
        f"payload_sha256={result['payload_sha256']}"
    )


if __name__ == "__main__":
    main()
