"""Real Open-Meteo historical weather ingestion for Bogotá into DuckDB."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_CACHE_PATH = REPO_ROOT / "data" / "raw" / "weather_bogota.json"
OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_TIMEZONE = "America/Bogota"
DEFAULT_WINDOW_DAYS = 365
DEFAULT_END_LAG_DAYS = 5


def _default_date_window(today: date | None = None) -> tuple[date, date]:
    ref_today = today if today is not None else date.today()
    end_date = ref_today - timedelta(days=DEFAULT_END_LAG_DAYS)
    start_date = end_date - timedelta(days=DEFAULT_WINDOW_DAYS - 1)
    return start_date, end_date


def _load_coordinates(assumptions_path: Path) -> tuple[float, float]:
    with assumptions_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "location" not in data:
        raise ValueError(f"Missing 'location' section in {assumptions_path}")
    location = data["location"]
    lat = float(location["latitude"])
    lon = float(location["longitude"])
    return lat, lon


def _parse_iso_date(value: Any, field_name: str) -> date:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip())
    raise ValueError(f"Invalid or missing {field_name}: {value!r}")


def parse_open_meteo_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized daily weather records from an Open-Meteo Archive JSON payload."""
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        raise TypeError("Open-Meteo payload missing 'daily' object")

    dates = daily.get("time")
    temp_max = daily.get("temperature_2m_max")
    temp_min = daily.get("temperature_2m_min")
    precip = daily.get("precipitation_sum")

    if not all(isinstance(col, list) for col in (dates, temp_max, temp_min, precip)):
        raise ValueError("Open-Meteo payload missing required daily arrays")

    lengths = {len(dates), len(temp_max), len(temp_min), len(precip)}
    if len(lengths) != 1:
        raise ValueError("Open-Meteo daily arrays have mismatched lengths")

    records: list[dict[str, Any]] = []
    for idx in range(len(dates)):
        records.append(
            {
                "weather_date": dates[idx],
                "temp_max_c": temp_max[idx],
                "temp_min_c": temp_min[idx],
                "precip_mm": precip[idx],
                "source": "open-meteo",
            }
        )
    return records


def _cache_covers_range(cache_path: Path, start_date: date, end_date: date) -> bool:
    if not cache_path.exists():
        return False
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return False
    times = daily.get("time")
    if not isinstance(times, list) or not times:
        return False
    available = {date.fromisoformat(item) for item in times}
    expected = {
        start_date + timedelta(days=offset)
        for offset in range((end_date - start_date).days + 1)
    }
    return expected.issubset(available)


def _filter_records_to_range(
    records: list[dict[str, Any]], start_date: date, end_date: date
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []
    for rec in records:
        rec_date = _parse_iso_date(rec.get("weather_date"), "weather_date")
        if start_date <= rec_date <= end_date:
            filtered.append(rec)
    return filtered


def fetch_weather_payload(
    latitude: float,
    longitude: float,
    start_date: date,
    end_date: date,
    timeout_s: int = 30,
) -> dict[str, Any]:
    """Fetch daily historical weather from the Open-Meteo Archive API."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum",
        "timezone": DEFAULT_TIMEZONE,
    }
    response = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout_s)
    if response.status_code != 200:
        raise RuntimeError(
            f"Open-Meteo API failed with HTTP {response.status_code}: {response.text[:300]}"
        )
    payload = response.json()
    if not isinstance(payload, dict):
        raise TypeError("Open-Meteo API returned a non-object JSON payload")
    return payload


def validate_weather_records(
    records: list[dict[str, Any]], today: date | None = None
) -> list[dict[str, Any]]:
    """Fail-closed validation for daily weather records before writing to DuckDB."""
    if not records:
        raise ValueError("Weather batch is empty")

    ref_today = today if today is not None else date.today()
    seen_dates: set[date] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        weather_date = _parse_iso_date(rec.get("weather_date"), f"weather_date[{idx}]")
        if weather_date > ref_today:
            raise ValueError(
                f"Future weather_date rejected: {weather_date.isoformat()} > {ref_today.isoformat()}"
            )
        if weather_date in seen_dates:
            raise ValueError(f"Duplicate weather_date detected: {weather_date.isoformat()}")
        seen_dates.add(weather_date)

        temp_max_raw = rec.get("temp_max_c")
        temp_min_raw = rec.get("temp_min_c")
        precip_raw = rec.get("precip_mm")

        if temp_max_raw is None or temp_min_raw is None or precip_raw is None:
            raise ValueError(
                f"Null weather measurement rejected on {weather_date.isoformat()}"
            )

        temp_max_c = float(temp_max_raw)
        temp_min_c = float(temp_min_raw)
        precip_mm = float(precip_raw)

        if temp_max_c < temp_min_c:
            raise ValueError(
                f"Invalid temperatures on {weather_date.isoformat()}: "
                f"temp_max_c ({temp_max_c}) < temp_min_c ({temp_min_c})"
            )
        if precip_mm < 0:
            raise ValueError(
                f"Negative precipitation rejected on {weather_date.isoformat()}: {precip_mm}"
            )

        validated.append(
            {
                "weather_date": weather_date,
                "temp_max_c": round(temp_max_c, 2),
                "temp_min_c": round(temp_min_c, 2),
                "precip_mm": round(precip_mm, 2),
                "source": str(rec.get("source") or "open-meteo"),
            }
        )

    validated.sort(key=lambda item: item["weather_date"])
    return validated


def load_weather_to_duckdb(
    duckdb_path: Path | str,
    records: list[dict[str, Any]],
    today: date | None = None,
) -> int:
    """Validate and idempotently load daily weather rows into raw.weather_daily."""
    validated = validate_weather_records(records, today=today)
    min_date = validated[0]["weather_date"]
    max_date = validated[-1]["weather_date"]

    rows = [
        (
            item["weather_date"],
            item["temp_max_c"],
            item["temp_min_c"],
            item["precip_mm"],
            item["source"],
        )
        for item in validated
    ]

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                """
                DELETE FROM raw.weather_daily
                WHERE weather_date BETWEEN ? AND ?
                """,
                [min_date, max_date],
            )
            conn.executemany(
                """
                INSERT INTO raw.weather_daily (
                    weather_date,
                    temp_max_c,
                    temp_min_c,
                    precip_mm,
                    source
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return len(rows)


def run_weather_ingestion(
    start_date: date | None = None,
    end_date: date | None = None,
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[int, str]:
    """Fetch (or reuse cached) weather data, validate, and load into DuckDB."""
    default_start, default_end = _default_date_window()
    target_start = start_date if start_date is not None else default_start
    target_end = end_date if end_date is not None else default_end
    if target_start > target_end:
        raise ValueError(
            f"start_date ({target_start}) cannot be after end_date ({target_end})"
        )

    cache_file = Path(cache_path)
    assumptions_file = Path(assumptions_path)

    if not refresh and _cache_covers_range(cache_file, target_start, target_end):
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
        source_mode = "cache"
    elif offline:
        raise FileNotFoundError(
            f"Offline mode requested but cache {cache_file} does not cover "
            f"{target_start.isoformat()}..{target_end.isoformat()}"
        )
    else:
        lat, lon = _load_coordinates(assumptions_file)
        payload = fetch_weather_payload(lat, lon, target_start, target_end)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        source_mode = "open-meteo-api"

    all_records = parse_open_meteo_payload(payload)
    scoped_records = _filter_records_to_range(all_records, target_start, target_end)
    loaded = load_weather_to_duckdb(duckdb_path, scoped_records)
    return loaded, source_mode


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Load historical Bogotá daily weather from Open-Meteo into DuckDB."
    )
    parser.add_argument("--start-date", type=date.fromisoformat, default=None)
    parser.add_argument("--end-date", type=date.fromisoformat, default=None)
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--cache-path", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--assumptions-path", type=Path, default=DEFAULT_ASSUMPTIONS_PATH)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--offline", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    count, mode = run_weather_ingestion(
        start_date=args.start_date,
        end_date=args.end_date,
        duckdb_path=args.duckdb_path,
        cache_path=args.cache_path,
        assumptions_path=args.assumptions_path,
        refresh=args.refresh,
        offline=args.offline,
    )
    print(f"Loaded {count} weather rows into {args.duckdb_path} (source={mode})")


if __name__ == "__main__":
    main()
