"""Deterministic weather- and calendar-linked synthetic POS ingestion for DuckDB."""

from __future__ import annotations

import argparse
import csv
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_OUTPUT_CSV = REPO_ROOT / "data" / "raw" / "pos_sales_synthetic.csv"
DEFAULT_SEED = 42

SKU_BASE_DEMAND: dict[str, float] = {
    "SKU_MANGO": 22.0,
    "SKU_LULO": 18.0,
    "SKU_MARACUYA": 16.0,
    "SKU_MORA": 15.0,
    "SKU_FRESA_BANANO": 16.0,
    "SKU_VERDE": 13.0,
}

WEEKDAY_MULTIPLIERS: dict[int, float] = {
    0: 0.90,  # Monday
    1: 0.93,  # Tuesday
    2: 0.98,  # Wednesday
    3: 1.02,  # Thursday
    4: 1.12,  # Friday
    5: 1.24,  # Saturday
    6: 1.10,  # Sunday
}

CSV_FIELDNAMES = [
    "sale_id",
    "sale_ts",
    "sku_id",
    "qty_cups",
    "unit_price",
    "payment_method",
]


def _load_payment_mix(assumptions_path: Path) -> tuple[list[str], np.ndarray]:
    with assumptions_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {assumptions_path}")
    raw_mix = data.get("finance", {}).get("payment_mix")
    if not isinstance(raw_mix, dict) or not raw_mix:
        raise ValueError(f"Missing finance.payment_mix in {assumptions_path}")
    methods = list(raw_mix.keys())
    weights = np.array([float(raw_mix[m]) for m in methods], dtype=float)
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("payment_mix weights must sum to a positive number")
    return methods, weights / total


def _is_quincena(day_date: date) -> bool:
    return day_date.day in {1, 2, 15, 16, 17, 28, 29, 30, 31}


def _read_inputs_from_duckdb(
    duckdb_path: Path | str,
) -> tuple[list[tuple[str, float]], list[tuple[date, float, float]]]:
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        products = conn.execute(
            """
            SELECT sku_id, CAST(list_price AS DOUBLE)
            FROM silver.dim_products
            WHERE is_active = TRUE
            ORDER BY sku_id
            """
        ).fetchall()
        if not products:
            raise ValueError("silver.dim_products has no active products")

        weather_rows = conn.execute(
            """
            SELECT weather_date, CAST(temp_max_c AS DOUBLE), CAST(precip_mm AS DOUBLE)
            FROM raw.weather_daily
            ORDER BY weather_date
            """
        ).fetchall()
        if not weather_rows:
            raise ValueError("raw.weather_daily is empty; run load_weather.py first")

    return (
        [(str(sku), float(price)) for sku, price in products],
        [(w_date, float(t_max), float(precip)) for w_date, t_max, precip in weather_rows],
    )


def generate_pos_records(
    products: list[tuple[str, float]],
    weather_rows: list[tuple[date, float, float]],
    payment_methods: list[str],
    payment_probs: np.ndarray,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    """Generate deterministic, weather- and calendar-responsive POS transactions."""
    if not products:
        raise ValueError("Cannot generate POS records without products")
    if not weather_rows:
        raise ValueError("Cannot generate POS records without weather rows")

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []

    for w_date, temp_max_c, precip_mm in weather_rows:
        # Temperature elasticity around typical Bogotá high (~19C).
        temp_factor = float(np.clip(1.0 + 0.04 * (temp_max_c - 19.0), 0.78, 1.32))
        # Rain penalty: ~20% drop on rainy days (>= 5.0 mm), mild dip on light rain.
        if precip_mm >= 5.0:
            rain_factor = 0.80
        elif precip_mm >= 1.0:
            rain_factor = 0.93
        else:
            rain_factor = 1.03

        weekday_factor = WEEKDAY_MULTIPLIERS[w_date.weekday()]
        quincena_factor = 1.12 if _is_quincena(w_date) else 1.00
        daily_multiplier = temp_factor * rain_factor * weekday_factor * quincena_factor

        day_seq = 1
        for sku_id, unit_price in products:
            base = SKU_BASE_DEMAND.get(sku_id, 15.0)
            expected_cups = max(1.0, base * daily_multiplier)
            remaining_cups = int(rng.poisson(expected_cups))

            while remaining_cups > 0:
                max_order = min(4, remaining_cups)
                qty = int(rng.choice(np.arange(1, max_order + 1), p=_order_probs(max_order)))
                remaining_cups -= qty

                # Operating hours: 07:00 to 18:59:59
                seconds_offset = int(rng.integers(0, 12 * 3600))
                sale_ts = datetime.combine(w_date, time(7, 0, 0)) + timedelta(
                    seconds=seconds_offset
                )
                payment_method = str(rng.choice(payment_methods, p=payment_probs))
                sale_id = f"SALE-{w_date.strftime('%Y%m%d')}-{day_seq:04d}"
                day_seq += 1

                records.append(
                    {
                        "sale_id": sale_id,
                        "sale_ts": sale_ts,
                        "sku_id": sku_id,
                        "qty_cups": qty,
                        "unit_price": round(unit_price, 2),
                        "payment_method": payment_method,
                    }
                )

    return records


def _order_probs(max_order: int) -> np.ndarray:
    weights = np.array([0.55, 0.28, 0.12, 0.05][:max_order], dtype=float)
    return weights / weights.sum()


def _parse_timestamp(value: Any, field_name: str) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        return datetime.fromisoformat(value.strip())
    raise ValueError(f"Invalid or missing {field_name}: {value!r}")


def validate_pos_records(
    records: list[dict[str, Any]],
    valid_skus: set[str],
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Fail-closed validation for POS transaction records before DuckDB load."""
    if not records:
        raise ValueError("POS batch is empty")
    if not valid_skus:
        raise ValueError("valid_skus set is empty")

    ref_today = today if today is not None else date.today()
    seen_sale_ids: set[str] = set()
    validated: list[dict[str, Any]] = []

    for idx, rec in enumerate(records):
        sale_id = rec.get("sale_id")
        sku_id = rec.get("sku_id")
        payment_method = rec.get("payment_method")
        if not isinstance(sale_id, str) or not sale_id.strip():
            raise ValueError(f"Null or empty sale_id at index {idx}")
        if not isinstance(sku_id, str) or not sku_id.strip():
            raise ValueError(f"Null or empty sku_id at index {idx}")
        if not isinstance(payment_method, str) or not payment_method.strip():
            raise ValueError(f"Null or empty payment_method at index {idx}")

        sale_id_clean = sale_id.strip()
        sku_id_clean = sku_id.strip()
        payment_clean = payment_method.strip()

        if sale_id_clean in seen_sale_ids:
            raise ValueError(f"Duplicate sale_id detected: {sale_id_clean}")
        seen_sale_ids.add(sale_id_clean)

        if sku_id_clean not in valid_skus:
            raise ValueError(f"Unknown sku_id rejected: {sku_id_clean}")

        sale_ts = _parse_timestamp(rec.get("sale_ts"), f"sale_ts[{idx}]")
        if sale_ts.date() > ref_today:
            raise ValueError(
                f"Future sale_ts rejected: {sale_ts.isoformat()} > {ref_today.isoformat()}"
            )

        qty_raw = rec.get("qty_cups")
        price_raw = rec.get("unit_price")
        if qty_raw is None or price_raw is None:
            raise ValueError(f"Null qty_cups or unit_price for {sale_id_clean}")

        qty_cups = int(qty_raw)
        unit_price = float(price_raw)
        if qty_cups <= 0:
            raise ValueError(f"Non-positive qty_cups rejected for {sale_id_clean}: {qty_cups}")
        if unit_price <= 0:
            raise ValueError(
                f"Non-positive unit_price rejected for {sale_id_clean}: {unit_price}"
            )

        validated.append(
            {
                "sale_id": sale_id_clean,
                "sale_ts": sale_ts,
                "sku_id": sku_id_clean,
                "qty_cups": qty_cups,
                "unit_price": round(unit_price, 2),
                "payment_method": payment_clean,
            }
        )

    return validated


def write_pos_csv(records: list[dict[str, Any]], output_csv: Path | str) -> Path:
    target = Path(output_csv)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for rec in records:
            writer.writerow(
                {
                    "sale_id": rec["sale_id"],
                    "sale_ts": rec["sale_ts"].isoformat(sep=" "),
                    "sku_id": rec["sku_id"],
                    "qty_cups": rec["qty_cups"],
                    "unit_price": f"{rec['unit_price']:.2f}",
                    "payment_method": rec["payment_method"],
                }
            )
    return target


def load_pos_to_duckdb(
    duckdb_path: Path | str,
    records: list[dict[str, Any]],
    valid_skus: set[str],
    today: date | None = None,
) -> tuple[int, int]:
    """Validate and idempotently load raw.pos_sales and rebuild silver.fct_sales_daily."""
    validated = validate_pos_records(records, valid_skus=valid_skus, today=today)
    min_date = min(item["sale_ts"].date() for item in validated)
    max_date = max(item["sale_ts"].date() for item in validated)

    rows = [
        (
            item["sale_id"],
            item["sale_ts"],
            item["sku_id"],
            item["qty_cups"],
            item["unit_price"],
            item["payment_method"],
        )
        for item in validated
    ]

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute(
                """
                DELETE FROM raw.pos_sales
                WHERE CAST(sale_ts AS DATE) BETWEEN ? AND ?
                """,
                [min_date, max_date],
            )
            conn.executemany(
                """
                INSERT INTO raw.pos_sales (
                    sale_id,
                    sale_ts,
                    sku_id,
                    qty_cups,
                    unit_price,
                    payment_method
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.execute("DELETE FROM silver.fct_sales_daily")
            conn.execute(
                """
                INSERT INTO silver.fct_sales_daily (sale_date, sku_id, qty_cups, gross_revenue)
                SELECT
                    CAST(sale_ts AS DATE) AS sale_date,
                    sku_id,
                    CAST(SUM(qty_cups) AS INTEGER) AS qty_cups,
                    CAST(ROUND(SUM(qty_cups * unit_price), 2) AS DECIMAL(12, 2)) AS gross_revenue
                FROM raw.pos_sales
                GROUP BY CAST(sale_ts AS DATE), sku_id
                ORDER BY sale_date, sku_id
                """
            )
            silver_count = conn.execute(
                "SELECT COUNT(*) FROM silver.fct_sales_daily"
            ).fetchone()[0]
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return len(rows), int(silver_count)


def run_pos_ingestion(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
    output_csv: Path | str = DEFAULT_OUTPUT_CSV,
    seed: int = DEFAULT_SEED,
) -> tuple[int, int]:
    """Generate deterministic POS data, cache CSV, validate, and load raw -> silver."""
    products, weather_rows = _read_inputs_from_duckdb(duckdb_path)
    payment_methods, payment_probs = _load_payment_mix(Path(assumptions_path))
    records = generate_pos_records(
        products=products,
        weather_rows=weather_rows,
        payment_methods=payment_methods,
        payment_probs=payment_probs,
        seed=seed,
    )
    valid_skus = {sku_id for sku_id, _ in products}
    validated = validate_pos_records(records, valid_skus=valid_skus)
    write_pos_csv(validated, output_csv)
    raw_count, silver_count = load_pos_to_duckdb(
        duckdb_path=duckdb_path,
        records=validated,
        valid_skus=valid_skus,
    )
    return raw_count, silver_count


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic weather-linked POS data and load into DuckDB."
    )
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--assumptions-path", type=Path, default=DEFAULT_ASSUMPTIONS_PATH)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    raw_count, silver_count = run_pos_ingestion(
        duckdb_path=args.duckdb_path,
        assumptions_path=args.assumptions_path,
        output_csv=args.output_csv,
        seed=args.seed,
    )
    print(
        f"Loaded {raw_count} raw.pos_sales rows and {silver_count} "
        f"silver.fct_sales_daily rows into {args.duckdb_path}"
    )


if __name__ == "__main__":
    main()
