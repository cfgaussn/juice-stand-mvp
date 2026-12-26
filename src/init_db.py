"""Idempotent bootstrap script for DuckDB Medallion schema and audit SQLite."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any

import duckdb
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA_PATH = REPO_ROOT / "config" / "schema.sql"
DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_AUDIT_DB_PATH = REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite")

AUDIT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS ollama_draft_audit (
    draft_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    output_sha256 TEXT NOT NULL,
    prev_chain_hash TEXT,
    chain_hash TEXT NOT NULL,
    memo_path TEXT,
    validation_status TEXT NOT NULL,
    latency_ms INTEGER
);

CREATE TABLE IF NOT EXISTS hitl_decisions (
    decision_id TEXT PRIMARY KEY,
    draft_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    decided_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    payload_sha256 TEXT NOT NULL,
    notes TEXT,
    FOREIGN KEY (draft_id) REFERENCES ollama_draft_audit (draft_id)
);
"""


def _load_assumptions(assumptions_path: Path) -> dict[str, Any]:
    with assumptions_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected YAML mapping in {assumptions_path}")
    return data


def _seed_duckdb(conn: duckdb.DuckDBPyConnection, assumptions: dict[str, Any]) -> None:
    products = assumptions["products"]
    ingredients = assumptions["ingredients"]
    recipes_bom = assumptions["recipes_bom"]

    conn.executemany(
        """
        INSERT INTO silver.dim_products (sku_id, sku_name, category, list_price, is_active)
        VALUES (?, ?, ?, ?, ?)
        ON CONFLICT (sku_id) DO UPDATE SET
            sku_name = excluded.sku_name,
            category = excluded.category,
            list_price = excluded.list_price,
            is_active = excluded.is_active
        """,
        [
            (
                item["sku_id"],
                item["sku_name"],
                item.get("category"),
                item["list_price"],
                item.get("is_active", True),
            )
            for item in products
        ],
    )

    conn.executemany(
        """
        INSERT INTO silver.dim_ingredients (
            ingredient_id,
            ingredient_name,
            unit,
            yield_factor,
            shelf_life_days,
            unit_cost,
            supplier_moq_kg,
            lead_time_days
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT (ingredient_id) DO UPDATE SET
            ingredient_name = excluded.ingredient_name,
            unit = excluded.unit,
            yield_factor = excluded.yield_factor,
            shelf_life_days = excluded.shelf_life_days,
            unit_cost = excluded.unit_cost,
            supplier_moq_kg = excluded.supplier_moq_kg,
            lead_time_days = excluded.lead_time_days
        """,
        [
            (
                item["ingredient_id"],
                item["ingredient_name"],
                item.get("unit", "kg"),
                item["yield_factor"],
                item["shelf_life_days"],
                item["unit_cost"],
                item.get("supplier_moq_kg", 1.0),
                item.get("lead_time_days", 1),
            )
            for item in ingredients
        ],
    )

    conn.executemany(
        """
        INSERT INTO silver.bridge_recipe_bom (sku_id, ingredient_id, net_qty_per_cup)
        VALUES (?, ?, ?)
        ON CONFLICT (sku_id, ingredient_id) DO UPDATE SET
            net_qty_per_cup = excluded.net_qty_per_cup
        """,
        [
            (
                item["sku_id"],
                item["ingredient_id"],
                item["net_qty_per_cup"],
            )
            for item in recipes_bom
        ],
    )


def _init_audit_sqlite(audit_db_path: Path) -> None:
    audit_db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(audit_db_path) as conn:
        conn.executescript(AUDIT_SCHEMA_SQL)
        conn.commit()


def init_db(
    duckdb_path: Path | str | None = None,
    audit_db_path: Path | str | None = None,
    schema_path: Path | str = DEFAULT_SCHEMA_PATH,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
) -> tuple[Path, Path]:
    """Initialize DuckDB Medallion schema, seed dimensions/BOM, and create audit SQLite."""
    target_duckdb = Path(duckdb_path) if duckdb_path is not None else DEFAULT_DUCKDB_PATH
    target_audit = (
        Path(audit_db_path) if audit_db_path is not None else DEFAULT_AUDIT_DB_PATH
    )
    schema_file = Path(schema_path)
    assumptions_file = Path(assumptions_path)

    target_duckdb.parent.mkdir(parents=True, exist_ok=True)
    schema_sql = schema_file.read_text(encoding="utf-8")
    assumptions = _load_assumptions(assumptions_file)

    with duckdb.connect(str(target_duckdb)) as conn:
        conn.execute(schema_sql)
        _seed_duckdb(conn, assumptions)

    _init_audit_sqlite(target_audit)
    return target_duckdb, target_audit


def main() -> None:
    duckdb_path, audit_db_path = init_db()
    print(f"Initialized DuckDB: {duckdb_path}")
    print(f"Initialized Audit SQLite: {audit_db_path}")


if __name__ == "__main__":
    main()
