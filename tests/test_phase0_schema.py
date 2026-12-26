"""Phase 0 schema invariants and adversarial tests (isolated on tmp_path)."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import duckdb
import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.init_db import DEFAULT_ASSUMPTIONS_PATH, init_db


def test_reject_invalid_yield_factor(tmp_path: Path) -> None:
    """ADV-1: yield_factor > 1.0 or <= 0.0 must raise duckdb.ConstraintException."""
    duckdb_path = tmp_path / "adv1.duckdb"
    audit_path = tmp_path / "adv1_audit.sqlite"
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    with duckdb.connect(str(duckdb_path)) as conn:
        for bad_yield in (1.5, 0.0):
            with pytest.raises(duckdb.ConstraintException):
                conn.execute(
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
                    VALUES (?, 'Bad Fruit', 'kg', ?, 3, 5000, 1.0, 1)
                    """,
                    [f"ING_BAD_{bad_yield}", bad_yield],
                )


def test_reject_duplicate_sku_pk(tmp_path: Path) -> None:
    """ADV-2: Duplicate sku_id in silver.dim_products must raise duckdb.ConstraintException."""
    duckdb_path = tmp_path / "adv2.duckdb"
    audit_path = tmp_path / "adv2_audit.sqlite"
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    with (
        duckdb.connect(str(duckdb_path)) as conn,
        pytest.raises(duckdb.ConstraintException),
    ):
        conn.execute(
            """
            INSERT INTO silver.dim_products (sku_id, sku_name, category, list_price, is_active)
            VALUES ('SKU_MANGO', 'Duplicate Mango', 'classic', 9500, TRUE)
            """
        )


def test_init_db_is_idempotent(tmp_path: Path) -> None:
    """ADV-3: Running init_db twice keeps exact counts and creates both audit tables."""
    duckdb_path = tmp_path / "adv3.duckdb"
    audit_path = tmp_path / "adv3_audit.sqlite"
    assumptions = yaml.safe_load(DEFAULT_ASSUMPTIONS_PATH.read_text(encoding="utf-8"))
    expected_bom_count = len(assumptions["recipes_bom"])

    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)
    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

    with duckdb.connect(str(duckdb_path)) as conn:
        product_count = conn.execute("SELECT COUNT(*) FROM silver.dim_products").fetchone()[0]
        ingredient_count = conn.execute("SELECT COUNT(*) FROM silver.dim_ingredients").fetchone()[0]
        bom_count = conn.execute("SELECT COUNT(*) FROM silver.bridge_recipe_bom").fetchone()[0]

        inv1 = conn.execute(
            "SELECT COUNT(*) FROM silver.dim_products WHERE list_price <= 0;"
        ).fetchone()[0]
        inv2 = conn.execute(
            """
            SELECT COUNT(*) FROM silver.dim_ingredients
            WHERE yield_factor <= 0 OR yield_factor > 1 OR unit_cost < 0;
            """
        ).fetchone()[0]
        inv3 = conn.execute(
            """
            SELECT COUNT(*) FROM gold.v_sku_unit_economics
            WHERE cogs_per_cup <= 0 OR gross_margin_cop <= 0 OR gross_margin_pct < 0.40;
            """
        ).fetchone()[0]
        orphan_bom = conn.execute(
            """
            SELECT COUNT(*) FROM silver.bridge_recipe_bom AS b
            LEFT JOIN silver.dim_products AS p ON b.sku_id = p.sku_id
            LEFT JOIN silver.dim_ingredients AS i ON b.ingredient_id = i.ingredient_id
            WHERE p.sku_id IS NULL OR i.ingredient_id IS NULL;
            """
        ).fetchone()[0]

    assert product_count == 6
    assert ingredient_count == 9
    assert bom_count == expected_bom_count
    assert inv1 == 0
    assert inv2 == 0
    assert inv3 == 0
    assert orphan_bom == 0

    with sqlite3.connect(audit_path) as conn:
        tables = [
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
            ).fetchall()
        ]

    assert tables == ["hitl_decisions", "ollama_draft_audit"]
