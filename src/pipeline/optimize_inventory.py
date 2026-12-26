"""Shelf-life constrained Newsvendor perishable inventory & PO optimizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv("DUCKDB_PATH", "data/processed/juice_stand.duckdb")
Z_90 = float(norm.ppf(0.90))
VALID_APPROVAL_STATUSES = frozenset({"pending", "approved", "rejected"})
NON_PERISHABLE_DAYS = 30
NON_PERISHABLE_HOLDING_RATE = 0.05


def _to_date(value: Any) -> date:
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip())
    raise ValueError(f"Invalid date value: {value!r}")


def _resolve_forecast_run_id(conn: duckdb.DuckDBPyConnection, run_id: str | None) -> str:
    if run_id is not None:
        return run_id
    row = conn.execute(
        """
        SELECT r.run_id FROM silver.pipeline_runs AS r
        WHERE r.run_id LIKE 'fcst-%' AND r.status = 'PASS'
          AND EXISTS (SELECT 1 FROM silver.fct_demand_forecast f WHERE f.run_id = r.run_id)
        ORDER BY r.finished_at DESC LIMIT 1
        """
    ).fetchone()
    if row is not None:
        return str(row[0])
    fallback = conn.execute(
        "SELECT run_id FROM silver.fct_demand_forecast GROUP BY run_id "
        "ORDER BY MAX(forecast_date) DESC, run_id DESC LIMIT 1"
    ).fetchone()
    if fallback is None:
        raise ValueError("No forecast runs found in silver.fct_demand_forecast")
    return str(fallback[0])


def load_inventory_inputs(
    duckdb_path: Path | str, forecast_run_id: str | None = None
) -> tuple[str, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load forecast, BOM, ingredients, and unit economics with fail-closed checks."""
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        fcst_id = _resolve_forecast_run_id(conn, forecast_run_id)
        forecast_df = conn.execute(
            "SELECT forecast_date, sku_id, CAST(yhat_p10 AS DOUBLE) AS yhat_p10, "
            "CAST(yhat_p50 AS DOUBLE) AS yhat_p50, CAST(yhat_p90 AS DOUBLE) AS yhat_p90 "
            "FROM silver.fct_demand_forecast WHERE run_id = ? "
            "ORDER BY forecast_date ASC, sku_id ASC",
            [fcst_id],
        ).df()
        bom_df = conn.execute(
            "SELECT sku_id, ingredient_id, CAST(net_qty_per_cup AS DOUBLE) AS net_qty_per_cup "
            "FROM silver.bridge_recipe_bom ORDER BY sku_id ASC, ingredient_id ASC"
        ).df()
        ingredients_df = conn.execute(
            "SELECT ingredient_id, ingredient_name, unit, "
            "CAST(yield_factor AS DOUBLE) AS yield_factor, "
            "CAST(shelf_life_days AS INTEGER) AS shelf_life_days, "
            "CAST(unit_cost AS DOUBLE) AS unit_cost, "
            "CAST(supplier_moq_kg AS DOUBLE) AS supplier_moq_kg, "
            "CAST(lead_time_days AS INTEGER) AS lead_time_days "
            "FROM silver.dim_ingredients ORDER BY ingredient_id ASC"
        ).df()
        econ_df = conn.execute(
            "SELECT sku_id, CAST(list_price AS DOUBLE) AS list_price, "
            "CAST(gross_margin_cop AS DOUBLE) AS gross_margin_cop "
            "FROM gold.v_sku_unit_economics ORDER BY sku_id ASC"
        ).df()

    if forecast_df.empty:
        raise ValueError(f"No forecast rows found for run_id={fcst_id!r}")
    if bom_df.empty:
        raise ValueError("silver.bridge_recipe_bom is empty")
    if ingredients_df.empty:
        raise ValueError("silver.dim_ingredients is empty")

    forecast_skus = set(forecast_df["sku_id"])
    missing_bom = forecast_skus - set(bom_df["sku_id"])
    if missing_bom:
        raise ValueError(f"Forecasted SKUs missing BOM recipes: {sorted(missing_bom)}")
    missing_econ = forecast_skus - set(econ_df["sku_id"])
    if missing_econ:
        raise ValueError(f"Forecasted SKUs missing unit economics: {sorted(missing_econ)}")

    forecast_df["forecast_date"] = pd.to_datetime(forecast_df["forecast_date"]).dt.date
    return fcst_id, forecast_df, bom_df, ingredients_df, econ_df


def explode_daily_gross_demand(
    forecast_df: pd.DataFrame, bom_df: pd.DataFrame, ingredients_df: pd.DataFrame
) -> pd.DataFrame:
    """Explode SKU forecasts into daily yield-adjusted gross ingredient demand & std."""
    fcst = forecast_df.copy()
    fcst["sigma_sku"] = np.maximum(0.0, (fcst["yhat_p90"] - fcst["yhat_p10"]) / (2.0 * Z_90))
    bom_gross = bom_df.merge(
        ingredients_df[["ingredient_id", "yield_factor"]],
        on="ingredient_id",
        how="inner",
        validate="many_to_one",
    )
    bom_gross["gross_per_cup"] = bom_gross["net_qty_per_cup"] / bom_gross["yield_factor"]
    joined = fcst.merge(bom_gross, on="sku_id", how="inner")
    joined["mu_contrib"] = joined["gross_per_cup"] * joined["yhat_p50"]
    joined["var_contrib"] = (joined["gross_per_cup"] * joined["sigma_sku"]) ** 2

    daily = (
        joined.groupby(["forecast_date", "ingredient_id"], as_index=False)
        .agg(mu_day=("mu_contrib", "sum"), var_day=("var_contrib", "sum"))
        .sort_values(["ingredient_id", "forecast_date"])
        .reset_index(drop=True)
    )
    daily["sigma_day"] = np.sqrt(daily["var_day"])
    return daily[["forecast_date", "ingredient_id", "mu_day", "sigma_day"]]


def compute_underage_overage_costs(
    forecast_df: pd.DataFrame,
    bom_df: pd.DataFrame,
    ingredients_df: pd.DataFrame,
    econ_df: pd.DataFrame,
) -> dict[str, tuple[float, float]]:
    """Compute demand-weighted underage cost c_u and shelf-life overage cost c_o."""
    sku_totals = (
        forecast_df.groupby("sku_id", as_index=False)["yhat_p50"]
        .sum()
        .rename(columns={"yhat_p50": "total_p50"})
        .merge(econ_df[["sku_id", "gross_margin_cop"]], on="sku_id", how="inner")
    )
    joined = sku_totals.merge(bom_df, on="sku_id", how="inner").merge(
        ingredients_df[["ingredient_id", "yield_factor", "shelf_life_days", "unit_cost"]],
        on="ingredient_id",
        how="inner",
    )
    joined["margin_num"] = joined["total_p50"] * joined["gross_margin_cop"]
    joined["gross_den"] = joined["total_p50"] * (joined["net_qty_per_cup"] / joined["yield_factor"])

    agg = joined.groupby("ingredient_id", as_index=False).agg(
        margin_num=("margin_num", "sum"),
        gross_den=("gross_den", "sum"),
        shelf_life_days=("shelf_life_days", "first"),
        unit_cost=("unit_cost", "first"),
    )
    costs: dict[str, tuple[float, float]] = {}
    for row in agg.itertuples(index=False):
        if row.gross_den <= 0:
            raise ValueError(f"Zero total gross demand for {row.ingredient_id}")
        c_u = float(row.margin_num / row.gross_den)
        c_o = (
            float(row.unit_cost)
            if int(row.shelf_life_days) < NON_PERISHABLE_DAYS
            else float(NON_PERISHABLE_HOLDING_RATE * row.unit_cost)
        )
        costs[str(row.ingredient_id)] = (c_u, c_o)
    return costs


def compute_newsvendor_order(
    required_qty: float,
    demand_std: float,
    underage_cost: float,
    overage_cost: float,
    moq: float,
    is_integer_unit: bool = False,
) -> dict[str, float]:
    """Compute optimal Newsvendor order quantity subject to MOQ and unit rounding."""
    if required_qty < 0 or demand_std < 0:
        raise ValueError(f"Demand params must be >= 0: req={required_qty}, std={demand_std}")
    if underage_cost <= 0 or overage_cost <= 0 or moq <= 0:
        raise ValueError(
            f"Costs and MOQ must be > 0: c_u={underage_cost}, c_o={overage_cost}, moq={moq}"
        )

    cr = float(np.clip(underage_cost / (underage_cost + overage_cost), 0.05, 0.98))
    z = float(norm.ppf(cr))
    raw_target = max(0.0, required_qty + z * demand_std)
    safety_stock = max(0.0, z * demand_std)

    if raw_target == 0.0:
        suggested_buy = 0.0
    elif is_integer_unit:
        suggested_buy = float(math.ceil(max(raw_target, moq)))
    else:
        suggested_buy = round(max(raw_target, moq), 3)

    return {
        "critical_ratio": cr,
        "z_score": z,
        "safety_stock_kg": round(safety_stock, 3),
        "suggested_buy_kg": round(suggested_buy, 3),
    }


def build_planned_po_records(
    run_id: str,
    daily_demand_df: pd.DataFrame,
    ingredients_df: pd.DataFrame,
    costs_by_ing: dict[str, tuple[float, float]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition horizon by shelf life and compute Newsvendor POs per ingredient cycle."""
    forecast_dates = sorted(daily_demand_df["forecast_date"].unique())
    horizon = len(forecast_dates)
    demand_lookup = {
        (str(r.ingredient_id), r.forecast_date): (float(r.mu_day), float(r.sigma_day))
        for r in daily_demand_df.itertuples(index=False)
    }
    po_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    for ing in ingredients_df.itertuples(index=False):
        ing_id = str(ing.ingredient_id)
        if ing_id not in costs_by_ing:
            continue
        c_u, c_o = costs_by_ing[ing_id]
        cycle_days = max(1, min(int(ing.shelf_life_days), horizon))
        cycles = [forecast_dates[i : i + cycle_days] for i in range(0, horizon, cycle_days)]
        is_int_unit = str(ing.unit) == "unit"
        tot_req = tot_buy = tot_cost = cr_val = 0.0

        for cycle in cycles:
            order_date = cycle[0] - timedelta(days=int(ing.lead_time_days))
            req_qty = sum(demand_lookup.get((ing_id, d), (0.0, 0.0))[0] for d in cycle)
            sig_cycle = math.sqrt(
                sum(demand_lookup.get((ing_id, d), (0.0, 0.0))[1] ** 2 for d in cycle)
            )
            nv = compute_newsvendor_order(
                req_qty, sig_cycle, c_u, c_o, float(ing.supplier_moq_kg), is_int_unit
            )
            req_rounded = round(req_qty, 3)
            buy_qty = nv["suggested_buy_kg"]
            est_cost = round(buy_qty * float(ing.unit_cost), 2)
            cr_val = nv["critical_ratio"]
            po_records.append(
                {
                    "run_id": run_id,
                    "order_date": order_date,
                    "ingredient_id": ing_id,
                    "required_kg": req_rounded,
                    "safety_stock_kg": nv["safety_stock_kg"],
                    "suggested_buy_kg": buy_qty,
                    "estimated_cost": est_cost,
                    "approval_status": "pending",
                }
            )
            tot_req += req_rounded
            tot_buy += buy_qty
            tot_cost += est_cost

        summaries.append(
            {
                "ingredient_id": ing_id,
                "shelf_life_days": int(ing.shelf_life_days),
                "cycles": len(cycles),
                "c_u": round(c_u, 2),
                "c_o": round(c_o, 2),
                "critical_ratio": round(cr_val, 4),
                "total_required_kg": round(tot_req, 3),
                "total_suggested_buy_kg": round(tot_buy, 3),
                "total_estimated_cost": round(tot_cost, 2),
            }
        )

    po_records.sort(key=lambda r: (r["order_date"], r["ingredient_id"]))
    return po_records, summaries


def validate_po_records(
    records: list[dict[str, Any]], ingredients_map: dict[str, dict[str, float]]
) -> list[dict[str, Any]]:
    """Fail-closed validator for planned purchase orders before writing to DuckDB."""
    if not records:
        raise ValueError("Planned PO batch is empty")

    seen_keys: set[tuple[str, date, str]] = set()
    validated: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        run_id = str(rec.get("run_id") or "").strip()
        ing_id = str(rec.get("ingredient_id") or "").strip()
        status = str(rec.get("approval_status") or "").strip()
        if not run_id:
            raise ValueError(f"Empty run_id at index {idx}")
        if ing_id not in ingredients_map:
            raise ValueError(f"Unknown ingredient_id rejected: {ing_id!r}")
        if status not in VALID_APPROVAL_STATUSES:
            raise ValueError(f"Invalid approval_status {status!r} for {ing_id}")

        order_date = _to_date(rec.get("order_date"))
        key = (run_id, order_date, ing_id)
        if key in seen_keys:
            raise ValueError(f"Duplicate PO key detected: {key}")
        seen_keys.add(key)

        nums: dict[str, float] = {}
        for field in ("required_kg", "safety_stock_kg", "suggested_buy_kg", "estimated_cost"):
            val = rec.get(field)
            if val is None:
                raise ValueError(f"Null {field} for key {key}")
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval) or fval < 0.0:
                raise ValueError(f"Invalid {field}={fval} for key {key}")
            nums[field] = fval

        moq = ingredients_map[ing_id]["supplier_moq_kg"]
        unit_cost = ingredients_map[ing_id]["unit_cost"]
        if nums["suggested_buy_kg"] > 0.0 and nums["suggested_buy_kg"] < moq:
            raise ValueError(
                f"MOQ violation for {ing_id} on {order_date}: {nums['suggested_buy_kg']} < {moq}"
            )
        expected_cost = round(nums["suggested_buy_kg"] * unit_cost, 2)
        if abs(nums["estimated_cost"] - expected_cost) > 0.05:
            raise ValueError(
                f"Cost mismatch for {ing_id} on {order_date}: "
                f"{nums['estimated_cost']} != {expected_cost}"
            )

        validated.append(
            {
                "run_id": run_id,
                "order_date": order_date,
                "ingredient_id": ing_id,
                "required_kg": round(nums["required_kg"], 3),
                "safety_stock_kg": round(nums["safety_stock_kg"], 3),
                "suggested_buy_kg": round(nums["suggested_buy_kg"], 3),
                "estimated_cost": round(nums["estimated_cost"], 2),
                "approval_status": status,
            }
        )

    validated.sort(key=lambda r: (r["order_date"], r["ingredient_id"]))
    return validated


def compute_po_payload_sha256(validated_records: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest over sorted PO rows."""
    canonical = [
        {**r, "order_date": r["order_date"].isoformat()}
        for r in sorted(
            validated_records,
            key=lambda item: (item["order_date"].isoformat(), item["ingredient_id"]),
        )
    ]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def persist_planned_po(
    duckdb_path: Path | str,
    records: list[dict[str, Any]],
    ingredients_map: dict[str, dict[str, float]],
    run_id: str,
    started_at: datetime,
) -> tuple[int, str]:
    """Validate and atomically persist planned POs and lineage in DuckDB."""
    validated = validate_po_records(records, ingredients_map)
    payload_sha256 = compute_po_payload_sha256(validated)
    finished_at = datetime.now(UTC).replace(tzinfo=None)
    rows = [
        (
            r["run_id"],
            r["order_date"],
            r["ingredient_id"],
            r["required_kg"],
            r["safety_stock_kg"],
            r["suggested_buy_kg"],
            r["estimated_cost"],
            r["approval_status"],
        )
        for r in validated
    ]

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute("DELETE FROM silver.fct_planned_po WHERE run_id = ?", [run_id])
            conn.executemany(
                "INSERT INTO silver.fct_planned_po (run_id, order_date, ingredient_id, "
                "required_kg, safety_stock_kg, suggested_buy_kg, estimated_cost, approval_status) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )
            conn.execute(
                "INSERT INTO silver.pipeline_runs (run_id, started_at, finished_at, status, "
                "rows_processed, mape_score, payload_sha256) VALUES (?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (run_id) DO UPDATE SET started_at=excluded.started_at, "
                "finished_at=excluded.finished_at, status=excluded.status, "
                "rows_processed=excluded.rows_processed, mape_score=excluded.mape_score, "
                "payload_sha256=excluded.payload_sha256",
                [run_id, started_at, finished_at, "PASS", len(rows), None, payload_sha256],
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    return len(rows), payload_sha256


def run_inventory_optimization(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    forecast_run_id: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Run end-to-end perishable Newsvendor PO optimization and persist to DuckDB."""
    started_at = datetime.now(UTC).replace(tzinfo=None)
    fcst_id, forecast_df, bom_df, ingredients_df, econ_df = load_inventory_inputs(
        duckdb_path, forecast_run_id=forecast_run_id
    )
    if run_id is not None:
        resolved_run_id = run_id
    elif fcst_id.startswith("fcst-"):
        resolved_run_id = f"inv-{fcst_id.removeprefix('fcst-')}"
    else:
        resolved_run_id = f"inv-{(min(forecast_df['forecast_date']) - timedelta(days=1)).isoformat()}"

    daily_demand = explode_daily_gross_demand(forecast_df, bom_df, ingredients_df)
    costs_by_ing = compute_underage_overage_costs(forecast_df, bom_df, ingredients_df, econ_df)
    po_records, summaries = build_planned_po_records(
        resolved_run_id, daily_demand, ingredients_df, costs_by_ing
    )
    ingredients_map = {
        str(r.ingredient_id): {
            "supplier_moq_kg": float(r.supplier_moq_kg),
            "unit_cost": float(r.unit_cost),
        }
        for r in ingredients_df.itertuples(index=False)
    }
    rows_written, payload_sha256 = persist_planned_po(
        duckdb_path, po_records, ingredients_map, resolved_run_id, started_at
    )
    return {
        "run_id": resolved_run_id,
        "forecast_run_id": fcst_id,
        "rows_processed": rows_written,
        "payload_sha256": payload_sha256,
        "summaries": summaries,
        "po_records": po_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Optimize shelf-life constrained Newsvendor POs.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--forecast-run-id", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    result = run_inventory_optimization(
        duckdb_path=args.duckdb_path, forecast_run_id=args.forecast_run_id, run_id=args.run_id
    )
    print(
        f"Run ID: {result['run_id']} | forecast_run_id={result['forecast_run_id']} | "
        f"rows={result['rows_processed']} | payload_sha256={result['payload_sha256']}"
    )
    print("Per-Ingredient Newsvendor Summary:")
    print(
        "ingredient_id | shelf_life_days | cycles | c_u | c_o | critical_ratio | "
        "total_required_kg | total_suggested_buy_kg | total_estimated_cost"
    )
    for s in result["summaries"]:
        print(
            f"{s['ingredient_id']} | {s['shelf_life_days']} | {s['cycles']} | "
            f"{s['c_u']:.2f} | {s['c_o']:.2f} | {s['critical_ratio']:.4f} | "
            f"{s['total_required_kg']:.3f} | {s['total_suggested_buy_kg']:.3f} | "
            f"{s['total_estimated_cost']:.2f}"
        )


if __name__ == "__main__":
    main()
