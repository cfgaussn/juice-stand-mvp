"""Deterministic 12-week weekly cashflow projection and liquidity scenario engine."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.simulate_fefo import run_fefo_simulation

DEFAULT_ASSUMPTIONS_PATH = REPO_ROOT / "config" / "assumptions.yaml"
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_WEEKS = 12
REQUIRED_SCENARIOS = ("base", "upside", "downside")
STRESS_SHOCKS = (-0.30, -0.50, -0.70)
TOLERANCE = 0.01


def _to_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value.strip():
        return date.fromisoformat(value.strip())
    raise ValueError(f"Invalid date value: {value!r}")


def load_finance_assumptions(assumptions_path: Path | str) -> dict[str, Any]:
    """Load and validate the finance section from config/assumptions.yaml."""
    path = Path(assumptions_path)
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict) or "finance" not in data:
        raise ValueError(f"Missing 'finance' section in {path}")

    fin = data["finance"]
    for key in ("opening_cash_cop", "monthly_opex_cop", "payment_mix", "scenarios"):
        if key not in fin:
            raise ValueError(f"Missing finance.{key} in {path}")

    opening_cash = float(fin["opening_cash_cop"])
    monthly_opex = {k: float(v) for k, v in fin["monthly_opex_cop"].items()}
    monthly_opex_total = sum(monthly_opex.values())
    if monthly_opex_total <= 0:
        raise ValueError("monthly_opex_cop must sum to a positive value")

    payment_mix = {k: float(v) for k, v in fin["payment_mix"].items()}
    mix_sum = sum(payment_mix.values())
    if abs(mix_sum - 1.0) > 1e-6:
        raise ValueError(f"payment_mix weights must sum to 1.0 (got {mix_sum})")

    raw_scenarios = fin["scenarios"]
    if not isinstance(raw_scenarios, dict):
        raise TypeError("finance.scenarios must be a mapping")
    missing = set(REQUIRED_SCENARIOS) - set(raw_scenarios.keys())
    if missing:
        raise ValueError(f"Missing required scenarios in {path}: {sorted(missing)}")

    scenarios: dict[str, dict[str, float]] = {}
    for name in REQUIRED_SCENARIOS:
        sc = raw_scenarios[name]
        scenarios[name] = {
            "demand_multiplier": float(sc.get("demand_multiplier", 1.0)),
            "waste_multiplier": float(sc.get("waste_multiplier", 1.0)),
            "opex_multiplier": float(sc.get("opex_multiplier", 1.0)),
        }

    return {
        "opening_cash_cop": opening_cash,
        "monthly_opex_cop": monthly_opex,
        "monthly_opex_total": round(monthly_opex_total, 2),
        "base_weekly_opex": round(monthly_opex_total * 12.0 / 52.0, 2),
        "payment_mix": payment_mix,
        "scenarios": scenarios,
    }


def _resolve_latest_run(conn: duckdb.DuckDBPyConnection, prefix: str, table: str) -> str:
    row = conn.execute(
        f"""
        SELECT r.run_id FROM silver.pipeline_runs AS r
        WHERE r.run_id LIKE ? AND r.status = 'PASS'
          AND EXISTS (SELECT 1 FROM {table} AS t WHERE t.run_id = r.run_id)
        ORDER BY r.finished_at DESC LIMIT 1
        """,
        [f"{prefix}-%"],
    ).fetchone()
    if row is None:
        raise ValueError(f"No successful {prefix}-* run found in silver.pipeline_runs / {table}")
    return str(row[0])


def load_cashflow_inputs(
    duckdb_path: Path | str,
    forecast_run_id: str | None = None,
    inventory_run_id: str | None = None,
) -> dict[str, Any]:
    """Load Week 1 forecast/PO anchors and trailing 56-day weekly sales baseline."""
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        fcst_id = (
            forecast_run_id
            if forecast_run_id is not None
            else _resolve_latest_run(conn, "fcst", "silver.fct_demand_forecast")
        )
        inv_id = (
            inventory_run_id
            if inventory_run_id is not None
            else _resolve_latest_run(conn, "inv", "silver.fct_planned_po")
        )
        fcst_row = conn.execute(
            """
            SELECT MIN(f.forecast_date), ROUND(SUM(f.yhat_p50 * p.list_price), 2)
            FROM silver.fct_demand_forecast AS f
            JOIN silver.dim_products AS p ON f.sku_id = p.sku_id
            WHERE f.run_id = ?
            """,
            [fcst_id],
        ).fetchone()
        inv_row = conn.execute(
            """
            SELECT
                ROUND(SUM(po.estimated_cost), 2),
                ROUND(
                    SUM(
                        CASE
                            WHEN i.shelf_life_days < 30
                            THEN GREATEST(0.0, po.suggested_buy_kg - po.required_kg) * i.unit_cost
                            ELSE 0.0
                        END
                    ),
                    2
                )
            FROM silver.fct_planned_po AS po
            JOIN silver.dim_ingredients AS i ON po.ingredient_id = i.ingredient_id
            WHERE po.run_id = ?
            """,
            [inv_id],
        ).fetchone()
        hist_row = conn.execute(
            """
            SELECT COUNT(*), ROUND(SUM(daily_rev) / 8.0, 2)
            FROM (
                SELECT sale_date, SUM(gross_revenue) AS daily_rev
                FROM silver.fct_sales_daily
                GROUP BY sale_date
                ORDER BY sale_date DESC
                LIMIT 56
            )
            """
        ).fetchone()

    if fcst_row is None or fcst_row[0] is None or fcst_row[1] is None or float(fcst_row[1]) <= 0:
        raise ValueError(f"Invalid or empty forecast revenue for run_id={fcst_id!r}")
    if inv_row is None or inv_row[0] is None or float(inv_row[0]) <= 0:
        raise ValueError(f"Invalid or empty planned PO spend for run_id={inv_id!r}")
    if hist_row is None or int(hist_row[0]) == 0 or hist_row[1] is None or float(hist_row[1]) <= 0:
        raise ValueError("silver.fct_sales_daily has no valid historical sales")

    total_po_spend = float(inv_row[0])
    var_waste_cogs = round(float(inv_row[1] or 0.0), 2)
    demand_driven_cogs = round(total_po_spend - var_waste_cogs, 2)
    if (
        var_waste_cogs < 0.0
        or demand_driven_cogs < 0.0
        or abs((demand_driven_cogs + var_waste_cogs) - total_po_spend) > 0.05
    ):
        raise ValueError(
            f"PO COGS decomposition conservation failed: total={total_po_spend}, "
            f"demand={demand_driven_cogs}, waste={var_waste_cogs}"
        )

    return {
        "forecast_run_id": fcst_id,
        "inventory_run_id": inv_id,
        "week_1_start": _to_date(fcst_row[0]),
        "week1_forecast_p50_revenue": float(fcst_row[1]),
        "week1_planned_po_spend": total_po_spend,
        "week1_demand_driven_cogs": demand_driven_cogs,
        "week1_variable_waste_cogs": var_waste_cogs,
        "trailing_days_used": int(hist_row[0]),
        "trailing_weekly_revenue": float(hist_row[1]),
    }


def decompose_scenario_cogs(
    demand_driven_cogs: float,
    variable_waste_cogs: float,
    demand_multiplier: float,
    waste_multiplier: float,
) -> float:
    """Scale demand-driven COGS by demand_multiplier and perishable waste buffer by waste_multiplier."""
    if demand_driven_cogs < 0.0 or variable_waste_cogs < 0.0:
        raise ValueError(
            f"COGS components must be >= 0: demand={demand_driven_cogs}, waste={variable_waste_cogs}"
        )
    if demand_multiplier <= 0.0 or waste_multiplier <= 0.0:
        raise ValueError(
            f"Scenario multipliers must be > 0: demand={demand_multiplier}, waste={waste_multiplier}"
        )
    return round(
        demand_driven_cogs * demand_multiplier + variable_waste_cogs * waste_multiplier, 2
    )


def project_scenario_cashflow(
    opening_cash: float,
    weekly_inflows: list[float],
    weekly_cogs: list[float],
    weekly_opex: list[float],
    week_starts: list[date],
    run_id: str,
    scenario: str,
) -> list[dict[str, Any]]:
    """Pure weekly cashflow roll-forward without clamping negative ending cash."""
    n = len(week_starts)
    if not (len(weekly_inflows) == len(weekly_cogs) == len(weekly_opex) == n and n > 0):
        raise ValueError("Weekly input series must be non-empty and equal length")

    records: list[dict[str, Any]] = []
    prev_ending = round(float(opening_cash), 2)
    for w in range(n):
        opening = round(float(opening_cash), 2) if w == 0 else prev_ending
        inflow = round(float(weekly_inflows[w]), 2)
        cogs = round(float(weekly_cogs[w]), 2)
        opex = round(float(weekly_opex[w]), 2)
        net_cf = round(inflow - cogs - opex, 2)
        ending = round(opening + net_cf, 2)
        records.append(
            {
                "run_id": run_id,
                "week_start": week_starts[w],
                "scenario": scenario,
                "opening_cash": opening,
                "inflow_sales": inflow,
                "outflow_cogs": cogs,
                "outflow_opex": opex,
                "net_cashflow": net_cf,
                "ending_cash": ending,
            }
        )
        prev_ending = ending
    return records


def compute_liquidity_summary(
    scenario_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute liquidity, runway, and breakeven metrics for a single scenario."""
    ordered = sorted(scenario_records, key=lambda r: r["week_start"])
    if not ordered:
        raise ValueError("Cannot summarize empty scenario records")

    total_inflow = round(sum(r["inflow_sales"] for r in ordered), 2)
    total_cogs = round(sum(r["outflow_cogs"] for r in ordered), 2)
    total_opex = round(sum(r["outflow_opex"] for r in ordered), 2)
    cum_net = round(sum(r["net_cashflow"] for r in ordered), 2)

    min_row = min(ordered, key=lambda r: r["ending_cash"])
    neg_rows = [r for r in ordered if r["ending_cash"] < 0.0]
    avg_opex = total_opex / len(ordered)
    eff_cogs_ratio = total_cogs / total_inflow if total_inflow > 0 else 1.0
    breakeven = (
        round(avg_opex / (1.0 - eff_cogs_ratio), 2) if eff_cogs_ratio < 1.0 else math.inf
    )

    return {
        "scenario": ordered[0]["scenario"],
        "opening_cash": ordered[0]["opening_cash"],
        "ending_cash_w12": ordered[-1]["ending_cash"],
        "total_inflow": total_inflow,
        "total_cogs": total_cogs,
        "total_opex": total_opex,
        "cumulative_net_cashflow": cum_net,
        "min_ending_cash": min_row["ending_cash"],
        "min_cash_week": min_row["week_start"].isoformat(),
        "weeks_negative_cash": len(neg_rows),
        "first_negative_week": neg_rows[0]["week_start"].isoformat() if neg_rows else None,
        "weekly_breakeven_revenue": breakeven,
    }


def compute_stress_table(
    opening_cash: float,
    base_inflows: list[float],
    base_cogs: list[float],
    base_opex: list[float],
    week_starts: list[date],
    shocks: tuple[float, ...] = STRESS_SHOCKS,
) -> list[dict[str, Any]]:
    """In-memory severe revenue shock stress table (not persisted to DuckDB)."""
    rows: list[dict[str, Any]] = []
    for shock in shocks:
        factor = 1.0 + shock
        recs = project_scenario_cashflow(
            opening_cash=opening_cash,
            weekly_inflows=[v * factor for v in base_inflows],
            weekly_cogs=[v * factor for v in base_cogs],
            weekly_opex=base_opex,
            week_starts=week_starts,
            run_id="stress-mem",
            scenario=f"shock_{int(shock * 100)}pct",
        )
        summary = compute_liquidity_summary(recs)
        rows.append(
            {
                "shock_pct": f"{int(shock * 100)}%",
                "ending_cash_w12": summary["ending_cash_w12"],
                "min_ending_cash": summary["min_ending_cash"],
                "weeks_negative_cash": summary["weeks_negative_cash"],
                "first_negative_week": summary["first_negative_week"],
            }
        )
    return rows


def validate_cashflow_records(
    records: list[dict[str, Any]],
    opening_cash_cop: float,
    weeks: int = DEFAULT_WEEKS,
) -> list[dict[str, Any]]:
    """Fail-closed validation of weekly cashflow records before DuckDB persistence."""
    expected_rows = weeks * len(REQUIRED_SCENARIOS)
    if len(records) != expected_rows:
        raise ValueError(
            f"Cashflow row count mismatch: got {len(records)}, expected {expected_rows}"
        )

    scenarios_present = {str(r.get("scenario")) for r in records}
    if scenarios_present != set(REQUIRED_SCENARIOS):
        raise ValueError(
            f"Scenario set mismatch: got {sorted(scenarios_present)}, "
            f"expected {sorted(REQUIRED_SCENARIOS)}"
        )

    seen_keys: set[tuple[str, date, str]] = set()
    by_scenario: dict[str, list[dict[str, Any]]] = {s: [] for s in REQUIRED_SCENARIOS}

    for idx, rec in enumerate(records):
        run_id = str(rec.get("run_id") or "").strip()
        scenario = str(rec.get("scenario") or "").strip()
        if not run_id:
            raise ValueError(f"Empty run_id at index {idx}")
        week_start = _to_date(rec.get("week_start"))
        key = (run_id, week_start, scenario)
        if key in seen_keys:
            raise ValueError(f"Duplicate cashflow key detected: {key}")
        seen_keys.add(key)

        vals: dict[str, float] = {}
        for field in (
            "opening_cash",
            "inflow_sales",
            "outflow_cogs",
            "outflow_opex",
            "net_cashflow",
            "ending_cash",
        ):
            raw = rec.get(field)
            if raw is None:
                raise ValueError(f"Null {field} for key {key}")
            fval = float(raw)
            if math.isnan(fval) or math.isinf(fval):
                raise ValueError(f"NaN/Inf {field} for key {key}")
            vals[field] = round(fval, 2)

        if vals["inflow_sales"] < 0 or vals["outflow_cogs"] < 0 or vals["outflow_opex"] <= 0:
            raise ValueError(f"Invalid sign in flows for key {key}: {vals}")

        expected_net = vals["inflow_sales"] - vals["outflow_cogs"] - vals["outflow_opex"]
        if abs(expected_net - vals["net_cashflow"]) > TOLERANCE:
            raise ValueError(
                f"Accounting identity failed (net_cashflow) for {key}: "
                f"{vals['net_cashflow']} != {expected_net:.2f}"
            )
        expected_end = vals["opening_cash"] + vals["net_cashflow"]
        if abs(expected_end - vals["ending_cash"]) > TOLERANCE:
            raise ValueError(
                f"Accounting identity failed (ending_cash) for {key}: "
                f"{vals['ending_cash']} != {expected_end:.2f}"
            )

        by_scenario[scenario].append({"run_id": run_id, "week_start": week_start, "scenario": scenario, **vals})

    final_ending: dict[str, float] = {}
    validated: list[dict[str, Any]] = []
    for scenario in REQUIRED_SCENARIOS:
        rows = sorted(by_scenario[scenario], key=lambda r: r["week_start"])
        if len(rows) != weeks:
            raise ValueError(f"Scenario {scenario} has {len(rows)} rows, expected {weeks}")
        if abs(rows[0]["opening_cash"] - round(float(opening_cash_cop), 2)) > TOLERANCE:
            raise ValueError(
                f"Week 1 opening_cash mismatch for {scenario}: "
                f"{rows[0]['opening_cash']} != {opening_cash_cop:.2f}"
            )
        for i in range(1, len(rows)):
            if (rows[i]["week_start"] - rows[i - 1]["week_start"]).days != 7:
                raise ValueError(
                    f"Non-consecutive weeks in {scenario}: "
                    f"{rows[i - 1]['week_start']} -> {rows[i]['week_start']}"
                )
            if abs(rows[i]["opening_cash"] - rows[i - 1]["ending_cash"]) > TOLERANCE:
                raise ValueError(
                    f"Broken inter-week cash chain in {scenario} on {rows[i]['week_start']}: "
                    f"{rows[i]['opening_cash']} != {rows[i - 1]['ending_cash']}"
                )
        final_ending[scenario] = rows[-1]["ending_cash"]
        validated.extend(rows)

    if not (final_ending["downside"] < final_ending["base"] < final_ending["upside"]):
        raise ValueError(
            f"Scenario ordering violated at Week {weeks}: "
            f"downside={final_ending['downside']}, base={final_ending['base']}, "
            f"upside={final_ending['upside']}"
        )

    validated.sort(key=lambda r: (r["scenario"], r["week_start"]))
    return validated


def compute_cashflow_payload_sha256(validated_records: list[dict[str, Any]]) -> str:
    """Compute canonical SHA-256 hex digest over sorted cashflow rows."""
    canonical = [
        {**r, "week_start": r["week_start"].isoformat()}
        for r in sorted(
            validated_records,
            key=lambda item: (item["scenario"], item["week_start"].isoformat()),
        )
    ]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def persist_cashflow(
    duckdb_path: Path | str,
    records: list[dict[str, Any]],
    opening_cash_cop: float,
    run_id: str,
    started_at: datetime,
    weeks: int = DEFAULT_WEEKS,
) -> tuple[int, str]:
    """Validate and atomically persist weekly cashflow and lineage to DuckDB."""
    validated = validate_cashflow_records(records, opening_cash_cop=opening_cash_cop, weeks=weeks)
    payload_sha256 = compute_cashflow_payload_sha256(validated)
    finished_at = datetime.now(UTC).replace(tzinfo=None)
    rows = [
        (
            r["run_id"], r["week_start"], r["scenario"], r["opening_cash"],
            r["inflow_sales"], r["outflow_cogs"], r["outflow_opex"],
            r["net_cashflow"], r["ending_cash"],
        )
        for r in validated
    ]

    with duckdb.connect(str(duckdb_path)) as conn:
        conn.execute("BEGIN TRANSACTION")
        try:
            conn.execute("DELETE FROM silver.fct_cashflow_weekly WHERE run_id = ?", [run_id])
            conn.executemany(
                "INSERT INTO silver.fct_cashflow_weekly (run_id, week_start, scenario, "
                "opening_cash, inflow_sales, outflow_cogs, outflow_opex, net_cashflow, ending_cash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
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


def run_cashflow_model(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    assumptions_path: Path | str = DEFAULT_ASSUMPTIONS_PATH,
    forecast_run_id: str | None = None,
    inventory_run_id: str | None = None,
    run_id: str | None = None,
    weeks: int = DEFAULT_WEEKS,
) -> dict[str, Any]:
    """Run end-to-end 12-week cashflow scenario projection and persist to DuckDB."""
    if weeks < 2:
        raise ValueError(f"weeks must be >= 2, got {weeks}")

    started_at = datetime.now(UTC).replace(tzinfo=None)
    fin = load_finance_assumptions(assumptions_path)
    inputs = load_cashflow_inputs(
        duckdb_path, forecast_run_id=forecast_run_id, inventory_run_id=inventory_run_id
    )
    if run_id is not None:
        resolved_run_id = run_id
    elif inputs["forecast_run_id"].startswith("fcst-"):
        resolved_run_id = f"cf-{inputs['forecast_run_id'].removeprefix('fcst-')}"
    else:
        resolved_run_id = f"cf-{(inputs['week_1_start'] - timedelta(days=1)).isoformat()}"

    week_starts = [inputs["week_1_start"] + timedelta(weeks=w) for w in range(weeks)]
    eff_cogs_ratio = inputs["week1_planned_po_spend"] / inputs["week1_forecast_p50_revenue"]
    demand_cogs_ratio = inputs["week1_demand_driven_cogs"] / inputs["week1_forecast_p50_revenue"]
    waste_cogs_ratio = inputs["week1_variable_waste_cogs"] / inputs["week1_forecast_p50_revenue"]

    base_inflows = [inputs["week1_forecast_p50_revenue"]] + [
        inputs["trailing_weekly_revenue"]
    ] * (weeks - 1)
    base_demand_cogs = [inputs["week1_demand_driven_cogs"]] + [
        inputs["trailing_weekly_revenue"] * demand_cogs_ratio
    ] * (weeks - 1)
    base_waste_cogs = [inputs["week1_variable_waste_cogs"]] + [
        inputs["trailing_weekly_revenue"] * waste_cogs_ratio
    ] * (weeks - 1)
    base_cogs = [
        decompose_scenario_cogs(d_c, w_c, 1.0, 1.0)
        for d_c, w_c in zip(base_demand_cogs, base_waste_cogs, strict=True)
    ]
    base_opex = [fin["base_weekly_opex"]] * weeks

    all_records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for scenario in REQUIRED_SCENARIOS:
        mult = fin["scenarios"][scenario]
        sc_recs = project_scenario_cashflow(
            opening_cash=fin["opening_cash_cop"],
            weekly_inflows=[v * mult["demand_multiplier"] for v in base_inflows],
            weekly_cogs=[
                decompose_scenario_cogs(
                    d_c, w_c, mult["demand_multiplier"], mult["waste_multiplier"]
                )
                for d_c, w_c in zip(base_demand_cogs, base_waste_cogs, strict=True)
            ],
            weekly_opex=[v * mult["opex_multiplier"] for v in base_opex],
            week_starts=week_starts,
            run_id=resolved_run_id,
            scenario=scenario,
        )
        all_records.extend(sc_recs)
        summaries.append(compute_liquidity_summary(sc_recs))

    fefo_diag = run_fefo_simulation(
        duckdb_path=duckdb_path,
        forecast_run_id=inputs["forecast_run_id"],
        inventory_run_id=inputs["inventory_run_id"],
        n_sims=200,
        seed=42,
        write_reports=False,
    )
    fefo_spoil_cop = fefo_diag["portfolio"]["newsvendor"]["mc_expected_spoilage_cop"]
    spoil_share_pct = (
        round(100.0 * fefo_spoil_cop / inputs["week1_variable_waste_cogs"], 2)
        if inputs["week1_variable_waste_cogs"] > 0
        else 0.0
    )

    stress_table = compute_stress_table(
        fin["opening_cash_cop"], base_inflows, base_cogs, base_opex, week_starts
    )
    rows_written, payload_sha256 = persist_cashflow(
        duckdb_path, all_records, fin["opening_cash_cop"], resolved_run_id, started_at, weeks=weeks
    )
    return {
        "run_id": resolved_run_id,
        "finance": fin,
        "inputs": inputs,
        "effective_cogs_ratio": round(eff_cogs_ratio, 4),
        "fefo_mc_expected_spoilage_cop": fefo_spoil_cop,
        "spoilage_share_of_buffer_pct": spoil_share_pct,
        "rows_processed": rows_written,
        "payload_sha256": payload_sha256,
        "summaries": summaries,
        "stress_table": stress_table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 12-week weekly cashflow scenario model.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--assumptions-path", type=Path, default=DEFAULT_ASSUMPTIONS_PATH)
    parser.add_argument("--forecast-run-id", type=str, default=None)
    parser.add_argument("--inventory-run-id", type=str, default=None)
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--weeks", type=int, default=DEFAULT_WEEKS)
    args = parser.parse_args()

    res = run_cashflow_model(
        duckdb_path=args.duckdb_path,
        assumptions_path=args.assumptions_path,
        forecast_run_id=args.forecast_run_id,
        inventory_run_id=args.inventory_run_id,
        run_id=args.run_id,
        weeks=args.weeks,
    )
    print(
        f"Run ID: {res['run_id']} | rows={res['rows_processed']} | "
        f"eff_cogs_ratio={res['effective_cogs_ratio']:.4f} | "
        f"payload_sha256={res['payload_sha256']}"
    )
    print(f"Payment Mix (sum=1.0, T+0/T+1): {res['finance']['payment_mix']}")
    print(
        f"Cost & Spoilage Decomposition (W1): demand_driven_cogs=COP "
        f"{res['inputs']['week1_demand_driven_cogs']:,.2f} | variable_waste_buffer=COP "
        f"{res['inputs']['week1_variable_waste_cogs']:,.2f} | fefo_mc_expected_spoilage=COP "
        f"{res['fefo_mc_expected_spoilage_cop']:,.2f} "
        f"({res['spoilage_share_of_buffer_pct']:.2f}% of buffer)"
    )
    print("Scenario Liquidity Summary:")
    print(
        "scenario | ending_cash_w12 | total_inflow | total_cogs | total_opex | "
        "cum_net_cf | min_ending_cash | min_cash_week | weeks_neg | first_neg_week | "
        "weekly_breakeven"
    )
    for s in res["summaries"]:
        print(
            f"{s['scenario']} | {s['ending_cash_w12']:.2f} | {s['total_inflow']:.2f} | "
            f"{s['total_cogs']:.2f} | {s['total_opex']:.2f} | {s['cumulative_net_cashflow']:.2f} | "
            f"{s['min_ending_cash']:.2f} | {s['min_cash_week']} | {s['weeks_negative_cash']} | "
            f"{s['first_negative_week']} | {s['weekly_breakeven_revenue']:.2f}"
        )
    print("Severe Downside Stress Table (in-memory only):")
    print("shock_pct | ending_cash_w12 | min_ending_cash | weeks_negative_cash | first_negative_week")
    for st in res["stress_table"]:
        print(
            f"{st['shock_pct']} | {st['ending_cash_w12']:.2f} | {st['min_ending_cash']:.2f} | "
            f"{st['weeks_negative_cash']} | {st['first_negative_week']}"
        )


if __name__ == "__main__":
    main()
