"""Read-only daily FEFO perishable inventory simulator & Newsvendor vs Naive P50 benchmark."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.pipeline.optimize_inventory import (
    compute_underage_overage_costs,
    explode_daily_gross_demand,
    load_inventory_inputs,
)

DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "simulations"
EPS = 1e-12


def simulate_fefo_path(
    daily_demand: Sequence[float],
    deliveries_by_day: dict[int, float],
    shelf_life_days: int,
) -> dict[str, float]:
    """Simulate strict First-Expired-First-Out (FEFO) daily lot carry-over & expiration."""
    if shelf_life_days <= 0:
        raise ValueError(f"shelf_life_days must be > 0, got {shelf_life_days}")
    horizon = len(daily_demand)
    if horizon == 0:
        raise ValueError("daily_demand must not be empty")

    demands = [float(d) for d in daily_demand]
    if any(d < 0.0 or math.isnan(d) or math.isinf(d) for d in demands):
        raise ValueError("daily_demand must contain finite non-negative numbers")

    deliveries: dict[int, float] = {}
    for day_idx, qty in deliveries_by_day.items():
        if not (0 <= int(day_idx) < horizon):
            raise ValueError(f"Delivery day index {day_idx} out of range [0, {horizon - 1}]")
        fqty = float(qty)
        if fqty < 0.0 or math.isnan(fqty) or math.isinf(fqty):
            raise ValueError(f"Invalid delivery quantity {qty} on day {day_idx}")
        deliveries[int(day_idx)] = deliveries.get(int(day_idx), 0.0) + fqty

    lots: list[list[float]] = []  # [qty, days_left]
    total_consumed = 0.0
    total_expired = 0.0
    total_stockout = 0.0

    for t in range(horizon):
        arr = deliveries.get(t, 0.0)
        if arr > 0.0:
            lots.append([arr, float(shelf_life_days)])

        lots.sort(key=lambda lot: lot[1])
        rem_demand = demands[t]
        surviving: list[list[float]] = []
        for qty, days_left in lots:
            if rem_demand > EPS:
                take = min(qty, rem_demand)
                qty -= take
                rem_demand -= take
                total_consumed += take
            if qty > EPS:
                surviving.append([qty, days_left])

        if rem_demand > EPS:
            total_stockout += rem_demand

        next_lots: list[list[float]] = []
        for qty, days_left in surviving:
            new_days = days_left - 1.0
            if new_days <= 0.0:
                total_expired += qty
            else:
                next_lots.append([qty, new_days])
        lots = next_lots

    ending_carryover = sum(lot[0] for lot in lots)
    total_demand = sum(demands)
    total_delivered = sum(deliveries.values())

    if abs(total_delivered - (total_consumed + total_expired + ending_carryover)) > 1e-6:
        raise RuntimeError(
            f"FEFO mass conservation violated: delivered={total_delivered}, "
            f"consumed+expired+carry={total_consumed + total_expired + ending_carryover}"
        )
    if abs(total_demand - (total_consumed + total_stockout)) > 1e-6:
        raise RuntimeError(
            f"FEFO demand conservation violated: demand={total_demand}, "
            f"consumed+stockout={total_consumed + total_stockout}"
        )

    return {
        "total_demand_kg": total_demand,
        "total_delivered_kg": total_delivered,
        "total_consumed_kg": total_consumed,
        "total_expired_kg": total_expired,
        "total_stockout_kg": total_stockout,
        "ending_carryover_kg": ending_carryover,
    }


def _resolve_inventory_run_id(conn: duckdb.DuckDBPyConnection, inv_run_id: str | None) -> str:
    if inv_run_id is not None:
        return inv_run_id
    row = conn.execute(
        """
        SELECT r.run_id FROM silver.pipeline_runs AS r
        WHERE r.run_id LIKE 'inv-%' AND r.status = 'PASS'
          AND EXISTS (SELECT 1 FROM silver.fct_planned_po p WHERE p.run_id = r.run_id)
        ORDER BY r.finished_at DESC LIMIT 1
        """
    ).fetchone()
    if row is None:
        raise ValueError("No successful inv-* run found in silver.pipeline_runs")
    return str(row[0])


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def _render_fefo_markdown(payload: dict[str, Any]) -> str:
    nv = payload["portfolio"]["newsvendor"]
    naive = payload["portfolio"]["naive_p50"]
    lines = [
        f"# Daily FEFO Perishable Inventory Simulation (`{payload['as_of_date']}`)",
        "",
        f"- **Timestamp (UTC):** {payload['timestamp_utc']}",
        f"- **Runs:** `{payload['forecast_run_id']}` | `{payload['inventory_run_id']}`",
        f"- **Monte Carlo Config:** `n_sims={payload['n_sims']}`, `seed={payload['seed']}` (Common Random Numbers)",
        "",
        "## Portfolio Comparison: Newsvendor vs. Naive P50 Baseline",
        "",
        "| Policy | Planned Spend (COP) | MC Fill Rate (%) | MC Spoilage Rate (%) | MC Spoilage (COP) | MC Lost Margin (COP) | Total Mismatch Cost (COP) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| **Newsvendor (Persisted)** | {nv['total_spend_cop']:,.2f} | "
            f"{nv['mc_fill_rate_pct']:.2f}% | {nv['mc_spoilage_rate_pct']:.2f}% | "
            f"{nv['mc_expected_spoilage_cop']:,.2f} | {nv['mc_expected_lost_margin_cop']:,.2f} | "
            f"**{nv['mc_total_mismatch_cost_cop']:,.2f}** |"
        ),
        (
            f"| Naive P50 (Zero Safety) | {naive['total_spend_cop']:,.2f} | "
            f"{naive['mc_fill_rate_pct']:.2f}% | {naive['mc_spoilage_rate_pct']:.2f}% | "
            f"{naive['mc_expected_spoilage_cop']:,.2f} | {naive['mc_expected_lost_margin_cop']:,.2f} | "
            f"{naive['mc_total_mismatch_cost_cop']:,.2f} |"
        ),
        "",
        f"- **Net Economic Savings (Newsvendor vs Naive P50):** **COP {payload['portfolio']['net_economic_savings_cop']:,.2f}** per 7-day horizon",
        f"- **Deterministic P50 Path Spoilage (Newsvendor):** COP {nv['det_spoilage_cop']:,.2f}",
        "",
        "## Per-Ingredient FEFO Breakdown (Newsvendor Plan, Monte Carlo Means)",
        "",
        "| Ingredient | Shelf Life | Delivered | MC Expired | MC Spoilage (COP) | MC Stockout | MC Lost Margin (COP) | Fill Rate | Carryover |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in payload["ingredients"]:
        lines.append(
            f"| `{r['ingredient_id']}` ({r['ingredient_name']}) | {r['shelf_life_days']}d | "
            f"{r['mc_expected_delivered_kg']:.3f} | {r['mc_expected_expired_kg']:.3f} | "
            f"{r['mc_expected_spoilage_cop']:,.2f} | {r['mc_expected_stockout_kg']:.3f} | "
            f"{r['mc_expected_lost_margin_cop']:,.2f} | {r['mc_fill_rate_pct']:.2f}% | "
            f"{r['mc_expected_carryover_kg']:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_fefo_simulation(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    forecast_run_id: str | None = None,
    inventory_run_id: str | None = None,
    n_sims: int = 500,
    seed: int = 42,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Run deterministic P50 + Monte Carlo FEFO simulation strictly read-only on DuckDB."""
    if n_sims < 1:
        raise ValueError(f"n_sims must be >= 1, got {n_sims}")

    fcst_id, forecast_df, bom_df, ingredients_df, econ_df = load_inventory_inputs(
        duckdb_path, forecast_run_id=forecast_run_id
    )
    daily_df = explode_daily_gross_demand(forecast_df, bom_df, ingredients_df)
    costs_by_ing = compute_underage_overage_costs(forecast_df, bom_df, ingredients_df, econ_df)

    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        inv_id = _resolve_inventory_run_id(conn, inventory_run_id)
        po_rows = conn.execute(
            """
            SELECT order_date, ingredient_id,
                   CAST(required_kg AS DOUBLE), CAST(suggested_buy_kg AS DOUBLE),
                   CAST(estimated_cost AS DOUBLE)
            FROM silver.fct_planned_po
            WHERE run_id = ?
            ORDER BY order_date ASC, ingredient_id ASC
            """,
            [inv_id],
        ).fetchall()

    if not po_rows:
        raise ValueError(f"No PO rows found in silver.fct_planned_po for run_id={inv_id!r}")

    forecast_dates = sorted(daily_df["forecast_date"].unique())
    date_to_idx = {d: idx for idx, d in enumerate(forecast_dates)}
    horizon = len(forecast_dates)
    as_of_date = (forecast_dates[0] - timedelta(days=1)).isoformat()

    ing_meta = {str(r.ingredient_id): r for r in ingredients_df.itertuples(index=False)}
    nv_sched: dict[str, dict[int, float]] = {}
    naive_sched: dict[str, dict[int, float]] = {}
    nv_spend_by_ing: dict[str, float] = {}
    naive_spend_by_ing: dict[str, float] = {}

    for order_date, ing_id_raw, req_kg, buy_kg, est_cost in po_rows:
        ing_id = str(ing_id_raw)
        meta = ing_meta[ing_id]
        delivery_date = order_date + timedelta(days=int(meta.lead_time_days))
        if delivery_date not in date_to_idx:
            raise ValueError(
                f"Delivery date {delivery_date} for {ing_id} falls outside forecast horizon "
                f"[{forecast_dates[0]}..{forecast_dates[-1]}]"
            )
        day_idx = date_to_idx[delivery_date]
        moq = float(meta.supplier_moq_kg)
        naive_qty = (
            float(math.ceil(max(float(req_kg), moq)))
            if str(meta.unit) == "unit"
            else round(max(float(req_kg), moq), 3)
        )
        nv_sched.setdefault(ing_id, {})[day_idx] = (
            nv_sched.get(ing_id, {}).get(day_idx, 0.0) + float(buy_kg)
        )
        naive_sched.setdefault(ing_id, {})[day_idx] = (
            naive_sched.get(ing_id, {}).get(day_idx, 0.0) + naive_qty
        )
        nv_spend_by_ing[ing_id] = nv_spend_by_ing.get(ing_id, 0.0) + float(est_cost)
        naive_spend_by_ing[ing_id] = naive_spend_by_ing.get(ing_id, 0.0) + round(
            naive_qty * float(meta.unit_cost), 2
        )

    demand_lookup = {
        (str(r.ingredient_id), r.forecast_date): (float(r.mu_day), float(r.sigma_day))
        for r in daily_df.itertuples(index=False)
    }

    rng = np.random.default_rng(seed)
    ing_results: list[dict[str, Any]] = []

    port_nv = {
        "total_spend_cop": 0.0,
        "det_spoilage_cop": 0.0,
        "mc_demand": 0.0,
        "mc_delivered": 0.0,
        "mc_consumed": 0.0,
        "mc_expired": 0.0,
        "mc_expected_spoilage_cop": 0.0,
        "mc_expected_lost_margin_cop": 0.0,
    }
    port_naive = {
        "total_spend_cop": 0.0,
        "det_spoilage_cop": 0.0,
        "mc_demand": 0.0,
        "mc_delivered": 0.0,
        "mc_consumed": 0.0,
        "mc_expired": 0.0,
        "mc_expected_spoilage_cop": 0.0,
        "mc_expected_lost_margin_cop": 0.0,
    }

    for ing_id in sorted(nv_sched.keys()):
        meta = ing_meta[ing_id]
        shelf_life = int(meta.shelf_life_days)
        unit_cost = float(meta.unit_cost)
        c_u, _c_o = costs_by_ing[ing_id]

        mu_vec = [demand_lookup.get((ing_id, d), (0.0, 0.0))[0] for d in forecast_dates]
        sig_vec = [demand_lookup.get((ing_id, d), (0.0, 0.0))[1] for d in forecast_dates]

        det_nv = simulate_fefo_path(mu_vec, nv_sched[ing_id], shelf_life)
        det_naive = simulate_fefo_path(mu_vec, naive_sched[ing_id], shelf_life)

        sim_demands = np.maximum(
            0.0,
            rng.normal(
                loc=np.array(mu_vec, dtype=float),
                scale=np.array(sig_vec, dtype=float),
                size=(n_sims, horizon),
            ),
        )

        nv_acc = dict.fromkeys(det_nv.keys(), 0.0)
        naive_acc = dict.fromkeys(det_naive.keys(), 0.0)
        for s in range(n_sims):
            traj = sim_demands[s]
            r_nv = simulate_fefo_path(traj, nv_sched[ing_id], shelf_life)
            r_na = simulate_fefo_path(traj, naive_sched[ing_id], shelf_life)
            for k in nv_acc:
                nv_acc[k] += r_nv[k]
                naive_acc[k] += r_na[k]

        nv_mean = {k: v / n_sims for k, v in nv_acc.items()}
        na_mean = {k: v / n_sims for k, v in naive_acc.items()}

        nv_spoil_cop = round(nv_mean["total_expired_kg"] * unit_cost, 2)
        nv_lost_cop = round(nv_mean["total_stockout_kg"] * c_u, 2)
        na_spoil_cop = round(na_mean["total_expired_kg"] * unit_cost, 2)
        na_lost_cop = round(na_mean["total_stockout_kg"] * c_u, 2)

        ing_results.append(
            {
                "ingredient_id": ing_id,
                "ingredient_name": str(meta.ingredient_name),
                "shelf_life_days": shelf_life,
                "det_expired_kg": round(det_nv["total_expired_kg"], 3),
                "det_spoilage_cop": round(det_nv["total_expired_kg"] * unit_cost, 2),
                "det_carryover_kg": round(det_nv["ending_carryover_kg"], 3),
                "mc_expected_demand_kg": round(nv_mean["total_demand_kg"], 3),
                "mc_expected_delivered_kg": round(nv_mean["total_delivered_kg"], 3),
                "mc_expected_consumed_kg": round(nv_mean["total_consumed_kg"], 3),
                "mc_expected_expired_kg": round(nv_mean["total_expired_kg"], 3),
                "mc_expected_stockout_kg": round(nv_mean["total_stockout_kg"], 3),
                "mc_expected_carryover_kg": round(nv_mean["ending_carryover_kg"], 3),
                "mc_fill_rate_pct": round(
                    100.0 * nv_mean["total_consumed_kg"] / max(nv_mean["total_demand_kg"], EPS), 2
                ),
                "mc_spoilage_rate_pct": round(
                    100.0 * nv_mean["total_expired_kg"] / max(nv_mean["total_delivered_kg"], EPS), 2
                ),
                "mc_expected_spoilage_cop": nv_spoil_cop,
                "mc_expected_lost_margin_cop": nv_lost_cop,
                "mc_total_mismatch_cost_cop": round(nv_spoil_cop + nv_lost_cop, 2),
                "naive_mc_expected_spoilage_cop": na_spoil_cop,
                "naive_mc_expected_lost_margin_cop": na_lost_cop,
                "naive_mc_total_mismatch_cost_cop": round(na_spoil_cop + na_lost_cop, 2),
            }
        )

        port_nv["total_spend_cop"] += nv_spend_by_ing[ing_id]
        port_nv["det_spoilage_cop"] += det_nv["total_expired_kg"] * unit_cost
        port_nv["mc_demand"] += nv_mean["total_demand_kg"]
        port_nv["mc_delivered"] += nv_mean["total_delivered_kg"]
        port_nv["mc_consumed"] += nv_mean["total_consumed_kg"]
        port_nv["mc_expired"] += nv_mean["total_expired_kg"]
        port_nv["mc_expected_spoilage_cop"] += nv_spoil_cop
        port_nv["mc_expected_lost_margin_cop"] += nv_lost_cop

        port_naive["total_spend_cop"] += naive_spend_by_ing[ing_id]
        port_naive["det_spoilage_cop"] += det_naive["total_expired_kg"] * unit_cost
        port_naive["mc_demand"] += na_mean["total_demand_kg"]
        port_naive["mc_delivered"] += na_mean["total_delivered_kg"]
        port_naive["mc_consumed"] += na_mean["total_consumed_kg"]
        port_naive["mc_expired"] += na_mean["total_expired_kg"]
        port_naive["mc_expected_spoilage_cop"] += na_spoil_cop
        port_naive["mc_expected_lost_margin_cop"] += na_lost_cop

    def _finalize(acc: dict[str, float]) -> dict[str, float]:
        spoil = round(acc["mc_expected_spoilage_cop"], 2)
        lost = round(acc["mc_expected_lost_margin_cop"], 2)
        return {
            "total_spend_cop": round(acc["total_spend_cop"], 2),
            "det_spoilage_cop": round(acc["det_spoilage_cop"], 2),
            "mc_fill_rate_pct": round(100.0 * acc["mc_consumed"] / max(acc["mc_demand"], EPS), 2),
            "mc_spoilage_rate_pct": round(
                100.0 * acc["mc_expired"] / max(acc["mc_delivered"], EPS), 2
            ),
            "mc_expected_spoilage_cop": spoil,
            "mc_expected_lost_margin_cop": lost,
            "mc_total_mismatch_cost_cop": round(spoil + lost, 2),
        }

    nv_summary = _finalize(port_nv)
    naive_summary = _finalize(port_naive)
    net_savings = round(
        naive_summary["mc_total_mismatch_cost_cop"] - nv_summary["mc_total_mismatch_cost_cop"], 2
    )

    payload: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_date": as_of_date,
        "forecast_run_id": fcst_id,
        "inventory_run_id": inv_id,
        "n_sims": n_sims,
        "seed": seed,
        "portfolio": {
            "newsvendor": nv_summary,
            "naive_p50": naive_summary,
            "net_economic_savings_cop": net_savings,
        },
        "ingredients": ing_results,
    }

    if write_reports:
        out_dir = Path(output_dir)
        json_path = out_dir / f"fefo_simulation_{as_of_date}.json"
        md_path = out_dir / f"fefo_simulation_{as_of_date}.md"
        _atomic_write(json_path, json.dumps(payload, indent=2) + "\n")
        _atomic_write(md_path, _render_fefo_markdown(payload) + "\n")
        payload["json_path"] = str(json_path)
        payload["md_path"] = str(md_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily FEFO perishable inventory simulation.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--forecast-run-id", type=str, default=None)
    parser.add_argument("--inventory-run-id", type=str, default=None)
    parser.add_argument("--n-sims", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--no-write-reports", action="store_true")
    args = parser.parse_args()

    res = run_fefo_simulation(
        duckdb_path=args.duckdb_path,
        forecast_run_id=args.forecast_run_id,
        inventory_run_id=args.inventory_run_id,
        n_sims=args.n_sims,
        seed=args.seed,
        output_dir=args.output_dir,
        write_reports=not args.no_write_reports,
    )
    nv = res["portfolio"]["newsvendor"]
    na = res["portfolio"]["naive_p50"]
    print(
        f"FEFO Simulation ({res['as_of_date']}, n_sims={res['n_sims']}, seed={res['seed']}) | "
        f"Newsvendor mismatch=COP {nv['mc_total_mismatch_cost_cop']:,.2f} "
        f"(fill={nv['mc_fill_rate_pct']:.2f}%, spoil=COP {nv['mc_expected_spoilage_cop']:,.2f}) vs "
        f"Naive P50 mismatch=COP {na['mc_total_mismatch_cost_cop']:,.2f} "
        f"(fill={na['mc_fill_rate_pct']:.2f}%) | "
        f"Net Savings=COP {res['portfolio']['net_economic_savings_cop']:,.2f}"
    )
    if "md_path" in res:
        print(f"Report MD:   {res['md_path']}")
        print(f"Report JSON: {res['json_path']}")


if __name__ == "__main__":
    main()
