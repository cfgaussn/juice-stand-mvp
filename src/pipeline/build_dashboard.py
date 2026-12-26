"""Interactive, zero-dependency, offline, bilingual (ES/EN) SVG/HTML executive BI dashboard."""

from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import sys
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.memo_agent import (
    compute_pending_po_payload_sha256,
    verify_audit_chain,
)
from src.pipeline.cashflow_model import (
    DEFAULT_ASSUMPTIONS_PATH,
    load_cashflow_inputs,
    load_finance_assumptions,
)
from src.pipeline.simulate_fefo import run_fefo_simulation

DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_AUDIT_DB_PATH = REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite")
DEFAULT_OUTPUT_PATH = REPO_ROOT / "reports" / "dashboard.html"
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "reports" / "benchmarks"
SUPPORTED_LANGS = ("es", "en")

DASHBOARD_I18N: dict[str, dict[str, str]] = {
    "es": {
        "page_title": "Juice Stand MVP — Tablero Ejecutivo BI (Bogotá, COP)",
        "header_title": "Tablero Ejecutivo BI — Puesto de Jugos (Bogotá, COP)",
        "header_runs": "Ejecuciones",
        "toggle_btn": "ES · Cambiar a EN",
        "badge_chain": "Cadena SHA-256: VÁLIDA",
        "badge_rows": "filas",
        "badge_hitl": "Decisiones HITL",
        "kpi_demand_label": "Demanda P50 (7 días)",
        "kpi_demand_unit": "vasos",
        "kpi_model": "Modelo",
        "kpi_revenue_label": "Ingresos P50 (7 días)",
        "kpi_revenue_sub": "Ventas brutas proyectadas",
        "kpi_po_label": "Gasto OC Pendientes",
        "kpi_po_batch_label": "Gasto Lote OC",
        "kpi_po_pending_word": "Órdenes Pendientes",
        "kpi_po_zero_pending": "0 pendientes",
        "kpi_po_approved_word": "aprobadas",
        "kpi_po_rejected_word": "rechazadas",
        "kpi_po_rev_share": "del ingreso",
        "kpi_cash_label": "Caja Final Sem 12 (Base)",
        "kpi_cash_downside": "Pesimista",
        "kpi_gov_label": "Bloqueo de Gobernanza",
        "kpi_gov_draft": "Último borrador",
        "gov_state_pending": "Pendiente HITL",
        "gov_state_approved": "Aprobado vía HITL",
        "gov_state_rejected": "Rechazado vía HITL",
        "gov_state_decided": "Decidido vía HITL",
        "chart_fcst_title": "Pronóstico Probabilístico de Demanda 7 Días (P10 / P50 / P90)",
        "chart_fcst_delta": "Variación histórica lluvia (≥5mm) vs seco (<1mm):",
        "sku_filter_label": "Filtrar SKU:",
        "sku_ALL": "Todos los SKUs (Total Puesto)",
        "chart_po_title": "Gasto Planeado en OC por Ingrediente — 7 Días (COP)",
        "chart_cf_title": "Flujo de Caja Acumulado 12 Semanas por Escenario (COP)",
        "chart_unit_title": "Economía Unitaria por SKU (Precio Lista vs Costo/vaso)",
        "chart_fefo_title": "Benchmark Económico FEFO: Newsvendor vs Naive P50 (COP)",
        "fefo_nv_label": "Newsvendor (Persistido)",
        "fefo_naive_label": "Naive P50 (Sin Seguridad)",
        "fefo_legend_spoil": "Merma Esperada (COP)",
        "fefo_legend_lost": "Margen Perdido (COP)",
        "fefo_savings_prefix": "Ahorro económico neto semanal:",
        "legend_upside": "Optimista",
        "legend_base": "Base",
        "legend_downside": "Pesimista",
        "legend_whatif": "What-If",
        "cf_open_prefix": "Apertura",
        "whatif_title": "Simulador Exploratorio What-If (12 Semanas — Cashflow v2)",
        "whatif_disclaimer": (
            "Simulación exploratoria local en el navegador — nunca modifica DuckDB ni el "
            "libro de auditoría SQLite."
        ),
        "whatif_demand_lbl": "Multiplicador Demanda",
        "whatif_waste_lbl": "Multiplicador Merma Perecedera",
        "whatif_opex_lbl": "Multiplicador OPEX",
        "whatif_reset_btn": "Restablecer Base",
        "whatif_w12_lbl": "Caja Final Sem 12",
        "whatif_min_lbl": "Caja Mínima",
        "whatif_neg_lbl": "Semanas Negativas",
        "whatif_be_lbl": "Equilibrio Semanal",
        "po_table_title": "Cronograma de Órdenes de Compra (Lote Actual)",
        "po_table_total": "Total Filtrado",
        "po_empty_msg": "No hay órdenes de compra que coincidan con los filtros seleccionados.",
        "po_filter_date_lbl": "Entrega:",
        "po_filter_perish_lbl": "Vida útil:",
        "po_filter_status_lbl": "Estado:",
        "po_filter_all": "Todos",
        "po_perish_2d": "≤2 días (Alta merma)",
        "po_perish_3_5d": "3–5 días (Perecedero)",
        "po_perish_dry": "≥30 días (Seco)",
        "po_export_btn": "Exportar CSV",
        "col_order_date": "Fecha Orden",
        "col_delivery_date": "Fecha Entrega",
        "col_ingredient": "Ingrediente",
        "col_shelf": "Vida Útil",
        "col_unit": "Unidad",
        "col_req": "Requerido",
        "col_safety": "Seguridad",
        "col_buy": "Comprar",
        "col_est_cost": "Costo Est. (COP)",
        "col_status": "Estado",
        "status_pending": "Pendiente",
        "status_approved": "Aprobada",
        "status_rejected": "Rechazada",
        "status_PASS": "VÁLIDO",
        "status_FAIL": "FALLO",
        "unit_unit": "und",
        "unit_kg": "kg",
        "bench_title": "Benchmark Local Ollama (7b vs 14b)",
        "bench_rec": "Recomendado",
        "bench_col_model": "Modelo",
        "bench_col_status": "Estado",
        "bench_col_lat": "Latencia (ms)",
        "bench_col_score": "Puntaje (/100)",
        "audit_table_title": "Libro de Auditoría SHA-256 (Borradores Recientes)",
        "col_draft_id": "ID Borrador",
        "col_run_id": "ID Ejecución",
        "col_model": "Modelo",
        "col_ms": "ms",
        "col_chain": "Cadena",
        "memo_title": "Extracto del Último Memorando Auditado",
        "memo_disclaimer": (
            "Memorando auditado original — preservado literalmente en inglés para "
            "mantener integridad SHA-256"
        ),
        "memo_empty": "No se encontró memorando aprobado (PASS).",
        "sku_SKU_MANGO": "Jugo de Mango Tommy",
        "sku_SKU_LULO": "Jugo de Lulo",
        "sku_SKU_MARACUYA": "Jugo de Maracuyá",
        "sku_SKU_MORA": "Jugo de Mora",
        "sku_SKU_FRESA_BANANO": "Batido de Fresa y Banano",
        "sku_SKU_VERDE": "Jugo Verde Funcional",
        "ing_ING_MANGO": "Mango Tommy",
        "ing_ING_LULO": "Lulo",
        "ing_ING_MARACUYA": "Maracuyá",
        "ing_ING_MORA": "Mora",
        "ing_ING_FRESA": "Fresa",
        "ing_ING_BANANO": "Banano",
        "ing_ING_PINA": "Piña",
        "ing_ING_ESPINACA": "Espinaca",
        "ing_ING_CUP_PACK": "Vaso, Tapa y Pitillo",
    },
    "en": {
        "page_title": "Juice Stand MVP — Executive BI Dashboard (Bogotá, COP)",
        "header_title": "Juice Stand MVP — Executive BI Dashboard (Bogotá, COP)",
        "header_runs": "Runs",
        "toggle_btn": "EN · Switch to ES",
        "badge_chain": "SHA-256 Chain: VALID",
        "badge_rows": "rows",
        "badge_hitl": "HITL Decisions",
        "kpi_demand_label": "7-Day P50 Demand",
        "kpi_demand_unit": "cups",
        "kpi_model": "Model",
        "kpi_revenue_label": "7-Day P50 Revenue",
        "kpi_revenue_sub": "Forecasted gross sales",
        "kpi_po_label": "Pending PO Spend",
        "kpi_po_batch_label": "Planned PO Batch Spend",
        "kpi_po_pending_word": "Pending POs",
        "kpi_po_zero_pending": "0 pending",
        "kpi_po_approved_word": "approved",
        "kpi_po_rejected_word": "rejected",
        "kpi_po_rev_share": "of revenue",
        "kpi_cash_label": "W12 Ending Cash (Base)",
        "kpi_cash_downside": "Downside",
        "kpi_gov_label": "Governance Lock",
        "kpi_gov_draft": "Latest draft",
        "gov_state_pending": "Pending HITL",
        "gov_state_approved": "Approved via HITL",
        "gov_state_rejected": "Rejected via HITL",
        "gov_state_decided": "Decided via HITL",
        "chart_fcst_title": "7-Day Probabilistic Demand Forecast (P10 / P50 / P90)",
        "chart_fcst_delta": "Historical rainy (≥5mm) vs dry (<1mm) delta:",
        "sku_filter_label": "Filter SKU:",
        "sku_ALL": "All SKUs (Stand Total)",
        "chart_po_title": "7-Day Planned PO Spend by Ingredient (COP)",
        "chart_cf_title": "12-Week Cumulative Cashflow by Scenario (COP)",
        "chart_unit_title": "SKU Unit Economics (List Price vs COGS/cup)",
        "chart_fefo_title": "FEFO Economic Benchmark: Newsvendor vs Naive P50 (COP)",
        "fefo_nv_label": "Newsvendor (Persisted)",
        "fefo_naive_label": "Naive P50 (Zero Safety)",
        "fefo_legend_spoil": "MC Spoilage (COP)",
        "fefo_legend_lost": "MC Lost Margin (COP)",
        "fefo_savings_prefix": "Net weekly economic savings:",
        "legend_upside": "Upside",
        "legend_base": "Base",
        "legend_downside": "Downside",
        "legend_whatif": "What-If",
        "cf_open_prefix": "Open",
        "whatif_title": "Exploratory What-If Simulator (12 Weeks — Cashflow v2)",
        "whatif_disclaimer": (
            "Local browser exploratory simulation — never modifies DuckDB or the SQLite "
            "audit ledger."
        ),
        "whatif_demand_lbl": "Demand Multiplier",
        "whatif_waste_lbl": "Perishable Waste Multiplier",
        "whatif_opex_lbl": "OPEX Multiplier",
        "whatif_reset_btn": "Reset to Base",
        "whatif_w12_lbl": "W12 Ending Cash",
        "whatif_min_lbl": "Min Ending Cash",
        "whatif_neg_lbl": "Negative Weeks",
        "whatif_be_lbl": "Weekly Breakeven",
        "po_table_title": "Purchase Order Schedule (Latest Batch)",
        "po_table_total": "Filtered Total",
        "po_empty_msg": "No purchase orders match the selected filters.",
        "po_filter_date_lbl": "Delivery:",
        "po_filter_perish_lbl": "Shelf Life:",
        "po_filter_status_lbl": "Status:",
        "po_filter_all": "All",
        "po_perish_2d": "≤2 days (Ultra-perishable)",
        "po_perish_3_5d": "3–5 days (Perishable)",
        "po_perish_dry": "≥30 days (Dry goods)",
        "po_export_btn": "Export CSV",
        "col_order_date": "Order Date",
        "col_delivery_date": "Delivery Date",
        "col_ingredient": "Ingredient",
        "col_shelf": "Shelf Life",
        "col_unit": "Unit",
        "col_req": "Req",
        "col_safety": "Safety",
        "col_buy": "Buy",
        "col_est_cost": "Est. Cost (COP)",
        "col_status": "Status",
        "status_pending": "Pending",
        "status_approved": "Approved",
        "status_rejected": "Rejected",
        "status_PASS": "PASS",
        "status_FAIL": "FAIL",
        "unit_unit": "unit",
        "unit_kg": "kg",
        "bench_title": "Local Ollama Benchmark (7b vs 14b)",
        "bench_rec": "Recommended",
        "bench_col_model": "Model",
        "bench_col_status": "Status",
        "bench_col_lat": "Latency (ms)",
        "bench_col_score": "Score (/100)",
        "audit_table_title": "SHA-256 Audit Ledger (Recent Drafts)",
        "col_draft_id": "Draft ID",
        "col_run_id": "Run ID",
        "col_model": "Model",
        "col_ms": "ms",
        "col_chain": "Chain",
        "memo_title": "Latest Grounded Memo Excerpt",
        "memo_disclaimer": (
            "Original audited memo — preserved verbatim for SHA-256 integrity"
        ),
        "memo_empty": "No PASS memo found.",
        "sku_SKU_MANGO": "Mango Tommy Juice",
        "sku_SKU_LULO": "Lulo Juice",
        "sku_SKU_MARACUYA": "Passion Fruit Juice",
        "sku_SKU_MORA": "Blackberry Juice",
        "sku_SKU_FRESA_BANANO": "Strawberry Banana Smoothie",
        "sku_SKU_VERDE": "Green Functional Juice",
        "ing_ING_MANGO": "Mango Tommy",
        "ing_ING_LULO": "Lulo",
        "ing_ING_MARACUYA": "Passion Fruit",
        "ing_ING_MORA": "Blackberry",
        "ing_ING_FRESA": "Strawberry",
        "ing_ING_BANANO": "Banana",
        "ing_ING_PINA": "Pineapple",
        "ing_ING_ESPINACA": "Spinach",
        "ing_ING_CUP_PACK": "Cup Lid Straw Pack",
    },
}


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _fmt_cop(val: float) -> str:
    return f"COP {val:,.2f}"


def _t(lang: str, key: str) -> str:
    return DASHBOARD_I18N[lang][key]


def _entity_label(lang: str, prefix: str, entity_id: str, fallback: str) -> str:
    return DASHBOARD_I18N[lang].get(f"{prefix}_{entity_id}", fallback)


def _entity_span(lang: str, prefix: str, entity_id: str, fallback: str) -> str:
    key = f"{prefix}_{entity_id}"
    if key in DASHBOARD_I18N[lang]:
        return f'<span data-i18n="{_esc(key)}">{_esc(DASHBOARD_I18N[lang][key])}</span>'
    return _esc(fallback)


def _entity_svg_text(lang: str, prefix: str, entity_id: str, fallback: str) -> tuple[str, str]:
    key = f"{prefix}_{entity_id}"
    if key in DASHBOARD_I18N[lang]:
        return f' data-i18n="{_esc(key)}"', _esc(DASHBOARD_I18N[lang][key])
    return "", _esc(fallback)


def _latest_pass_run(
    conn: duckdb.DuckDBPyConnection, prefix: str
) -> tuple[str, float | None, str | None]:
    row = conn.execute(
        """
        SELECT run_id, CAST(mape_score AS DOUBLE), payload_sha256
        FROM silver.pipeline_runs
        WHERE run_id LIKE ? AND status = 'PASS'
        ORDER BY finished_at DESC LIMIT 1
        """,
        [f"{prefix}-%"],
    ).fetchone()
    if row is None:
        raise ValueError(f"Missing successful {prefix}-* run in silver.pipeline_runs")
    return (
        str(row[0]),
        (float(row[1]) if row[1] is not None else None),
        (str(row[2]) if row[2] is not None else None),
    )


def _load_optional_benchmark(benchmark_dir: Path) -> dict[str, Any] | None:
    if not benchmark_dir.is_dir():
        return None
    candidates = sorted(benchmark_dir.glob("model_benchmark_*.json"), reverse=True)
    for path in candidates:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get("results"), list):
            continue
        models_out = []
        for r in raw["results"]:
            if not isinstance(r, dict):
                continue
            sc = r.get("scores") if isinstance(r.get("scores"), dict) else {}
            models_out.append(
                {
                    "model": str(r.get("model", "")),
                    "status": str(r.get("status", "")),
                    "latency_ms": int(r.get("latency_ms", 0)),
                    "total_score": int(sc.get("total_score", 0)),
                }
            )
        if models_out:
            return {
                "prompt_version": str(raw.get("prompt_version", "v2.0")),
                "recommended_model": str(raw.get("recommended_model", models_out[0]["model"])),
                "models": models_out,
            }
    return None


def _load_dashboard_data(
    duckdb_path: Path, audit_db_path: Path, benchmark_dir: Path
) -> dict[str, Any]:
    chain = verify_audit_chain(audit_db_path)
    if not chain["valid"]:
        raise ValueError(f"Refusing to build dashboard: tampered audit chain: {chain['errors']}")

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        fcst_id, mape_score, _ = _latest_pass_run(dconn, "fcst")
        inv_id, _, inv_payload_sha = _latest_pass_run(dconn, "inv")
        cf_id, _, _ = _latest_pass_run(dconn, "cf")

        fcst_daily = dconn.execute(
            """
            SELECT forecast_date,
                   ROUND(SUM(yhat_p10), 2), ROUND(SUM(yhat_p50), 2), ROUND(SUM(yhat_p90), 2),
                   ANY_VALUE(model_name)
            FROM silver.fct_demand_forecast WHERE run_id = ?
            GROUP BY forecast_date ORDER BY forecast_date ASC
            """,
            [fcst_id],
        ).fetchall()
        if not fcst_daily:
            raise ValueError(f"No rows in silver.fct_demand_forecast for {fcst_id}")

        fcst_by_sku = dconn.execute(
            """
            SELECT f.sku_id, p.sku_name, f.forecast_date,
                   CAST(f.yhat_p10 AS DOUBLE), CAST(f.yhat_p50 AS DOUBLE), CAST(f.yhat_p90 AS DOUBLE)
            FROM silver.fct_demand_forecast f
            JOIN silver.dim_products p ON f.sku_id = p.sku_id
            WHERE f.run_id = ?
            ORDER BY f.sku_id ASC, f.forecast_date ASC
            """,
            [fcst_id],
        ).fetchall()

        fcst_rev = float(
            dconn.execute(
                """
                SELECT COALESCE(ROUND(SUM(f.yhat_p50 * p.list_price), 2), 0)
                FROM silver.fct_demand_forecast f
                JOIN silver.dim_products p ON f.sku_id = p.sku_id
                WHERE f.run_id = ?
                """,
                [fcst_id],
            ).fetchone()[0]
        )

        po_batch_rows = dconn.execute(
            """
            SELECT po.order_date, po.ingredient_id, i.ingredient_name, i.unit,
                   CAST(i.shelf_life_days AS INTEGER), CAST(i.lead_time_days AS INTEGER),
                   CAST(po.required_kg AS DOUBLE), CAST(po.safety_stock_kg AS DOUBLE),
                   CAST(po.suggested_buy_kg AS DOUBLE), CAST(po.estimated_cost AS DOUBLE),
                   po.approval_status
            FROM silver.fct_planned_po po
            JOIN silver.dim_ingredients i ON po.ingredient_id = i.ingredient_id
            WHERE po.run_id = ?
            ORDER BY po.order_date ASC, po.ingredient_id ASC
            """,
            [inv_id],
        ).fetchall()
        if not po_batch_rows:
            raise ValueError(f"No rows in silver.fct_planned_po for {inv_id}")

        pending_cnt, pending_spend, po_sha = compute_pending_po_payload_sha256(dconn, inv_id)
        ing_spend = dconn.execute(
            """
            SELECT po.ingredient_id, i.ingredient_name, i.shelf_life_days,
                   COUNT(*) AS cycles, ROUND(SUM(po.estimated_cost), 2) AS total_cost
            FROM silver.fct_planned_po po
            JOIN silver.dim_ingredients i ON po.ingredient_id = i.ingredient_id
            WHERE po.run_id = ?
            GROUP BY po.ingredient_id, i.ingredient_name, i.shelf_life_days
            ORDER BY total_cost DESC, po.ingredient_id ASC
            """,
            [inv_id],
        ).fetchall()

        cf_rows = dconn.execute(
            """
            SELECT scenario, week_start, CAST(opening_cash AS DOUBLE),
                   CAST(inflow_sales AS DOUBLE), CAST(outflow_cogs AS DOUBLE),
                   CAST(outflow_opex AS DOUBLE), CAST(net_cashflow AS DOUBLE),
                   CAST(ending_cash AS DOUBLE)
            FROM silver.fct_cashflow_weekly WHERE run_id = ?
            ORDER BY week_start ASC, scenario ASC
            """,
            [cf_id],
        ).fetchall()
        if not cf_rows:
            raise ValueError(f"No rows in silver.fct_cashflow_weekly for {cf_id}")

        unit_econ = dconn.execute(
            """
            SELECT sku_id, sku_name, CAST(list_price AS DOUBLE),
                   CAST(cogs_per_cup AS DOUBLE), CAST(gross_margin_pct AS DOUBLE)
            FROM gold.v_sku_unit_economics ORDER BY list_price DESC, sku_id ASC
            """
        ).fetchall()

        rain_delta = dconn.execute(
            """
            WITH d AS (
                SELECT s.sale_date, SUM(s.qty_cups) AS cups, w.precip_mm
                FROM silver.fct_sales_daily s
                JOIN raw.weather_daily w ON s.sale_date = w.weather_date
                GROUP BY s.sale_date, w.precip_mm
            )
            SELECT AVG(CASE WHEN precip_mm < 1.0 THEN cups END),
                   AVG(CASE WHEN precip_mm >= 5.0 THEN cups END)
            FROM d
            """
        ).fetchone()

    fin = load_finance_assumptions(DEFAULT_ASSUMPTIONS_PATH)
    cf_inputs = load_cashflow_inputs(
        duckdb_path, forecast_run_id=fcst_id, inventory_run_id=inv_id
    )
    fefo_sim = run_fefo_simulation(
        duckdb_path=duckdb_path,
        forecast_run_id=fcst_id,
        inventory_run_id=inv_id,
        n_sims=200,
        seed=42,
        write_reports=False,
    )

    uri = f"file:{audit_db_path.resolve()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as sconn:
        audit_rows = sconn.execute(
            """
            SELECT draft_id, run_id, model_name, validation_status,
                   latency_ms, substr(chain_hash, 1, 12), memo_path
            FROM ollama_draft_audit ORDER BY rowid DESC LIMIT 6
            """
        ).fetchall()
        hitl_count = int(sconn.execute("SELECT COUNT(*) FROM hitl_decisions").fetchone()[0])
        hitl_inv_row = sconn.execute(
            """
            SELECT decision, payload_sha256
            FROM hitl_decisions
            WHERE run_id = ?
            ORDER BY rowid DESC LIMIT 1
            """,
            [inv_id],
        ).fetchone()

    latest_pass = next((r for r in audit_rows if r[3] == "PASS" and r[6]), None)
    latest_draft_id = str(latest_pass[0]) if latest_pass else "NONE"
    memo_excerpt = ""
    if latest_pass:
        raw_mp = Path(str(latest_pass[6]))
        mp = raw_mp if raw_mp.is_absolute() else REPO_ROOT / raw_mp
        if mp.is_file():
            memo_excerpt = mp.read_text(encoding="utf-8")[:2200]

    dry_avg, rain_avg = rain_delta[0], rain_delta[1]
    rain_drop_pct = (
        round((1.0 - float(rain_avg) / float(dry_avg)) * 100.0, 2)
        if dry_avg and rain_avg
        else 0.0
    )

    forecast_series: dict[str, list[dict[str, Any]]] = {
        "ALL": [
            {
                "date": r[0].isoformat(),
                "p10": round(float(r[1]), 2),
                "p50": round(float(r[2]), 2),
                "p90": round(float(r[3]), 2),
            }
            for r in fcst_daily
        ]
    }
    sku_labels: dict[str, dict[str, str]] = {
        "ALL": {"es": _t("es", "sku_ALL"), "en": _t("en", "sku_ALL")}
    }
    for sku_id, sku_name, f_date, p10, p50, p90 in fcst_by_sku:
        sid = str(sku_id)
        forecast_series.setdefault(sid, []).append(
            {"date": f_date.isoformat(), "p10": round(p10, 2), "p50": round(p50, 2), "p90": round(p90, 2)}
        )
        if sid not in sku_labels:
            sku_labels[sid] = {
                "es": _entity_label("es", "sku", sid, str(sku_name)),
                "en": _entity_label("en", "sku", sid, str(sku_name)),
            }

    po_rows_struct: list[dict[str, Any]] = []
    for r in po_batch_rows:
        ord_d, ing_id, ing_name, unit, shelf, lead, req, saf, buy, cost, status = r
        deliv_d = ord_d + timedelta(days=int(lead))
        iid = str(ing_id)
        po_rows_struct.append(
            {
                "order_date": ord_d.isoformat(),
                "delivery_date": deliv_d.isoformat(),
                "ingredient_id": iid,
                "name_es": _entity_label("es", "ing", iid, str(ing_name)),
                "name_en": _entity_label("en", "ing", iid, str(ing_name)),
                "unit": str(unit),
                "shelf_life_days": int(shelf),
                "required_kg": round(float(req), 3),
                "safety_stock_kg": round(float(saf), 3),
                "suggested_buy_kg": round(float(buy), 3),
                "estimated_cost": round(float(cost), 2),
                "approval_status": str(status),
            }
        )
    po_rows_struct.sort(key=lambda item: (item["delivery_date"], item["ingredient_id"]))

    cf_series: dict[str, list[dict[str, Any]]] = {"base": [], "upside": [], "downside": []}
    for sc, wk, _op, infl, cogs, opex, net, end in cf_rows:
        cf_series.setdefault(str(sc), []).append(
            {
                "week_start": wk.isoformat(),
                "inflow_sales": round(float(infl), 2),
                "outflow_cogs": round(float(cogs), 2),
                "outflow_opex": round(float(opex), 2),
                "net_cashflow": round(float(net), 2),
                "ending_cash": round(float(end), 2),
            }
        )

    w1_rev = cf_inputs["week1_forecast_p50_revenue"]
    w1_dem = cf_inputs["week1_demand_driven_cogs"]
    w1_wst = cf_inputs["week1_variable_waste_cogs"]
    whatif_params = {
        "opening_cash": round(float(fin["opening_cash_cop"]), 2),
        "week_starts": [item["week_start"] for item in cf_series["base"]],
        "week1_revenue": w1_rev,
        "trailing_weekly_revenue": cf_inputs["trailing_weekly_revenue"],
        "week1_demand_cogs": w1_dem,
        "week1_waste_cogs": w1_wst,
        "demand_cogs_ratio": w1_dem / w1_rev,
        "waste_cogs_ratio": w1_wst / w1_rev,
        "base_weekly_opex": fin["base_weekly_opex"],
    }

    nv_f = fefo_sim["portfolio"]["newsvendor"]
    na_f = fefo_sim["portfolio"]["naive_p50"]
    fefo_data = {
        "newsvendor": {
            "planned_spend_cop": nv_f["total_spend_cop"],
            "mc_fill_rate_pct": nv_f["mc_fill_rate_pct"],
            "mc_spoilage_rate_pct": nv_f["mc_spoilage_rate_pct"],
            "mc_spoilage_cop": nv_f["mc_expected_spoilage_cop"],
            "mc_lost_margin_cop": nv_f["mc_expected_lost_margin_cop"],
            "mc_total_mismatch_cost_cop": nv_f["mc_total_mismatch_cost_cop"],
        },
        "naive_p50": {
            "planned_spend_cop": na_f["total_spend_cop"],
            "mc_fill_rate_pct": na_f["mc_fill_rate_pct"],
            "mc_spoilage_rate_pct": na_f["mc_spoilage_rate_pct"],
            "mc_spoilage_cop": na_f["mc_expected_spoilage_cop"],
            "mc_lost_margin_cop": na_f["mc_expected_lost_margin_cop"],
            "mc_total_mismatch_cost_cop": na_f["mc_total_mismatch_cost_cop"],
        },
        "net_economic_savings_cop": fefo_sim["portfolio"]["net_economic_savings_cop"],
    }

    benchmark_data = _load_optional_benchmark(benchmark_dir)
    as_of_date = fefo_sim["as_of_date"]

    embedded_data = {
        "as_of_date": as_of_date,
        "rain_drop_pct": rain_drop_pct,
        "forecast_series": forecast_series,
        "sku_labels": sku_labels,
        "cashflow_series": cf_series,
        "whatif_params": whatif_params,
        "fefo": fefo_data,
        "po_rows": po_rows_struct,
        "benchmark": benchmark_data,
    }

    approved_po_count = sum(1 for r in po_rows_struct if r["approval_status"] == "approved")
    rejected_po_count = sum(1 for r in po_rows_struct if r["approval_status"] == "rejected")
    if pending_cnt > 0:
        gov_po_sha = po_sha
        gov_state = "pending"
    else:
        gov_po_sha = (
            str(hitl_inv_row[1])
            if (hitl_inv_row and hitl_inv_row[1])
            else (inv_payload_sha or po_sha)
        )
        raw_dec = str(hitl_inv_row[0]).lower() if (hitl_inv_row and hitl_inv_row[0]) else ""
        if raw_dec in ("approved", "rejected"):
            gov_state = raw_dec
        elif approved_po_count > 0 and rejected_po_count == 0:
            gov_state = "approved"
        elif rejected_po_count > 0 and approved_po_count == 0:
            gov_state = "rejected"
        else:
            gov_state = "decided"

    return {
        "fcst_id": fcst_id,
        "inv_id": inv_id,
        "cf_id": cf_id,
        "model_name": str(fcst_daily[0][4]),
        "mape_pct": round((mape_score or 0.0) * 100.0, 2),
        "fcst_daily": fcst_daily,
        "total_p50_cups": round(sum(float(r[2]) for r in fcst_daily), 2),
        "total_p50_rev": fcst_rev,
        "rain_drop_pct": rain_drop_pct,
        "pending_po_count": pending_cnt,
        "pending_spend": pending_spend,
        "approved_po_count": approved_po_count,
        "rejected_po_count": rejected_po_count,
        "po_batch_count": len(po_rows_struct),
        "po_batch_spend": round(sum(r["estimated_cost"] for r in po_rows_struct), 2),
        "po_sha": po_sha,
        "gov_po_sha": gov_po_sha,
        "gov_state": gov_state,
        "ing_spend": ing_spend,
        "cf_series": cf_series,
        "opening_cash": round(float(fin["opening_cash_cop"]), 2),
        "unit_econ": unit_econ,
        "fefo_data": fefo_data,
        "po_rows_struct": po_rows_struct,
        "benchmark_data": benchmark_data,
        "chain": chain,
        "audit_rows": audit_rows,
        "hitl_count": hitl_count,
        "latest_draft_id": latest_draft_id,
        "memo_excerpt": memo_excerpt,
        "embedded_data": embedded_data,
    }


def _svg_forecast_chart(fcst_daily: list[tuple], rain_drop_pct: float, lang: str) -> str:
    w, h, ml, mr, mt, mb = 680, 250, 52, 20, 32, 42
    pw, ph = w - ml - mr, h - mt - mb
    n = len(fcst_daily)
    y_max = max(float(r[3]) for r in fcst_daily) * 1.15 or 100.0

    def px(i: int) -> float:
        return ml + (pw * i / max(1, n - 1))

    def py(v: float) -> float:
        return mt + ph - (ph * v / y_max)

    upper = [f"{px(i):.1f},{py(float(r[3])):.1f}" for i, r in enumerate(fcst_daily)]
    lower = [
        f"{px(i):.1f},{py(float(r[1])):.1f}" for i, r in reversed(list(enumerate(fcst_daily)))
    ]
    p50_pts = " ".join(f"{px(i):.1f},{py(float(r[2])):.1f}" for i, r in enumerate(fcst_daily))
    labels = []
    for i, r in enumerate(fcst_daily):
        ds = str(r[0])
        tip_es = f"{ds}: P50 {float(r[2]):.1f} vasos (P10 {float(r[1]):.1f} – P90 {float(r[3]):.1f})"
        tip_en = f"{ds}: P50 {float(r[2]):.1f} cups (P10 {float(r[1]):.1f} – P90 {float(r[3]):.1f})"
        labels.append(
            f'<circle cx="{px(i):.1f}" cy="{py(float(r[2])):.1f}" r="5" fill="#0f766e" '
            f'tabindex="0" class="tip-target" data-tip-es="{_esc(tip_es)}" data-tip-en="{_esc(tip_en)}"/>'
            f'<text x="{px(i):.1f}" y="{py(float(r[2])) - 10:.1f}" text-anchor="middle" '
            f'font-size="11" fill="#0f172a">{float(r[2]):.1f}</text>'
            f'<text x="{px(i):.1f}" y="{h - 14}" text-anchor="middle" font-size="10" '
            f'fill="#475569">{_esc(ds[5:])}</text>'
        )
    return (
        f'<svg id="chart-forecast" viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="7-Day Probabilistic Demand Forecast">'
        f'<text x="{ml}" y="18" font-size="12" font-weight="600" fill="#0f172a">'
        f'<tspan data-i18n="chart_fcst_delta">{_esc(_t(lang, "chart_fcst_delta"))}</tspan>'
        f" -{rain_drop_pct:.2f}%</text>"
        f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f'<polygon points="{" ".join(upper + lower)}" fill="#99f6e4" fill-opacity="0.55"/>'
        f'<polyline points="{p50_pts}" fill="none" stroke="#0f766e" stroke-width="2.5"/>'
        f"{''.join(labels)}</svg>"
    )


def _svg_po_spend_chart(ing_spend: list[tuple], lang: str) -> str:
    w, h, ml, mr, mt = 680, 290, 155, 115, 18
    row_h = (h - mt - 12) / max(1, len(ing_spend))
    max_val = max(float(r[4]) for r in ing_spend) or 1.0
    bw_max = w - ml - mr
    bars = []
    for i, r in enumerate(ing_spend):
        y = mt + i * row_h + 4
        bh = max(12.0, row_h - 9)
        val = float(r[4])
        bw = bw_max * val / max_val
        iid = str(r[0])
        attr, lbl = _entity_svg_text(lang, "ing", iid, str(r[1]))
        nes = _entity_label("es", "ing", iid, str(r[1]))
        nen = _entity_label("en", "ing", iid, str(r[1]))
        tip_es = f"{nes}: COP {val:,.2f} · vida útil {r[2]}d · {r[3]} ciclos"
        tip_en = f"{nen}: COP {val:,.2f} · shelf life {r[2]}d · {r[3]} cycles"
        bars.append(
            f'<text x="{ml - 8}" y="{y + bh * 0.72:.1f}" text-anchor="end" '
            f'font-size="11" fill="#1e293b"{attr}>{lbl}</text>'
            f'<rect x="{ml}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb" '
            f'tabindex="0" class="tip-target" data-tip-es="{_esc(tip_es)}" data-tip-en="{_esc(tip_en)}"/>'
            f'<text x="{ml + bw + 6:.1f}" y="{y + bh * 0.72:.1f}" font-size="10" fill="#334155">'
            f"COP {val:,.0f} ({r[2]}d / {r[3]}c)</text>"
        )
    return (
        f'<svg id="chart-po" viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="Planned PO Spend by Ingredient">{"".join(bars)}</svg>'
    )


def _svg_cashflow_chart(cf_series: dict[str, list[dict[str, Any]]], opening_cash: float, lang: str) -> str:
    w, h, ml, mr, mt, mb = 680, 260, 78, 24, 30, 42
    pw, ph = w - ml - mr, h - mt - mb
    weeks = [item["week_start"] for item in cf_series["base"]]
    all_vals = [opening_cash, 0.0] + [
        float(pt["ending_cash"]) for rows in cf_series.values() for pt in rows
    ]
    y_min, y_max = min(all_vals) * 1.05, max(all_vals) * 1.08
    span = max(1.0, y_max - y_min)

    def px(i: int) -> float:
        return ml + (pw * i / max(1, len(weeks) - 1))

    def py(v: float) -> float:
        return mt + ph - (ph * (v - y_min) / span)

    colors = {"upside": "#16a34a", "base": "#0f766e", "downside": "#dc2626"}
    lines = []
    for idx, sc in enumerate(("upside", "base", "downside")):
        rows = cf_series.get(sc, [])
        if not rows:
            continue
        pts = " ".join(f"{px(i):.1f},{py(float(r['ending_cash'])):.1f}" for i, r in enumerate(rows))
        col = colors[sc]
        lkey = f"legend_{sc}"
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        lx = ml + idx * 108
        lines.append(
            f'<rect x="{lx}" y="8" width="12" height="4" fill="{col}"/>'
            f'<text x="{lx + 16}" y="14" font-size="11" fill="#0f172a" '
            f'data-i18n="{lkey}">{_esc(_t(lang, lkey))}</text>'
        )
        for i, r in enumerate(rows):
            tip_es = f"{_t('es', lkey)} S{i + 1} ({r['week_start']}): Caja COP {r['ending_cash']:,.2f}"
            tip_en = f"{_t('en', lkey)} W{i + 1} ({r['week_start']}): Cash COP {r['ending_cash']:,.2f}"
            lines.append(
                f'<circle cx="{px(i):.1f}" cy="{py(float(r["ending_cash"])):.1f}" r="3.5" '
                f'fill="{col}" tabindex="0" class="tip-target" '
                f'data-tip-es="{_esc(tip_es)}" data-tip-en="{_esc(tip_en)}"/>'
            )

    lx_wi = ml + 3 * 108
    lines.append(
        f'<line x1="{lx_wi}" y1="10" x2="{lx_wi + 14}" y2="10" stroke="#7c3aed" '
        'stroke-width="2.5" stroke-dasharray="4 3"/>'
        f'<text x="{lx_wi + 18}" y="14" font-size="11" fill="#7c3aed" '
        f'data-i18n="legend_whatif">{_esc(_t(lang, "legend_whatif"))}</text>'
        '<g id="whatif-svg-layer"></g>'
    )
    y0 = py(0.0)
    open_y = py(opening_cash)
    xlabels = "".join(
        f'<text x="{px(i):.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="#475569">'
        f"S/W{i + 1}</text>"
        for i in range(len(weeks))
    )
    return (
        f'<svg id="chart-cashflow" viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'data-ymin="{y_min:.2f}" data-ymax="{y_max:.2f}" '
        'aria-label="12-Week Cashflow Scenarios">'
        f'<line x1="{ml}" y1="{y0:.1f}" x2="{w - mr}" y2="{y0:.1f}" '
        'stroke="#64748b" stroke-dasharray="4 4"/>'
        f'<line x1="{ml}" y1="{open_y:.1f}" x2="{w - mr}" y2="{open_y:.1f}" '
        'stroke="#94a3b8" stroke-dasharray="2 4"/>'
        f'<text x="{ml - 6}" y="{open_y + 4:.1f}" text-anchor="end" font-size="9" fill="#475569">'
        f'<tspan data-i18n="cf_open_prefix">{_esc(_t(lang, "cf_open_prefix"))}</tspan> '
        f"{opening_cash / 1e6:.1f}M</text>"
        f'<text x="{ml - 6}" y="{mt + 8:.1f}" text-anchor="end" font-size="9" '
        f'fill="#475569">{y_max / 1e6:.1f}M</text>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f"{''.join(lines)}{xlabels}</svg>"
    )


def _svg_unit_econ_chart(unit_econ: list[tuple], lang: str) -> str:
    w, h, ml, mr, mt = 680, 220, 185, 115, 16
    row_h = (h - mt - 12) / max(1, len(unit_econ))
    max_price = max(float(r[2]) for r in unit_econ) or 1.0
    bw_max = w - ml - mr
    bars = []
    for i, r in enumerate(unit_econ):
        y = mt + i * row_h + 4
        bh = max(12.0, row_h - 9)
        price, cogs, gm_pct = float(r[2]), float(r[3]), float(r[4]) * 100.0
        pw = bw_max * price / max_price
        cw = bw_max * cogs / max_price
        sid = str(r[0])
        attr, lbl = _entity_svg_text(lang, "sku", sid, str(r[1]))
        nes = _entity_label("es", "sku", sid, str(r[1]))
        nen = _entity_label("en", "sku", sid, str(r[1]))
        tip_es = f"{nes}: Precio COP {price:,.0f} | Costo COP {cogs:,.2f} | Margen {gm_pct:.1f}%"
        tip_en = f"{nen}: Price COP {price:,.0f} | COGS COP {cogs:,.2f} | Margin {gm_pct:.1f}%"
        bars.append(
            f'<text x="{ml - 8}" y="{y + bh * 0.72:.1f}" text-anchor="end" '
            f'font-size="11" fill="#1e293b"{attr}>{lbl}</text>'
            f'<g tabindex="0" class="tip-target" data-tip-es="{_esc(tip_es)}" data-tip-en="{_esc(tip_en)}">'
            f'<rect x="{ml}" y="{y:.1f}" width="{pw:.1f}" height="{bh:.1f}" rx="3" fill="#0f766e"/>'
            f'<rect x="{ml}" y="{y:.1f}" width="{cw:.1f}" height="{bh:.1f}" rx="3" fill="#f59e0b"/>'
            "</g>"
            f'<text x="{ml + pw + 6:.1f}" y="{y + bh * 0.72:.1f}" font-size="10" fill="#334155">'
            f"COP {price:,.0f} ({gm_pct:.1f}% GM)</text>"
        )
    return (
        f'<svg id="chart-unit-econ" viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="SKU Unit Economics">{"".join(bars)}</svg>'
    )


def _svg_fefo_chart(fefo_data: dict[str, Any], lang: str) -> str:
    w, h, ml, mr, mt = 680, 175, 175, 145, 42
    bw_max = w - ml - mr
    nv = fefo_data["newsvendor"]
    na = fefo_data["naive_p50"]
    max_total = max(nv["mc_total_mismatch_cost_cop"], na["mc_total_mismatch_cost_cop"], 1.0)
    rows = [
        ("fefo_nv_label", nv),
        ("fefo_naive_label", na),
    ]
    bars = []
    for idx, (lbl_key, stats) in enumerate(rows):
        y = mt + idx * 52 + 8
        bh = 28.0
        spoil = stats["mc_spoilage_cop"]
        lost = stats["mc_lost_margin_cop"]
        tot = stats["mc_total_mismatch_cost_cop"]
        sw = bw_max * spoil / max_total
        lw = bw_max * lost / max_total
        tip_es = (
            f"{_t('es', lbl_key)}: Total COP {tot:,.2f} (Merma COP {spoil:,.2f} + "
            f"Margen perdido COP {lost:,.2f}) · Fill {stats['mc_fill_rate_pct']:.2f}%"
        )
        tip_en = (
            f"{_t('en', lbl_key)}: Total COP {tot:,.2f} (Spoilage COP {spoil:,.2f} + "
            f"Lost margin COP {lost:,.2f}) · Fill {stats['mc_fill_rate_pct']:.2f}%"
        )
        bars.append(
            f'<text x="{ml - 8}" y="{y + 18:.1f}" text-anchor="end" font-size="11" '
            f'font-weight="600" fill="#1e293b" data-i18n="{lbl_key}">{_esc(_t(lang, lbl_key))}</text>'
            f'<g tabindex="0" class="tip-target" data-tip-es="{_esc(tip_es)}" data-tip-en="{_esc(tip_en)}">'
            f'<rect x="{ml}" y="{y:.1f}" width="{sw:.1f}" height="{bh:.1f}" rx="3" fill="#f59e0b"/>'
            f'<rect x="{ml + sw:.1f}" y="{y:.1f}" width="{lw:.1f}" height="{bh:.1f}" rx="3" fill="#dc2626"/>'
            "</g>"
            f'<text x="{ml + sw + lw + 6:.1f}" y="{y + 18:.1f}" font-size="10" fill="#334155">'
            f"COP {tot:,.0f} ({stats['mc_fill_rate_pct']:.1f}%)</text>"
        )
    savings = fefo_data["net_economic_savings_cop"]
    return (
        f'<svg id="chart-fefo" viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="FEFO Economic Benchmark">'
        f'<rect x="{ml}" y="8" width="12" height="10" rx="2" fill="#f59e0b"/>'
        f'<text x="{ml + 16}" y="17" font-size="11" fill="#0f172a" data-i18n="fefo_legend_spoil">'
        f'{_esc(_t(lang, "fefo_legend_spoil"))}</text>'
        f'<rect x="{ml + 175}" y="8" width="12" height="10" rx="2" fill="#dc2626"/>'
        f'<text x="{ml + 191}" y="17" font-size="11" fill="#0f172a" data-i18n="fefo_legend_lost">'
        f'{_esc(_t(lang, "fefo_legend_lost"))}</text>'
        f"{''.join(bars)}"
        f'<text x="{ml}" y="{h - 8}" font-size="12" font-weight="700" fill="#15803d">'
        f'<tspan data-i18n="fefo_savings_prefix">{_esc(_t(lang, "fefo_savings_prefix"))}</tspan> '
        f"COP {savings:,.2f}</text></svg>"
    )


def _render_benchmark_card(bench: dict[str, Any] | None, lang: str) -> str:
    if not bench:
        return ""
    trs = "".join(
        f"<tr><td><code>{_esc(m['model'])}</code></td>"
        f"<td>{_entity_span(lang, 'status', str(m['status']), str(m['status']))}</td>"
        f"<td class='num'>{m['latency_ms']:,}</td>"
        f"<td class='num'><strong>{m['total_score']}</strong></td></tr>"
        for m in bench["models"]
    )
    return (
        '<div class="card">'
        f'<h2><span data-i18n="bench_title">{_esc(_t(lang, "bench_title"))}</span> '
        f'(Prompt {_esc(bench["prompt_version"])})</h2>'
        f'<div class="sub" style="margin-bottom:8px;"><span data-i18n="bench_rec">'
        f'{_esc(_t(lang, "bench_rec"))}</span>: <code>{_esc(bench["recommended_model"])}</code></div>'
        "<table><thead><tr>"
        f'<th data-i18n="bench_col_model">{_esc(_t(lang, "bench_col_model"))}</th>'
        f'<th data-i18n="bench_col_status">{_esc(_t(lang, "bench_col_status"))}</th>'
        f'<th class="num" data-i18n="bench_col_lat">{_esc(_t(lang, "bench_col_lat"))}</th>'
        f'<th class="num" data-i18n="bench_col_score">{_esc(_t(lang, "bench_col_score"))}</th>'
        f"</tr></thead><tbody>{trs}</tbody></table></div>"
    )


def build_dashboard(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    audit_db_path: Path | str = DEFAULT_AUDIT_DB_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    default_lang: str = "es",
    benchmark_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Generate interactive, offline, bilingual (ES/EN) HTML executive BI dashboard."""
    if default_lang not in SUPPORTED_LANGS:
        raise ValueError(
            f"Unsupported default_lang {default_lang!r}; expected one of {SUPPORTED_LANGS}"
        )

    lang = default_lang
    d_path = Path(duckdb_path)
    a_path = Path(audit_db_path)
    out_path = Path(output_path)
    b_dir = Path(benchmark_dir) if benchmark_dir is not None else DEFAULT_BENCHMARK_DIR

    data = _load_dashboard_data(d_path, a_path, b_dir)
    base_w12 = data["cf_series"]["base"][-1]["ending_cash"]
    down_w12 = data["cf_series"]["downside"][-1]["ending_cash"]
    base_min = min(r["ending_cash"] for r in data["cf_series"]["base"])
    base_tot_in = sum(r["inflow_sales"] for r in data["cf_series"]["base"])
    base_tot_cogs = sum(r["outflow_cogs"] for r in data["cf_series"]["base"])
    base_avg_opex = sum(r["outflow_opex"] for r in data["cf_series"]["base"]) / len(
        data["cf_series"]["base"]
    )
    base_be = base_avg_opex / (1.0 - base_tot_cogs / base_tot_in) if base_tot_in > 0 else 0.0
    if data["pending_po_count"] > 0:
        po_pct = (
            (data["pending_spend"] / data["total_p50_rev"] * 100.0)
            if data["total_p50_rev"] > 0
            else 0.0
        )
        po_kpi_card = (
            f'<div class="card"><div class="label" data-i18n="kpi_po_label">'
            f'{_esc(_t(lang, "kpi_po_label"))}</div>'
            f'<div class="val">{_fmt_cop(data["pending_spend"])}</div>'
            f'<div class="sub">{data["pending_po_count"]} '
            f'<span data-i18n="kpi_po_pending_word">{_esc(_t(lang, "kpi_po_pending_word"))}</span> '
            f'({po_pct:.2f}% <span data-i18n="kpi_po_rev_share">'
            f'{_esc(_t(lang, "kpi_po_rev_share"))}</span>)</div></div>'
        )
    else:
        batch_pct = (
            (data["po_batch_spend"] / data["total_p50_rev"] * 100.0)
            if data["total_p50_rev"] > 0
            else 0.0
        )
        decided_parts = []
        if data["approved_po_count"] > 0:
            decided_parts.append(
                f'{data["approved_po_count"]} <span data-i18n="kpi_po_approved_word">'
                f'{_esc(_t(lang, "kpi_po_approved_word"))}</span>'
            )
        if data["rejected_po_count"] > 0:
            decided_parts.append(
                f'{data["rejected_po_count"]} <span data-i18n="kpi_po_rejected_word">'
                f'{_esc(_t(lang, "kpi_po_rejected_word"))}</span>'
            )
        decided_html = " · ".join(decided_parts) if decided_parts else f'{data["po_batch_count"]}'
        po_kpi_card = (
            f'<div class="card"><div class="label" data-i18n="kpi_po_batch_label">'
            f'{_esc(_t(lang, "kpi_po_batch_label"))}</div>'
            f'<div class="val">{_fmt_cop(data["po_batch_spend"])}</div>'
            f'<div class="sub"><span data-i18n="kpi_po_zero_pending">'
            f'{_esc(_t(lang, "kpi_po_zero_pending"))}</span> &middot; {decided_html} '
            f'({batch_pct:.2f}% <span data-i18n="kpi_po_rev_share">'
            f'{_esc(_t(lang, "kpi_po_rev_share"))}</span>)</div></div>'
        )
    gov_state_key = f"gov_state_{data['gov_state']}"

    svg1 = _svg_forecast_chart(data["fcst_daily"], data["rain_drop_pct"], lang)
    svg2 = _svg_po_spend_chart(data["ing_spend"], lang)
    svg3 = _svg_cashflow_chart(data["cf_series"], data["opening_cash"], lang)
    svg4 = _svg_unit_econ_chart(data["unit_econ"], lang)
    svg5 = _svg_fefo_chart(data["fefo_data"], lang)

    sku_opts = "".join(
        f'<option value="{_esc(sid)}" data-i18n="sku_{_esc(sid)}">'
        f"{_esc(lbls[lang])}</option>"
        for sid, lbls in data["embedded_data"]["sku_labels"].items()
    )
    deliv_dates = sorted({r["delivery_date"] for r in data["po_rows_struct"]})
    date_opts = (
        f'<option value="ALL" data-i18n="po_filter_all">{_esc(_t(lang, "po_filter_all"))}</option>'
        + "".join(f'<option value="{_esc(d)}">{_esc(d)}</option>' for d in deliv_dates)
    )

    po_trs = "".join(
        f"<tr><td>{_esc(r['order_date'])}</td><td>{_esc(r['delivery_date'])}</td>"
        f"<td>{_entity_span(lang, 'ing', r['ingredient_id'], r['name_en'])}</td>"
        f"<td class='num'>{r['shelf_life_days']}d</td>"
        f"<td>{_entity_span(lang, 'unit', r['unit'], r['unit'])}</td>"
        f"<td class='num'>{r['required_kg']:.3f}</td><td class='num'>{r['safety_stock_kg']:.3f}</td>"
        f"<td class='num'>{r['suggested_buy_kg']:.3f}</td>"
        f"<td class='num'>{r['estimated_cost']:,.2f}</td>"
        f"<td>{_entity_span(lang, 'status', r['approval_status'], r['approval_status'])}</td></tr>"
        for r in data["po_rows_struct"]
    )
    audit_trs = "".join(
        f"<tr><td><code>{_esc(r[0])}</code></td><td>{_esc(r[1])}</td><td>{_esc(r[2])}</td>"
        f"<td>{_entity_span(lang, 'status', str(r[3]), str(r[3]))}</td>"
        f"<td class='num'>{_esc(r[4])}</td><td><code>{_esc(r[5])}</code></td></tr>"
        for r in data["audit_rows"]
    )
    bench_card_html = _render_benchmark_card(data["benchmark_data"], lang)
    memo_block = (
        _esc(data["memo_excerpt"])
        if data["memo_excerpt"]
        else f'<span data-i18n="memo_empty">{_esc(_t(lang, "memo_empty"))}</span>'
    )

    def _safe_script_json(obj: Any) -> str:
        return (
            json.dumps(obj, ensure_ascii=True, sort_keys=True)
            .replace("<", "\\u003c")
            .replace(">", "\\u003e")
            .replace("&", "\\u0026")
        )

    i18n_json = _safe_script_json(DASHBOARD_I18N)
    data_json = _safe_script_json(data["embedded_data"])

    doc = f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(_t(lang, "page_title"))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1240px; margin: 0 auto; padding: 20px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }}
  .hdr-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .badge {{ background: #dcfce7; color: #166534; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .btn {{ background: #0f172a; color: #f8fafc; border: 1px solid #0f172a; padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .btn:hover {{ background: #1e293b; }}
  .btn-pill {{ border-radius: 999px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; break-inside: avoid; }}
  .chart-card {{ break-inside: avoid; }}
  .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .sub {{ font-size: 11px; color: #475569; margin-top: 2px; }}
  .note {{ font-size: 11px; color: #475569; background: #f1f5f9; padding: 6px 8px; border-radius: 4px; margin-bottom: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 14px; margin-bottom: 14px; }}
  .toolbar {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 10px; font-size: 12px; }}
  select, input[type="range"] {{ font-size: 12px; }}
  select {{ padding: 4px 8px; border: 1px solid #cbd5e1; border-radius: 6px; background: #fff; }}
  .whatif-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin: 10px 0; }}
  .pill {{ background: #f5f3ff; border: 1px solid #ddd6fe; border-radius: 6px; padding: 8px 10px; }}
  .pill .val {{ font-size: 15px; color: #5b21b6; }}
  h2 {{ margin: 0 0 8px 0; font-size: 14px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  tr {{ break-inside: avoid; }}
  th {{ background: #f1f5f9; font-size: 11px; color: #334155; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  pre {{ white-space: pre-wrap; overflow-wrap: anywhere; word-break: break-word; overflow-x: auto; background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; font-size: 11px; }}
  .memo-card {{ grid-column: 1 / -1; }}
  .tip-target {{ cursor: pointer; }}
  #svg-tooltip {{ position: fixed; display: none; pointer-events: none; z-index: 9999; background: #0f172a; color: #f8fafc; padding: 6px 10px; border-radius: 6px; font-size: 11px; max-width: 300px; box-shadow: 0 4px 12px rgba(15,23,42,0.25); }}
  @media print {{
    body {{ background: #fff; color: #000; }}
    .no-print, #svg-tooltip {{ display: none !important; }}
    .wrap {{ max-width: 100%; padding: 0; }}
    .card, .chart-card, tr {{ break-inside: avoid; page-break-inside: avoid; box-shadow: none; }}
    .grid {{ grid-template-columns: 1fr 1fr; }}
  }}
</style>
</head>
<body>
<div id="svg-tooltip" role="tooltip"></div>
<div class="wrap">
  <header>
    <div>
      <h1 data-i18n="header_title">{_esc(_t(lang, "header_title"))}</h1>
      <div class="sub"><span data-i18n="header_runs">{_esc(_t(lang, "header_runs"))}</span>: {_esc(data['fcst_id'])} | {_esc(data['inv_id'])} | {_esc(data['cf_id'])}</div>
    </div>
    <div class="hdr-actions">
      <span class="badge"><span data-i18n="badge_chain">{_esc(_t(lang, "badge_chain"))}</span> ({data['chain']['row_count']} <span data-i18n="badge_rows">{_esc(_t(lang, "badge_rows"))}</span>) &bull; <span data-i18n="badge_hitl">{_esc(_t(lang, "badge_hitl"))}</span>: {data['hitl_count']}</span>
      <button id="lang-toggle" class="btn btn-pill no-print" type="button" data-current-lang="{lang}" aria-label="Cambiar idioma / Switch language">{_esc(_t(lang, "toggle_btn"))}</button>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="label" data-i18n="kpi_demand_label">{_esc(_t(lang, "kpi_demand_label"))}</div><div class="val"><span id="kpi-demand-val">{data['total_p50_cups']:,.2f}</span> <span data-i18n="kpi_demand_unit">{_esc(_t(lang, "kpi_demand_unit"))}</span></div><div class="sub"><span data-i18n="kpi_model">{_esc(_t(lang, "kpi_model"))}</span>: {_esc(data['model_name'])} (MAPE {data['mape_pct']:.2f}%)</div></div>
    <div class="card"><div class="label" data-i18n="kpi_revenue_label">{_esc(_t(lang, "kpi_revenue_label"))}</div><div class="val">{_fmt_cop(data['total_p50_rev'])}</div><div class="sub" data-i18n="kpi_revenue_sub">{_esc(_t(lang, "kpi_revenue_sub"))}</div></div>
    {po_kpi_card}
    <div class="card"><div class="label" data-i18n="kpi_cash_label">{_esc(_t(lang, "kpi_cash_label"))}</div><div class="val">{_fmt_cop(base_w12)}</div><div class="sub"><span data-i18n="kpi_cash_downside">{_esc(_t(lang, "kpi_cash_downside"))}</span>: {_fmt_cop(down_w12)}</div></div>
    <div class="card"><div class="label" data-i18n="kpi_gov_label">{_esc(_t(lang, "kpi_gov_label"))}</div><div class="val"><code>{_esc(data['gov_po_sha'][:12])}</code></div><div class="sub"><span data-i18n="{gov_state_key}">{_esc(_t(lang, gov_state_key))}</span> &bull; <span data-i18n="kpi_gov_draft">{_esc(_t(lang, "kpi_gov_draft"))}</span>: {_esc(data['latest_draft_id'])}</div></div>
  </section>

  <section class="grid">
    <div class="card chart-card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <h2 data-i18n="chart_fcst_title">{_esc(_t(lang, "chart_fcst_title"))}</h2>
        <div id="sku-filter-wrap" class="toolbar no-print" style="margin:0;">
          <label for="sku-filter" data-i18n="sku_filter_label">{_esc(_t(lang, "sku_filter_label"))}</label>
          <select id="sku-filter">{sku_opts}</select>
        </div>
      </div>
      {svg1}
    </div>
    <div class="card chart-card"><h2 data-i18n="chart_po_title">{_esc(_t(lang, "chart_po_title"))}</h2>{svg2}</div>
    <div class="card chart-card"><h2 data-i18n="chart_cf_title">{_esc(_t(lang, "chart_cf_title"))}</h2>{svg3}</div>
    <div class="card chart-card"><h2 data-i18n="chart_unit_title">{_esc(_t(lang, "chart_unit_title"))}</h2>{svg4}</div>
  </section>

  <section class="grid">
    <div class="card chart-card"><h2 data-i18n="chart_fefo_title">{_esc(_t(lang, "chart_fefo_title"))}</h2>{svg5}</div>
    <div id="whatif-panel" class="card">
      <h2 data-i18n="whatif_title">{_esc(_t(lang, "whatif_title"))}</h2>
      <div class="note" data-i18n="whatif_disclaimer">{_esc(_t(lang, "whatif_disclaimer"))}</div>
      <div id="whatif-controls" class="whatif-grid no-print">
        <label><span data-i18n="whatif_demand_lbl">{_esc(_t(lang, "whatif_demand_lbl"))}</span>: <strong id="whatif-demand-val">1.00x</strong><br/><input id="whatif-demand" type="range" min="0.50" max="1.50" step="0.05" value="1.00" style="width:100%;"/></label>
        <label><span data-i18n="whatif_waste_lbl">{_esc(_t(lang, "whatif_waste_lbl"))}</span>: <strong id="whatif-waste-val">1.00x</strong><br/><input id="whatif-waste" type="range" min="0.50" max="2.00" step="0.05" value="1.00" style="width:100%;"/></label>
        <label><span data-i18n="whatif_opex_lbl">{_esc(_t(lang, "whatif_opex_lbl"))}</span>: <strong id="whatif-opex-val">1.00x</strong><br/><input id="whatif-opex" type="range" min="0.70" max="1.50" step="0.05" value="1.00" style="width:100%;"/></label>
        <div style="display:flex;align-items:flex-end;"><button id="whatif-reset" class="btn" type="button" data-i18n="whatif_reset_btn">{_esc(_t(lang, "whatif_reset_btn"))}</button></div>
      </div>
      <div class="whatif-grid">
        <div class="pill"><div class="label" data-i18n="whatif_w12_lbl">{_esc(_t(lang, "whatif_w12_lbl"))}</div><div id="whatif-w12" class="val">{_fmt_cop(base_w12)}</div></div>
        <div class="pill"><div class="label" data-i18n="whatif_min_lbl">{_esc(_t(lang, "whatif_min_lbl"))}</div><div id="whatif-min" class="val">{_fmt_cop(base_min)}</div></div>
        <div class="pill"><div class="label" data-i18n="whatif_neg_lbl">{_esc(_t(lang, "whatif_neg_lbl"))}</div><div id="whatif-neg-weeks" class="val">0</div></div>
        <div class="pill"><div class="label" data-i18n="whatif_be_lbl">{_esc(_t(lang, "whatif_be_lbl"))}</div><div id="whatif-breakeven" class="val">{_fmt_cop(base_be)}</div></div>
      </div>
    </div>
  </section>

  <section class="card" style="margin-bottom:14px;">
    <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
      <h2><span data-i18n="po_table_title">{_esc(_t(lang, "po_table_title"))}</span> (<span id="po-count-val">{data['po_batch_count']}</span> <span data-i18n="badge_rows">{_esc(_t(lang, "badge_rows"))}</span> &bull; <span data-i18n="po_table_total">{_esc(_t(lang, "po_table_total"))}</span> <span id="po-spend-val">{_fmt_cop(data['po_batch_spend'])}</span>)</h2>
      <div id="po-filters" class="toolbar no-print" style="margin:0;">
        <label><span data-i18n="po_filter_date_lbl">{_esc(_t(lang, "po_filter_date_lbl"))}</span> <select id="po-filter-date">{date_opts}</select></label>
        <label><span data-i18n="po_filter_perish_lbl">{_esc(_t(lang, "po_filter_perish_lbl"))}</span>
          <select id="po-filter-perish">
            <option value="ALL" data-i18n="po_filter_all">{_esc(_t(lang, "po_filter_all"))}</option>
            <option value="2d" data-i18n="po_perish_2d">{_esc(_t(lang, "po_perish_2d"))}</option>
            <option value="3_5d" data-i18n="po_perish_3_5d">{_esc(_t(lang, "po_perish_3_5d"))}</option>
            <option value="dry" data-i18n="po_perish_dry">{_esc(_t(lang, "po_perish_dry"))}</option>
          </select>
        </label>
        <label><span data-i18n="po_filter_status_lbl">{_esc(_t(lang, "po_filter_status_lbl"))}</span>
          <select id="po-filter-status">
            <option value="ALL" data-i18n="po_filter_all">{_esc(_t(lang, "po_filter_all"))}</option>
            <option value="pending" data-i18n="status_pending">{_esc(_t(lang, "status_pending"))}</option>
            <option value="approved" data-i18n="status_approved">{_esc(_t(lang, "status_approved"))}</option>
            <option value="rejected" data-i18n="status_rejected">{_esc(_t(lang, "status_rejected"))}</option>
          </select>
        </label>
        <button id="po-export-csv" class="btn" type="button" data-i18n="po_export_btn">{_esc(_t(lang, "po_export_btn"))}</button>
      </div>
    </div>
    <table>
      <thead><tr><th data-i18n="col_order_date">{_esc(_t(lang, "col_order_date"))}</th><th data-i18n="col_delivery_date">{_esc(_t(lang, "col_delivery_date"))}</th><th data-i18n="col_ingredient">{_esc(_t(lang, "col_ingredient"))}</th><th class="num" data-i18n="col_shelf">{_esc(_t(lang, "col_shelf"))}</th><th data-i18n="col_unit">{_esc(_t(lang, "col_unit"))}</th><th class="num" data-i18n="col_req">{_esc(_t(lang, "col_req"))}</th><th class="num" data-i18n="col_safety">{_esc(_t(lang, "col_safety"))}</th><th class="num" data-i18n="col_buy">{_esc(_t(lang, "col_buy"))}</th><th class="num" data-i18n="col_est_cost">{_esc(_t(lang, "col_est_cost"))}</th><th data-i18n="col_status">{_esc(_t(lang, "col_status"))}</th></tr></thead>
      <tbody id="po-table-body">{po_trs}</tbody>
    </table>
  </section>

  <section class="grid">
    <div class="card">
      <h2 data-i18n="audit_table_title">{_esc(_t(lang, "audit_table_title"))}</h2>
      <table>
        <thead><tr><th data-i18n="col_draft_id">{_esc(_t(lang, "col_draft_id"))}</th><th data-i18n="col_run_id">{_esc(_t(lang, "col_run_id"))}</th><th data-i18n="col_model">{_esc(_t(lang, "col_model"))}</th><th data-i18n="col_status">{_esc(_t(lang, "col_status"))}</th><th class="num" data-i18n="col_ms">{_esc(_t(lang, "col_ms"))}</th><th data-i18n="col_chain">{_esc(_t(lang, "col_chain"))}</th></tr></thead>
        <tbody>{audit_trs}</tbody>
      </table>
    </div>
    {bench_card_html}
    <div class="card memo-card">
      <h2><span data-i18n="memo_title">{_esc(_t(lang, "memo_title"))}</span> ({_esc(data['latest_draft_id'])})</h2>
      <div class="note" data-i18n="memo_disclaimer">{_esc(_t(lang, "memo_disclaimer"))}</div>
      <pre>{memo_block}</pre>
    </div>
  </section>
</div>
<script>
(function () {{
  const I18N = {i18n_json};
  const DASHBOARD_DATA = {data_json};
  const SVG_NS = "http://www.w3.org/2000/svg";
  const STORAGE_KEY = "juice_stand_dashboard_lang";
  let currentLang = "{lang}";

  function fmtCop(v) {{
    return "COP " + Number(v).toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }});
  }}
  function round2(v) {{ return Math.round(v * 100) / 100; }}
  function svgEl(tag, attrs, text) {{
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {{
      Object.keys(attrs).forEach(function (k) {{ el.setAttribute(k, String(attrs[k])); }});
    }}
    if (text !== undefined) {{ el.textContent = String(text); }}
    return el;
  }}

  const tooltip = document.getElementById("svg-tooltip");
  function showTip(target, ev) {{
    if (!tooltip || !target) {{ return; }}
    const txt = target.getAttribute(currentLang === "es" ? "data-tip-es" : "data-tip-en");
    if (!txt) {{ return; }}
    tooltip.textContent = txt;
    tooltip.style.display = "block";
    if (ev && typeof ev.clientX === "number") {{
      tooltip.style.left = Math.min(window.innerWidth - 320, ev.clientX + 12) + "px";
      tooltip.style.top = Math.max(8, ev.clientY - 32) + "px";
    }} else {{
      const rect = target.getBoundingClientRect();
      tooltip.style.left = Math.min(window.innerWidth - 320, rect.left + 8) + "px";
      tooltip.style.top = Math.max(8, rect.top - 32) + "px";
    }}
  }}
  function hideTip() {{ if (tooltip) {{ tooltip.style.display = "none"; }} }}
  document.addEventListener("mousemove", function (ev) {{
    const t = ev.target && ev.target.closest ? ev.target.closest(".tip-target") : null;
    if (t) {{ showTip(t, ev); }} else {{ hideTip(); }}
  }});
  document.addEventListener("focusin", function (ev) {{
    const t = ev.target && ev.target.closest ? ev.target.closest(".tip-target") : null;
    if (t) {{ showTip(t, null); }}
  }});
  document.addEventListener("focusout", hideTip);
  window.addEventListener("scroll", hideTip, {{ passive: true }});
  window.addEventListener("resize", hideTip, {{ passive: true }});
  document.addEventListener("keydown", function (ev) {{
    if (ev.key === "Escape") {{ hideTip(); }}
  }});
  document.addEventListener("pointerdown", function (ev) {{
    if (!(ev.target && ev.target.closest && ev.target.closest(".tip-target"))) {{ hideTip(); }}
  }});

  function renderForecastChart(skuId) {{
    const svg = document.getElementById("chart-forecast");
    const series = DASHBOARD_DATA.forecast_series[skuId] || DASHBOARD_DATA.forecast_series.ALL;
    if (!svg || !series || !series.length) {{ return; }}
    const w = 680, h = 250, ml = 52, mr = 20, mt = 32, mb = 42;
    const pw = w - ml - mr, ph = h - mt - mb;
    const n = series.length;
    const yMax = Math.max.apply(null, series.map(function (r) {{ return r.p90; }})) * 1.15 || 100;
    const px = function (i) {{ return ml + (pw * i / Math.max(1, n - 1)); }};
    const py = function (v) {{ return mt + ph - (ph * v / yMax); }};

    const nodes = [];
    const hdr = svgEl("text", {{ x: ml, y: 18, "font-size": 12, "font-weight": 600, fill: "#0f172a" }});
    const skuLbl = (DASHBOARD_DATA.sku_labels[skuId] || {{}})[currentLang] || skuId;
    hdr.appendChild(svgEl("tspan", {{ "data-i18n": "chart_fcst_delta" }}, I18N[currentLang].chart_fcst_delta));
    hdr.appendChild(svgEl("tspan", {{}}, " -" + DASHBOARD_DATA.rain_drop_pct.toFixed(2) + "% · " + skuLbl));
    nodes.push(hdr);
    nodes.push(svgEl("line", {{ x1: ml, y1: mt + ph, x2: w - mr, y2: mt + ph, stroke: "#cbd5e1" }}));
    nodes.push(svgEl("line", {{ x1: ml, y1: mt, x2: ml, y2: mt + ph, stroke: "#cbd5e1" }}));

    const upper = series.map(function (r, i) {{ return px(i).toFixed(1) + "," + py(r.p90).toFixed(1); }});
    const lower = series.slice().reverse().map(function (r, idx) {{
      const i = n - 1 - idx;
      return px(i).toFixed(1) + "," + py(r.p10).toFixed(1);
    }});
    nodes.push(svgEl("polygon", {{ points: upper.concat(lower).join(" "), fill: "#99f6e4", "fill-opacity": 0.55 }}));
    const p50Pts = series.map(function (r, i) {{ return px(i).toFixed(1) + "," + py(r.p50).toFixed(1); }}).join(" ");
    nodes.push(svgEl("polyline", {{ points: p50Pts, fill: "none", stroke: "#0f766e", "stroke-width": 2.5 }}));

    let totalCups = 0;
    series.forEach(function (r, i) {{
      totalCups += r.p50;
      const tipEs = r.date + " (" + ((DASHBOARD_DATA.sku_labels[skuId] || {{}}).es || skuId) + "): P50 " + r.p50.toFixed(1) + " vasos (P10 " + r.p10.toFixed(1) + " – P90 " + r.p90.toFixed(1) + ")";
      const tipEn = r.date + " (" + ((DASHBOARD_DATA.sku_labels[skuId] || {{}}).en || skuId) + "): P50 " + r.p50.toFixed(1) + " cups (P10 " + r.p10.toFixed(1) + " – P90 " + r.p90.toFixed(1) + ")";
      nodes.push(svgEl("circle", {{
        cx: px(i).toFixed(1), cy: py(r.p50).toFixed(1), r: 5, fill: "#0f766e",
        tabindex: 0, class: "tip-target", "data-tip-es": tipEs, "data-tip-en": tipEn
      }}));
      nodes.push(svgEl("text", {{ x: px(i).toFixed(1), y: (py(r.p50) - 10).toFixed(1), "text-anchor": "middle", "font-size": 11, fill: "#0f172a" }}, r.p50.toFixed(1)));
      nodes.push(svgEl("text", {{ x: px(i).toFixed(1), y: h - 14, "text-anchor": "middle", "font-size": 10, fill: "#475569" }}, r.date.slice(5)));
    }});
    svg.replaceChildren.apply(svg, nodes);
    const kpiVal = document.getElementById("kpi-demand-val");
    if (kpiVal) {{ kpiVal.textContent = totalCups.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}); }}
  }}

  function runWhatIf() {{
    const dEl = document.getElementById("whatif-demand");
    const wEl = document.getElementById("whatif-waste");
    const oEl = document.getElementById("whatif-opex");
    if (!dEl || !wEl || !oEl) {{ return; }}
    const dM = parseFloat(dEl.value), wM = parseFloat(wEl.value), oM = parseFloat(oEl.value);
    document.getElementById("whatif-demand-val").textContent = dM.toFixed(2) + "x";
    document.getElementById("whatif-waste-val").textContent = wM.toFixed(2) + "x";
    document.getElementById("whatif-opex-val").textContent = oM.toFixed(2) + "x";

    const wp = DASHBOARD_DATA.whatif_params;
    const pts = [];
    let prev = round2(wp.opening_cash), totIn = 0, totCogs = 0, totOpex = 0, negWeeks = 0;
    let minCash = Infinity;
    for (let i = 0; i < wp.week_starts.length; i++) {{
      const infl = round2((i === 0 ? wp.week1_revenue : wp.trailing_weekly_revenue) * dM);
      const dCogs = i === 0 ? wp.week1_demand_cogs : wp.trailing_weekly_revenue * wp.demand_cogs_ratio;
      const wCogs = i === 0 ? wp.week1_waste_cogs : wp.trailing_weekly_revenue * wp.waste_cogs_ratio;
      const cogs = round2(dCogs * dM + wCogs * wM);
      const opex = round2(wp.base_weekly_opex * oM);
      const net = round2(infl - cogs - opex);
      const end = round2(prev + net);
      pts.push({{ week_start: wp.week_starts[i], ending_cash: end }});
      totIn += infl; totCogs += cogs; totOpex += opex;
      if (end < 0) {{ negWeeks += 1; }}
      if (end < minCash) {{ minCash = end; }}
      prev = end;
    }}
    const avgOpex = totOpex / pts.length;
    const marginRatio = totIn > 0 ? 1.0 - totCogs / totIn : 0;
    const breakeven = marginRatio > 0 ? avgOpex / marginRatio : Infinity;

    document.getElementById("whatif-w12").textContent = fmtCop(pts[pts.length - 1].ending_cash);
    document.getElementById("whatif-min").textContent = fmtCop(minCash);
    document.getElementById("whatif-neg-weeks").textContent = String(negWeeks);
    document.getElementById("whatif-breakeven").textContent = Number.isFinite(breakeven) ? fmtCop(breakeven) : "N/A";

    const svg = document.getElementById("chart-cashflow");
    const layer = document.getElementById("whatif-svg-layer");
    if (!svg || !layer) {{ return; }}
    const yMin = parseFloat(svg.getAttribute("data-ymin")), yMax = parseFloat(svg.getAttribute("data-ymax"));
    const span = Math.max(1, yMax - yMin), ml = 78, mr = 24, mt = 30, mb = 42, pw = 680 - ml - mr, ph = 260 - mt - mb;
    const px = function (i) {{ return ml + (pw * i / Math.max(1, pts.length - 1)); }};
    const py = function (v) {{ return Math.max(mt, Math.min(mt + ph, mt + ph - (ph * (v - yMin) / span))); }};
    const kids = [];
    kids.push(svgEl("polyline", {{
      points: pts.map(function (p, i) {{ return px(i).toFixed(1) + "," + py(p.ending_cash).toFixed(1); }}).join(" "),
      fill: "none", stroke: "#7c3aed", "stroke-width": 2.5, "stroke-dasharray": "6 4"
    }}));
    pts.forEach(function (p, i) {{
      const tipEs = "What-If S" + (i + 1) + " (" + p.week_start + "): Caja " + fmtCop(p.ending_cash);
      const tipEn = "What-If W" + (i + 1) + " (" + p.week_start + "): Cash " + fmtCop(p.ending_cash);
      kids.push(svgEl("circle", {{
        cx: px(i).toFixed(1), cy: py(p.ending_cash).toFixed(1), r: 3.5, fill: "#7c3aed",
        tabindex: 0, class: "tip-target", "data-tip-es": tipEs, "data-tip-en": tipEn
      }}));
    }});
    layer.replaceChildren.apply(layer, kids);
  }}

  function getFilteredPoRows() {{
    const dVal = (document.getElementById("po-filter-date") || {{ value: "ALL" }}).value;
    const pVal = (document.getElementById("po-filter-perish") || {{ value: "ALL" }}).value;
    const sVal = (document.getElementById("po-filter-status") || {{ value: "ALL" }}).value;
    return DASHBOARD_DATA.po_rows.filter(function (r) {{
      if (dVal !== "ALL" && r.delivery_date !== dVal) {{ return false; }}
      if (pVal === "2d" && r.shelf_life_days > 2) {{ return false; }}
      if (pVal === "3_5d" && (r.shelf_life_days < 3 || r.shelf_life_days > 5)) {{ return false; }}
      if (pVal === "dry" && r.shelf_life_days < 30) {{ return false; }}
      if (sVal !== "ALL" && r.approval_status !== sVal) {{ return false; }}
      return true;
    }});
  }}

  function renderPoTable() {{
    const tbody = document.getElementById("po-table-body");
    if (!tbody) {{ return; }}
    const rows = getFilteredPoRows();
    const trs = [];
    let totSpend = 0;
    if (!rows.length) {{
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.setAttribute("colspan", "10");
      td.setAttribute("data-i18n", "po_empty_msg");
      td.textContent = I18N[currentLang].po_empty_msg;
      tr.appendChild(td);
      trs.push(tr);
    }} else {{
      rows.forEach(function (r) {{
        totSpend += r.estimated_cost;
        const tr = document.createElement("tr");
        const cells = [
          [r.order_date, ""], [r.delivery_date, ""],
          [currentLang === "es" ? r.name_es : r.name_en, ""],
          [r.shelf_life_days + "d", "num"], [I18N[currentLang]["unit_" + r.unit] || r.unit, ""],
          [r.required_kg.toFixed(3), "num"], [r.safety_stock_kg.toFixed(3), "num"],
          [r.suggested_buy_kg.toFixed(3), "num"],
          [r.estimated_cost.toLocaleString("en-US", {{ minimumFractionDigits: 2, maximumFractionDigits: 2 }}), "num"],
          [I18N[currentLang]["status_" + r.approval_status] || r.approval_status, ""]
        ];
        cells.forEach(function (c) {{
          const td = document.createElement("td");
          if (c[1]) {{ td.className = c[1]; }}
          td.textContent = c[0];
          tr.appendChild(td);
        }});
        trs.push(tr);
      }});
    }}
    tbody.replaceChildren.apply(tbody, trs);
    document.getElementById("po-count-val").textContent = String(rows.length);
    document.getElementById("po-spend-val").textContent = fmtCop(totSpend);
  }}

  function exportFilteredCsv() {{
    const rows = getFilteredPoRows();
    const dict = I18N[currentLang];
    const headers = [
      dict.col_order_date, dict.col_delivery_date, dict.col_ingredient, dict.col_shelf,
      dict.col_unit, dict.col_req, dict.col_safety, dict.col_buy, dict.col_est_cost, dict.col_status
    ];
    function csvCell(v) {{
      const s = String(v);
      return /[",\\n]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    }}
    const lines = [headers.map(csvCell).join(",")];
    rows.forEach(function (r) {{
      lines.push([
        r.order_date, r.delivery_date, currentLang === "es" ? r.name_es : r.name_en,
        r.shelf_life_days, dict["unit_" + r.unit] || r.unit, r.required_kg.toFixed(3), r.safety_stock_kg.toFixed(3),
        r.suggested_buy_kg.toFixed(3), r.estimated_cost.toFixed(2),
        dict["status_" + r.approval_status] || r.approval_status
      ].map(csvCell).join(","));
    }});
    const blob = new Blob(["\\ufeff" + lines.join("\\n") + "\\n"], {{ type: "text/csv;charset=utf-8;" }});
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "juice_stand_pos_" + DASHBOARD_DATA.as_of_date + "_" + currentLang + ".csv";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }}

  const btn = document.getElementById("lang-toggle");
  function applyLang(lang) {{
    const dict = I18N[lang];
    if (!dict) {{ return; }}
    currentLang = lang;
    document.documentElement.lang = lang;
    document.title = dict.page_title;
    if (btn) {{
      btn.setAttribute("data-current-lang", lang);
      btn.textContent = dict.toggle_btn;
    }}
    const nodes = document.querySelectorAll("[data-i18n]");
    for (let i = 0; i < nodes.length; i++) {{
      const key = nodes[i].getAttribute("data-i18n");
      if (Object.prototype.hasOwnProperty.call(dict, key)) {{
        nodes[i].textContent = dict[key];
      }}
    }}
    const skuSel = document.getElementById("sku-filter");
    renderForecastChart(skuSel ? skuSel.value : "ALL");
    renderPoTable();
    try {{ window.localStorage.setItem(STORAGE_KEY, lang); }} catch (_) {{}}
  }}

  let initial = "{lang}";
  try {{
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && I18N[saved]) {{ initial = saved; }}
  }} catch (_) {{}}

  if (btn) {{
    btn.addEventListener("click", function () {{
      applyLang(currentLang === "es" ? "en" : "es");
    }});
  }}
  const skuFilter = document.getElementById("sku-filter");
  if (skuFilter) {{
    skuFilter.addEventListener("change", function () {{ renderForecastChart(skuFilter.value); }});
  }}
  ["whatif-demand", "whatif-waste", "whatif-opex"].forEach(function (id) {{
    const el = document.getElementById(id);
    if (el) {{ el.addEventListener("input", runWhatIf); }}
  }});
  const resetBtn = document.getElementById("whatif-reset");
  if (resetBtn) {{
    resetBtn.addEventListener("click", function () {{
      document.getElementById("whatif-demand").value = "1.00";
      document.getElementById("whatif-waste").value = "1.00";
      document.getElementById("whatif-opex").value = "1.00";
      runWhatIf();
    }});
  }}
  ["po-filter-date", "po-filter-perish", "po-filter-status"].forEach(function (id) {{
    const el = document.getElementById(id);
    if (el) {{ el.addEventListener("change", renderPoTable); }}
  }});
  const csvBtn = document.getElementById("po-export-csv");
  if (csvBtn) {{ csvBtn.addEventListener("click", exportFilteredCsv); }}

  applyLang(initial);
  runWhatIf();
}})();
</script>
</body>
</html>
"""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(out_path.parent), suffix=".tmp", delete=False
    ) as tmp_file:
        tmp_file.write(doc)
        tmp_name = Path(tmp_file.name)
    tmp_name.replace(out_path)

    return {
        "output_path": str(out_path),
        "bytes_written": out_path.stat().st_size,
        "svg_count": doc.count("<svg "),
        "audit_valid": True,
        "pending_po_count": data["pending_po_count"],
        "po_batch_count": data["po_batch_count"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build interactive offline bilingual (ES/EN) SVG/HTML executive BI dashboard."
    )
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--audit-db-path", type=Path, default=DEFAULT_AUDIT_DB_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument(
        "--default-lang", type=str, choices=SUPPORTED_LANGS, default="es"
    )
    args = parser.parse_args()

    res = build_dashboard(
        duckdb_path=args.duckdb_path,
        audit_db_path=args.audit_db_path,
        output_path=args.output_path,
        default_lang=args.default_lang,
        benchmark_dir=args.benchmark_dir,
    )
    print(
        f"Built Dashboard: {res['output_path']} | bytes={res['bytes_written']} | "
        f"svg_count={res['svg_count']} | po_batch={res['po_batch_count']} | "
        f"pending_pos={res['pending_po_count']} | audit_valid={res['audit_valid']} | "
        f"default_lang={args.default_lang}"
    )


if __name__ == "__main__":
    main()
