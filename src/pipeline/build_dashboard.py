"""Zero-dependency, offline, bilingual (ES/EN) SVG/HTML executive BI dashboard."""

from __future__ import annotations

import argparse
import html
import json
import os
import sqlite3
import sys
import tempfile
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

DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv(
    "DUCKDB_PATH", "data/processed/juice_stand.duckdb"
)
DEFAULT_AUDIT_DB_PATH = REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite")
DEFAULT_OUTPUT_PATH = REPO_ROOT / "reports" / "dashboard.html"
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
        "kpi_po_pending_word": "Órdenes Pendientes",
        "kpi_po_rev_share": "del ingreso",
        "kpi_cash_label": "Caja Final Sem 12 (Base)",
        "kpi_cash_downside": "Pesimista",
        "kpi_gov_label": "Bloqueo de Gobernanza",
        "kpi_gov_draft": "Último borrador",
        "chart_fcst_title": "Pronóstico Probabilístico de Demanda 7 Días (P10 / P50 / P90)",
        "chart_fcst_delta": "Variación histórica lluvia (≥5mm) vs seco (<1mm):",
        "chart_po_title": "Gasto Planeado en OC por Ingrediente — 7 Días (COP)",
        "chart_cf_title": "Flujo de Caja Acumulado 12 Semanas por Escenario (COP)",
        "chart_unit_title": "Economía Unitaria por SKU (Precio Lista vs Costo/vaso)",
        "legend_upside": "Optimista",
        "legend_base": "Base",
        "legend_downside": "Pesimista",
        "cf_open_prefix": "Apertura",
        "po_table_title": "Órdenes de Compra Pendientes",
        "po_table_total": "Total",
        "po_empty_msg": "No hay órdenes de compra pendientes — todas fueron procesadas por HITL.",
        "col_order_date": "Fecha Orden",
        "col_ingredient": "Ingrediente",
        "col_unit": "Unidad",
        "col_req": "Requerido",
        "col_safety": "Seguridad",
        "col_buy": "Comprar",
        "col_est_cost": "Costo Est. (COP)",
        "col_status": "Estado",
        "status_pending": "Pendiente",
        "status_approved": "Aprobada",
        "status_rejected": "Rechazada",
        "status_PASS": "APROBADO",
        "status_FAIL": "FALLIDO",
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
        "kpi_po_pending_word": "Pending POs",
        "kpi_po_rev_share": "of revenue",
        "kpi_cash_label": "W12 Ending Cash (Base)",
        "kpi_cash_downside": "Downside",
        "kpi_gov_label": "Governance Lock",
        "kpi_gov_draft": "Latest draft",
        "chart_fcst_title": "7-Day Probabilistic Demand Forecast (P10 / P50 / P90)",
        "chart_fcst_delta": "Historical rainy (≥5mm) vs dry (<1mm) delta:",
        "chart_po_title": "7-Day Planned PO Spend by Ingredient (COP)",
        "chart_cf_title": "12-Week Cumulative Cashflow by Scenario (COP)",
        "chart_unit_title": "SKU Unit Economics (List Price vs COGS/cup)",
        "legend_upside": "Upside",
        "legend_base": "Base",
        "legend_downside": "Downside",
        "cf_open_prefix": "Open",
        "po_table_title": "Pending Purchase Orders",
        "po_table_total": "Total",
        "po_empty_msg": "No pending purchase orders — all POs have been processed via HITL.",
        "col_order_date": "Order Date",
        "col_ingredient": "Ingredient",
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


def _latest_pass_run(conn: duckdb.DuckDBPyConnection, prefix: str) -> tuple[str, float | None]:
    row = conn.execute(
        """
        SELECT run_id, CAST(mape_score AS DOUBLE)
        FROM silver.pipeline_runs
        WHERE run_id LIKE ? AND status = 'PASS'
        ORDER BY finished_at DESC LIMIT 1
        """,
        [f"{prefix}-%"],
    ).fetchone()
    if row is None:
        raise ValueError(f"Missing successful {prefix}-* run in silver.pipeline_runs")
    return str(row[0]), (float(row[1]) if row[1] is not None else None)


def _load_dashboard_data(duckdb_path: Path, audit_db_path: Path) -> dict[str, Any]:
    chain = verify_audit_chain(audit_db_path)
    if not chain["valid"]:
        raise ValueError(f"Refusing to build dashboard: tampered audit chain: {chain['errors']}")

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        fcst_id, mape_score = _latest_pass_run(dconn, "fcst")
        inv_id, _ = _latest_pass_run(dconn, "inv")
        cf_id, _ = _latest_pass_run(dconn, "cf")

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

        po_count_total = int(
            dconn.execute(
                "SELECT COUNT(*) FROM silver.fct_planned_po WHERE run_id = ?", [inv_id]
            ).fetchone()[0]
        )
        if po_count_total == 0:
            raise ValueError(f"No rows in silver.fct_planned_po for {inv_id}")

        pending_cnt, pending_spend, po_sha = compute_pending_po_payload_sha256(dconn, inv_id)
        pending_rows = dconn.execute(
            """
            SELECT order_date, ingredient_id, ingredient_name, unit,
                   CAST(required_kg AS DOUBLE), CAST(safety_stock_kg AS DOUBLE),
                   CAST(suggested_buy_kg AS DOUBLE), CAST(estimated_cost AS DOUBLE),
                   approval_status
            FROM gold.v_pending_purchase_orders
            WHERE run_id = ?
            ORDER BY order_date ASC, ingredient_name ASC
            """,
            [inv_id],
        ).fetchall()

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
            SELECT scenario, week_start, CAST(opening_cash AS DOUBLE), CAST(ending_cash AS DOUBLE)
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
        "po_sha": po_sha,
        "pending_rows": pending_rows,
        "ing_spend": ing_spend,
        "cf_rows": cf_rows,
        "unit_econ": unit_econ,
        "chain": chain,
        "audit_rows": audit_rows,
        "hitl_count": hitl_count,
        "latest_draft_id": latest_draft_id,
        "memo_excerpt": memo_excerpt,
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
    labels = "".join(
        f'<circle cx="{px(i):.1f}" cy="{py(float(r[2])):.1f}" r="4" fill="#0f766e"/>'
        f'<text x="{px(i):.1f}" y="{py(float(r[2])) - 10:.1f}" text-anchor="middle" '
        f'font-size="11" fill="#0f172a">{float(r[2]):.1f}</text>'
        f'<text x="{px(i):.1f}" y="{h - 14}" text-anchor="middle" font-size="10" '
        f'fill="#475569">{_esc(str(r[0])[5:])}</text>'
        for i, r in enumerate(fcst_daily)
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="7-Day Probabilistic Demand Forecast">'
        f'<text x="{ml}" y="18" font-size="12" font-weight="600" fill="#0f172a">'
        f'<tspan data-i18n="chart_fcst_delta">{_esc(_t(lang, "chart_fcst_delta"))}</tspan>'
        f" -{rain_drop_pct:.2f}%</text>"
        f'<line x1="{ml}" y1="{mt + ph}" x2="{w - mr}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f'<polygon points="{" ".join(upper + lower)}" fill="#99f6e4" fill-opacity="0.55"/>'
        f'<polyline points="{p50_pts}" fill="none" stroke="#0f766e" stroke-width="2.5"/>'
        f"{labels}</svg>"
    )


def _svg_po_spend_chart(ing_spend: list[tuple], lang: str) -> str:
    w, h, ml, mr, mt = 680, 290, 155, 110, 18
    row_h = (h - mt - 12) / max(1, len(ing_spend))
    max_val = max(float(r[4]) for r in ing_spend) or 1.0
    bw_max = w - ml - mr
    bars = []
    for i, r in enumerate(ing_spend):
        y = mt + i * row_h + 4
        bh = max(12.0, row_h - 9)
        val = float(r[4])
        bw = bw_max * val / max_val
        attr, lbl = _entity_svg_text(lang, "ing", str(r[0]), str(r[1]))
        bars.append(
            f'<text x="{ml - 8}" y="{y + bh * 0.72:.1f}" text-anchor="end" '
            f'font-size="11" fill="#1e293b"{attr}>{lbl}</text>'
            f'<rect x="{ml}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb"/>'
            f'<text x="{ml + bw + 6:.1f}" y="{y + bh * 0.72:.1f}" font-size="10" fill="#334155">'
            f"COP {val:,.0f} ({r[2]}d / {r[3]}c)</text>"
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="Planned PO Spend by Ingredient">{"".join(bars)}</svg>'
    )


def _svg_cashflow_chart(cf_rows: list[tuple], lang: str) -> str:
    w, h, ml, mr, mt, mb = 680, 260, 78, 24, 30, 42
    pw, ph = w - ml - mr, h - mt - mb
    by_sc: dict[str, list[tuple]] = {}
    for r in cf_rows:
        by_sc.setdefault(str(r[0]), []).append(r)
    weeks = sorted({r[1] for r in cf_rows})
    all_vals = [float(r[3]) for r in cf_rows] + [float(cf_rows[0][2]), 0.0]
    y_min, y_max = min(all_vals) * 1.05, max(all_vals) * 1.08
    span = max(1.0, y_max - y_min)

    def px(i: int) -> float:
        return ml + (pw * i / max(1, len(weeks) - 1))

    def py(v: float) -> float:
        return mt + ph - (ph * (v - y_min) / span)

    colors = {"upside": "#16a34a", "base": "#0f766e", "downside": "#dc2626"}
    lines = []
    for idx, sc in enumerate(("upside", "base", "downside")):
        if sc not in by_sc:
            continue
        pts = " ".join(f"{px(i):.1f},{py(float(r[3])):.1f}" for i, r in enumerate(by_sc[sc]))
        col = colors[sc]
        lkey = f"legend_{sc}"
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        lx = ml + idx * 115
        lines.append(
            f'<rect x="{lx}" y="8" width="12" height="4" fill="{col}"/>'
            f'<text x="{lx + 16}" y="14" font-size="11" fill="#0f172a" '
            f'data-i18n="{lkey}">{_esc(_t(lang, lkey))}</text>'
        )
    y0 = py(0.0)
    open_y = py(float(cf_rows[0][2]))
    xlabels = "".join(
        f'<text x="{px(i):.1f}" y="{h - 14}" text-anchor="middle" font-size="10" fill="#475569">'
        f"S/W{i + 1}</text>"
        for i in range(len(weeks))
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="12-Week Cashflow Scenarios">'
        f'<line x1="{ml}" y1="{y0:.1f}" x2="{w - mr}" y2="{y0:.1f}" '
        'stroke="#64748b" stroke-dasharray="4 4"/>'
        f'<line x1="{ml}" y1="{open_y:.1f}" x2="{w - mr}" y2="{open_y:.1f}" '
        'stroke="#94a3b8" stroke-dasharray="2 4"/>'
        f'<text x="{ml - 6}" y="{open_y + 4:.1f}" text-anchor="end" font-size="9" fill="#475569">'
        f'<tspan data-i18n="cf_open_prefix">{_esc(_t(lang, "cf_open_prefix"))}</tspan> '
        f"{float(cf_rows[0][2]) / 1e6:.1f}M</text>"
        f'<text x="{ml - 6}" y="{mt + 8:.1f}" text-anchor="end" font-size="9" '
        f'fill="#475569">{y_max / 1e6:.1f}M</text>'
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#cbd5e1"/>'
        f"{''.join(lines)}{xlabels}</svg>"
    )


def _svg_unit_econ_chart(unit_econ: list[tuple], lang: str) -> str:
    w, h, ml, mr, mt = 680, 220, 185, 110, 16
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
        attr, lbl = _entity_svg_text(lang, "sku", str(r[0]), str(r[1]))
        bars.append(
            f'<text x="{ml - 8}" y="{y + bh * 0.72:.1f}" text-anchor="end" '
            f'font-size="11" fill="#1e293b"{attr}>{lbl}</text>'
            f'<rect x="{ml}" y="{y:.1f}" width="{pw:.1f}" height="{bh:.1f}" rx="3" fill="#0f766e"/>'
            f'<rect x="{ml}" y="{y:.1f}" width="{cw:.1f}" height="{bh:.1f}" rx="3" fill="#f59e0b"/>'
            f'<text x="{ml + pw + 6:.1f}" y="{y + bh * 0.72:.1f}" font-size="10" fill="#334155">'
            f"COP {price:,.0f} ({gm_pct:.1f}% GM)</text>"
        )
    return (
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        f'aria-label="SKU Unit Economics">{"".join(bars)}</svg>'
    )


def build_dashboard(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    audit_db_path: Path | str = DEFAULT_AUDIT_DB_PATH,
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
    default_lang: str = "es",
) -> dict[str, Any]:
    """Generate offline, self-contained bilingual (ES/EN) HTML executive BI dashboard."""
    if default_lang not in SUPPORTED_LANGS:
        raise ValueError(
            f"Unsupported default_lang {default_lang!r}; expected one of {SUPPORTED_LANGS}"
        )

    lang = default_lang
    d_path = Path(duckdb_path)
    a_path = Path(audit_db_path)
    out_path = Path(output_path)

    data = _load_dashboard_data(d_path, a_path)
    endings = {str(r[0]): float(r[3]) for r in data["cf_rows"]}
    po_pct = (
        (data["pending_spend"] / data["total_p50_rev"] * 100.0)
        if data["total_p50_rev"] > 0
        else 0.0
    )

    svg1 = _svg_forecast_chart(data["fcst_daily"], data["rain_drop_pct"], lang)
    svg2 = _svg_po_spend_chart(data["ing_spend"], lang)
    svg3 = _svg_cashflow_chart(data["cf_rows"], lang)
    svg4 = _svg_unit_econ_chart(data["unit_econ"], lang)

    if data["pending_rows"]:
        po_trs = "".join(
            f"<tr><td>{_esc(r[0])}</td>"
            f"<td>{_entity_span(lang, 'ing', str(r[1]), str(r[2]))}</td>"
            f"<td>{_esc(r[3])}</td>"
            f"<td class='num'>{r[4]:.3f}</td><td class='num'>{r[5]:.3f}</td>"
            f"<td class='num'>{r[6]:.3f}</td><td class='num'>{r[7]:,.2f}</td>"
            f"<td>{_entity_span(lang, 'status', str(r[8]), str(r[8]))}</td></tr>"
            for r in data["pending_rows"]
        )
    else:
        po_trs = (
            f'<tr><td colspan="8" data-i18n="po_empty_msg">'
            f"{_esc(_t(lang, 'po_empty_msg'))}</td></tr>"
        )

    audit_trs = "".join(
        f"<tr><td><code>{_esc(r[0])}</code></td><td>{_esc(r[1])}</td><td>{_esc(r[2])}</td>"
        f"<td>{_entity_span(lang, 'status', str(r[3]), str(r[3]))}</td>"
        f"<td class='num'>{_esc(r[4])}</td><td><code>{_esc(r[5])}</code></td></tr>"
        for r in data["audit_rows"]
    )
    memo_block = (
        _esc(data["memo_excerpt"])
        if data["memo_excerpt"]
        else f'<span data-i18n="memo_empty">{_esc(_t(lang, "memo_empty"))}</span>'
    )
    i18n_json = json.dumps(DASHBOARD_I18N, ensure_ascii=True).replace("</", "<\\/")

    doc = f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{_esc(_t(lang, "page_title"))}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
  header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; flex-wrap: wrap; gap: 10px; }}
  .hdr-actions {{ display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }}
  h1 {{ margin: 0; font-size: 20px; }}
  .badge {{ background: #dcfce7; color: #166534; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .lang-btn {{ background: #0f172a; color: #f8fafc; border: 1px solid #0f172a; padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .lang-btn:hover {{ background: #1e293b; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
  .label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.04em; }}
  .val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  .sub {{ font-size: 11px; color: #475569; margin-top: 2px; }}
  .note {{ font-size: 11px; color: #475569; background: #f1f5f9; padding: 6px 8px; border-radius: 4px; margin-bottom: 8px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 14px; margin-bottom: 14px; }}
  h2 {{ margin: 0 0 8px 0; font-size: 14px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 6px 8px; text-align: left; }}
  th {{ background: #f1f5f9; font-size: 11px; color: #334155; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  pre {{ white-space: pre-wrap; background: #f8fafc; border: 1px solid #e2e8f0; padding: 10px; border-radius: 6px; font-size: 11px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1 data-i18n="header_title">{_esc(_t(lang, "header_title"))}</h1>
      <div class="sub"><span data-i18n="header_runs">{_esc(_t(lang, "header_runs"))}</span>: {_esc(data['fcst_id'])} | {_esc(data['inv_id'])} | {_esc(data['cf_id'])}</div>
    </div>
    <div class="hdr-actions">
      <span class="badge"><span data-i18n="badge_chain">{_esc(_t(lang, "badge_chain"))}</span> ({data['chain']['row_count']} <span data-i18n="badge_rows">{_esc(_t(lang, "badge_rows"))}</span>) &bull; <span data-i18n="badge_hitl">{_esc(_t(lang, "badge_hitl"))}</span>: {data['hitl_count']}</span>
      <button id="lang-toggle" class="lang-btn" type="button" data-current-lang="{lang}" aria-label="Cambiar idioma / Switch language">{_esc(_t(lang, "toggle_btn"))}</button>
    </div>
  </header>

  <section class="kpis">
    <div class="card"><div class="label" data-i18n="kpi_demand_label">{_esc(_t(lang, "kpi_demand_label"))}</div><div class="val">{data['total_p50_cups']:,.2f} <span data-i18n="kpi_demand_unit">{_esc(_t(lang, "kpi_demand_unit"))}</span></div><div class="sub"><span data-i18n="kpi_model">{_esc(_t(lang, "kpi_model"))}</span>: {_esc(data['model_name'])} (MAPE {data['mape_pct']:.2f}%)</div></div>
    <div class="card"><div class="label" data-i18n="kpi_revenue_label">{_esc(_t(lang, "kpi_revenue_label"))}</div><div class="val">{_fmt_cop(data['total_p50_rev'])}</div><div class="sub" data-i18n="kpi_revenue_sub">{_esc(_t(lang, "kpi_revenue_sub"))}</div></div>
    <div class="card"><div class="label" data-i18n="kpi_po_label">{_esc(_t(lang, "kpi_po_label"))}</div><div class="val">{_fmt_cop(data['pending_spend'])}</div><div class="sub">{data['pending_po_count']} <span data-i18n="kpi_po_pending_word">{_esc(_t(lang, "kpi_po_pending_word"))}</span> ({po_pct:.2f}% <span data-i18n="kpi_po_rev_share">{_esc(_t(lang, "kpi_po_rev_share"))}</span>)</div></div>
    <div class="card"><div class="label" data-i18n="kpi_cash_label">{_esc(_t(lang, "kpi_cash_label"))}</div><div class="val">{_fmt_cop(endings.get('base', 0.0))}</div><div class="sub"><span data-i18n="kpi_cash_downside">{_esc(_t(lang, "kpi_cash_downside"))}</span>: {_fmt_cop(endings.get('downside', 0.0))}</div></div>
    <div class="card"><div class="label" data-i18n="kpi_gov_label">{_esc(_t(lang, "kpi_gov_label"))}</div><div class="val"><code>{_esc(data['po_sha'][:12])}</code></div><div class="sub"><span data-i18n="kpi_gov_draft">{_esc(_t(lang, "kpi_gov_draft"))}</span>: {_esc(data['latest_draft_id'])}</div></div>
  </section>

  <section class="grid">
    <div class="card"><h2 data-i18n="chart_fcst_title">{_esc(_t(lang, "chart_fcst_title"))}</h2>{svg1}</div>
    <div class="card"><h2 data-i18n="chart_po_title">{_esc(_t(lang, "chart_po_title"))}</h2>{svg2}</div>
    <div class="card"><h2 data-i18n="chart_cf_title">{_esc(_t(lang, "chart_cf_title"))}</h2>{svg3}</div>
    <div class="card"><h2 data-i18n="chart_unit_title">{_esc(_t(lang, "chart_unit_title"))}</h2>{svg4}</div>
  </section>

  <section class="card" style="margin-bottom:14px;">
    <h2><span data-i18n="po_table_title">{_esc(_t(lang, "po_table_title"))}</span> ({data['pending_po_count']} <span data-i18n="badge_rows">{_esc(_t(lang, "badge_rows"))}</span> &bull; <span data-i18n="po_table_total">{_esc(_t(lang, "po_table_total"))}</span> {_fmt_cop(data['pending_spend'])})</h2>
    <table>
      <thead><tr><th data-i18n="col_order_date">{_esc(_t(lang, "col_order_date"))}</th><th data-i18n="col_ingredient">{_esc(_t(lang, "col_ingredient"))}</th><th data-i18n="col_unit">{_esc(_t(lang, "col_unit"))}</th><th class="num" data-i18n="col_req">{_esc(_t(lang, "col_req"))}</th><th class="num" data-i18n="col_safety">{_esc(_t(lang, "col_safety"))}</th><th class="num" data-i18n="col_buy">{_esc(_t(lang, "col_buy"))}</th><th class="num" data-i18n="col_est_cost">{_esc(_t(lang, "col_est_cost"))}</th><th data-i18n="col_status">{_esc(_t(lang, "col_status"))}</th></tr></thead>
      <tbody>{po_trs}</tbody>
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
    <div class="card">
      <h2><span data-i18n="memo_title">{_esc(_t(lang, "memo_title"))}</span> ({_esc(data['latest_draft_id'])})</h2>
      <div class="note" data-i18n="memo_disclaimer">{_esc(_t(lang, "memo_disclaimer"))}</div>
      <pre>{memo_block}</pre>
    </div>
  </section>
</div>
<script>
(function () {{
  var I18N = {i18n_json};
  var STORAGE_KEY = "juice_stand_dashboard_lang";
  var btn = document.getElementById("lang-toggle");
  function applyLang(lang) {{
    var dict = I18N[lang];
    if (!dict) {{ return; }}
    document.documentElement.lang = lang;
    document.title = dict.page_title;
    if (btn) {{
      btn.setAttribute("data-current-lang", lang);
      btn.textContent = dict.toggle_btn;
    }}
    var nodes = document.querySelectorAll("[data-i18n]");
    for (var i = 0; i < nodes.length; i++) {{
      var key = nodes[i].getAttribute("data-i18n");
      if (Object.prototype.hasOwnProperty.call(dict, key)) {{
        nodes[i].textContent = dict[key];
      }}
    }}
    try {{ window.localStorage.setItem(STORAGE_KEY, lang); }} catch (_) {{}}
  }}
  var initial = "{lang}";
  try {{
    var saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved && I18N[saved]) {{ initial = saved; }}
  }} catch (_) {{}}
  applyLang(initial);
  if (btn) {{
    btn.addEventListener("click", function () {{
      var current = btn.getAttribute("data-current-lang") || "{lang}";
      applyLang(current === "es" ? "en" : "es");
    }});
  }}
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build offline bilingual (ES/EN) SVG/HTML executive BI dashboard."
    )
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--audit-db-path", type=Path, default=DEFAULT_AUDIT_DB_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--default-lang", type=str, choices=SUPPORTED_LANGS, default="es"
    )
    args = parser.parse_args()

    res = build_dashboard(
        duckdb_path=args.duckdb_path,
        audit_db_path=args.audit_db_path,
        output_path=args.output_path,
        default_lang=args.default_lang,
    )
    print(
        f"Built Dashboard: {res['output_path']} | bytes={res['bytes_written']} | "
        f"svg_count={res['svg_count']} | pending_pos={res['pending_po_count']} | "
        f"audit_valid={res['audit_valid']} | default_lang={args.default_lang}"
    )


if __name__ == "__main__":
    main()
