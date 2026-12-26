"""Phase 11 interactive offline executive BI dashboard contract & XSS tests."""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.hitl_cli import apply_hitl_decision
from src.pipeline.build_dashboard import DASHBOARD_I18N, build_dashboard
from src.run_all import run_all


def _write_weather_fixture(cache_path: Path, n_days: int = 150) -> None:
    end_date = date.today() - timedelta(days=5)
    start_date = end_date - timedelta(days=n_days - 1)
    rng = np.random.default_rng(7)
    dates = [(start_date + timedelta(days=i)).isoformat() for i in range(n_days)]
    temp_max = [
        round(float(19.0 + 3.0 * np.sin(i / 6.0) + rng.normal(0.0, 1.2)), 2)
        for i in range(n_days)
    ]
    temp_min = [round(t - float(rng.uniform(7.5, 10.5)), 2) for t in temp_max]
    precip = [
        round(
            float(
                rng.choice(
                    [0.0, 0.2, 0.8, 2.5, 6.5, 11.0],
                    p=[0.3, 0.15, 0.1, 0.15, 0.18, 0.12],
                )
            ),
            2,
        )
        for _ in range(n_days)
    ]
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(
            {
                "daily": {
                    "time": dates,
                    "temperature_2m_max": temp_max,
                    "temperature_2m_min": temp_min,
                    "precipitation_sum": precip,
                }
            }
        ),
        encoding="utf-8",
    )


def _tmp_paths(tmp_path: Path) -> dict[str, Path]:
    return {
        "duckdb_path": tmp_path / "p11.duckdb",
        "audit_db_path": tmp_path / "audit.sqlite",
        "weather_cache_path": tmp_path / "weather.json",
        "forecast_cache_path": tmp_path / "forecast_weather.json",
        "pos_csv_path": tmp_path / "pos.csv",
        "memo_dir": tmp_path / "memos",
        "dashboard_path": tmp_path / "dashboard.html",
    }


def _extract_embedded_data(html_text: str) -> dict:
    match = re.search(r"const DASHBOARD_DATA = (\{.*?\});\n", html_text)
    assert match is not None, "Embedded DASHBOARD_DATA JSON not found"
    raw = match.group(1).replace("<\\/", "</")
    return json.loads(raw)


def _replay_whatif_w12(wp: dict, d_mult: float, w_mult: float, o_mult: float) -> float:
    prev = round(float(wp["opening_cash"]), 2)
    for i in range(len(wp["week_starts"])):
        infl = round((wp["week1_revenue"] if i == 0 else wp["trailing_weekly_revenue"]) * d_mult, 2)
        d_cogs = (
            wp["week1_demand_cogs"]
            if i == 0
            else wp["trailing_weekly_revenue"] * wp["demand_cogs_ratio"]
        )
        w_cogs = (
            wp["week1_waste_cogs"]
            if i == 0
            else wp["trailing_weekly_revenue"] * wp["waste_cogs_ratio"]
        )
        cogs = round(d_cogs * d_mult + w_cogs * w_mult, 2)
        opex = round(wp["base_weekly_opex"] * o_mult, 2)
        prev = round(prev + round(infl - cogs - opex, 2), 2)
    return prev


def test_interactive_dashboard_has_five_svgs_fefo_controls_and_print_css(tmp_path: Path) -> None:
    """ADV-1: All 5 SVGs, interactive controls, tooltip attrs, and @media print exist."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    dash_res = build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=paths["dashboard_path"],
        benchmark_dir=tmp_path / "empty_bench",
    )
    html_text = paths["dashboard_path"].read_text(encoding="utf-8")

    assert dash_res["svg_count"] == 5
    assert html_text.count("<svg ") == 5
    for req_id in (
        "chart-forecast",
        "chart-po",
        "chart-cashflow",
        "chart-unit-econ",
        "chart-fefo",
        "sku-filter",
        "svg-tooltip",
        "whatif-panel",
        "whatif-demand",
        "whatif-waste",
        "whatif-opex",
        "whatif-reset",
        "po-filter-date",
        "po-filter-perish",
        "po-filter-status",
        "po-export-csv",
    ):
        assert f'id="{req_id}"' in html_text, f"Missing required element id={req_id!r}"

    assert "@media print" in html_text
    assert "data-tip-es=" in html_text
    assert "data-tip-en=" in html_text


def test_strict_single_script_zero_innerhtml_and_full_i18n_parity(tmp_path: Path) -> None:
    """ADV-2: Single <script>, zero innerHTML, zero external tags, full ES/EN key parity."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    html_text = paths["dashboard_path"].read_text(encoding="utf-8")
    assert html_text.count("<script>") == 1
    assert html_text.count("</script>") == 1
    assert "innerHTML" not in html_text
    assert not re.search(r"<(script|link|img)[^>]+https?://", html_text, flags=re.IGNORECASE)

    es_keys = set(DASHBOARD_I18N["es"].keys())
    en_keys = set(DASHBOARD_I18N["en"].keys())
    assert es_keys == en_keys
    used_keys = set(re.findall(r'data-i18n="([^"]+)"', html_text))
    assert used_keys - es_keys == set()
    assert used_keys - en_keys == set()


def test_embedded_data_reconciles_skus_pos_fefo_and_whatif_v2_math(tmp_path: Path) -> None:
    """ADV-3: Embedded JSON reconciles 6 SKUs, 24 POs, FEFO savings, and Cashflow v2 math."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    html_text = paths["dashboard_path"].read_text(encoding="utf-8")
    embedded = _extract_embedded_data(html_text)

    fcst = embedded["forecast_series"]
    assert "ALL" in fcst
    assert len(fcst) == 7  # ALL + 6 SKUs
    assert all(len(series) == 7 for series in fcst.values())

    po_rows = embedded["po_rows"]
    assert len(po_rows) == 24
    assert all(r["delivery_date"] >= r["order_date"] and r["shelf_life_days"] >= 2 for r in po_rows)

    fefo = embedded["fefo"]
    assert (
        fefo["newsvendor"]["mc_total_mismatch_cost_cop"]
        < fefo["naive_p50"]["mc_total_mismatch_cost_cop"]
    )
    assert fefo["net_economic_savings_cop"] > 0

    with duckdb.connect(str(paths["duckdb_path"]), read_only=True) as dconn:
        w12_db = dict(
            dconn.execute(
                """
                SELECT scenario, CAST(ending_cash AS DOUBLE)
                FROM silver.fct_cashflow_weekly
                WHERE week_start = (SELECT MAX(week_start) FROM silver.fct_cashflow_weekly)
                """
            ).fetchall()
        )
    wp = embedded["whatif_params"]
    assert _replay_whatif_w12(wp, 1.0, 1.0, 1.0) == pytest.approx(w12_db["base"], abs=0.05)
    assert _replay_whatif_w12(wp, 1.15, 0.85, 1.0) == pytest.approx(w12_db["upside"], abs=0.10)


def test_interactive_dashboard_handles_approved_pos_optional_benchmark_and_xss(
    tmp_path: Path,
) -> None:
    """ADV-4: Handles approved POs, missing benchmark dir, and XSS in benchmark JSON safely."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    res = run_all(**paths, offline=True, mock_llm=True)
    draft_id = res["artifacts"]["memo_agent"]["draft_id"]

    apply_hitl_decision(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        draft_id=draft_id,
        decision="approve",
        reviewer="reyfen",
    )

    # (a) Empty benchmark_dir degrades gracefully
    empty_bench = tmp_path / "no_bench"
    empty_bench.mkdir()
    out_a = tmp_path / "dash_a.html"
    res_a = build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=out_a,
        benchmark_dir=empty_bench,
    )
    assert res_a["pending_po_count"] == 0
    assert res_a["po_batch_count"] == 24
    emb_a = _extract_embedded_data(out_a.read_text(encoding="utf-8"))
    assert emb_a["benchmark"] is None

    # (b) Benchmark JSON with XSS breakout attempt is escaped cleanly
    xss_bench = tmp_path / "xss_bench"
    xss_bench.mkdir()
    bad_model = "qwen</script><script>alert(1)</script>"
    (xss_bench / "model_benchmark_2026-12-20.json").write_text(
        json.dumps(
            {
                "prompt_version": "v2.0",
                "recommended_model": bad_model,
                "results": [
                    {
                        "model": bad_model,
                        "status": "PASS",
                        "latency_ms": 1234,
                        "scores": {"total_score": 100},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    out_b = tmp_path / "dash_b.html"
    build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=out_b,
        benchmark_dir=xss_bench,
    )
    html_b = out_b.read_text(encoding="utf-8")
    assert html_b.count("<script>") == 1
    assert html_b.count("</script>") == 1
    assert "<script>alert(1)" not in html_b
    assert "&lt;/script&gt;&lt;script&gt;alert(1)&lt;/script&gt;" in html_b


def test_approved_batch_displays_real_po_hash_not_empty_array_hash(tmp_path: Path) -> None:
    """ADV-5: Approved batch shows real locked PO SHA-256 and batch spend, never empty-array hash."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_res = run_all(**paths, offline=True, mock_llm=True)
    draft_id = run_res["artifacts"]["memo_agent"]["draft_id"]
    locked_sha = run_res["artifacts"]["memo_agent"]["po_payload_sha256"]

    apply_hitl_decision(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        draft_id=draft_id,
        decision="approve",
        reviewer="reyfen",
    )

    dash_res = build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=paths["dashboard_path"],
        benchmark_dir=tmp_path / "no_bench",
    )
    html_text = paths["dashboard_path"].read_text(encoding="utf-8")

    assert dash_res["pending_po_count"] == 0
    assert dash_res["po_batch_count"] == 24
    assert "4f53cda18c2b" not in html_text
    assert locked_sha[:12] in html_text
    assert "COP 0.00" not in html_text


def test_visual_polish_memo_wrap_scroll_hide_and_spanish_disambiguation(tmp_path: Path) -> None:
    """ADV-6: Full-width memo wrap, scroll-hide tooltip, and ES VÁLIDO/und disambiguation."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    bench_dir = tmp_path / "bench"
    bench_dir.mkdir()
    (bench_dir / "model_benchmark_2026-12-20.json").write_text(
        json.dumps(
            {
                "prompt_version": "v2.0",
                "recommended_model": "qwen2.5-coder:14b",
                "results": [
                    {
                        "model": "qwen2.5-coder:7b",
                        "status": "PASS",
                        "latency_ms": 9809,
                        "scores": {"total_score": 76},
                    },
                    {
                        "model": "qwen2.5-coder:14b",
                        "status": "PASS",
                        "latency_ms": 50350,
                        "scores": {"total_score": 100},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=paths["dashboard_path"],
        benchmark_dir=bench_dir,
    )
    html_text = paths["dashboard_path"].read_text(encoding="utf-8")

    assert "overflow-wrap: anywhere" in html_text or "overflow-wrap:anywhere" in html_text
    assert "grid-column: 1 / -1" in html_text or "grid-column:1 / -1" in html_text
    assert 'addEventListener("scroll"' in html_text or "addEventListener('scroll'" in html_text
    assert DASHBOARD_I18N["es"]["status_PASS"] == "VÁLIDO"
    assert "VÁLIDO" in html_text
    assert ">und<" in html_text
    assert set(DASHBOARD_I18N["es"].keys()) == set(DASHBOARD_I18N["en"].keys())
    assert html_text.count("<script>") == 1
    assert html_text.count("</script>") == 1
    assert "innerHTML" not in html_text
    assert not re.search(r"<(script|link|img)[^>]+https?://", html_text, flags=re.IGNORECASE)
