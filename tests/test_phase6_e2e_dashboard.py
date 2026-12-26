"""Phase 6 E2E orchestrator & offline SVG/HTML dashboard adversarial tests."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.memo_agent import verify_audit_chain
from src.pipeline.build_dashboard import build_dashboard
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
        "duckdb_path": tmp_path / "e2e.duckdb",
        "audit_db_path": tmp_path / "audit.sqlite",
        "weather_cache_path": tmp_path / "weather.json",
        "forecast_cache_path": tmp_path / "forecast_weather.json",
        "pos_csv_path": tmp_path / "pos.csv",
        "memo_dir": tmp_path / "memos",
        "dashboard_path": tmp_path / "dashboard.html",
    }


def test_dashboard_fails_closed_on_tampered_audit_chain(tmp_path: Path) -> None:
    """ADV-1: Tampered audit chain causes build_dashboard to raise ValueError and write no HTML."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    with sqlite3.connect(str(paths["audit_db_path"])) as sconn:
        sconn.execute("UPDATE ollama_draft_audit SET output_sha256 = ?", ["a" * 64])
        sconn.commit()

    bad_out = tmp_path / "should_not_exist.html"
    with pytest.raises(ValueError, match="tampered audit chain"):
        build_dashboard(
            duckdb_path=paths["duckdb_path"],
            audit_db_path=paths["audit_db_path"],
            output_path=bad_out,
        )
    assert not bad_out.exists()


def test_dashboard_html_is_offline_self_contained_and_escapes_html(tmp_path: Path) -> None:
    """ADV-2: Generated HTML is offline-only, has >=4 SVGs, and escapes injected XSS."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    res = run_all(**paths, offline=True, mock_llm=True)

    # Inject XSS payload into the memo file on disk and rebuild dashboard
    memo_file = Path(res["artifacts"]["memo_agent"]["memo_path"])
    memo_file.write_text(
        memo_file.read_text(encoding="utf-8") + '\n<script>alert("xss")</script>\n',
        encoding="utf-8",
    )
    dash_res = build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=paths["dashboard_path"],
    )

    html_text = paths["dashboard_path"].read_text(encoding="utf-8")
    assert dash_res["svg_count"] >= 4
    assert html_text.count("<svg ") >= 4
    assert not re.search(r"<(script|link|img)[^>]+https?://", html_text, flags=re.IGNORECASE)
    assert "<script>alert(" not in html_text
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text


def test_run_all_e2e_offline_is_idempotent_and_valid(tmp_path: Path) -> None:
    """ADV-3: Two consecutive offline run_all executions pass all 9 stages & keep DB counts."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])

    r1 = run_all(**paths, offline=True, mock_llm=True)
    r2 = run_all(**paths, offline=True, mock_llm=True)

    assert len(r1["stages"]) == 9 and all(s["status"] == "PASS" for s in r1["stages"])
    assert len(r2["stages"]) == 9 and all(s["status"] == "PASS" for s in r2["stages"])
    assert paths["dashboard_path"].is_file()

    with duckdb.connect(str(paths["duckdb_path"]), read_only=True) as dconn:
        assert dconn.execute("SELECT COUNT(*) FROM silver.fct_demand_forecast").fetchone()[0] == 42
        assert (
            dconn.execute(
                "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
            ).fetchone()[0]
            == 24
        )
        assert dconn.execute("SELECT COUNT(*) FROM silver.fct_cashflow_weekly").fetchone()[0] == 36
        assert dconn.execute("SELECT COUNT(*) FROM silver.pipeline_runs").fetchone()[0] == 3

    chain = verify_audit_chain(paths["audit_db_path"])
    assert chain["valid"] is True
    assert chain["row_count"] == 2


def test_run_all_fails_closed_on_missing_weather_cache_offline(tmp_path: Path) -> None:
    """ADV-4: Missing weather cache in offline mode raises and never creates dashboard.html."""
    paths = _tmp_paths(tmp_path)
    with pytest.raises((FileNotFoundError, ValueError, RuntimeError)):
        run_all(**paths, offline=True, mock_llm=True)
    assert not paths["dashboard_path"].exists()
