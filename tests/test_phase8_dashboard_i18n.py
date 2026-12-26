"""Phase 8 bilingual (ES/EN) offline executive dashboard contract & XSS tests."""

from __future__ import annotations

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
        "duckdb_path": tmp_path / "i18n.duckdb",
        "audit_db_path": tmp_path / "audit.sqlite",
        "weather_cache_path": tmp_path / "weather.json",
        "forecast_cache_path": tmp_path / "forecast_weather.json",
        "pos_csv_path": tmp_path / "pos.csv",
        "memo_dir": tmp_path / "memos",
        "dashboard_path": tmp_path / "dashboard.html",
    }


def test_i18n_catalog_parity_and_rendered_keys_complete(tmp_path: Path) -> None:
    """ADV-1: Exact ES/EN key parity, non-empty strings, and all rendered keys covered."""
    assert set(DASHBOARD_I18N.keys()) == {"es", "en"}
    es_keys = set(DASHBOARD_I18N["es"].keys())
    en_keys = set(DASHBOARD_I18N["en"].keys())
    assert es_keys == en_keys

    for lang in ("es", "en"):
        empty = [k for k, v in DASHBOARD_I18N[lang].items() if not isinstance(v, str) or not v.strip()]
        assert empty == [], f"Empty translations in {lang}: {empty}"

    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    html_text = paths["dashboard_path"].read_text(encoding="utf-8")
    used_keys = set(re.findall(r'data-i18n="([^"]+)"', html_text))
    assert len(used_keys) >= 25
    assert used_keys - es_keys == set()
    assert used_keys - en_keys == set()


def test_dashboard_defaults_to_spanish_and_supports_safe_offline_toggle(tmp_path: Path) -> None:
    """ADV-2: Defaults to ES, includes safe textContent-only toggle, supports EN, rejects FR."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    html_es = paths["dashboard_path"].read_text(encoding="utf-8")
    assert '<html lang="es">' in html_es
    assert 'id="lang-toggle"' in html_es
    assert "Tablero Ejecutivo BI" in html_es
    assert "Executive BI Dashboard" in html_es
    assert html_es.count("<svg ") >= 4
    assert not re.search(r"<(script|link|img)[^>]+https?://", html_es, flags=re.IGNORECASE)
    assert "textContent" in html_es
    assert "innerHTML" not in html_es

    en_out = tmp_path / "dashboard_en.html"
    build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=en_out,
        default_lang="en",
    )
    html_en = en_out.read_text(encoding="utf-8")
    assert '<html lang="en">' in html_en

    with pytest.raises(ValueError, match="Unsupported default_lang"):
        build_dashboard(
            duckdb_path=paths["duckdb_path"],
            audit_db_path=paths["audit_db_path"],
            output_path=tmp_path / "bad.html",
            default_lang="fr",
        )


def test_i18n_dashboard_preserves_xss_escaping_and_script_safety(tmp_path: Path) -> None:
    """ADV-3: Memo XSS payloads are escaped and cannot break out of the inline script tag."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    res = run_all(**paths, offline=True, mock_llm=True)

    memo_file = Path(res["artifacts"]["memo_agent"]["memo_path"])
    memo_file.write_text(
        memo_file.read_text(encoding="utf-8") + '\n</script><script>alert("xss")</script>\n',
        encoding="utf-8",
    )
    dash_res = build_dashboard(
        duckdb_path=paths["duckdb_path"],
        audit_db_path=paths["audit_db_path"],
        output_path=paths["dashboard_path"],
    )
    html_text = paths["dashboard_path"].read_text(encoding="utf-8")

    assert dash_res["svg_count"] >= 4
    assert "<script>alert(" not in html_text
    assert "&lt;/script&gt;&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_text
    assert html_text.count("<script>") == 1
    assert html_text.count("</script>") == 1
