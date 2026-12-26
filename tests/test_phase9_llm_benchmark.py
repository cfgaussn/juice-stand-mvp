"""Phase 9 Prompt v2.0 domain guardrails & isolated 7b vs 14b benchmark tests."""

from __future__ import annotations

import json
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

from src.agent.benchmark_models import run_model_benchmark, score_draft_quality
from src.agent.hitl_cli import apply_hitl_decision
from src.agent.memo_agent import (
    PROMPT_VERSION,
    build_grounding_packet,
    build_mock_llm_response,
    build_prompt,
    run_memo_agent,
    verify_audit_chain,
)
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
        "duckdb_path": tmp_path / "p9.duckdb",
        "audit_db_path": tmp_path / "audit.sqlite",
        "weather_cache_path": tmp_path / "weather.json",
        "forecast_cache_path": tmp_path / "forecast_weather.json",
        "pos_csv_path": tmp_path / "pos.csv",
        "memo_dir": tmp_path / "memos",
        "dashboard_path": tmp_path / "dashboard.html",
    }


def test_prompt_v2_includes_perishability_and_moq_rules(tmp_path: Path) -> None:
    """ADV-1: Prompt v2.0 includes 2-day perishables, MOQ rule, and forbids PO reduction."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    packet = build_grounding_packet(paths["duckdb_path"])
    prompt = build_prompt(packet)

    assert PROMPT_VERSION == "v2.0"
    perish = packet["inventory"]["perishable_constraints"]
    assert perish["two_day_perishables"] == ["Blackberry", "Spinach", "Strawberry"]
    assert perish["min_shelf_life_days"] == 2
    assert perish["max_cycles_per_ingredient"] == 4
    assert perish["moq_enforced"] is True
    assert "MOQ" in prompt
    assert "NEVER recommend reducing" in prompt


def test_domain_validator_rejects_naive_po_reduction_and_moq_violation(tmp_path: Path) -> None:
    """ADV-2: Domain anti-patterns raise ValueError, chain FAIL audit rows, write no memo."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)

    packet = build_grounding_packet(paths["duckdb_path"])
    valid_obj = json.loads(build_mock_llm_response(packet))
    adv_memo_dir = tmp_path / "adv_memos"

    bad_actions = [
        ["Reduce pending POs to cut complexity"],
        ["Order below MOQ for Spinach to save cash"],
        ["Consolidate 2-day perishable strawberry orders into a single weekly delivery"],
    ]

    for actions in bad_actions:
        tampered = json.loads(json.dumps(valid_obj))
        tampered["recommended_actions"] = actions
        with pytest.raises(ValueError, match="Domain guardrail violations"):
            run_memo_agent(
                duckdb_path=paths["duckdb_path"],
                audit_db_path=paths["audit_db_path"],
                memo_dir=adv_memo_dir,
                llm_callable=lambda _p, payload=tampered: json.dumps(payload),
            )

    assert not adv_memo_dir.exists() or list(adv_memo_dir.glob("*.md")) == []
    chain = verify_audit_chain(paths["audit_db_path"])
    assert chain["valid"] is True
    assert chain["row_count"] == 4  # 1 initial PASS + 3 chained FAIL rows

    with sqlite3.connect(str(paths["audit_db_path"])) as sconn:
        fail_cnt = sconn.execute(
            "SELECT COUNT(*) FROM ollama_draft_audit WHERE validation_status = 'FAIL'"
        ).fetchone()[0]
    assert fail_cnt == 3


def test_benchmark_scores_domain_aware_draft_above_generic_draft(tmp_path: Path) -> None:
    """ADV-3: Rubric scores domain-aware draft 100 and generic violating draft < 50."""
    paths = _tmp_paths(tmp_path)
    _write_weather_fixture(paths["weather_cache_path"])
    run_all(**paths, offline=True, mock_llm=True)
    packet = build_grounding_packet(paths["duckdb_path"])

    good_draft = json.loads(build_mock_llm_response(packet))
    good_score = score_draft_quality(good_draft, packet, numeric_pass=True, domain_pass=True)
    assert good_score["total_score"] == 100
    assert (
        good_score["numeric_grounding_pts"]
        + good_score["domain_guardrail_pts"]
        + good_score["entity_specificity_pts"]
        + good_score["operational_depth_pts"]
        == good_score["total_score"]
    )

    generic_draft = {
        "top_risks": ["High pending PO count", "Downside cash flow risk"],
        "recommended_actions": ["Reduce pending POs", "Monitor cash flow closely"],
    }
    generic_score = score_draft_quality(
        generic_draft, packet, numeric_pass=True, domain_pass=False
    )
    assert generic_score["total_score"] < 50
    assert (
        generic_score["numeric_grounding_pts"]
        + generic_score["domain_guardrail_pts"]
        + generic_score["entity_specificity_pts"]
        + generic_score["operational_depth_pts"]
        == generic_score["total_score"]
    )


def test_benchmark_runner_is_isolated_and_does_not_mutate_source_db(tmp_path: Path) -> None:
    """ADV-4: Benchmark clones approved source DB, passes both models, leaves prod DB untouched."""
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

    with sqlite3.connect(str(paths["audit_db_path"])) as sconn:
        before_audit_cnt = sconn.execute("SELECT COUNT(*) FROM ollama_draft_audit").fetchone()[0]

    bench_dir = tmp_path / "bench"
    bench = run_model_benchmark(
        duckdb_path=paths["duckdb_path"],
        models=["mock-7b", "mock-14b"],
        trials=1,
        output_dir=bench_dir,
        mock_llm=True,
    )

    assert Path(bench["md_path"]).is_file()
    assert Path(bench["json_path"]).is_file()
    assert len(bench["results"]) == 2
    assert all(r["status"] == "PASS" and r["scores"]["total_score"] == 100 for r in bench["results"])

    with duckdb.connect(str(paths["duckdb_path"]), read_only=True) as dconn:
        approved = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'approved'"
        ).fetchone()[0]
        pending = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
        ).fetchone()[0]
    assert approved == 24
    assert pending == 0

    with sqlite3.connect(str(paths["audit_db_path"])) as sconn:
        hitl_cnt = sconn.execute("SELECT COUNT(*) FROM hitl_decisions").fetchone()[0]
        after_audit_cnt = sconn.execute("SELECT COUNT(*) FROM ollama_draft_audit").fetchone()[0]
    assert hitl_cnt == 1
    assert after_audit_cnt == before_audit_cnt
