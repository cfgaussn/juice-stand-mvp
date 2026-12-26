"""Phase 5 grounded Ollama agent, SHA-256 audit chain & HITL adversarial tests."""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock, patch

import duckdb
import numpy as np
import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.hitl_cli import apply_hitl_decision
from src.agent.memo_agent import (
    build_grounding_packet,
    build_mock_llm_response,
    run_memo_agent,
    verify_audit_chain,
)
from src.ingest.load_pos import run_pos_ingestion
from src.ingest.load_weather import run_weather_ingestion
from src.init_db import init_db
from src.pipeline.cashflow_model import run_cashflow_model
from src.pipeline.forecast_demand import run_forecast_pipeline
from src.pipeline.optimize_inventory import run_inventory_optimization


def _bootstrap_full_env(tmp_path: Path, n_days: int = 150) -> tuple[Path, Path, Path]:
    duckdb_path = tmp_path / "agent_test.duckdb"
    audit_path = tmp_path / "agent_audit.sqlite"
    memo_dir = tmp_path / "memos"
    weather_cache = tmp_path / "weather_fixture.json"
    pos_csv = tmp_path / "pos_fixture.csv"

    init_db(duckdb_path=duckdb_path, audit_db_path=audit_path)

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
    weather_cache.write_text(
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
    run_weather_ingestion(
        start_date=start_date,
        end_date=end_date,
        duckdb_path=duckdb_path,
        cache_path=weather_cache,
        offline=True,
    )
    run_pos_ingestion(duckdb_path=duckdb_path, output_csv=pos_csv, seed=42)
    run_forecast_pipeline(duckdb_path=duckdb_path, offline=True)
    run_inventory_optimization(duckdb_path=duckdb_path)
    run_cashflow_model(duckdb_path=duckdb_path)
    return duckdb_path, audit_path, memo_dir


@pytest.fixture(scope="module")
def seeded_template(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base_dir = tmp_path_factory.mktemp("phase5_seed")
    duckdb_path, audit_path, _ = _bootstrap_full_env(base_dir, n_days=150)
    return duckdb_path, audit_path


def _clone_env(seeded_template: tuple[Path, Path], tmp_path: Path) -> tuple[Path, Path, Path]:
    src_duck, src_audit = seeded_template
    dst_duck = tmp_path / "test.duckdb"
    dst_audit = tmp_path / "audit.sqlite"
    memo_dir = tmp_path / "memos"
    dst_duck.write_bytes(src_duck.read_bytes())
    dst_audit.write_bytes(src_audit.read_bytes())
    return dst_duck, dst_audit, memo_dir


def test_reject_hallucinated_number_in_llm_output(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-1: Both tampered key_metrics and invented prose numbers fail closed & chain FAIL."""
    duckdb_path, audit_path, memo_dir = _clone_env(seeded_template, tmp_path)
    packet = build_grounding_packet(duckdb_path)
    valid_obj = json.loads(build_mock_llm_response(packet))

    # Case (a): tampered key_metrics value
    bad_metric_obj = json.loads(json.dumps(valid_obj))
    bad_metric_obj["key_metrics"]["total_planned_po_spend_cop"] += 50000.0
    with pytest.raises(ValueError, match="key_metrics.total_planned_po_spend_cop"):
        run_memo_agent(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            memo_dir=memo_dir,
            llm_callable=lambda _p: json.dumps(bad_metric_obj),
        )

    # Case (b): invented monetary figure in executive_summary prose
    bad_prose_obj = json.loads(json.dumps(valid_obj))
    bad_prose_obj["executive_summary"] = "Total spend is COP 99,999,999 across the week."
    with pytest.raises(ValueError, match="Ungrounded numeric tokens"):
        run_memo_agent(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            memo_dir=memo_dir,
            llm_callable=lambda _p: json.dumps(bad_prose_obj),
        )

    assert not memo_dir.exists() or list(memo_dir.glob("*.md")) == []
    chain = verify_audit_chain(audit_path)
    assert chain["valid"] is True
    assert chain["row_count"] == 2

    with sqlite3.connect(str(audit_path)) as sconn:
        statuses = [
            r[0] for r in sconn.execute("SELECT validation_status FROM ollama_draft_audit").fetchall()
        ]
    assert statuses == ["FAIL", "FAIL"]

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        pending = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
        ).fetchone()[0]
    assert pending == 24


def test_audit_chain_detects_sqlite_tampering(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-2: Raw SQLite UPDATE on row 1 breaks chain verification and blocks HITL."""
    duckdb_path, audit_path, memo_dir = _clone_env(seeded_template, tmp_path)
    res1 = run_memo_agent(duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=True)
    res2 = run_memo_agent(duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=True)

    assert verify_audit_chain(audit_path)["valid"] is True

    with sqlite3.connect(str(audit_path)) as sconn:
        sconn.execute(
            "UPDATE ollama_draft_audit SET output_sha256 = ? WHERE draft_id = ?",
            ["f" * 64, res1["draft_id"]],
        )
        sconn.commit()

    broken = verify_audit_chain(audit_path)
    assert broken["valid"] is False
    assert broken["errors"]

    with pytest.raises(ValueError, match="Audit chain integrity failed"):
        apply_hitl_decision(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            draft_id=res2["draft_id"],
            decision="approve",
            reviewer="reyfen",
        )

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        pending = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
        ).fetchone()[0]
    assert pending == 24


def test_hitl_rejects_failed_draft_or_missing_reviewer(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-3: Approving a FAIL draft or PASS draft with blank reviewer raises ValueError."""
    duckdb_path, audit_path, memo_dir = _clone_env(seeded_template, tmp_path)
    with pytest.raises(ValueError):
        run_memo_agent(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            memo_dir=memo_dir,
            llm_callable=lambda _p: '{"bad": true}',
        )
    with sqlite3.connect(str(audit_path)) as sconn:
        fail_draft_id = sconn.execute(
            "SELECT draft_id FROM ollama_draft_audit WHERE validation_status = 'FAIL'"
        ).fetchone()[0]

    with pytest.raises(ValueError, match="must be PASS"):
        apply_hitl_decision(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            draft_id=fail_draft_id,
            decision="approve",
            reviewer="reyfen",
        )

    pass_res = run_memo_agent(
        duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=True
    )
    with pytest.raises(ValueError, match="reviewer"):
        apply_hitl_decision(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            draft_id=pass_res["draft_id"],
            decision="approve",
            reviewer="   ",
        )

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        pending = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
        ).fetchone()[0]
    with sqlite3.connect(str(audit_path)) as sconn:
        dec_cnt = sconn.execute("SELECT COUNT(*) FROM hitl_decisions").fetchone()[0]
    assert pending == 24
    assert dec_cnt == 0


def test_hitl_rejects_po_payload_drift_toctou(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-4: Mutating silver.fct_planned_po after memo generation triggers TOCTOU abort."""
    duckdb_path, audit_path, memo_dir = _clone_env(seeded_template, tmp_path)
    pass_res = run_memo_agent(
        duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=True
    )

    with duckdb.connect(str(duckdb_path)) as dconn:
        dconn.execute(
            """
            UPDATE silver.fct_planned_po
            SET estimated_cost = estimated_cost + 1000.00
            WHERE ingredient_id = 'ING_CUP_PACK'
            """
        )

    with pytest.raises(ValueError, match="TOCTOU PO payload drift"):
        apply_hitl_decision(
            duckdb_path=duckdb_path,
            audit_db_path=audit_path,
            draft_id=pass_res["draft_id"],
            decision="approve",
            reviewer="reyfen",
        )

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        pending = dconn.execute(
            "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'pending'"
        ).fetchone()[0]
    with sqlite3.connect(str(audit_path)) as sconn:
        dec_cnt = sconn.execute("SELECT COUNT(*) FROM hitl_decisions").fetchone()[0]
    assert pending == 24
    assert dec_cnt == 0


def test_hitl_approve_and_reject_workflows_are_atomic_and_single_decision(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-5: Approve and reject workflows update all 24 POs atomically and block re-decision."""
    # DB A: Approve workflow
    (tmp_path / "db_a").mkdir(parents=True, exist_ok=True)
    duck_a, audit_a, memo_a = _clone_env(seeded_template, tmp_path / "db_a")
    res_a = run_memo_agent(duckdb_path=duck_a, audit_db_path=audit_a, memo_dir=memo_a, mock_llm=True)

    dec_a = apply_hitl_decision(
        duckdb_path=duck_a,
        audit_db_path=audit_a,
        draft_id=res_a["draft_id"],
        decision="approve",
        reviewer="reyfen",
        notes="Approved for Monday delivery",
    )
    assert dec_a["decision"] == "approved"
    assert dec_a["rows_updated"] == 24
    assert dec_a["payload_sha256"] == res_a["po_payload_sha256"]

    with duckdb.connect(str(duck_a), read_only=True) as dconn:
        assert dconn.execute("SELECT COUNT(*) FROM gold.v_pending_purchase_orders").fetchone()[0] == 0
        assert (
            dconn.execute(
                "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'approved'"
            ).fetchone()[0]
            == 24
        )
    with sqlite3.connect(str(audit_a)) as sconn:
        row_a = sconn.execute(
            "SELECT decision, payload_sha256 FROM hitl_decisions WHERE draft_id = ?",
            [res_a["draft_id"]],
        ).fetchone()
    assert row_a == ("approved", res_a["po_payload_sha256"])

    with pytest.raises(ValueError, match="already decided"):
        apply_hitl_decision(
            duckdb_path=duck_a,
            audit_db_path=audit_a,
            draft_id=res_a["draft_id"],
            decision="reject",
            reviewer="reyfen",
        )

    # DB B: Reject workflow
    (tmp_path / "db_b").mkdir(parents=True, exist_ok=True)
    duck_b, audit_b, memo_b = _clone_env(seeded_template, tmp_path / "db_b")
    res_b = run_memo_agent(duckdb_path=duck_b, audit_db_path=audit_b, memo_dir=memo_b, mock_llm=True)

    dec_b = apply_hitl_decision(
        duckdb_path=duck_b,
        audit_db_path=audit_b,
        draft_id=res_b["draft_id"],
        decision="reject",
        reviewer="reyfen",
        notes="Supplier holiday delay",
    )
    assert dec_b["decision"] == "rejected"
    assert dec_b["rows_updated"] == 24

    with duckdb.connect(str(duck_b), read_only=True) as dconn:
        assert dconn.execute("SELECT COUNT(*) FROM gold.v_pending_purchase_orders").fetchone()[0] == 0
        assert (
            dconn.execute(
                "SELECT COUNT(*) FROM silver.fct_planned_po WHERE approval_status = 'rejected'"
            ).fetchone()[0]
            == 24
        )
    with sqlite3.connect(str(audit_b)) as sconn:
        row_b = sconn.execute(
            "SELECT decision FROM hitl_decisions WHERE draft_id = ?", [res_b["draft_id"]]
        ).fetchone()
    assert row_b == ("rejected",)


def test_ollama_http_failure_fails_closed(
    seeded_template: tuple[Path, Path], tmp_path: Path
) -> None:
    """ADV-6: HTTP 500 or ConnectionError fails closed with RuntimeError and zero PASS rows."""
    duckdb_path, audit_path, memo_dir = _clone_env(seeded_template, tmp_path)

    resp_500 = MagicMock(status_code=500, text="Internal Server Error")
    with (
        patch("src.agent.memo_agent.requests.post", return_value=resp_500),
        pytest.raises(RuntimeError, match="Ollama HTTP 500"),
    ):
        run_memo_agent(
            duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=False
        )

    with (
        patch(
            "src.agent.memo_agent.requests.post",
            side_effect=requests.ConnectionError("connection refused"),
        ),
        pytest.raises(RuntimeError, match="Ollama request failed"),
    ):
        run_memo_agent(
            duckdb_path=duckdb_path, audit_db_path=audit_path, memo_dir=memo_dir, mock_llm=False
        )

    assert not memo_dir.exists() or list(memo_dir.glob("*.md")) == []
    with sqlite3.connect(str(audit_path)) as sconn:
        pass_cnt = sconn.execute(
            "SELECT COUNT(*) FROM ollama_draft_audit WHERE validation_status = 'PASS'"
        ).fetchone()[0]
    assert pass_cnt == 0
