"""Fail-closed Human-in-the-Loop (HITL) purchase order approval CLI."""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.memo_agent import (
    DEFAULT_AUDIT_DB_PATH,
    DEFAULT_DUCKDB_PATH,
    compute_pending_po_payload_sha256,
    sha256_hex,
    verify_audit_chain,
)

DECISION_MAP = {
    "approve": "approved",
    "approved": "approved",
    "reject": "rejected",
    "rejected": "rejected",
}
META_COMMENT_RE = re.compile(r"<!--\s*AUDIT_METADATA_JSON:\s*(\{.*?\})\s*-->")


def _resolve_memo_path(raw_memo_path: str) -> Path:
    path = Path(raw_memo_path)
    return path if path.is_absolute() else REPO_ROOT / path


def extract_memo_metadata(memo_path: Path, expected_output_sha256: str) -> dict[str, Any]:
    """Verify rendered memo hash on disk and extract embedded audit metadata."""
    if not memo_path.is_file():
        raise ValueError(f"Memo file does not exist: {memo_path}")
    memo_text = memo_path.read_text(encoding="utf-8")
    actual_sha = sha256_hex(memo_text)
    if actual_sha != expected_output_sha256:
        raise ValueError(
            f"Memo integrity check failed for {memo_path}: "
            f"sha256={actual_sha} != audit output_sha256={expected_output_sha256}"
        )
    match = META_COMMENT_RE.search(memo_text)
    if match is None:
        raise ValueError(f"Memo file missing AUDIT_METADATA_JSON footer: {memo_path}")
    meta = json.loads(match.group(1))
    if not isinstance(meta, dict) or not meta.get("po_payload_sha256"):
        raise ValueError(f"Invalid AUDIT_METADATA_JSON in {memo_path}")
    return meta


def preflight_hitl_check(
    duckdb_path: Path | str,
    audit_db_path: Path | str,
    draft_id: str | None = None,
    decision: str | None = None,
    reviewer: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run all 6 fail-closed HITL pre-flight gates strictly read-only."""
    chain = verify_audit_chain(audit_db_path)
    if not chain["valid"]:
        raise ValueError(f"Audit chain integrity failed: {chain['errors']}")

    with sqlite3.connect(str(audit_db_path)) as sconn:
        if draft_id is None:
            if not dry_run:
                raise ValueError("--draft-id is required unless --dry-run is set")
            row = sconn.execute(
                """
                SELECT draft_id, run_id, output_sha256, memo_path, validation_status
                FROM ollama_draft_audit
                WHERE validation_status = 'PASS'
                ORDER BY rowid DESC LIMIT 1
                """
            ).fetchone()
            if row is None:
                raise ValueError("No PASS draft found in ollama_draft_audit")
        else:
            row = sconn.execute(
                """
                SELECT draft_id, run_id, output_sha256, memo_path, validation_status
                FROM ollama_draft_audit WHERE draft_id = ?
                """,
                [draft_id],
            ).fetchone()
            if row is None:
                raise ValueError(f"Draft not found in ollama_draft_audit: {draft_id!r}")

        resolved_draft_id, run_id, output_sha256, raw_memo_path, val_status = row
        if val_status != "PASS":
            raise ValueError(
                f"Draft {resolved_draft_id!r} has validation_status={val_status!r} (must be PASS)"
            )

        existing = sconn.execute(
            "SELECT decision_id, decision FROM hitl_decisions WHERE draft_id = ?",
            [resolved_draft_id],
        ).fetchone()
        if existing is not None:
            raise ValueError(
                f"Draft {resolved_draft_id!r} already decided ({existing[0]}: {existing[1]})"
            )

    if not raw_memo_path:
        raise ValueError(f"Draft {resolved_draft_id!r} has empty memo_path")
    memo_file = _resolve_memo_path(str(raw_memo_path))
    meta = extract_memo_metadata(memo_file, str(output_sha256))
    if meta.get("draft_id") != resolved_draft_id or meta.get("run_id") != run_id:
        raise ValueError(f"Memo metadata mismatch for draft {resolved_draft_id!r}")
    locked_po_sha = str(meta["po_payload_sha256"])

    with duckdb.connect(str(duckdb_path), read_only=True) as dconn:
        pending_cnt, total_spend, live_po_sha = compute_pending_po_payload_sha256(dconn, str(run_id))

    if pending_cnt == 0:
        raise ValueError(f"No pending purchase orders remaining in DuckDB for run_id={run_id!r}")
    if live_po_sha != locked_po_sha:
        raise ValueError(
            f"TOCTOU PO payload drift detected for {run_id!r}: "
            f"live={live_po_sha} != locked={locked_po_sha}"
        )

    normalized_decision: str | None = None
    clean_reviewer: str | None = None
    if not dry_run:
        dec_key = str(decision or "").strip().lower()
        if dec_key not in DECISION_MAP:
            raise ValueError(f"Invalid decision {decision!r}; expected approve or reject")
        normalized_decision = DECISION_MAP[dec_key]
        clean_reviewer = str(reviewer or "").strip()
        if not clean_reviewer:
            raise ValueError("Non-empty --reviewer is required to apply a HITL decision")

    return {
        "draft_id": str(resolved_draft_id),
        "run_id": str(run_id),
        "memo_path": str(memo_file),
        "pending_po_count": pending_cnt,
        "total_planned_po_spend_cop": total_spend,
        "po_payload_sha256": live_po_sha,
        "chain_valid": True,
        "chain_rows": chain["row_count"],
        "normalized_decision": normalized_decision,
        "reviewer": clean_reviewer,
    }


def apply_hitl_decision(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    audit_db_path: Path | str = DEFAULT_AUDIT_DB_PATH,
    *,
    draft_id: str,
    decision: str,
    reviewer: str,
    notes: str = "",
) -> dict[str, Any]:
    """Verify all pre-flight gates, update pending POs in DuckDB, and log HITL decision."""
    check = preflight_hitl_check(
        duckdb_path=duckdb_path,
        audit_db_path=audit_db_path,
        draft_id=draft_id,
        decision=decision,
        reviewer=reviewer,
        dry_run=False,
    )
    target_status = str(check["normalized_decision"])
    run_id = str(check["run_id"])
    po_sha = str(check["po_payload_sha256"])
    decision_id = f"hitl-{uuid.uuid4().hex[:12]}"
    decided_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    with duckdb.connect(str(duckdb_path)) as dconn:
        dconn.execute("BEGIN TRANSACTION")
        try:
            dconn.execute(
                """
                UPDATE silver.fct_planned_po
                SET approval_status = ?
                WHERE run_id = ? AND approval_status = 'pending'
                """,
                [target_status, run_id],
            )
            updated_cnt = int(
                dconn.execute(
                    """
                    SELECT COUNT(*) FROM silver.fct_planned_po
                    WHERE run_id = ? AND approval_status = ?
                    """,
                    [run_id, target_status],
                ).fetchone()[0]
            )
            dconn.execute("COMMIT")
        except Exception:
            dconn.execute("ROLLBACK")
            raise

    sconn = sqlite3.connect(str(audit_db_path), isolation_level=None)
    try:
        sconn.execute("BEGIN IMMEDIATE")
        sconn.execute(
            """
            INSERT INTO hitl_decisions (
                decision_id, draft_id, run_id, decided_at,
                reviewer, decision, payload_sha256, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                decision_id,
                check["draft_id"],
                run_id,
                decided_at,
                check["reviewer"],
                target_status,
                po_sha,
                notes.strip(),
            ),
        )
        sconn.execute("COMMIT")
    except Exception:
        sconn.execute("ROLLBACK")
        raise
    finally:
        sconn.close()

    return {
        "decision_id": decision_id,
        "draft_id": check["draft_id"],
        "run_id": run_id,
        "decision": target_status,
        "reviewer": check["reviewer"],
        "rows_updated": updated_cnt,
        "payload_sha256": po_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fail-closed HITL PO approval CLI.")
    parser.add_argument(
        "--duckdb-path",
        type=Path,
        default=REPO_ROOT / os.getenv("DUCKDB_PATH", "data/processed/juice_stand.duckdb"),
    )
    parser.add_argument(
        "--audit-db-path",
        type=Path,
        default=REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite"),
    )
    parser.add_argument("--draft-id", type=str, default=None)
    parser.add_argument("--decision", type=str, choices=["approve", "reject"], default=None)
    parser.add_argument("--reviewer", type=str, default=None)
    parser.add_argument("--notes", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        info = preflight_hitl_check(
            duckdb_path=args.duckdb_path,
            audit_db_path=args.audit_db_path,
            draft_id=args.draft_id,
            dry_run=True,
        )
        print("HITL Pre-Flight Dry-Run: PASS (read-only; zero mutations)")
        print(
            f"Draft ID: {info['draft_id']} | Run ID: {info['run_id']} | "
            f"Audit Chain: VALID ({info['chain_rows']} rows)"
        )
        print(
            f"Pending POs: {info['pending_po_count']} | "
            f"Total Spend: COP {info['total_planned_po_spend_cop']:,.2f}"
        )
        print(f"PO Payload SHA-256 (verified): {info['po_payload_sha256']}")
        return

    res = apply_hitl_decision(
        duckdb_path=args.duckdb_path,
        audit_db_path=args.audit_db_path,
        draft_id=str(args.draft_id or ""),
        decision=str(args.decision or ""),
        reviewer=str(args.reviewer or ""),
        notes=args.notes,
    )
    print(
        f"HITL Decision Recorded: {res['decision_id']} | draft={res['draft_id']} | "
        f"run={res['run_id']} | decision={res['decision']} | rows_updated={res['rows_updated']}"
    )
    print(f"Payload SHA-256: {res['payload_sha256']}")


if __name__ == "__main__":
    main()
