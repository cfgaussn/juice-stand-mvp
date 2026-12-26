"""Fail-closed grounded local Ollama operational memo agent with SHA-256 audit chain."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DUCKDB_PATH = REPO_ROOT / os.getenv("DUCKDB_PATH", "data/processed/juice_stand.duckdb")
DEFAULT_AUDIT_DB_PATH = REPO_ROOT / os.getenv("AUDIT_DB_PATH", "logs/audit.sqlite")
DEFAULT_MEMO_DIR = REPO_ROOT / "reports" / "memos"
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:7b")

PROMPT_VERSION = "v2.0"
GENESIS_HASH = "0" * 64
DOMAIN_ANTI_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "naive_po_reduction",
        re.compile(
            r"\b(reduce|cut|lower|decrease|minimize|eliminate|fewer)\b[^.\n]{0,35}"
            r"\b(pending\s+pos?|purchase\s+orders?|po\s+count|number\s+of\s+pos?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "moq_violation",
        re.compile(
            r"\b(below|under|ignore|bypass|skip|violat\w*)\b[^.\n]{0,25}"
            r"\b(moq|minimum\s+order)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unsafe_perishable_consolidation",
        re.compile(
            r"\b(consolidat\w*|combine|single\s+weekly|once\s+a\s+week|bulk\s+order)\b"
            r"[^.\n]{0,40}\b(perishabl\w*|spinach|strawberry|blackberry|2-day|two-day)\b",
            re.IGNORECASE,
        ),
    ),
)
VALID_RECOMMENDATIONS = frozenset({"APPROVE", "REVIEW", "HOLD"})
REQUIRED_TOP_KEYS = (
    "executive_summary",
    "key_metrics",
    "top_risks",
    "recommended_actions",
    "approval_recommendation",
)
REQUIRED_METRIC_KEYS = (
    "total_p50_cups",
    "total_p50_revenue_cop",
    "pending_po_count",
    "total_planned_po_spend_cop",
    "base_ending_cash_w12_cop",
    "downside_ending_cash_w12_cop",
    "upside_ending_cash_w12_cop",
)
STRIP_PATTERNS = (
    re.compile(r"\b(?:fcst|inv|cf)-\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:SKU|ING)_[A-Z0-9_]+\b"),
    re.compile(r"\bP(?:10|50|90)\b"),
    re.compile(r"\bW12\b"),
)
NUMERIC_TOKEN_RE = re.compile(r"(?<!\w)-?\d[\d,]*(?:\.\d+)?%?")


def canonical_json(obj: Any) -> str:
    """Serialize an object to canonical compact ASCII JSON."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_hex(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_pending_po_payload_sha256(
    conn: duckdb.DuckDBPyConnection, inventory_run_id: str
) -> tuple[int, float, str]:
    """Compute canonical SHA-256 over pending PO rows for inventory_run_id."""
    rows = conn.execute(
        """
        SELECT run_id, order_date, ingredient_id,
               CAST(required_kg AS DOUBLE), CAST(safety_stock_kg AS DOUBLE),
               CAST(suggested_buy_kg AS DOUBLE), CAST(estimated_cost AS DOUBLE),
               approval_status
        FROM silver.fct_planned_po
        WHERE run_id = ? AND approval_status = 'pending'
        ORDER BY order_date ASC, ingredient_id ASC
        """,
        [inventory_run_id],
    ).fetchall()
    canonical = [
        {
            "run_id": str(r[0]),
            "order_date": r[1].isoformat(),
            "ingredient_id": str(r[2]),
            "required_kg": round(float(r[3]), 3),
            "safety_stock_kg": round(float(r[4]), 3),
            "suggested_buy_kg": round(float(r[5]), 3),
            "estimated_cost": round(float(r[6]), 2),
            "approval_status": str(r[7]),
        }
        for r in rows
    ]
    total_spend = round(sum(item["estimated_cost"] for item in canonical), 2)
    return len(canonical), total_spend, sha256_hex(canonical_json(canonical))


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
        raise ValueError(f"Missing successful upstream run for prefix {prefix!r}")
    return str(row[0]), (float(row[1]) if row[1] is not None else None)


def build_grounding_packet(duckdb_path: Path | str) -> dict[str, Any]:
    """Build canonical ground-truth KPI packet using a strictly read-only DuckDB handle."""
    with duckdb.connect(str(duckdb_path), read_only=True) as conn:
        fcst_id, mape_score = _latest_pass_run(conn, "fcst")
        inv_id, _ = _latest_pass_run(conn, "inv")
        cf_id, _ = _latest_pass_run(conn, "cf")

        as_of_row = conn.execute("SELECT MAX(sale_date) FROM silver.fct_sales_daily").fetchone()
        fcst_agg = conn.execute(
            """
            SELECT COUNT(DISTINCT f.forecast_date),
                   ANY_VALUE(f.model_name),
                   ROUND(SUM(f.yhat_p50), 2),
                   ROUND(SUM(f.yhat_p50 * p.list_price), 2)
            FROM silver.fct_demand_forecast AS f
            JOIN silver.dim_products AS p ON f.sku_id = p.sku_id
            WHERE f.run_id = ?
            """,
            [fcst_id],
        ).fetchone()
        top_sku = conn.execute(
            """
            SELECT sku_id, ROUND(SUM(yhat_p50), 2) AS cups
            FROM silver.fct_demand_forecast WHERE run_id = ?
            GROUP BY sku_id ORDER BY cups DESC, sku_id ASC LIMIT 1
            """,
            [fcst_id],
        ).fetchone()

        pending_cnt, po_spend, po_sha = compute_pending_po_payload_sha256(conn, inv_id)
        if pending_cnt == 0:
            raise ValueError(f"No pending purchase orders found for {inv_id}")

        top_ings = conn.execute(
            """
            SELECT po.ingredient_id, i.ingredient_name, ROUND(SUM(po.estimated_cost), 2) AS cost
            FROM silver.fct_planned_po AS po
            JOIN silver.dim_ingredients AS i ON po.ingredient_id = i.ingredient_id
            WHERE po.run_id = ? AND po.approval_status = 'pending'
            GROUP BY po.ingredient_id, i.ingredient_name
            ORDER BY cost DESC, po.ingredient_id ASC LIMIT 3
            """,
            [inv_id],
        ).fetchall()

        perish_rows = conn.execute(
            """
            SELECT i.ingredient_name, i.shelf_life_days, COUNT(*) AS cycles
            FROM silver.fct_planned_po AS po
            JOIN silver.dim_ingredients AS i ON po.ingredient_id = i.ingredient_id
            WHERE po.run_id = ? AND po.approval_status = 'pending'
            GROUP BY i.ingredient_name, i.shelf_life_days
            """,
            [inv_id],
        ).fetchall()

        cf_rows = conn.execute(
            """
            SELECT scenario, COUNT(*),
                   MIN(opening_cash),
                   ARG_MAX(ending_cash, week_start),
                   MIN(ending_cash),
                   SUM(CASE WHEN ending_cash < 0 THEN 1 ELSE 0 END)
            FROM silver.fct_cashflow_weekly WHERE run_id = ?
            GROUP BY scenario
            """,
            [cf_id],
        ).fetchall()

    cf_map = {str(r[0]): r for r in cf_rows}
    if not {"base", "downside", "upside"}.issubset(cf_map):
        raise ValueError(f"Incomplete cashflow scenarios for {cf_id}")

    total_rev = round(float(fcst_agg[3]), 2)
    po_pct_rev = round((po_spend / total_rev) * 100.0, 2) if total_rev > 0 else 0.0
    as_of_str = as_of_row[0].isoformat() if as_of_row and as_of_row[0] else fcst_id.removeprefix("fcst-")

    min_shelf_life = min(int(r[1]) for r in perish_rows)
    max_cycles = max(int(r[2]) for r in perish_rows)
    two_day_perishables = sorted(
        str(r[0]) for r in perish_rows if int(r[1]) <= 2
    )

    return {
        "run_ids": {
            "forecast_run_id": fcst_id,
            "inventory_run_id": inv_id,
            "cashflow_run_id": cf_id,
        },
        "forecast": {
            "as_of_date": as_of_str,
            "horizon_days": int(fcst_agg[0]),
            "winning_model": str(fcst_agg[1]),
            "mape_pct": round((mape_score or 0.0) * 100.0, 2),
            "total_p50_cups": round(float(fcst_agg[2]), 2),
            "total_p50_revenue_cop": total_rev,
            "top_sku_id": str(top_sku[0]),
            "top_sku_p50_cups": round(float(top_sku[1]), 2),
        },
        "inventory": {
            "pending_po_count": pending_cnt,
            "total_planned_po_spend_cop": po_spend,
            "po_spend_pct_of_revenue": po_pct_rev,
            "po_payload_sha256": po_sha,
            "top_3_ingredients": [
                {
                    "ingredient_id": str(r[0]),
                    "ingredient_name": str(r[1]),
                    "total_estimated_cost": round(float(r[2]), 2),
                }
                for r in top_ings
            ],
            "perishable_constraints": {
                "min_shelf_life_days": min_shelf_life,
                "max_cycles_per_ingredient": max_cycles,
                "two_day_perishables": two_day_perishables,
                "moq_enforced": True,
                "structural_po_rationale": (
                    f"{pending_cnt} pending POs are structurally split into 2-to-5 day "
                    "perishable replenishment cycles plus supplier MOQs; reducing order "
                    "frequency on 2-day items increases spoilage or stockout risk."
                ),
            },
        },
        "cashflow": {
            "weeks": int(cf_map["base"][1]),
            "opening_cash_cop": round(float(cf_map["base"][2]), 2),
            "base_ending_cash_w12_cop": round(float(cf_map["base"][3]), 2),
            "downside_ending_cash_w12_cop": round(float(cf_map["downside"][3]), 2),
            "upside_ending_cash_w12_cop": round(float(cf_map["upside"][3]), 2),
            "base_min_ending_cash_cop": round(float(cf_map["base"][4]), 2),
            "downside_weeks_negative": int(cf_map["downside"][5]),
        },
    }


def _expected_key_metrics(packet: dict[str, Any]) -> dict[str, float | int]:
    return {
        "total_p50_cups": packet["forecast"]["total_p50_cups"],
        "total_p50_revenue_cop": packet["forecast"]["total_p50_revenue_cop"],
        "pending_po_count": packet["inventory"]["pending_po_count"],
        "total_planned_po_spend_cop": packet["inventory"]["total_planned_po_spend_cop"],
        "base_ending_cash_w12_cop": packet["cashflow"]["base_ending_cash_w12_cop"],
        "downside_ending_cash_w12_cop": packet["cashflow"]["downside_ending_cash_w12_cop"],
        "upside_ending_cash_w12_cop": packet["cashflow"]["upside_ending_cash_w12_cop"],
    }


def build_prompt(packet: dict[str, Any]) -> str:
    """Build Prompt v2.0 strict JSON-only grounding prompt with perishability & MOQ rules."""
    metrics_json = json.dumps(_expected_key_metrics(packet), indent=2)
    packet_json = json.dumps(packet, indent=2)
    perish = packet["inventory"]["perishable_constraints"]
    two_day = ", ".join(perish["two_day_perishables"]) or "short-shelf-life fruits"
    top_names = ", ".join(item["ingredient_name"] for item in packet["inventory"]["top_3_ingredients"])
    return (
        "You are a senior operations and FP&A analyst for a Bogotá juice stand operating in COP.\n"
        "Respond ONLY with a single valid JSON object (no markdown fences, no commentary) "
        "matching this exact schema:\n"
        "{\n"
        '  "executive_summary": "<2-3 concise English sentences citing ONLY numbers from GROUNDING_PACKET>",\n'
        f'  "key_metrics": {metrics_json},\n'
        '  "top_risks": ["<concrete risk 1>", "<concrete risk 2>", "<concrete risk 3>"],\n'
        '  "recommended_actions": ["<domain-aware action 1>", "<domain-aware action 2>", "<domain-aware action 3>"],\n'
        '  "approval_recommendation": "APPROVE" | "REVIEW" | "HOLD"\n'
        "}\n\n"
        "MANDATORY DOMAIN & GROUNDING RULES:\n"
        "1. STRICT NUMERIC GROUNDING: Include ALL 7 numeric fields inside key_metrics verbatim "
        "as shown above. Never invent, estimate, or compute any number not literally present in "
        "GROUNDING_PACKET.\n"
        "2. PERISHABILITY RULE: NEVER recommend reducing, cutting, or consolidating the number of "
        f"pending POs. The {packet['inventory']['pending_po_count']} POs exist structurally because "
        f"2-day perishables ({two_day}) require {perish['max_cycles_per_ingredient']} separate "
        "replenishment cycles over 7 days to prevent spoilage and stockouts.\n"
        "3. MOQ RULE: NEVER recommend ordering below supplier minimum order quantities (MOQ).\n"
        "4. SPECIFICITY RULE: In top_risks and recommended_actions, reference concrete entities "
        f"from GROUNDING_PACKET: top-spend ingredients ({top_names}), 2-day perishables "
        f"({two_day}), forecast model ({packet['forecast']['winning_model']}) weather uncertainty, "
        "supplier MOQ/safety-buffer execution, and 12-week downside cashflow monitoring.\n\n"
        f"GROUNDING_PACKET:\n{packet_json}\n"
    )


def call_ollama(
    prompt: str,
    base_url: str = DEFAULT_OLLAMA_URL,
    model: str = DEFAULT_OLLAMA_MODEL,
    timeout: int = 120,
) -> str:
    """Call local Ollama /api/generate strictly fail-closed (no silent fallback)."""
    url = f"{base_url.rstrip('/')}/api/generate"
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0, "seed": 42},
    }
    try:
        resp = requests.post(url, json=body, timeout=timeout)
    except requests.RequestException as exc:
        raise RuntimeError(f"Ollama request failed ({url}): {exc}") from exc

    if resp.status_code != 200:
        raise RuntimeError(f"Ollama HTTP {resp.status_code}: {resp.text[:300]}")
    data = resp.json()
    text = str(data.get("response") or "").strip()
    if not text:
        raise RuntimeError("Ollama returned an empty response body")
    return text


def build_mock_llm_response(packet: dict[str, Any]) -> str:
    """Return deterministic, strictly grounded v2.0 JSON response for offline --mock-llm runs."""
    fc, inv, cf = packet["forecast"], packet["inventory"], packet["cashflow"]
    top_ings = inv["top_3_ingredients"]
    top1 = top_ings[0]
    top2 = top_ings[1] if len(top_ings) > 1 else top1
    perish_names = ", ".join(inv["perishable_constraints"]["two_day_perishables"])
    draft = {
        "executive_summary": (
            f"{fc['winning_model']} forecasts {fc['total_p50_cups']:.2f} cups "
            f"(COP {fc['total_p50_revenue_cop']:,.2f}, MAPE {fc['mape_pct']:.2f}%). "
            f"{inv['pending_po_count']} POs total COP {inv['total_planned_po_spend_cop']:,.2f} "
            f"({inv['po_spend_pct_of_revenue']:.2f}% rev); W12 cash reaches "
            f"COP {cf['base_ending_cash_w12_cop']:,.2f} base / "
            f"COP {cf['downside_ending_cash_w12_cop']:,.2f} downside."
        ),
        "key_metrics": _expected_key_metrics(packet),
        "top_risks": [
            (
                f"Weather uncertainty ({fc['winning_model']}, {fc['mape_pct']:.2f}% MAPE) "
                f"affects {fc['top_sku_id']} ({fc['top_sku_p50_cups']:.2f} cups)."
            ),
            f"2-day perishables ({perish_names}) face spoilage across 4 replenishment cycles.",
            (
                f"Spend concentrates in {top1['ingredient_name']} "
                f"(COP {top1['total_estimated_cost']:,.2f}) and {top2['ingredient_name']} "
                f"(COP {top2['total_estimated_cost']:,.2f}) with supplier MOQ buffers."
            ),
        ],
        "recommended_actions": [
            (
                f"Approve all {inv['pending_po_count']} POs via hitl_cli.py, keeping 2-day "
                f"shelf-life cycles for {perish_names} and MOQ safety buffers."
            ),
            (
                f"Confirm {top1['ingredient_name']} and {top2['ingredient_name']} deliveries "
                f"to avoid stockouts on {fc['top_sku_id']}."
            ),
            (
                f"Monitor downside cash margin (COP {cf['downside_ending_cash_w12_cop']:,.2f}, "
                f"{cf['downside_weeks_negative']} negative weeks)."
            ),
        ],
        "approval_recommendation": "APPROVE",
    }
    return json.dumps(draft, sort_keys=True)


def _collect_numeric_allowlist(obj: Any, acc: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        val = float(obj)
        acc.update({val, round(val, 2), round(val, 1), float(round(val))})
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_numeric_allowlist(v, acc)
    elif isinstance(obj, list):
        for item in obj:
            _collect_numeric_allowlist(item, acc)


def validate_domain_rules(parsed: dict[str, Any], packet: dict[str, Any]) -> list[str]:
    """Check perishability and MOQ domain anti-patterns across LLM prose."""
    _ = packet
    combined = "\n".join(
        [
            str(parsed.get("executive_summary", "")),
            *(str(x) for x in parsed.get("top_risks", [])),
            *(str(x) for x in parsed.get("recommended_actions", [])),
        ]
    )
    violations: list[str] = []
    for rule_name, pattern in DOMAIN_ANTI_PATTERNS:
        match = pattern.search(combined)
        if match is not None:
            violations.append(f"{rule_name}: matched {match.group(0)!r}")
    return violations


def validate_draft_grounding(raw_llm_text: str, packet: dict[str, Any]) -> dict[str, Any]:
    """Fail-closed schema, exact KPI, numeric anti-hallucination, and domain verifier."""
    try:
        parsed = json.loads(raw_llm_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM output is not valid JSON: {exc}") from exc
    if type(parsed) is not dict:
        raise ValueError("LLM output JSON root must be an object")

    missing = [k for k in REQUIRED_TOP_KEYS if k not in parsed]
    if missing:
        raise ValueError(f"LLM output missing required keys: {missing}")

    if not isinstance(parsed["executive_summary"], str) or not parsed["executive_summary"].strip():
        raise ValueError("executive_summary must be a non-empty string")
    for list_key in ("top_risks", "recommended_actions"):
        items = parsed[list_key]
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(x, str) and x.strip() for x in items)
        ):
            raise ValueError(f"{list_key} must be a non-empty list of strings")
    if parsed["approval_recommendation"] not in VALID_RECOMMENDATIONS:
        raise ValueError(f"Invalid approval_recommendation: {parsed['approval_recommendation']!r}")

    km = parsed["key_metrics"]
    if type(km) is not dict:
        raise ValueError("key_metrics must be a JSON object")
    expected_km = _expected_key_metrics(packet)
    for k in REQUIRED_METRIC_KEYS:
        val = km.get(k)
        if type(val) not in (int, float):
            raise ValueError(f"key_metrics.{k} must be numeric, got {val!r}")
        exp = expected_km[k]
        if k == "pending_po_count":
            if int(val) != int(exp) or float(val) != float(int(val)):
                raise ValueError(f"key_metrics.pending_po_count mismatch: {val} != {exp}")
        elif abs(float(val) - float(exp)) > 0.05:
            raise ValueError(f"key_metrics.{k} mismatch: {val} != {exp}")

    allowlist: set[float] = set()
    _collect_numeric_allowlist(packet, allowlist)
    texts = [parsed["executive_summary"], *parsed["top_risks"], *parsed["recommended_actions"]]
    ungrounded: list[str] = []
    for text in texts:
        cleaned = text
        for pattern in STRIP_PATTERNS:
            cleaned = pattern.sub(" ", cleaned)
        for token in NUMERIC_TOKEN_RE.findall(cleaned):
            has_dec_or_pct = "." in token or "%" in token
            num_val = float(token.replace(",", "").rstrip("%"))
            if not has_dec_or_pct and 0 <= int(num_val) <= 12:
                continue
            if not any(abs(num_val - a) <= max(1.0, 0.005 * abs(a)) for a in allowlist):
                ungrounded.append(token)

    if ungrounded:
        raise ValueError(f"Ungrounded numeric tokens detected in LLM prose: {ungrounded}")

    domain_violations = validate_domain_rules(parsed, packet)
    if domain_violations:
        raise ValueError(f"Domain guardrail violations: {domain_violations}")
    return parsed


def render_memo_markdown(
    draft_id: str,
    packet: dict[str, Any],
    parsed_draft: dict[str, Any],
    input_sha256: str,
    raw_output_sha256: str,
) -> str:
    """Render grounded operational Markdown memo with tamper-evident metadata footer."""
    fc, inv, cf, runs = (
        packet["forecast"],
        packet["inventory"],
        packet["cashflow"],
        packet["run_ids"],
    )
    meta = {
        "draft_id": draft_id,
        "input_sha256": input_sha256,
        "po_payload_sha256": inv["po_payload_sha256"],
        "raw_output_sha256": raw_output_sha256,
        "run_id": runs["inventory_run_id"],
    }
    risks_md = "\n".join(f"- {item}" for item in parsed_draft["top_risks"])
    actions_md = "\n".join(f"- {item}" for item in parsed_draft["recommended_actions"])
    return (
        f"# Operational Decision Memo — {fc['as_of_date']}\n\n"
        f"- **Draft ID:** `{draft_id}`\n"
        f"- **Forecast Run:** `{runs['forecast_run_id']}` | **Inventory Run:** "
        f"`{runs['inventory_run_id']}` | **Cashflow Run:** `{runs['cashflow_run_id']}`\n"
        f"- **Locked PO Payload SHA-256:** `{inv['po_payload_sha256']}`\n"
        f"- **Recommendation:** `{parsed_draft['approval_recommendation']}`\n\n"
        "## Reconciled KPI Summary\n\n"
        "| Metric | Value |\n"
        "| --- | ---: |\n"
        f"| 7-Day Forecast P50 Demand (cups) | {fc['total_p50_cups']:,.2f} |\n"
        f"| 7-Day Forecast P50 Gross Revenue (COP) | {fc['total_p50_revenue_cop']:,.2f} |\n"
        f"| Pending Purchase Orders | {inv['pending_po_count']} |\n"
        f"| Total Planned PO Spend (COP) | {inv['total_planned_po_spend_cop']:,.2f} |\n"
        f"| 12-Week Base Ending Cash (COP) | {cf['base_ending_cash_w12_cop']:,.2f} |\n"
        f"| 12-Week Downside Ending Cash (COP) | {cf['downside_ending_cash_w12_cop']:,.2f} |\n"
        f"| 12-Week Upside Ending Cash (COP) | {cf['upside_ending_cash_w12_cop']:,.2f} |\n\n"
        f"## Executive Summary\n\n{parsed_draft['executive_summary']}\n\n"
        f"## Top Risks\n\n{risks_md}\n\n"
        f"## Recommended Actions\n\n{actions_md}\n\n"
        "---\n"
        "**STATUS: PENDING HUMAN APPROVAL** — Execute `src/agent/hitl_cli.py` to approve or "
        "reject this PO batch.\n\n"
        f"<!-- AUDIT_METADATA_JSON: {canonical_json(meta)} -->\n"
    )


def compute_chain_hash(
    prev_chain_hash: str,
    draft_id: str,
    run_id: str,
    input_sha256: str,
    output_sha256: str,
    validation_status: str,
) -> str:
    """Deterministic SHA-256 hash chain formula for ollama_draft_audit."""
    return sha256_hex(
        f"{prev_chain_hash}|{draft_id}|{run_id}|{input_sha256}|{output_sha256}|{validation_status}"
    )


def append_audit_record(
    audit_db_path: Path | str,
    *,
    draft_id: str,
    run_id: str,
    model_name: str,
    prompt_version: str,
    input_sha256: str,
    output_sha256: str,
    memo_path: str,
    validation_status: str,
    latency_ms: int,
) -> tuple[str, str]:
    """Atomically append a SHA-256 hash-chained row into ollama_draft_audit."""
    created_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    conn = sqlite3.connect(str(audit_db_path), isolation_level=None)
    try:
        conn.execute("BEGIN IMMEDIATE")
        prev_row = conn.execute(
            "SELECT chain_hash FROM ollama_draft_audit ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        prev_hash = str(prev_row[0]) if prev_row is not None else GENESIS_HASH
        chain_hash = compute_chain_hash(
            prev_hash, draft_id, run_id, input_sha256, output_sha256, validation_status
        )
        conn.execute(
            """
            INSERT INTO ollama_draft_audit (
                draft_id, run_id, created_at, model_name, prompt_version,
                input_sha256, output_sha256, prev_chain_hash, chain_hash,
                memo_path, validation_status, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                draft_id, run_id, created_at, model_name, prompt_version,
                input_sha256, output_sha256, prev_hash, chain_hash,
                memo_path, validation_status, int(latency_ms),
            ),
        )
        conn.execute("COMMIT")
        return prev_hash, chain_hash
    except Exception:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.close()


def verify_audit_chain(audit_db_path: Path | str) -> dict[str, Any]:
    """Verify integrity of every prev_chain_hash and chain_hash in ollama_draft_audit."""
    with sqlite3.connect(str(audit_db_path)) as conn:
        rows = conn.execute(
            """
            SELECT draft_id, run_id, input_sha256, output_sha256,
                   prev_chain_hash, chain_hash, validation_status
            FROM ollama_draft_audit ORDER BY rowid ASC
            """
        ).fetchall()

    errors: list[str] = []
    expected_prev = GENESIS_HASH
    for idx, r in enumerate(rows):
        draft_id, run_id, in_sha, out_sha, prev_sha, cur_sha, status = r
        if prev_sha != expected_prev:
            errors.append(f"Row {idx} ({draft_id}): prev_chain_hash mismatch")
        recomputed = compute_chain_hash(
            str(prev_sha), str(draft_id), str(run_id), str(in_sha), str(out_sha), str(status)
        )
        if cur_sha != recomputed:
            errors.append(f"Row {idx} ({draft_id}): chain_hash mismatch")
        expected_prev = str(cur_sha)

    return {"valid": len(errors) == 0, "row_count": len(rows), "errors": errors}


def run_memo_agent(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    audit_db_path: Path | str = DEFAULT_AUDIT_DB_PATH,
    memo_dir: Path | str = DEFAULT_MEMO_DIR,
    ollama_base_url: str = DEFAULT_OLLAMA_URL,
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    mock_llm: bool = False,
    llm_callable: Callable[[str], str] | None = None,
    timeout: int = 120,
) -> dict[str, Any]:
    """Run read-only grounded memo generation, verify numerics & domain rules, and audit."""
    packet = build_grounding_packet(duckdb_path)
    prompt = build_prompt(packet)
    input_sha256 = sha256_hex(canonical_json({"prompt_version": PROMPT_VERSION, "packet": packet}))
    draft_id = f"draft-{uuid.uuid4().hex[:12]}"
    run_id = packet["run_ids"]["inventory_run_id"]

    t0 = time.perf_counter()
    if llm_callable is not None:
        raw_llm_text = llm_callable(prompt)
        model_used = "injected-llm"
    elif mock_llm:
        raw_llm_text = build_mock_llm_response(packet)
        model_used = "mock-grounded-v2"
    else:
        raw_llm_text = call_ollama(
            prompt, base_url=ollama_base_url, model=ollama_model, timeout=timeout
        )
        model_used = ollama_model
    latency_ms = int((time.perf_counter() - t0) * 1000)

    raw_output_sha256 = sha256_hex(raw_llm_text)
    try:
        parsed_draft = validate_draft_grounding(raw_llm_text, packet)
    except ValueError:
        append_audit_record(
            audit_db_path,
            draft_id=draft_id,
            run_id=run_id,
            model_name=model_used,
            prompt_version=PROMPT_VERSION,
            input_sha256=input_sha256,
            output_sha256=raw_output_sha256,
            memo_path="",
            validation_status="FAIL",
            latency_ms=latency_ms,
        )
        raise

    memo_text = render_memo_markdown(draft_id, packet, parsed_draft, input_sha256, raw_output_sha256)
    output_sha256 = sha256_hex(memo_text)
    target_dir = Path(memo_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    memo_file = target_dir / f"memo_{packet['forecast']['as_of_date']}_{draft_id}.md"
    memo_file.write_text(memo_text, encoding="utf-8")

    try:
        stored_memo_path = str(memo_file.relative_to(REPO_ROOT))
    except ValueError:
        stored_memo_path = str(memo_file)

    prev_hash, chain_hash = append_audit_record(
        audit_db_path,
        draft_id=draft_id,
        run_id=run_id,
        model_name=model_used,
        prompt_version=PROMPT_VERSION,
        input_sha256=input_sha256,
        output_sha256=output_sha256,
        memo_path=stored_memo_path,
        validation_status="PASS",
        latency_ms=latency_ms,
    )
    return {
        "draft_id": draft_id,
        "run_id": run_id,
        "model_name": model_used,
        "validation_status": "PASS",
        "memo_path": str(memo_file),
        "po_payload_sha256": packet["inventory"]["po_payload_sha256"],
        "input_sha256": input_sha256,
        "output_sha256": output_sha256,
        "prev_chain_hash": prev_hash,
        "chain_hash": chain_hash,
        "latency_ms": latency_ms,
        "parsed_draft": parsed_draft,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate grounded operational memo via Ollama.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--audit-db-path", type=Path, default=DEFAULT_AUDIT_DB_PATH)
    parser.add_argument("--memo-dir", type=Path, default=DEFAULT_MEMO_DIR)
    parser.add_argument("--ollama-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--model", type=str, default=DEFAULT_OLLAMA_MODEL)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    res = run_memo_agent(
        duckdb_path=args.duckdb_path,
        audit_db_path=args.audit_db_path,
        memo_dir=args.memo_dir,
        ollama_base_url=args.ollama_url,
        ollama_model=args.model,
        mock_llm=args.mock_llm,
        timeout=args.timeout,
    )
    print(
        f"Draft ID: {res['draft_id']} | run_id={res['run_id']} | model={res['model_name']} | "
        f"status={res['validation_status']} | latency_ms={res['latency_ms']}"
    )
    print(f"Memo: {res['memo_path']}")
    print(f"PO Payload SHA-256: {res['po_payload_sha256']}")
    print(f"Chain Hash: {res['chain_hash']}")


if __name__ == "__main__":
    main()
