"""Isolated local Ollama 7b vs 14b benchmark runner with deterministic quality rubric."""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.memo_agent import (
    DEFAULT_DUCKDB_PATH,
    DEFAULT_OLLAMA_URL,
    PROMPT_VERSION,
    build_grounding_packet,
    run_memo_agent,
    verify_audit_chain,
)
from src.init_db import AUDIT_SCHEMA_SQL

DEFAULT_BENCHMARK_MODELS = ("qwen2.5-coder:7b", "qwen2.5-coder:14b")
DEFAULT_OUTPUT_DIR = REPO_ROOT / "reports" / "benchmarks"

PILLAR_KEYWORDS: tuple[tuple[str, int, tuple[str, ...]], ...] = (
    ("perishability", 9, ("shelf", "perish", "spoil", "cycle", "2-day", "fresh")),
    ("inventory_moq", 8, ("moq", "minimum", "safety", "buffer", "stockout", "newsvendor")),
    ("cashflow_weather", 8, ("cash", "downside", "liquidity", "rain", "weather", "margin")),
)


def _prepare_isolated_workspace(
    source_duckdb_path: Path, work_dir: Path
) -> tuple[Path, Path, Path]:
    """Copy source DuckDB read-only into temp dir, reset POs to pending, init temp SQLite."""
    if not source_duckdb_path.is_file():
        raise FileNotFoundError(f"Source DuckDB not found: {source_duckdb_path}")
    bench_duck = work_dir / "bench.duckdb"
    bench_audit = work_dir / "bench_audit.sqlite"
    bench_memos = work_dir / "memos"
    bench_memos.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source_duckdb_path, bench_duck)
    with duckdb.connect(str(bench_duck)) as conn:
        conn.execute("UPDATE silver.fct_planned_po SET approval_status = 'pending'")

    with sqlite3.connect(str(bench_audit)) as sconn:
        sconn.executescript(AUDIT_SCHEMA_SQL)
        sconn.commit()
    return bench_duck, bench_audit, bench_memos


def score_draft_quality(
    parsed: dict[str, Any] | None,
    packet: dict[str, Any],
    numeric_pass: bool,
    domain_pass: bool,
) -> dict[str, Any]:
    """Compute transparent 0-100 deterministic quality rubric (zero LLM-as-a-judge)."""
    numeric_pts = 25 if numeric_pass else 0
    domain_pts = 25 if domain_pass else 0

    if not isinstance(parsed, dict):
        return {
            "numeric_grounding_pts": numeric_pts,
            "domain_guardrail_pts": domain_pts,
            "entity_specificity_pts": 0,
            "operational_depth_pts": 0,
            "entities_matched": [],
            "pillars_matched": [],
            "total_score": numeric_pts + domain_pts,
        }

    prose = "\n".join(
        [*(str(x) for x in parsed.get("top_risks", [])), *(str(x) for x in parsed.get("recommended_actions", []))]
    ).lower()

    candidates: set[str] = {
        str(packet["forecast"]["winning_model"]).lower(),
        str(packet["forecast"]["top_sku_id"]).lower(),
    }
    for ing in packet["inventory"]["top_3_ingredients"]:
        candidates.add(str(ing["ingredient_name"]).lower())
    for p_name in packet["inventory"]["perishable_constraints"]["two_day_perishables"]:
        candidates.add(str(p_name).lower())

    matched_entities = sorted(c for c in candidates if c and c in prose)
    ent_count = len(matched_entities)
    if ent_count >= 3:
        spec_pts = 25
    elif ent_count == 2:
        spec_pts = 18
    elif ent_count == 1:
        spec_pts = 10
    else:
        spec_pts = 0

    depth_pts = 0
    matched_pillars: list[str] = []
    for pillar, pts, keywords in PILLAR_KEYWORDS:
        if any(kw in prose for kw in keywords):
            depth_pts += pts
            matched_pillars.append(pillar)

    total = numeric_pts + domain_pts + spec_pts + depth_pts
    return {
        "numeric_grounding_pts": numeric_pts,
        "domain_guardrail_pts": domain_pts,
        "entity_specificity_pts": spec_pts,
        "operational_depth_pts": depth_pts,
        "entities_matched": matched_entities,
        "pillars_matched": matched_pillars,
        "total_score": total,
    }


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=str(path.parent), suffix=".tmp", delete=False
    ) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    tmp_path.replace(path)


def _render_benchmark_markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Local Ollama Model Benchmark — Prompt `{payload['prompt_version']}` (`{payload['as_of_date']}`)",
        "",
        f"- **Timestamp (UTC):** {payload['timestamp_utc']}",
        f"- **Models Tested:** {', '.join(payload['models'])}",
        f"- **Trials per Model:** {payload['trials']}",
        f"- **Recommended Default Model:** `{payload['recommended_model']}`",
        "",
        "## Model Comparison Table",
        "",
        "| Model | Trial | Status | Latency (ms) | Numeric | Domain | Specificity | Depth | Total (/100) | Rec |",
        "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for r in payload["results"]:
        sc = r["scores"]
        lines.append(
            f"| `{r['model']}` | {r['trial']} | {r['status']} | {r['latency_ms']} | "
            f"{r['numeric_pass']} | {r['domain_pass']} | {sc['entity_specificity_pts']} | "
            f"{sc['operational_depth_pts']} | **{sc['total_score']}** | {r['approval_recommendation']} |"
        )

    lines.extend(["", "## Qualitative Outputs by Model", ""])
    for r in payload["results"]:
        lines.append(f"### `{r['model']}` (Trial {r['trial']} — {r['status']}, {r['latency_ms']} ms)")
        if r["error"]:
            lines.append(f"- **Error:** `{r['error']}`")
        if r["executive_summary"]:
            lines.append(f"- **Executive Summary:** {r['executive_summary']}")
        lines.append("- **Top Risks:**")
        for item in r["top_risks"] or ["(none)"]:
            lines.append(f"  - {item}")
        lines.append("- **Recommended Actions:**")
        for item in r["recommended_actions"] or ["(none)"]:
            lines.append(f"  - {item}")
        lines.append("")
    return "\n".join(lines)


def run_model_benchmark(
    duckdb_path: Path | str = DEFAULT_DUCKDB_PATH,
    models: list[str] | tuple[str, ...] = DEFAULT_BENCHMARK_MODELS,
    trials: int = 1,
    timeout: int = 300,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    base_url: str = DEFAULT_OLLAMA_URL,
    mock_llm: bool = False,
) -> dict[str, Any]:
    """Run isolated head-to-head benchmark across local Ollama models without touching prod DBs."""
    if trials < 1:
        raise ValueError(f"trials must be >= 1, got {trials}")
    model_list = [m.strip() for m in models if m.strip()]
    if not model_list:
        raise ValueError("models list must not be empty")

    source_duck = Path(duckdb_path)
    out_dir = Path(output_dir)
    trial_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="juice_bench_") as tmp_root:
        bench_duck, bench_audit, bench_memos = _prepare_isolated_workspace(
            source_duck, Path(tmp_root)
        )
        packet = build_grounding_packet(bench_duck)
        as_of_date = str(packet["forecast"]["as_of_date"])

        for model_name in model_list:
            for trial_idx in range(1, trials + 1):
                t0 = time.perf_counter()
                try:
                    res = run_memo_agent(
                        duckdb_path=bench_duck,
                        audit_db_path=bench_audit,
                        memo_dir=bench_memos,
                        ollama_base_url=base_url,
                        ollama_model=model_name,
                        mock_llm=mock_llm,
                        timeout=timeout,
                    )
                    parsed = res["parsed_draft"]
                    scores = score_draft_quality(parsed, packet, numeric_pass=True, domain_pass=True)
                    chain = verify_audit_chain(bench_audit)
                    trial_results.append(
                        {
                            "model": model_name,
                            "trial": trial_idx,
                            "status": "PASS",
                            "latency_ms": int(res["latency_ms"]),
                            "numeric_pass": True,
                            "domain_pass": True,
                            "audit_chain_valid": chain["valid"],
                            "scores": scores,
                            "approval_recommendation": parsed["approval_recommendation"],
                            "executive_summary": parsed["executive_summary"],
                            "top_risks": parsed["top_risks"],
                            "recommended_actions": parsed["recommended_actions"],
                            "error": "",
                        }
                    )
                except ValueError as exc:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    msg = str(exc)
                    is_domain_only = "Domain guardrail violations" in msg
                    scores = score_draft_quality(
                        None, packet, numeric_pass=is_domain_only, domain_pass=False
                    )
                    chain = verify_audit_chain(bench_audit)
                    trial_results.append(
                        {
                            "model": model_name,
                            "trial": trial_idx,
                            "status": "FAIL_VALIDATION",
                            "latency_ms": elapsed_ms,
                            "numeric_pass": is_domain_only,
                            "domain_pass": False,
                            "audit_chain_valid": chain["valid"],
                            "scores": scores,
                            "approval_recommendation": "N/A",
                            "executive_summary": "",
                            "top_risks": [],
                            "recommended_actions": [],
                            "error": msg,
                        }
                    )
                except RuntimeError as exc:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    trial_results.append(
                        {
                            "model": model_name,
                            "trial": trial_idx,
                            "status": "ERROR_RUNTIME",
                            "latency_ms": elapsed_ms,
                            "numeric_pass": False,
                            "domain_pass": False,
                            "audit_chain_valid": verify_audit_chain(bench_audit)["valid"],
                            "scores": score_draft_quality(None, packet, False, False),
                            "approval_recommendation": "N/A",
                            "executive_summary": "",
                            "top_risks": [],
                            "recommended_actions": [],
                            "error": str(exc),
                        }
                    )

    aggregates: dict[str, dict[str, Any]] = {}
    for m in model_list:
        m_rows = [r for r in trial_results if r["model"] == m]
        avg_score = round(sum(r["scores"]["total_score"] for r in m_rows) / len(m_rows), 2)
        avg_lat = round(sum(r["latency_ms"] for r in m_rows) / len(m_rows), 1)
        pass_rate = round(sum(1 for r in m_rows if r["status"] == "PASS") / len(m_rows), 4)
        aggregates[m] = {
            "pass_rate": pass_rate,
            "avg_score": avg_score,
            "avg_latency_ms": avg_lat,
        }

    ranked = sorted(
        model_list,
        key=lambda m: (
            -aggregates[m]["pass_rate"],
            -aggregates[m]["avg_score"],
            aggregates[m]["avg_latency_ms"],
        ),
    )
    payload = {
        "timestamp_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "prompt_version": PROMPT_VERSION,
        "as_of_date": as_of_date,
        "models": model_list,
        "trials": trials,
        "recommended_model": ranked[0],
        "aggregates": aggregates,
        "results": trial_results,
    }

    json_path = out_dir / f"model_benchmark_{as_of_date}.json"
    md_path = out_dir / f"model_benchmark_{as_of_date}.md"
    _atomic_write(json_path, json.dumps(payload, indent=2) + "\n")
    _atomic_write(md_path, _render_benchmark_markdown(payload) + "\n")
    payload["json_path"] = str(json_path)
    payload["md_path"] = str(md_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark local Ollama models on Prompt v2.0.")
    parser.add_argument("--duckdb-path", type=Path, default=DEFAULT_DUCKDB_PATH)
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_BENCHMARK_MODELS))
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--base-url", type=str, default=DEFAULT_OLLAMA_URL)
    parser.add_argument("--mock-llm", action="store_true")
    args = parser.parse_args()

    res = run_model_benchmark(
        duckdb_path=args.duckdb_path,
        models=[m.strip() for m in args.models.split(",") if m.strip()],
        trials=args.trials,
        timeout=args.timeout,
        output_dir=args.output_dir,
        base_url=args.base_url,
        mock_llm=args.mock_llm,
    )
    print(f"Benchmark Complete (Prompt {res['prompt_version']}) | Recommended: {res['recommended_model']}")
    for m, agg in res["aggregates"].items():
        print(
            f"  {m}: pass_rate={agg['pass_rate']:.2f} | avg_score={agg['avg_score']:.2f}/100 | "
            f"avg_latency_ms={agg['avg_latency_ms']:.1f}"
        )
    print(f"Report MD:   {res['md_path']}")
    print(f"Report JSON: {res['json_path']}")


if __name__ == "__main__":
    main()
