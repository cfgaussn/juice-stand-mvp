"""Phase 7 GitHub Actions CI contract and pre-publication repository hygiene tests."""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
USER_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")
FORBIDDEN_TRACKED_PATTERNS = (
    ".env",
    "*.duckdb",
    "*.sqlite",
    "reports/dashboard.html",
    "reports/memos/*.md",
    "data/raw/*.json",
    "data/raw/*.csv",
)


def _git_tracked_files() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


def test_ci_workflow_yaml_and_required_gates() -> None:
    """ADV-1: CI workflow YAML is valid and includes all mandatory verification gates."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"

    data = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)

    # PyYAML parses bare YAML key 'on' as boolean True in YAML 1.1
    triggers = data.get("on", data.get(True))
    assert isinstance(triggers, dict)
    assert "push" in triggers
    assert "pull_request" in triggers

    verify_job = data["jobs"]["verify"]
    assert verify_job["runs-on"] == "ubuntu-latest"

    steps = verify_job["steps"]
    assert any(
        str(step.get("with", {}).get("python-version")) == "3.12"
        for step in steps
        if isinstance(step, dict)
    )
    all_runs = "\n".join(str(step.get("run", "")) for step in steps if isinstance(step, dict))
    for required_cmd in (
        "pip install -r requirements.txt",
        "ruff check src tests",
        "pytest -vv",
        "src/run_all.py --offline --mock-llm",
    ):
        assert required_cmd in all_runs, f"Missing required CI command: {required_cmd}"


def test_no_hardcoded_local_user_paths_in_tracked_files() -> None:
    """ADV-2: Zero tracked text files contain hardcoded personal home directory paths."""
    violations: list[str] = []
    for rel_path in _git_tracked_files():
        file_path = REPO_ROOT / rel_path
        if not file_path.is_file():
            continue
        try:
            content = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if USER_PATH_RE.search(line):
                violations.append(f"{rel_path}:{lineno}")

    assert violations == [], f"Hardcoded local user paths detected: {violations}"


def test_no_runtime_databases_memos_or_secrets_tracked() -> None:
    """ADV-3: Zero secrets, runtime DBs, caches, or generated memos/dashboards are tracked."""
    violations: list[str] = []
    for rel_path in _git_tracked_files():
        name = Path(rel_path).name
        for pattern in FORBIDDEN_TRACKED_PATTERNS:
            if fnmatch.fnmatch(rel_path, pattern) or (
                "/" not in pattern and fnmatch.fnmatch(name, pattern)
            ):
                violations.append(f"{rel_path} (matched {pattern})")
                break

    assert violations == [], f"Forbidden runtime/secret files tracked in Git: {violations}"


PORTFOLIO_REQUIRED_PATHS = (
    "src/init_db.py",
    "src/ingest/load_weather.py",
    "src/ingest/load_pos.py",
    "src/pipeline/forecast_demand.py",
    "src/pipeline/optimize_inventory.py",
    "src/pipeline/simulate_fefo.py",
    "src/pipeline/cashflow_model.py",
    "src/pipeline/build_dashboard.py",
    "src/agent/memo_agent.py",
    "src/agent/hitl_cli.py",
    "src/agent/benchmark_models.py",
    "src/run_all.py",
    "config/assumptions.yaml",
    "docs/WORKFLOW.md",
    ".github/workflows/ci.yml",
    "LICENSE",
)


def test_portfolio_license_and_readme_contract() -> None:
    """ADV-4: MIT LICENSE, reconciled README metrics/badges, and valid Repository Map paths."""
    license_path = REPO_ROOT / "LICENSE"
    assert license_path.is_file(), "Missing LICENSE at repository root"
    license_text = license_path.read_text(encoding="utf-8")
    assert "MIT License" in license_text
    assert "Permission is hereby granted, free of charge" in license_text

    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file(), "Missing README.md at repository root"
    readme_text = readme_path.read_text(encoding="utf-8")

    assert (
        "https://github.com/cfgaussn/juice-stand-mvp/actions/workflows/ci.yml/badge.svg"
        in readme_text
    ), "Missing live CI badge URL in README.md"
    assert "(LICENSE)" in readme_text, "Missing link to LICENSE in README.md"

    for stale in ("4 inline SVG charts", "Phases 0–7", "Phases 0-7"):
        assert stale not in readme_text, f"Stale documentation string found in README.md: {stale}"

    assert "5 inline" in readme_text, "README.md must document 5 inline SVG charts"
    assert (
        "Phases 0–11" in readme_text or "Phases 0-11" in readme_text
    ), "README.md must document Phases 0–11 test suite"

    missing_paths = [
        rel_path for rel_path in PORTFOLIO_REQUIRED_PATHS if not (REPO_ROOT / rel_path).is_file()
    ]
    assert missing_paths == [], f"Repository Map paths missing on disk: {missing_paths}"
