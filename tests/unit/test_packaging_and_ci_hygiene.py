"""Static hygiene tests for reproducible packaging (uv.lock) and GitHub Actions CI."""

from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_uv_lockfile_exists_and_nonempty() -> None:
    lock_file = PROJECT_ROOT / "uv.lock"
    assert lock_file.exists(), "uv.lock is missing at repository root."
    content = lock_file.read_text(encoding="utf-8")
    assert "version =" in content
    assert "izvor" in content


def test_github_actions_ci_workflow_is_valid_and_complete() -> None:
    ci_file = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_file.exists(), ".github/workflows/ci.yml is missing."

    raw_text = ci_file.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)
    assert isinstance(data, dict)
    assert "jobs" in data and isinstance(data["jobs"], dict)

    jobs = data["jobs"]
    expected_stages = {
        "lint-and-typecheck": "lint",
        "dependency-audit": "audit",
        "test": "test",
    }
    for required_job, stage in expected_stages.items():
        assert required_job in jobs, f"CI workflow missing required job '{required_job}'."
        job = jobs[required_job]
        steps = [step for step in job.get("steps", []) if isinstance(step, dict)]
        uses = [step.get("uses", "") for step in steps]
        run_commands = [step.get("run", "") for step in steps]

        # Shared setup: checkout, uv, and frozen dependency sync must be preserved.
        assert "actions/checkout@v4" in uses, f"Job '{required_job}' must use actions/checkout@v4."
        assert "astral-sh/setup-uv@v5" in uses, f"Job '{required_job}' must use astral-sh/setup-uv@v5."
        assert any(
            "uv sync --frozen --group dev" in command for command in run_commands
        ), f"Job '{required_job}' must run 'uv sync --frozen --group dev'."

        # Each job must delegate its gate to the shared runner instead of duplicating raw commands.
        delegation = f"uv run --no-sync python scripts/ci_checks.py --stage {stage}"
        assert any(
            delegation in command for command in run_commands
        ), f"Job '{required_job}' must delegate to '{delegation}'."

    # Raw check commands must live only in scripts/ci_checks.py, never duplicated in the workflow.
    assert "ruff check ." not in raw_text
    assert "mypy engine/core" not in raw_text
    assert "pip-audit" not in raw_text
    assert "pytest -n auto --dist loadscope" not in raw_text

