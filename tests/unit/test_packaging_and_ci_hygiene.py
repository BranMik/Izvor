"""Static hygiene tests for reproducible packaging (uv.lock) and GitHub Actions CI."""

from __future__ import annotations

import importlib.util
import sys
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


def test_shared_ci_runner_and_prepush_hook_parity() -> None:
    """scripts/ci_checks.py defines every CI gate once; .githooks/pre-push must invoke the same runner."""
    runner_path = PROJECT_ROOT / "scripts" / "ci_checks.py"
    assert runner_path.exists(), "scripts/ci_checks.py is missing."
    spec = importlib.util.spec_from_file_location("ci_checks", runner_path)
    assert spec is not None and spec.loader is not None, "cannot load scripts/ci_checks.py as a module."
    ci_checks = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ci_checks
    spec.loader.exec_module(ci_checks)

    stages = ci_checks.build_stage_steps(python_executable="PY", uv_executable=None)
    assert set(stages) == {"lint", "audit", "test"}, f"unexpected stages: {sorted(stages)}"

    lint_cmds = [" ".join(step.argv) for step in stages["lint"]]
    assert "uv lock --check" in lint_cmds, f"lint stage missing 'uv lock --check': {lint_cmds}"
    assert "PY -m ruff check ." in lint_cmds, f"lint stage missing 'ruff check .': {lint_cmds}"
    assert "PY -m mypy engine/core engine/orchestration/protocols.py" in lint_cmds, (
        f"lint stage missing mypy gate: {lint_cmds}"
    )

    audit_cmds = [" ".join(step.argv) for step in stages["audit"]]
    assert any("pip_audit" in cmd for cmd in audit_cmds), f"audit stage missing pip_audit: {audit_cmds}"

    test_cmds = [" ".join(step.argv) for step in stages["test"]]
    assert "PY -u -m pytest -n auto --dist loadscope" in test_cmds, (
        f"test stage missing 'pytest -n auto --dist loadscope': {test_cmds}"
    )

    hook_path = PROJECT_ROOT / ".githooks" / "pre-push"
    assert hook_path.exists(), ".githooks/pre-push is missing."
    raw_hook = hook_path.read_bytes()
    assert b"\r\n" not in raw_hook, ".githooks/pre-push must have LF-only line endings (no CRLF)."
    hook_text = raw_hook.decode("utf-8")
    assert "scripts/ci_checks.py --stage all" in hook_text, "pre-push hook must run the shared runner (--stage all)."
    assert "git archive --format=tar" in hook_text, "pre-push hook must export commit snapshots via git archive."
    assert "env -i" in hook_text, "pre-push hook must scrub the inherited environment with env -i."
    assert "uv sync --frozen --group dev" in hook_text, "pre-push hook must run 'uv sync --frozen --group dev'."
    assert "--exec /bin/bash" in hook_text, (
        ".githooks/pre-push must invoke WSL2 via raw exec '--exec /bin/bash' "
        "(never '-- bash -c \"$RUNNER\"', which WSL's default shell layer re-parses and mangles)."
    )
    assert "base64" in hook_text, (
        ".githooks/pre-push must transport the multiline runner base64-encoded "
        "so wsl.exe never re-parses it."
    )
    assert "-- bash -c" not in hook_text, (
        ".githooks/pre-push must never use '-- bash -c' (the shell-mangling WSL invocation)."
    )


def test_ci_runner_memory_aware_pytest_worker_sizing(tmp_path) -> None:
    """resolve_pytest_workers sizes pytest-xdist by memory; explicit overrides win (pure DI, no monkeypatch)."""
    runner_path = PROJECT_ROOT / "scripts" / "ci_checks.py"
    assert runner_path.exists(), "scripts/ci_checks.py is missing."
    spec = importlib.util.spec_from_file_location("ci_checks_workers", runner_path)
    assert spec is not None and spec.loader is not None, "cannot load scripts/ci_checks.py as a module."
    ci_checks = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ci_checks
    spec.loader.exec_module(ci_checks)

    resolve = ci_checks.resolve_pytest_workers
    assert resolve(None, 3_917_444) == "2", "3.7 GiB WSL2 VM must cap xdist at 2 workers."
    assert resolve(None, 8 * 1024 * 1024) == "4", "8 GiB host must cap xdist at 4 workers."
    assert resolve(None, 16 * 1024 * 1024) == "auto", "16 GiB CI runner must keep '-n auto'."
    assert resolve(None, None) == "auto", "no /proc/meminfo (non-Linux) must fall back to 'auto'."
    assert resolve("3", 3_917_444) == "3", "explicit worker override must win over memory sizing."
    assert resolve("  5  ", None) == "5", "explicit override must be stripped and win even without meminfo."
    assert resolve("", 3_917_444) == "2", "empty override must fall through to memory-aware sizing."
    assert resolve(None, 6 * 1024 * 1024) == "4", "6 GiB boundary belongs to the 4-worker tier."
    assert resolve(None, 10 * 1024 * 1024) == "auto", "10 GiB boundary belongs to the auto tier."

    read_mem = ci_checks._read_linux_mem_total_kb
    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text("MemTotal:        3917444 kB\nMemFree:          123456 kB\n", encoding="utf-8")
    assert read_mem(fake_meminfo) == 3_917_444, "MemTotal line must parse to its kB value."
    assert read_mem(tmp_path / "missing") is None, "missing meminfo file must yield None."
    bad_meminfo = tmp_path / "bad-meminfo"
    bad_meminfo.write_text("MemTotal: not-a-number kB\n", encoding="utf-8")
    assert read_mem(bad_meminfo) is None, "unparseable MemTotal must yield None."

    steps = ci_checks.build_stage_steps(python_executable="PY", uv_executable=None, pytest_workers="2")
    test_argv = steps["test"][0].argv
    assert "-n" in test_argv and "2" in test_argv, f"test stage must pass '-n 2': {test_argv}"
    assert "--dist" in test_argv and "loadscope" in test_argv, f"test stage must keep loadscope: {test_argv}"

    default_steps = ci_checks.build_stage_steps(python_executable="PY", uv_executable=None)
    default_argv = default_steps["test"][0].argv
    assert "auto" in default_argv, f"default worker sizing must stay 'auto': {default_argv}"

