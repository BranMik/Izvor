"""Canonical CI check runner shared by GitHub Actions and the local pre-push hook.

Every CI gate (lint, dependency audit, tests) is defined exactly once in this
stdlib-only script so that `.github/workflows/ci.yml` and `.githooks/pre-push`
cannot drift apart. Each step runs with `cwd=REPO_ROOT`, streams its output
live, and the runner fails fast on the first non-zero exit code.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGE_ORDER: tuple[str, ...] = ("lint", "audit", "test")


@dataclass(frozen=True)
class CheckStep:
    """A single CI gate command.

    `optional_skip_env` names an environment variable that, when set to "1",
    skips this step (used for the optional dependency audit).
    """

    name: str
    argv: tuple[str, ...]
    optional_skip_env: str | None = None


def build_stage_steps(python_executable: str, uv_executable: str | None) -> dict[str, tuple[CheckStep, ...]]:
    """Build the canonical step list per stage.

    `python_executable` is the interpreter used for in-venv tools (ruff, mypy,
    pip_audit, pytest); `uv_executable` (or "uv" from PATH when None) is used
    for the lockfile consistency check.
    """
    uv = uv_executable or "uv"
    return {
        "lint": (
            CheckStep(name="uv lock --check", argv=(uv, "lock", "--check")),
            CheckStep(name="ruff check", argv=(python_executable, "-m", "ruff", "check", ".")),
            CheckStep(
                name="mypy",
                argv=(python_executable, "-m", "mypy", "engine/core", "engine/orchestration/protocols.py"),
            ),
        ),
        "audit": (
            CheckStep(
                name="pip-audit",
                argv=(python_executable, "-m", "pip_audit", "--progress-spinner", "off"),
                optional_skip_env="SKIP_PIP_AUDIT",
            ),
        ),
        "test": (
            CheckStep(
                name="pytest",
                argv=(python_executable, "-u", "-m", "pytest", "-n", "auto", "--dist", "loadscope"),
            ),
        ),
    }


def _is_skipped(step: CheckStep, skip_audit: bool) -> bool:
    if step.optional_skip_env is None:
        return False
    if skip_audit:
        return True
    return os.environ.get(step.optional_skip_env) == "1"


def _run_step(step: CheckStep) -> int:
    print(f"[ci-checks] running: {' '.join(step.argv)}", flush=True)
    try:
        result = subprocess.run(step.argv, cwd=REPO_ROOT, check=False)
    except FileNotFoundError:
        if Path(step.argv[0]).name == "uv":
            print(
                f"[ci-checks] error: '{step.argv[0]}' was not found on PATH. "
                "Install uv (https://docs.astral.sh/uv/) or ensure astral-sh/setup-uv ran, "
                "then re-run this stage.",
                file=sys.stderr,
                flush=True,
            )
        else:
            print(
                f"[ci-checks] error: executable '{step.argv[0]}' was not found on PATH.",
                file=sys.stderr,
                flush=True,
            )
        return 1
    return result.returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CI check stages (single source of truth for GitHub Actions and the pre-push hook)."
    )
    parser.add_argument(
        "--stage",
        choices=[*STAGE_ORDER, "all"],
        default="all",
        help="Which stage to run (default: all).",
    )
    parser.add_argument(
        "--skip-audit",
        action="store_true",
        help="Skip the optional dependency audit step (same as SKIP_PIP_AUDIT=1).",
    )
    args = parser.parse_args(argv)

    stages = STAGE_ORDER if args.stage == "all" else (args.stage,)
    steps_by_stage = build_stage_steps(python_executable=sys.executable, uv_executable=shutil.which("uv"))

    for stage in stages:
        print(f"[ci-checks] === stage '{stage}' ===", flush=True)
        for step in steps_by_stage[stage]:
            if _is_skipped(step, skip_audit=args.skip_audit):
                print(f"[ci-checks] skipping optional step '{step.name}'", flush=True)
                continue
            returncode = _run_step(step)
            if returncode != 0:
                print(
                    f"[ci-checks] FAILED: step '{step.name}' exited with code {returncode} "
                    f"(stage '{stage}'). Fix the failure above and re-run.",
                    file=sys.stderr,
                    flush=True,
                )
                return returncode if returncode > 0 else 1
    print("[ci-checks] all requested stages passed.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
