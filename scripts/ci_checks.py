"""Canonical CI check runner shared by GitHub Actions and the local pre-push hook.

Every CI gate (lint, dependency audit, tests) is defined exactly once in this
stdlib-only script so that `.github/workflows/ci.yml` and `.githooks/pre-push`
cannot drift apart. Each step runs with `cwd=REPO_ROOT`, streams its output
live, and the runner fails fast on the first non-zero exit code.
"""

from __future__ import annotations

import argparse
import collections
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

REPO_ROOT = Path(__file__).resolve().parents[1]

STAGE_ORDER: tuple[str, ...] = ("lint", "audit", "test")

FAILURE_TAIL_LINES = 80


@dataclass(frozen=True)
class CheckStep:
    """A single CI gate command.

    `optional_skip_env` names an environment variable that, when set to "1",
    skips this step (used for the optional dependency audit).
    """

    name: str
    argv: tuple[str, ...]
    optional_skip_env: str | None = None


def _read_linux_mem_total_kb(meminfo_path: Path = Path("/proc/meminfo")) -> int | None:
    """Return the Linux `MemTotal` value in kB, or None when unavailable/unparseable."""
    try:
        lines = meminfo_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemTotal:"):
            fields = line.split()
            if len(fields) >= 2:
                try:
                    return int(fields[1])
                except ValueError:
                    return None
            return None
    return None


def resolve_pytest_workers(explicit_workers: str | None = None, mem_total_kb: int | None = None) -> str:
    """Pick a safe `-n` value for pytest-xdist based on memory pressure.

    An explicit override (CLI flag or IZVOR_PYTEST_WORKERS) always wins.
    Otherwise the Linux MemTotal drives sizing so memory-constrained hosts
    (e.g. a 3.7 GiB WSL2 VM) do not spawn 8 xdist workers that load spaCy /
    Presidio / LanceDB / pyarrow simultaneously and trip the OOM killer.
    """
    if explicit_workers is not None and explicit_workers.strip():
        return explicit_workers.strip()
    if mem_total_kb is None:
        return "auto"
    if mem_total_kb < 6 * 1024 * 1024:
        return "2"
    if mem_total_kb < 10 * 1024 * 1024:
        return "4"
    return "auto"


def build_stage_steps(
    python_executable: str,
    uv_executable: str | None,
    pytest_workers: str = "auto",
) -> dict[str, tuple[CheckStep, ...]]:
    """Build the canonical step list per stage.

    `python_executable` is the interpreter used for in-venv tools (ruff, mypy,
    pip_audit, pytest); `uv_executable` (or "uv" from PATH when None) is used
    for the lockfile consistency check. `pytest_workers` is the `-n` value
    passed to pytest-xdist (see `resolve_pytest_workers`).
    """
    uv = uv_executable or "uv"
    return {
        "lint": (
            CheckStep(name="uv lock --check", argv=(uv, "lock", "--check")),
            CheckStep(name="ruff check", argv=(python_executable, "-m", "ruff", "check", ".")),
            CheckStep(
                name="mypy",
                argv=(python_executable, "-m", "mypy", "engine"),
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
                argv=(python_executable, "-u", "-m", "pytest", "-n", pytest_workers, "--dist", "loadscope"),
            ),
        ),
    }


def _is_skipped(step: CheckStep, skip_audit: bool) -> bool:
    if step.optional_skip_env is None:
        return False
    if skip_audit:
        return True
    return os.environ.get(step.optional_skip_env) == "1"


def _run_step(
    step: CheckStep,
    *,
    failure_tail_lines: int = FAILURE_TAIL_LINES,
    stdout_stream: TextIO | None = None,
    stderr_stream: TextIO | None = None,
) -> int:
    """Run a single CI step, streaming output live and replaying the failure tail to stderr.

    Every line the subprocess emits is streamed live to `stdout_stream` (default
    `sys.stdout`) while the last `failure_tail_lines` lines are retained in a bounded
    deque. When the step exits non-zero, the retained tail is replayed to
    `stderr_stream` (default `sys.stderr`) so IDE Git Sync surfaces the failing
    pytest traceback even when the hook's stdout is hidden. On success nothing is
    written to stderr.
    """
    out = stdout_stream if stdout_stream is not None else sys.stdout
    err = stderr_stream if stderr_stream is not None else sys.stderr
    print(f"[ci-checks] running: {' '.join(step.argv)}", file=out, flush=True)
    try:
        proc = subprocess.Popen(
            step.argv,
            cwd=REPO_ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except FileNotFoundError:
        if Path(step.argv[0]).name == "uv":
            print(
                f"[ci-checks] error: '{step.argv[0]}' was not found on PATH. "
                "Install uv (https://docs.astral.sh/uv/) or ensure astral-sh/setup-uv ran, "
                "then re-run this stage.",
                file=err,
                flush=True,
            )
        else:
            print(
                f"[ci-checks] error: executable '{step.argv[0]}' was not found on PATH.",
                file=err,
                flush=True,
            )
        return 1

    tail: collections.deque[str] = collections.deque(maxlen=failure_tail_lines)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", file=out, flush=True)
        tail.append(line)
    returncode = proc.wait()

    if returncode != 0 and tail:
        print(
            f"[ci-checks] --- last {len(tail)} line(s) of failing step '{step.name}' output ---",
            file=err,
            flush=True,
        )
        for line in tail:
            print(line, end="", file=err, flush=True)
        print(f"[ci-checks] --- end of '{step.name}' output ---", file=err, flush=True)

    return returncode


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
    parser.add_argument(
        "--pytest-workers",
        default=None,
        help=(
            "Explicit pytest-xdist worker count for '-n' (also via IZVOR_PYTEST_WORKERS). "
            "When unset, sizing is memory-aware via /proc/meminfo (see resolve_pytest_workers)."
        ),
    )
    args = parser.parse_args(argv)

    stages = STAGE_ORDER if args.stage == "all" else (args.stage,)
    workers = resolve_pytest_workers(
        explicit_workers=args.pytest_workers or os.environ.get("IZVOR_PYTEST_WORKERS"),
        mem_total_kb=_read_linux_mem_total_kb(),
    )
    steps_by_stage = build_stage_steps(
        python_executable=sys.executable,
        uv_executable=shutil.which("uv"),
        pytest_workers=workers,
    )

    print(f"[ci-checks] python: {sys.version.split()[0]} ({sys.executable})", flush=True)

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
