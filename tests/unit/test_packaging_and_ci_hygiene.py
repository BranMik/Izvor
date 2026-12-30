"""Static hygiene tests for reproducible packaging (uv.lock) and GitHub Actions CI."""

from __future__ import annotations

import importlib.util
import io
import os
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_mypy_strict_full_engine_config() -> None:
    """pyproject.toml must enforce top-level strict mypy with follow_imports skip limited to litellm."""
    pyproject_path = PROJECT_ROOT / "pyproject.toml"
    assert pyproject_path.exists(), "pyproject.toml is missing at repository root."
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)

    mypy_cfg = data["tool"]["mypy"]
    assert mypy_cfg.get("strict") is True, "strict = true must be set at top-level [tool.mypy]."

    overrides = mypy_cfg.get("overrides", [])
    assert isinstance(overrides, list)

    # Positive: the follow_imports = "skip" override covers litellm only.
    skip_modules: set[str] = set()
    for override in overrides:
        assert isinstance(override, dict)
        assert "strict" not in override, (
            "strict must live at top-level [tool.mypy], not inside [[tool.mypy.overrides]]."
        )
        if override.get("follow_imports") == "skip":
            skip_modules.update(override.get("module", []))
    assert "litellm" in skip_modules, "follow_imports skip override must include 'litellm'."
    assert "litellm.*" in skip_modules, "follow_imports skip override must include 'litellm.*'."

    # Negative: internal packages must never be follow_imports-skipped (degrades cross-module
    # imports to Any on partial/phase-scoped mypy runs).
    for internal in ("services.*", "agents.*", "pipeline.*", "core.*"):
        assert internal not in skip_modules, (
            f"internal package '{internal}' must not be follow_imports-skipped: {sorted(skip_modules)}"
        )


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

    # CI triggers are scoped to the long-lived dev -> main workflow. PyYAML (YAML 1.1)
    # parses the bare `on:` key as boolean True, so look it up under either key.
    triggers = data.get("on") if "on" in data else data.get(True)
    assert isinstance(triggers, dict), "CI workflow must define 'on' triggers."
    push_branches = triggers["push"]["branches"]
    pr_branches = triggers["pull_request"]["branches"]
    assert push_branches == ["main", "dev"], (
        f"push triggers must be scoped to ['main', 'dev'], got {push_branches!r}."
    )
    assert pr_branches == ["main"], (
        f"pull_request triggers must target ['main'] only, got {pr_branches!r}."
    )
    assert "**" not in push_branches, "push triggers must not use the '**' wildcard."
    assert "**" not in pr_branches, "pull_request triggers must not use the '**' wildcard."

    # Concurrency cancels superseded non-main runs but never main runs.
    concurrency = data.get("concurrency")
    assert isinstance(concurrency, dict), "CI workflow must define a concurrency group."
    assert "github.workflow" in concurrency["group"]
    assert "github.event.pull_request.number || github.ref" in concurrency["group"]
    assert "github.ref != 'refs/heads/main'" in str(concurrency["cancel-in-progress"]), (
        "cancel-in-progress must never cancel main runs."
    )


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
    assert "PY -m mypy engine" in lint_cmds, (
        f"lint stage missing full-engine mypy gate: {lint_cmds}"
    )
    assert "PY -m mypy engine/core engine/orchestration/protocols.py" not in lint_cmds, (
        f"lint stage must no longer use the old partial mypy scope: {lint_cmds}"
    )
    assert not any(cmd.startswith("PY -m mypy engine/") for cmd in lint_cmds), (
        f"lint stage mypy gate must cover the full engine package, not a subpath: {lint_cmds}"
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
    assert "refs/heads/main" in hook_text, (
        ".githooks/pre-push must contain the fail-fast refs/heads/main guard."
    )
    assert hook_text.index("refs/heads/main") < hook_text.index("git archive --format=tar"), (
        ".githooks/pre-push must reject refs/heads/main before any CI dispatch (git archive)."
    )
    assert "refs/tags/*" in hook_text, (
        ".githooks/pre-push must skip tag refs (refs/tags/*) for CI parity with GitHub Actions."
    )
    assert hook_text.index("refs/heads/main") < hook_text.index("refs/tags/*") < hook_text.index(
        "git archive --format=tar"
    ), (
        ".githooks/pre-push must guard refs/heads/main first, then skip refs/tags/*, "
        "before any CI dispatch (git archive)."
    )
    assert "$HOME/.cache/izvor-prepush" in hook_text, (
        ".githooks/pre-push must place its workdir and run temp dir under disk-backed $HOME/.cache/izvor-prepush."
    )
    assert 'TMPDIR="$RUN_TMP"' in hook_text, (
        ".githooks/pre-push must pass disk-backed TMPDIR=\"$RUN_TMP\" into scrubbed env -i runs."
    )
    assert 'trap \'rm -rf "$RUN_ROOT"\'' in hook_text, (
        ".githooks/pre-push must clean up both workdir and run-scoped TMPDIR via trap."
    )
    assert "/tmp/izvor-prepush-" not in hook_text, (
        ".githooks/pre-push must not place workdirs on /tmp tmpfs."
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


def test_precommit_hook_blocks_main_and_allows_dev_and_detached(tmp_path) -> None:
    """Static + behavioral checks: .githooks/pre-commit blocks commits on main only."""
    hook_path = PROJECT_ROOT / ".githooks" / "pre-commit"
    assert hook_path.exists(), ".githooks/pre-commit is missing."
    raw_hook = hook_path.read_bytes()
    assert b"\r\n" not in raw_hook, ".githooks/pre-commit must have LF-only line endings (no CRLF)."
    hook_text = raw_hook.decode("utf-8")
    assert hook_text.startswith("#!/bin/sh"), "pre-commit must start with a '#!/bin/sh' shebang."
    assert "symbolic-ref" in hook_text, "pre-commit must resolve the current branch via symbolic-ref."

    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args], cwd=repo, capture_output=True, text=True, check=False
        )

    assert git("init", "-q", "-b", "main", ".").returncode == 0
    assert git("config", "user.email", "test@example.com").returncode == 0
    assert git("config", "user.name", "Test").returncode == 0
    assert git("config", "commit.gpgsign", "false").returncode == 0
    assert git("config", "core.hooksPath", (PROJECT_ROOT / ".githooks").as_posix()).returncode == 0

    tracked = repo / "file.txt"
    tracked.write_text("a\n", encoding="utf-8")
    assert git("add", "file.txt").returncode == 0
    blocked = git("commit", "-m", "on main")
    assert blocked.returncode != 0, "commit on 'main' must be blocked by the pre-commit hook."
    assert "Direct commits on 'main' are blocked" in blocked.stderr

    assert git("switch", "-c", "dev").returncode == 0
    tracked.write_text("b\n", encoding="utf-8")
    assert git("add", "file.txt").returncode == 0
    allowed = git("commit", "-m", "on dev")
    assert allowed.returncode == 0, f"commit on 'dev' must be allowed: {allowed.stderr}"

    assert git("checkout", "--detach", "HEAD").returncode == 0
    tracked.write_text("c\n", encoding="utf-8")
    assert git("add", "file.txt").returncode == 0
    detached = git("commit", "-m", "detached")
    assert detached.returncode == 0, f"commit on detached HEAD must be allowed: {detached.stderr}"


def _resolve_sh_path() -> str:
    """Resolve a POSIX shell for behavioral hook tests (Git for Windows fallback)."""
    sh_path = shutil.which("sh")
    if sh_path is not None:
        return sh_path
    git_path = shutil.which("git")
    assert git_path is not None, "cannot resolve a shell: neither sh nor git is on PATH."
    return str(Path(git_path).parents[1] / "bin" / "sh.exe")


def test_prepush_hook_failfast_blocks_main_before_ci(tmp_path) -> None:
    """Piped stdin lines prove the refs/heads/main guard fires before any CI dispatch."""
    hook_path = PROJECT_ROOT / ".githooks" / "pre-push"
    assert hook_path.exists(), ".githooks/pre-push is missing."

    sh_path = _resolve_sh_path()

    zero40 = "0" * 40
    oid = "1" * 40

    def run_hook(line: str) -> subprocess.CompletedProcess[bytes]:
        # Bytes on stdin: git feeds the hook LF-terminated lines, and text mode on
        # Windows would translate them to CRLF.
        return subprocess.run(
            [sh_path, str(hook_path)],
            input=line.encode("utf-8"),
            capture_output=True,
            cwd=tmp_path,
            check=False,
        )

    pushed_main = run_hook(f"refs/heads/main {oid} refs/heads/main {oid}\n")
    assert pushed_main.returncode != 0, "direct push of main must be rejected."
    assert "Direct pushes to 'main'" in pushed_main.stderr.decode("utf-8", errors="replace")
    assert b"Verifying pushed commit" not in pushed_main.stdout, (
        "fail-fast guard must fire before any 'Verifying pushed commit' CI dispatch."
    )

    dev_to_main = run_hook(f"refs/heads/dev {oid} refs/heads/main {oid}\n")
    assert dev_to_main.returncode != 0, "dev:main push must be rejected."
    assert "Direct pushes to 'main'" in dev_to_main.stderr.decode("utf-8", errors="replace")

    delete_main = run_hook(f"(delete) {zero40} refs/heads/main {oid}\n")
    assert delete_main.returncode != 0, "remote main deletion must be rejected."
    assert "Direct pushes to 'main'" in delete_main.stderr.decode("utf-8", errors="replace")

    delete_other = run_hook(f"(delete) {zero40} refs/heads/feat/temp {oid}\n")
    assert delete_other.returncode == 0, f"non-main deletion must pass the guard: {delete_other.stderr!r}"
    assert "skipping local CI checks" in delete_other.stdout.decode("utf-8", errors="replace")


def test_prepush_hook_skips_tag_refs_and_preserves_branch_guards(tmp_path) -> None:
    """Behavioral: refs/tags/* pushes skip local CI; the main guard still fires fail-fast.

    GIT_CEILING_DIRECTORIES confines git's repo discovery to tmp_path's parent so
    any non-skipping path fails cleanly at `git rev-parse --show-toplevel` instead
    of invoking WSL2 or touching the real repository (pure env var, no monkeypatch).
    """
    hook_path = PROJECT_ROOT / ".githooks" / "pre-push"
    assert hook_path.exists(), ".githooks/pre-push is missing."

    sh_path = _resolve_sh_path()
    zero40 = "0" * 40
    oid1 = "1" * 40
    oid2 = "2" * 40
    branch_oid = "a" * 40
    tag_oid = "b" * 40

    env = dict(os.environ)
    env["GIT_CEILING_DIRECTORIES"] = str(tmp_path.parent)

    def run_hook(stdin_text: str) -> subprocess.CompletedProcess[bytes]:
        # Bytes on stdin: git feeds the hook LF-terminated lines, and text mode on
        # Windows would translate them to CRLF.
        return subprocess.run(
            [sh_path, str(hook_path)],
            input=stdin_text.encode("utf-8"),
            capture_output=True,
            cwd=tmp_path,
            env=env,
            check=False,
        )

    def stdout_of(result: subprocess.CompletedProcess[bytes]) -> str:
        return result.stdout.decode("utf-8", errors="replace")

    def stderr_of(result: subprocess.CompletedProcess[bytes]) -> str:
        return result.stderr.decode("utf-8", errors="replace")

    # Positive — multi-tag push only: exits 0 via the tag-skip path, no CI dispatch.
    tags_only = run_hook(
        f"refs/tags/v0.10.0 {oid1} refs/tags/v0.10.0 {zero40}\n"
        f"refs/tags/v0.14.3 {oid2} refs/tags/v0.14.3 {zero40}\n"
    )
    assert tags_only.returncode == 0, f"tag-only push must skip CI cleanly: {stderr_of(tags_only)}"
    assert "Tag push only (refs/tags/*) — skipping local CI checks." in stdout_of(tags_only)
    assert "Verifying pushed commit" not in stdout_of(tags_only)

    # Positive — tag deletion only: exits 0, no CI dispatch.
    tag_delete = run_hook(f"(delete) {zero40} refs/tags/v0.10.0 {oid1}\n")
    assert tag_delete.returncode == 0, f"tag deletion must skip CI cleanly: {stderr_of(tag_delete)}"
    assert "skipping local CI checks" in stdout_of(tag_delete)
    assert "Verifying pushed commit" not in stdout_of(tag_delete)

    # Positive — mixed remote branch deletion + tag push: exits 0, no CI dispatch.
    mixed_delete = run_hook(
        f"(delete) {zero40} refs/heads/old {oid1}\n"
        f"refs/tags/v0.14.3 {oid2} refs/tags/v0.14.3 {zero40}\n"
    )
    assert mixed_delete.returncode == 0, f"delete+tag push must skip CI cleanly: {stderr_of(mixed_delete)}"
    assert "Tag push / remote deletion only — skipping local CI checks." in stdout_of(mixed_delete)
    assert "Verifying pushed commit" not in stdout_of(mixed_delete)

    # Positive — mixed branch + tags (push.followTags=true), both stdin orders:
    # the tag ref is skipped but the branch commit is still queued for CI, so the
    # hook must NOT exit 0 via a skip path (it fails later at repo discovery here).
    for label, stdin_text in (
        (
            "branch-first",
            f"refs/heads/dev {branch_oid} refs/heads/dev {zero40}\n"
            f"refs/tags/v0.10.0 {tag_oid} refs/tags/v0.10.0 {zero40}\n",
        ),
        (
            "tag-first",
            f"refs/tags/v0.10.0 {tag_oid} refs/tags/v0.10.0 {zero40}\n"
            f"refs/heads/dev {branch_oid} refs/heads/dev {zero40}\n",
        ),
    ):
        mixed = run_hook(stdin_text)
        assert mixed.returncode != 0, f"{label}: mixed push must not exit 0 via a tag-skip path"
        mixed_stdout = stdout_of(mixed)
        assert "Skipping CI for tag ref(s) (refs/tags/*)" in mixed_stdout, (
            f"{label}: mixed push must announce the tag skip: {mixed_stdout!r}"
        )
        assert branch_oid in mixed_stdout, f"{label}: branch oid must be queued for CI: {mixed_stdout!r}"
        assert tag_oid not in mixed_stdout, f"{label}: tag oid must not be queued for CI: {mixed_stdout!r}"
        assert "Tag push only" not in mixed_stdout and "deletion only" not in mixed_stdout, (
            f"{label}: mixed push must not take an exit-0 skip path: {mixed_stdout!r}"
        )

    # Negative — tag pushed to refs/heads/main: fail-fast guard fires first.
    tag_to_main = run_hook(f"refs/tags/v0.14.3 {tag_oid} refs/heads/main {branch_oid}\n")
    assert tag_to_main.returncode != 0, "tag-to-main push must be rejected."
    assert "Direct pushes to 'main'" in stderr_of(tag_to_main)
    assert "Verifying pushed commit" not in stdout_of(tag_to_main)

    # Negative — tag line followed by refs/heads/main: the tag skip must not
    # short-circuit the fail-fast main guard.
    tag_then_main = run_hook(
        f"refs/tags/v0.10.0 {tag_oid} refs/tags/v0.10.0 {zero40}\n"
        f"refs/heads/main {branch_oid} refs/heads/main {branch_oid}\n"
    )
    assert tag_then_main.returncode != 0, "main guard must fire even after a tag line."
    assert "Direct pushes to 'main'" in stderr_of(tag_then_main)
    assert "skipping local CI checks" not in stdout_of(tag_then_main)
    assert "Verifying pushed commit" not in stdout_of(tag_then_main)

    # Negative — tag pushed onto a non-main remote branch (refs/tags/v0.14.3:refs/heads/dev):
    # matching is done on remote_ref, so this is NOT skipped and runs CI.
    tag_to_dev = run_hook(f"refs/tags/v0.14.3 {tag_oid} refs/heads/dev {zero40}\n")
    assert tag_to_dev.returncode != 0, "tag-to-branch push must not exit 0 via a tag-skip path."
    tag_to_dev_stdout = stdout_of(tag_to_dev)
    assert "skipping local CI checks" not in tag_to_dev_stdout
    assert "Skipping CI for tag ref(s)" not in tag_to_dev_stdout


def _load_ci_checks_module():
    """Load scripts/ci_checks.py as a module (shared by _run_step tests)."""
    runner_path = PROJECT_ROOT / "scripts" / "ci_checks.py"
    assert runner_path.exists(), "scripts/ci_checks.py is missing."
    spec = importlib.util.spec_from_file_location("ci_checks_run_step", runner_path)
    assert spec is not None and spec.loader is not None, "cannot load scripts/ci_checks.py as a module."
    ci_checks = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = ci_checks
    spec.loader.exec_module(ci_checks)
    return ci_checks


def test_ci_run_step_replays_failure_tail_to_stderr():
    """T-2.1 Positive (failure): a subprocess printing 10 lines and exiting 1 with
    failure_tail_lines=5 streams all 10 lines to stdout, replays only the last 5
    (plus header/footer) to stderr, and returns 1."""
    ci_checks = _load_ci_checks_module()

    script = (
        "import sys\n"
        "for i in range(1, 11):\n"
        "    print(f'line {i}')\n"
        "print('FAILED tests/unit/test_example.py::test_boom')\n"
        "sys.exit(1)\n"
    )
    step = ci_checks.CheckStep(name="pytest", argv=(sys.executable, "-c", script))
    stdout_stream = io.StringIO()
    stderr_stream = io.StringIO()

    returncode = ci_checks._run_step(
        step,
        failure_tail_lines=5,
        stdout_stream=stdout_stream,
        stderr_stream=stderr_stream,
    )

    assert returncode == 1, f"expected return code 1, got {returncode}"

    stdout_text = stdout_stream.getvalue()
    # All 11 lines (10 numbered + FAILED line) must appear in stdout.
    for i in range(1, 11):
        assert f"line {i}\n" in stdout_text, f"stdout missing 'line {i}': {stdout_text!r}"
    assert "FAILED tests/unit/test_example.py::test_boom\n" in stdout_text

    stderr_text = stderr_stream.getvalue()
    # Header + footer must be present.
    assert "--- last 5 line(s) of failing step 'pytest' output ---" in stderr_text
    assert "--- end of 'pytest' output ---" in stderr_text
    # The last 5 lines (lines 7-10 + FAILED) must be in stderr.
    assert "line 7\n" in stderr_text
    assert "line 8\n" in stderr_text
    assert "line 9\n" in stderr_text
    assert "line 10\n" in stderr_text
    assert "FAILED tests/unit/test_example.py::test_boom\n" in stderr_text
    # Lines 1-6 must NOT be in the stderr tail.
    assert "line 1\n" not in stderr_text
    assert "line 2\n" not in stderr_text
    assert "line 3\n" not in stderr_text
    assert "line 4\n" not in stderr_text
    assert "line 5\n" not in stderr_text
    assert "line 6\n" not in stderr_text


def test_ci_run_step_success_writes_nothing_to_stderr():
    """T-2.1 Negative (success): a subprocess exiting 0 streams output to stdout,
    writes nothing to stderr, and returns 0."""
    ci_checks = _load_ci_checks_module()

    script = "print('all good')\n"
    step = ci_checks.CheckStep(name="ruff check", argv=(sys.executable, "-c", script))
    stdout_stream = io.StringIO()
    stderr_stream = io.StringIO()

    returncode = ci_checks._run_step(
        step,
        stdout_stream=stdout_stream,
        stderr_stream=stderr_stream,
    )

    assert returncode == 0, f"expected return code 0, got {returncode}"
    assert "all good\n" in stdout_stream.getvalue()
    assert stderr_stream.getvalue() == "", (
        f"stderr must be empty on success, got: {stderr_stream.getvalue()!r}"
    )


def test_ci_run_step_missing_executable_returns_1_with_actionable_error():
    """T-2.1 Boundary: a nonexistent executable triggers the FileNotFoundError path,
    writes an actionable error to stderr, and returns 1."""
    ci_checks = _load_ci_checks_module()

    step = ci_checks.CheckStep(
        name="nonexistent-tool",
        argv=("nonexistent-executable-xyz-12345", "--version"),
    )
    stdout_stream = io.StringIO()
    stderr_stream = io.StringIO()

    returncode = ci_checks._run_step(
        step,
        stdout_stream=stdout_stream,
        stderr_stream=stderr_stream,
    )

    assert returncode == 1, f"expected return code 1, got {returncode}"
    stderr_text = stderr_stream.getvalue()
    assert "not found on PATH" in stderr_text, f"expected actionable error, got: {stderr_text!r}"
    assert "nonexistent-executable-xyz-12345" in stderr_text


def test_prepush_hook_logs_python_version_and_stays_lf_only():
    """T-2.1 Boundary: .githooks/pre-push remains LF-only and logs the clean-Linux
    venv Python version before invoking scripts/ci_checks.py."""
    hook_path = PROJECT_ROOT / ".githooks" / "pre-push"
    assert hook_path.exists(), ".githooks/pre-push is missing."
    raw_hook = hook_path.read_bytes()
    assert b"\r\n" not in raw_hook, ".githooks/pre-push must have LF-only line endings (no CRLF)."
    hook_text = raw_hook.decode("utf-8")
    assert "python --version" in hook_text, (
        ".githooks/pre-push must log the clean-Linux venv Python version (python --version)."
    )
    assert "[pre-push] ($OID) python:" in hook_text, (
        ".githooks/pre-push must emit a '[pre-push] ($OID) python:' banner."
    )

