"""Unit tests for scripts/start_server.py and the start_server wrapper scripts.

All tests use pure dependency injection (tmp_path, fake popen/which callables);
no monkeypatch.setattr on module constants, paths, or singletons.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
_START_SERVER_PATH = SCRIPTS_DIR / "start_server.py"


def _load_start_server_module() -> Any:
    spec = importlib.util.spec_from_file_location("start_server", _START_SERVER_PATH)
    assert spec is not None and spec.loader is not None, "cannot load scripts/start_server.py as a module."
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


start_server = _load_start_server_module()


def _parse_args(*argv: str) -> Any:
    return start_server.build_arg_parser().parse_args(list(argv))


def _write_env(tmp_path: Path, content: str) -> Path:
    env_path = tmp_path / ".env"
    env_path.write_text(content, encoding="utf-8")
    return env_path


class FakeProc:
    """Minimal subprocess.Popen stand-in for dependency-injected launcher tests."""

    def __init__(
        self,
        argv: list[str],
        env: dict[str, str] | None = None,
        *,
        exit_code: int | None = None,
        wait_error: BaseException | None = None,
    ) -> None:
        self.argv = list(argv)
        self.env = dict(env) if env else {}
        self._exit_code = exit_code  # None means "still running"
        self._wait_error = wait_error
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self) -> int | None:
        return self._exit_code

    def terminate(self) -> None:
        self.terminate_calls += 1
        if self._exit_code is None:
            self._exit_code = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls += 1
        if self._wait_error is not None:
            error, self._wait_error = self._wait_error, None
            raise error
        return self._exit_code if self._exit_code is not None else 0


# ---------------------------------------------------------------------------
# parse_env_file
# ---------------------------------------------------------------------------


def test_parse_env_file_missing_returns_empty(tmp_path: Path) -> None:
    assert start_server.parse_env_file(tmp_path / ".env") == {}


def test_parse_env_file_ignores_comments_blank_lines_and_junk(tmp_path: Path) -> None:
    env_path = _write_env(
        tmp_path,
        "# a comment line\n"
        "\n"
        "   \n"
        "no equals sign here\n"
        "=value-with-empty-key\n"
        "PORT=8000\n",
    )
    assert start_server.parse_env_file(env_path) == {"PORT": "8000"}


def test_parse_env_file_unquoted_values_and_inline_comments(tmp_path: Path) -> None:
    env_path = _write_env(
        tmp_path,
        "PORT=8000 # local port\n"
        "TOKEN=abc#123\n"
        "TABBED=value\t# tab comment\n"
        "TRAILING=keepme   \n",
    )
    parsed = start_server.parse_env_file(env_path)
    assert parsed["PORT"] == "8000"
    assert parsed["TOKEN"] == "abc#123"  # '#' not preceded by whitespace is preserved
    assert parsed["TABBED"] == "value"
    assert parsed["TRAILING"] == "keepme"


def test_parse_env_file_quoted_values(tmp_path: Path) -> None:
    env_path = _write_env(
        tmp_path,
        'DOUBLE="va=lue # not a comment" trailing junk ignored\n'
        "SINGLE='single # kept'\n"
        'ESCAPED="a\\"b"\n'
        "EMPTY=\n",
    )
    parsed = start_server.parse_env_file(env_path)
    assert parsed["DOUBLE"] == "va=lue # not a comment"
    assert parsed["SINGLE"] == "single # kept"
    assert parsed["ESCAPED"] == 'a"b'
    assert parsed["EMPTY"] == ""


def test_parse_env_file_export_prefix(tmp_path: Path) -> None:
    env_path = _write_env(tmp_path, 'export PORT=9000\nexport QUOTED="x"\n')
    parsed = start_server.parse_env_file(env_path)
    assert parsed == {"PORT": "9000", "QUOTED": "x"}


# ---------------------------------------------------------------------------
# resolve_launch_config + build_tunnel_invocation
# ---------------------------------------------------------------------------


def test_token_mode_from_env_file_never_leaks_token_into_argv(tmp_path: Path) -> None:
    _write_env(tmp_path, "CLOUDFLARE_TUNNEL_TOKEN=secret-token-123\nPORT=8000\n")
    config = start_server.resolve_launch_config(_parse_args(), tmp_path, {})
    assert config.tunnel_mode == "token"
    assert config.tunnel_token == "secret-token-123"
    assert config.port == 8000

    invocation = start_server.build_tunnel_invocation(config, {})
    assert invocation is not None
    argv, tunnel_env = invocation
    assert argv == ["cloudflared", "tunnel", "run"]
    assert tunnel_env["TUNNEL_TOKEN"] == "secret-token-123"
    assert "--token" not in argv
    assert all("secret-token-123" not in part for part in argv)


def test_process_env_overrides_env_file(tmp_path: Path) -> None:
    _write_env(tmp_path, "PORT=9000\nCLOUDFLARE_TUNNEL_TOKEN=file-token\n")
    config = start_server.resolve_launch_config(
        _parse_args(), tmp_path, {"PORT": "7000", "CLOUDFLARE_TUNNEL_TOKEN": "process-token"}
    )
    assert config.port == 7000
    assert config.tunnel_token == "process-token"


def test_cli_port_and_host_override_env(tmp_path: Path) -> None:
    _write_env(tmp_path, "PORT=9000\n")
    config = start_server.resolve_launch_config(_parse_args("--port", "9001", "--host", "0.0.0.0"), tmp_path, {})
    assert config.port == 9001
    assert config.host == "0.0.0.0"


def test_named_tunnel_mode_strips_stale_token_env(tmp_path: Path) -> None:
    _write_env(tmp_path, "CLOUDFLARE_TUNNEL_NAME=izvor-hub\n")
    config = start_server.resolve_launch_config(_parse_args(), tmp_path, {})
    assert config.tunnel_mode == "named"
    assert config.tunnel_name == "izvor-hub"

    invocation = start_server.build_tunnel_invocation(config, {"TUNNEL_TOKEN": "stale"})
    assert invocation is not None
    argv, tunnel_env = invocation
    assert argv == ["cloudflared", "tunnel", "run", "--url", "http://127.0.0.1:8000", "izvor-hub"]
    assert "TUNNEL_TOKEN" not in tunnel_env


def test_quick_tunnel_fallback_when_no_token_or_name(tmp_path: Path) -> None:
    config = start_server.resolve_launch_config(_parse_args(), tmp_path, {})
    assert config.tunnel_mode == "quick"

    invocation = start_server.build_tunnel_invocation(config, {"TUNNEL_TOKEN": "stale"})
    assert invocation is not None
    argv, tunnel_env = invocation
    assert argv == ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"]
    assert "TUNNEL_TOKEN" not in tunnel_env


def test_no_tunnel_flag_disables_tunnel(tmp_path: Path) -> None:
    _write_env(tmp_path, "CLOUDFLARE_TUNNEL_TOKEN=secret\nCLOUDFLARE_TUNNEL_NAME=izvor-hub\n")
    config = start_server.resolve_launch_config(_parse_args("--no-tunnel"), tmp_path, {})
    assert config.tunnel_mode == "none"
    assert config.tunnel_token is None
    assert config.tunnel_name is None
    assert start_server.build_tunnel_invocation(config, {}) is None


@pytest.mark.parametrize("env_key", ["ENVIRONMENT", "IZVOR_ENV", "APP_ENV"])
@pytest.mark.parametrize("env_value", ["production", "Production", "PRODUCTION"])
def test_production_environment_disables_reload_by_default(tmp_path: Path, env_key: str, env_value: str) -> None:
    config = start_server.resolve_launch_config(_parse_args(), tmp_path, {env_key: env_value})
    assert config.reload is False


def test_reload_default_and_explicit_overrides(tmp_path: Path) -> None:
    assert start_server.resolve_launch_config(_parse_args(), tmp_path, {}).reload is True
    assert start_server.resolve_launch_config(_parse_args(), tmp_path, {"ENVIRONMENT": "development"}).reload is True
    # Explicit flags win over the environment-derived default.
    assert (
        start_server.resolve_launch_config(_parse_args("--reload"), tmp_path, {"ENVIRONMENT": "production"}).reload
        is True
    )
    assert start_server.resolve_launch_config(_parse_args("--no-reload"), tmp_path, {}).reload is False


def test_build_uvicorn_command_with_and_without_reload(tmp_path: Path) -> None:
    base = {"repo_root": tmp_path, "host": "0.0.0.0", "port": 9000, "tunnel_mode": "none"}
    with_reload = start_server.LaunchConfig(**base, reload=True)
    assert start_server.build_uvicorn_command(with_reload, "python") == [
        "python",
        "-m",
        "uvicorn",
        "main:app",
        "--app-dir",
        str(tmp_path),
        "--host",
        "0.0.0.0",
        "--port",
        "9000",
        "--reload",
    ]
    without_reload = start_server.LaunchConfig(**base, reload=False)
    assert "--reload" not in start_server.build_uvicorn_command(without_reload, "python")


# ---------------------------------------------------------------------------
# Negative & boundary: invalid ports and placeholder tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_port", ["abc", "0", "70000", "65536", "-1", "12.5"])
def test_resolve_launch_config_invalid_port_raises(tmp_path: Path, bad_port: str) -> None:
    with pytest.raises(ValueError, match="PORT"):
        start_server.resolve_launch_config(_parse_args(), tmp_path, {"PORT": bad_port})


def test_empty_port_env_var_falls_back_to_default(tmp_path: Path) -> None:
    # An empty PORT is treated as unset (first-non-empty lookup semantics).
    config = start_server.resolve_launch_config(_parse_args(), tmp_path, {"PORT": ""})
    assert config.port == 8000


@pytest.mark.parametrize("bad_port", ["abc", "0", "70000"])
def test_run_launcher_invalid_port_returns_exit_code_2(tmp_path: Path, capsys: Any, bad_port: str) -> None:
    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={"PORT": bad_port},
        which=lambda _name: "/usr/bin/cloudflared",
        popen=lambda *a, **k: FakeProc(["unexpected"]),
    )
    assert result == 2
    assert "Configuration error" in capsys.readouterr().err


@pytest.mark.parametrize(
    "placeholder",
    ["[YOUR_SECRET_CLOUDFLARE_TOKEN]", "<your-token>", "your-cloudflare-tunnel-token", "change-me"],
)
def test_placeholder_token_rejected(tmp_path: Path, placeholder: str) -> None:
    with pytest.raises(ValueError, match="placeholder"):
        start_server.resolve_launch_config(_parse_args(), tmp_path, {"CLOUDFLARE_TUNNEL_TOKEN": placeholder})


def test_run_launcher_placeholder_token_returns_exit_code_2(tmp_path: Path, capsys: Any) -> None:
    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={"CLOUDFLARE_TUNNEL_TOKEN": "[YOUR_SECRET_CLOUDFLARE_TOKEN]"},
        which=lambda _name: "/usr/bin/cloudflared",
        popen=lambda *a, **k: FakeProc(["unexpected"]),
    )
    assert result == 2
    assert "placeholder" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# run_launcher supervision (fake popen / which)
# ---------------------------------------------------------------------------


def test_run_launcher_starts_tunnel_and_uvicorn_then_stops_only_own_tunnel(tmp_path: Path, capsys: Any) -> None:
    secret = "secret-token-xyz"
    _write_env(tmp_path, f"CLOUDFLARE_TUNNEL_TOKEN={secret}\n")
    popen_calls: list[FakeProc] = []

    def fake_popen(argv: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> FakeProc:
        proc = FakeProc(argv, env, exit_code=None if argv[0] == "cloudflared" else 0)
        popen_calls.append(proc)
        return proc

    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={},
        python_executable="python",
        which=lambda name: f"/usr/bin/{name}",
        popen=fake_popen,
        startup_check_delay=0,
    )
    assert result == 0
    assert len(popen_calls) == 2
    tunnel_proc, uvicorn_proc = popen_calls
    assert tunnel_proc.argv == ["cloudflared", "tunnel", "run"]
    assert tunnel_proc.env["TUNNEL_TOKEN"] == secret
    assert "--token" not in tunnel_proc.argv
    assert uvicorn_proc.argv[:3] == ["python", "-m", "uvicorn"]
    assert "--port" in uvicorn_proc.argv
    # The spawned tunnel is terminated on exit; nothing else is killed.
    assert tunnel_proc.terminate_calls == 1
    assert tunnel_proc.kill_calls == 0
    # The secret token never appears in stdout/stderr.
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err


def test_run_launcher_keyboard_interrupt_stops_tunnel_and_returns_0(tmp_path: Path) -> None:
    popen_calls: list[FakeProc] = []

    def fake_popen(argv: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> FakeProc:
        if argv[0] == "cloudflared":
            proc = FakeProc(argv, env, exit_code=None)
        else:
            proc = FakeProc(argv, env, exit_code=None, wait_error=KeyboardInterrupt())
        popen_calls.append(proc)
        return proc

    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={},
        python_executable="python",
        which=lambda name: f"/usr/bin/{name}",
        popen=fake_popen,
        startup_check_delay=0,
    )
    assert result == 0
    tunnel_proc = popen_calls[0]
    assert tunnel_proc.terminate_calls >= 1
    assert tunnel_proc.kill_calls == 0


def test_run_launcher_missing_cloudflared_returns_1_with_hint(tmp_path: Path, capsys: Any) -> None:
    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={},
        which=lambda _name: None,
        popen=lambda *a, **k: FakeProc(["unexpected"]),
    )
    assert result == 1
    err = capsys.readouterr().err
    assert "cloudflared" in err
    assert "--no-tunnel" in err


def test_run_launcher_no_tunnel_succeeds_without_cloudflared(tmp_path: Path) -> None:
    popen_calls: list[FakeProc] = []

    def fake_popen(argv: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> FakeProc:
        proc = FakeProc(argv, env, exit_code=0)
        popen_calls.append(proc)
        return proc

    result = start_server.run_launcher(
        ["--no-tunnel"],
        repo_root=tmp_path,
        base_env={},
        python_executable="python",
        which=lambda _name: None,
        popen=fake_popen,
        startup_check_delay=0,
    )
    assert result == 0
    assert len(popen_calls) == 1
    assert "uvicorn" in popen_calls[0].argv
    assert popen_calls[0].argv[0] == "python"


def test_run_launcher_cloudflared_immediate_crash_aborts_before_uvicorn(tmp_path: Path, capsys: Any) -> None:
    popen_calls: list[FakeProc] = []

    def fake_popen(argv: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> FakeProc:
        proc = FakeProc(argv, env, exit_code=1)  # cloudflared exits immediately
        popen_calls.append(proc)
        return proc

    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={},
        python_executable="python",
        which=lambda name: f"/usr/bin/{name}",
        popen=fake_popen,
        startup_check_delay=0,
    )
    assert result == 1
    assert len(popen_calls) == 1  # Uvicorn was never started
    assert "cloudflared" in capsys.readouterr().err


def test_run_launcher_returns_uvicorn_exit_code(tmp_path: Path) -> None:
    popen_calls: list[FakeProc] = []

    def fake_popen(argv: list[str], env: dict[str, str] | None = None, **kwargs: Any) -> FakeProc:
        proc = FakeProc(argv, env, exit_code=None if argv[0] == "cloudflared" else 3)
        popen_calls.append(proc)
        return proc

    result = start_server.run_launcher(
        [],
        repo_root=tmp_path,
        base_env={},
        python_executable="python",
        which=lambda name: f"/usr/bin/{name}",
        popen=fake_popen,
        startup_check_delay=0,
    )
    assert result == 3


# ---------------------------------------------------------------------------
# terminate_process
# ---------------------------------------------------------------------------


def test_terminate_process_noop_when_already_exited() -> None:
    proc = FakeProc(["cloudflared"], exit_code=0)
    start_server.terminate_process(proc)
    assert proc.terminate_calls == 0
    assert proc.kill_calls == 0


def test_terminate_process_escalates_to_kill_on_wait_timeout() -> None:
    proc = FakeProc(
        ["cloudflared"],
        exit_code=None,
        wait_error=subprocess.TimeoutExpired(cmd="cloudflared", timeout=0.01),
    )
    start_server.terminate_process(proc, timeout_seconds=0.01)
    assert proc.terminate_calls == 1
    assert proc.kill_calls == 1


def test_terminate_process_graceful_terminate_without_kill() -> None:
    proc = FakeProc(["cloudflared"], exit_code=None)
    start_server.terminate_process(proc, timeout_seconds=0.01)
    assert proc.terminate_calls == 1
    assert proc.kill_calls == 0


# ---------------------------------------------------------------------------
# Wrapper script hygiene
# ---------------------------------------------------------------------------


def test_windows_wrapper_hygiene() -> None:
    bat_path = SCRIPTS_DIR / "start_server.bat"
    assert bat_path.is_file(), "scripts/start_server.bat is missing."
    content = bat_path.read_text(encoding="utf-8")
    assert "%~dp0.." in content, "wrapper must auto-detect the repo root via %~dp0.."
    assert "start_server.py" in content, "wrapper must invoke scripts/start_server.py"
    assert ".venv" in content, "wrapper must use the project virtual environment"
    lowered = content.lower()
    assert "taskkill" not in lowered, "wrapper must never taskkill cloudflared by image name"
    assert "cloudflared.exe" not in lowered
    assert "c:\\" not in lowered, "wrapper must not contain hardcoded absolute paths"
    assert "tunnel_token" not in lowered, "wrapper must not hardcode tunnel tokens"


def test_posix_wrapper_hygiene() -> None:
    sh_path = SCRIPTS_DIR / "start_server.sh"
    assert sh_path.is_file(), "scripts/start_server.sh is missing."
    raw = sh_path.read_bytes()
    assert b"\r" not in raw, "scripts/start_server.sh must use LF-only line endings"
    content = raw.decode("utf-8")
    assert content.startswith("#!/usr/bin/env bash")
    assert "set -euo pipefail" in content
    assert "exec " in content, "wrapper must exec the Python supervisor (signal forwarding)"
    assert "start_server.py" in content
    assert ".venv/bin/python" in content
    assert "c:\\" not in content.lower(), "wrapper must not contain hardcoded absolute paths"
    assert "tunnel_token" not in content.lower(), "wrapper must not hardcode tunnel tokens"


def test_posix_wrapper_executable_bit_in_git_index() -> None:
    result = subprocess.run(
        ["git", "ls-files", "-s", "scripts/start_server.sh"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.startswith("100755"), (
        "scripts/start_server.sh must be staged with mode 100755 "
        "(run: git add scripts/start_server.sh && git update-index --chmod=+x scripts/start_server.sh)"
    )


def test_legacy_draft_script_removed() -> None:
    assert not (SCRIPTS_DIR / "Izvor-server.bat").exists(), "untracked draft scripts/Izvor-server.bat must be deleted"
