"""Cross-platform, .env-driven startup supervisor for the Izvor server.

Starts Uvicorn (and optionally a Cloudflare tunnel via ``cloudflared``) with
zero edits to tracked files: all configuration is read from the gitignored
``.env`` file (or the process environment, which takes precedence).

Stdlib-only: zero imports from ``engine/`` and zero third-party dependencies,
so it runs under the project ``.venv`` Python or any Python >= 3.11.

Usage:
    python scripts/start_server.py [--host HOST] [--port PORT]
                                   [--reload | --no-reload]
                                   [--no-tunnel] [--env-file PATH]
"""

from __future__ import annotations

import argparse
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[1]

_PLACEHOLDER_TOKENS: frozenset[str] = frozenset(
    {
        "[your_secret_cloudflare_token]",
        "your-cloudflare-tunnel-token",
        "your_cloudflare_tunnel_token",
        "<your-cloudflare-tunnel-token>",
        "change-me",
    }
)

_TunnelMode = Literal["token", "named", "quick", "none"]


@dataclass(frozen=True)
class LaunchConfig:
    """Fully resolved startup configuration (never logs the tunnel token)."""

    repo_root: Path
    host: str = "127.0.0.1"
    port: int = 8000
    reload: bool = True
    tunnel_mode: _TunnelMode = "quick"
    tunnel_token: str | None = None
    tunnel_name: str | None = None


def _is_placeholder_token(token: str) -> bool:
    normalized = token.strip().lower()
    if normalized in _PLACEHOLDER_TOKENS:
        return True
    return (normalized.startswith("[") and normalized.endswith("]")) or (
        normalized.startswith("<") and normalized.endswith(">")
    )


def _parse_env_value(value: str) -> str:
    """Parse a single .env value per dotenv-style quoting/comment rules."""
    if not value:
        return ""
    if value[0] in {'"', "'"}:
        quote = value[0]
        chars: list[str] = []
        index = 1
        while index < len(value):
            char = value[index]
            if char == "\\" and quote == '"' and index + 1 < len(value) and value[index + 1] == '"':
                chars.append('"')
                index += 2
                continue
            if char == quote:
                break
            chars.append(char)
            index += 1
        return "".join(chars)
    # Unquoted: strip an inline comment only when '#' is preceded by whitespace,
    # so '#' inside tokens/URLs (e.g. "abc#123") is preserved.
    cut = len(value)
    for index, char in enumerate(value):
        if char == "#" and index > 0 and value[index - 1] in " \t":
            cut = index
            break
    return value[:cut].rstrip()


def parse_env_file(env_path: Path) -> dict[str, str]:
    """Parse a .env file into a dict; returns {} when the file is missing."""
    if not env_path.is_file():
        return {}
    result: dict[str, str] = {}
    text = env_path.read_text(encoding="utf-8", errors="replace")
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if not key:
            continue
        result[key] = _parse_env_value(value.strip())
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="start_server.py",
        description=(
            "Start the Izvor Uvicorn server (and optionally a Cloudflare tunnel) "
            "using configuration from .env / the process environment."
        ),
    )
    parser.add_argument("--host", default=None, help="Override the Uvicorn bind host (default: 127.0.0.1).")
    parser.add_argument(
        "--port",
        default=None,
        help="Override the Uvicorn listen port (default: PORT from env/.env or 8000).",
    )
    reload_group = parser.add_mutually_exclusive_group()
    reload_group.add_argument(
        "--reload",
        dest="reload",
        action="store_true",
        default=None,
        help="Force-enable Uvicorn auto-reload.",
    )
    reload_group.add_argument(
        "--no-reload",
        dest="reload",
        action="store_false",
        default=None,
        help="Force-disable Uvicorn auto-reload.",
    )
    parser.add_argument("--no-tunnel", action="store_true", help="Start Uvicorn only, without cloudflared.")
    parser.add_argument(
        "--env-file",
        default=None,
        help="Optional custom .env path (default: <repo_root>/.env; relative paths resolve against the repo root).",
    )
    return parser


def _resolve_port(raw: str) -> int:
    try:
        port = int(raw.strip())
    except ValueError:
        raise ValueError(f"Invalid PORT value {raw!r}: must be an integer between 1 and 65535.") from None
    if not 1 <= port <= 65535:
        raise ValueError(f"Invalid PORT value {raw!r}: must be between 1 and 65535.")
    return port


def resolve_launch_config(args: argparse.Namespace, repo_root: Path, base_env: Mapping[str, str]) -> LaunchConfig:
    """Resolve a LaunchConfig with precedence: CLI flags > process env > .env > defaults."""
    if args.env_file:
        env_path = Path(args.env_file)
        if not env_path.is_absolute():
            env_path = repo_root / env_path
    else:
        env_path = repo_root / ".env"
    file_env = parse_env_file(env_path)

    def lookup(*keys: str) -> str:
        """First non-empty value across keys; process env beats .env per key."""
        for key in keys:
            process_value = base_env.get(key)
            if process_value:
                return process_value
            file_value = file_env.get(key)
            if file_value:
                return file_value
        return ""

    host = args.host or "127.0.0.1"
    port = _resolve_port(args.port if args.port is not None else (lookup("PORT") or "8000"))

    environment = lookup("ENVIRONMENT", "IZVOR_ENV", "APP_ENV").lower()
    if args.reload is not None:
        reload_enabled = bool(args.reload)
    else:
        reload_enabled = environment != "production"

    tunnel_mode: _TunnelMode
    tunnel_token: str | None = None
    tunnel_name: str | None = None
    if args.no_tunnel:
        tunnel_mode = "none"
    else:
        token = lookup("CLOUDFLARE_TUNNEL_TOKEN", "TUNNEL_TOKEN")
        name = lookup("CLOUDFLARE_TUNNEL_NAME")
        if token:
            if _is_placeholder_token(token):
                raise ValueError(
                    "CLOUDFLARE_TUNNEL_TOKEN contains an unedited placeholder value; "
                    "copy the real token from the Cloudflare Zero Trust Dashboard into .env."
                )
            tunnel_mode = "token"
            tunnel_token = token
        elif name:
            tunnel_mode = "named"
            tunnel_name = name
        else:
            tunnel_mode = "quick"

    return LaunchConfig(
        repo_root=repo_root,
        host=host,
        port=port,
        reload=reload_enabled,
        tunnel_mode=tunnel_mode,
        tunnel_token=tunnel_token,
        tunnel_name=tunnel_name,
    )


def build_tunnel_invocation(
    config: LaunchConfig, base_env: Mapping[str, str]
) -> tuple[list[str], dict[str, str]] | None:
    """Build the cloudflared argv + env; the token travels via TUNNEL_TOKEN env, never argv."""
    if config.tunnel_mode == "none":
        return None
    tunnel_env = dict(base_env)
    url = f"http://127.0.0.1:{config.port}"
    if config.tunnel_mode == "token":
        tunnel_env["TUNNEL_TOKEN"] = config.tunnel_token or ""
        return (["cloudflared", "tunnel", "run"], tunnel_env)
    tunnel_env.pop("TUNNEL_TOKEN", None)
    if config.tunnel_mode == "named":
        return (["cloudflared", "tunnel", "run", "--url", url, config.tunnel_name or ""], tunnel_env)
    return (["cloudflared", "tunnel", "--url", url], tunnel_env)


def build_uvicorn_command(config: LaunchConfig, python_executable: str) -> list[str]:
    command = [
        python_executable,
        "-m",
        "uvicorn",
        "main:app",
        "--app-dir",
        str(config.repo_root),
        "--host",
        config.host,
        "--port",
        str(config.port),
    ]
    if config.reload:
        command.append("--reload")
    return command


def terminate_process(proc: subprocess.Popen[Any], timeout_seconds: float = 5.0) -> None:
    """Terminate a spawned child process, escalating to kill() if it ignores terminate()."""
    if proc.poll() is not None:
        return
    with contextlib.suppress(OSError):
        proc.terminate()
    try:
        proc.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            proc.kill()
            proc.wait(timeout=timeout_seconds)


def _wait_for_tunnel_startup(tunnel_proc: Any, delay_seconds: float) -> bool:
    """Return False when cloudflared exits within the startup grace period."""
    deadline = time.monotonic() + delay_seconds
    while True:
        if tunnel_proc.poll() is not None:
            return False
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return True
        time.sleep(min(0.05, remaining))


def _print_startup_banner(config: LaunchConfig) -> None:
    tunnel_labels: dict[_TunnelMode, str] = {
        "token": "Cloudflare tunnel (Zero Trust dashboard token)",
        "named": f"Cloudflare named tunnel '{config.tunnel_name}'",
        "quick": "Cloudflare Quick Tunnel (ephemeral trycloudflare.com)",
        "none": "disabled (local only)",
    }
    print("[Izvor] Starting server:")
    print(f"  Address: http://{config.host}:{config.port}")
    print(f"  Reload:  {'enabled' if config.reload else 'disabled'}")
    print(f"  Tunnel:  {tunnel_labels[config.tunnel_mode]}")


def run_launcher(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path = REPO_ROOT,
    base_env: Mapping[str, str] | None = None,
    python_executable: str | None = None,
    which: Callable[[str], str | None] = shutil.which,
    popen: Callable[..., Any] = subprocess.Popen,
    startup_check_delay: float = 0.5,
) -> int:
    """Parse args, resolve config, spawn cloudflared + Uvicorn, and supervise them.

    Returns the Uvicorn exit code (0 on clean signal-driven shutdown),
    2 on configuration errors, and 1 when cloudflared is missing/crashes.
    """
    args = build_arg_parser().parse_args(argv)
    env = dict(base_env) if base_env is not None else dict(os.environ)

    try:
        config = resolve_launch_config(args, repo_root, env)
    except ValueError as exc:
        print(f"[Izvor] Configuration error: {exc}", file=sys.stderr)
        return 2

    if config.tunnel_mode != "none" and which("cloudflared") is None:
        print(
            "[Izvor] 'cloudflared' was not found on PATH but a tunnel mode is enabled.\n"
            "        Install it from https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/\n"
            "        or re-run with --no-tunnel to start Uvicorn only.",
            file=sys.stderr,
        )
        return 1

    python_exe = python_executable or sys.executable
    _print_startup_banner(config)

    tunnel_proc: Any = None
    uvicorn_proc: Any = None
    shutdown_requested = False

    def _request_shutdown(_signum: int, _frame: Any) -> None:
        nonlocal shutdown_requested
        shutdown_requested = True
        for proc in (uvicorn_proc, tunnel_proc):
            if proc is not None and proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()

    previous_handlers: dict[int, Any] = {}
    try:
        invocation = build_tunnel_invocation(config, env)
        if invocation is not None:
            tunnel_argv, tunnel_env = invocation
            tunnel_proc = popen(tunnel_argv, env=tunnel_env)
            if not _wait_for_tunnel_startup(tunnel_proc, startup_check_delay):
                exit_code = tunnel_proc.poll()
                print(
                    f"[Izvor] cloudflared exited during startup (code {exit_code}); aborting before Uvicorn launch.",
                    file=sys.stderr,
                )
                return 1

        uvicorn_proc = popen(build_uvicorn_command(config, python_exe), env=env)

        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.signal(sig, _request_shutdown)
        except ValueError:
            # Not running in the main thread; rely on the KeyboardInterrupt fallback below.
            previous_handlers.clear()

        try:
            exit_code = uvicorn_proc.wait()
        except KeyboardInterrupt:
            _request_shutdown(signal.SIGINT, None)
            return 0
        return 0 if shutdown_requested else int(exit_code)
    finally:
        for sig, handler in previous_handlers.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)
        # Only ever stop the exact PIDs this launcher spawned.
        if uvicorn_proc is not None:
            terminate_process(uvicorn_proc)
        if tunnel_proc is not None:
            terminate_process(tunnel_proc)


if __name__ == "__main__":
    sys.exit(run_launcher())
