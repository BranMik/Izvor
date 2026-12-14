"""
Environment sanitization for MCP stdio server subprocesses.

Ensures that child MCP server processes cannot inherit Izvor's internal secrets
(Slack tokens, HMAC secret, admin passwords). Process tree confinement on Windows
is handled natively by the MCP SDK (mcp>=2.0.0) via Win32 Job Objects
(JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE).
"""

from collections.abc import Mapping
import logging
import os

logger = logging.getLogger(__name__)

# Sensitive environment variables that must never leak to external MCP processes
BLOCKED_ENV_VARS: set[str] = {
    "SLACK_BOT_TOKEN",
    "SLACK_SIGNING_SECRET",
    "SLACK_APP_TOKEN",
    "AUDIT_HMAC_SECRET",
    "ADMIN_PASSWORD",
    "INTERNAL_API_KEY",
}

# Standard system environment variables preserved for subprocesses to function
SAFE_INHERITED_VARS: set[str] = {
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "TEMP",
    "TMP",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "PROCESSOR_ARCHITECTURE",
    "USERNAME",
    "COMSPEC",
    "PATHEXT",
    "WINDIR",
    "APPDATA",
    "LOCALAPPDATA",
    "HOME",
    "LANG",
    "LC_ALL",
    "NODE_PATH",
    "NVM_HOME",
    "NVM_SYMLINK",
}


def build_safe_stdio_env(
    extra_env: dict[str, str] | None = None,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """
    Builds a sanitized environment dictionary for an MCP stdio subprocess.

    Preserves safe system variables (e.g. PATH, SYSTEMROOT, TEMP), sets UTF-8
    encoding variables, merges explicitly allowed extra_env, and unconditionally
    strips Izvor internal secrets (case-insensitively).
    """
    clean_env: dict[str, str] = {}
    active_base = base_env if base_env is not None else os.environ
    safe_upper = {v.upper() for v in SAFE_INHERITED_VARS}
    blocked_upper = {v.upper() for v in BLOCKED_ENV_VARS}

    # 1. Inherit safe system variables from current environment (case-insensitive)
    for k, v in active_base.items():
        key_upper = str(k).upper()
        if key_upper in safe_upper and key_upper not in blocked_upper:
            clean_env[str(k)] = str(v)

    # 2. Set default UTF-8 encoding for Python / CLI children
    clean_env["PYTHONIOENCODING"] = "utf-8"
    clean_env["PYTHONUTF8"] = "1"

    # 3. Merge explicitly configured extra_env (e.g. API keys for the specific MCP server)
    if extra_env:
        for k, v in extra_env.items():
            key_str = str(k).strip()
            if key_str:
                clean_env[key_str] = str(v)

    # 4. Strip forbidden sensitive variables unconditionally (case-insensitive)
    for k in list(clean_env.keys()):
        if k.upper() in blocked_upper:
            del clean_env[k]

    return clean_env


__all__ = ["BLOCKED_ENV_VARS", "SAFE_INHERITED_VARS", "build_safe_stdio_env"]
