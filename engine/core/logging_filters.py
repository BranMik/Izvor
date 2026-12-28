"""
Log record filters for redacting credentials, secrets, and API tokens
from application log messages and arguments.
"""

from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import re
from typing import Any

# Regex patterns matching high-sensitivity tokens and API keys
_CREDENTIAL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Private Key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]*?-----END [A-Z ]+PRIVATE KEY-----",
            re.MULTILINE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Slack Bot / User / App / Refresh tokens
    (
        re.compile(r"\bxox[baprs]-[0-9a-zA-Z-]{10,}\b"),
        "[REDACTED_SLACK_TOKEN]",
    ),
    # Anthropic API Keys
    (
        re.compile(r"\bsk-ant-[a-zA-Z0-9_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    # OpenAI & generic sk- tokens
    (
        re.compile(r"\bsk-(?:proj-|live-)?[a-zA-Z0-9_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    # Groq API Keys
    (
        re.compile(r"\bgsk_[a-zA-Z0-9_-]{20,}\b"),
        "[REDACTED_API_KEY]",
    ),
    # Google API Keys
    (
        re.compile(r"\bAIza[0-9A-Za-z-_]{35}\b"),
        "[REDACTED_API_KEY]",
    ),
    # AWS Access Key ID
    (
        re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
        "[REDACTED_AWS_KEY]",
    ),
    # Bearer and Basic HTTP tokens
    (
        re.compile(r"Bearer\s+[a-zA-Z0-9_\-\.]{20,}", re.IGNORECASE),
        "Bearer [REDACTED_TOKEN]",
    ),
    (
        re.compile(r"\bBasic\s+[A-Za-z0-9+/=]{8,}", re.IGNORECASE),
        "Basic [REDACTED_TOKEN]",
    ),
    # URL userinfo credentials: https://user:pass@host/... -> https://user:[REDACTED_CREDENTIAL]@host/...
    # (DEEP-324 / T-3.5: strip the password while preserving scheme, user, host and path)
    # (R3-4 / DEEP-324: userinfo char classes also stop at ?, #, quotes, comma, } and ] so a
    # port number followed by JSON/URI delimiters and an unrelated @ is NOT over-matched,
    # e.g. {"url":"https://mcp.example:8080","email":"alice@corp.com"} stays byte-identical.)
    (
        re.compile(r"\b(https?)://([^/\s:@?#\"',}\]]+):([^/\s@?#\"',}\]]+)@"),
        r"\1://\2:[REDACTED_CREDENTIAL]@",
    ),
    # Common secret assignments: password=..., api_key=..., client_secret=... — including quoted
    # JSON keys ("api_key": "...") where surrounding quotes are captured and re-emitted so valid
    # JSON stays parseable and non-secret text remains byte-identical (DEEP-324 / T-3.5).
    # (R3-4 / DEEP-324: the negative lookahead also excludes a pure ${ENV_VAR} placeholder value
    # terminated by the same quote as \4, so "api_key": "${MCP_API_KEY}" is preserved instead of
    # being clobbered with [REDACTED_CREDENTIAL]; mixed values like "${FOO}extra" still redact.)
    # (Plan 299 / T-1.5: the generic matcher is split into two zero-backtracking patterns so
    # quoted values may contain spaces, truncated unclosed quoted values still redact at
    # EOL/EOF, and unquoted ${VAR}secret concatenations can no longer bypass via the
    # end-of-token-anchored ${ENV_VAR} lookahead.)
    # 1. Quoted value (closed, or truncated at EOL/EOF — spaces allowed inside the value):
    (
        re.compile(
            r"""(?i)(["']?)\b([A-Za-z0-9_]*(?:password|passwd|secret|api_key|access_token|client_secret|auth_token))\1\s*([:=])\s*(["'])(?!\[REDACTED_|\$\{[A-Za-z_][A-Za-z0-9_]*\}\4)([^"'\r\n]{6,})(\4|(?=$|\r|\n))"""
        ),
        r"""\1\2\1\3 \4[REDACTED_CREDENTIAL]\4""",
    ),
    # 2. Unquoted value (the ${ENV_VAR} lookahead requires an end-of-token boundary —
    # end-of-string or a delimiter — so pure refs are preserved while ${VAR}secret
    # concatenations redact; } is allowed inside the value so the concat matches fully):
    (
        re.compile(
            r"""(?i)(["']?)\b([A-Za-z0-9_]*(?:password|passwd|secret|api_key|access_token|client_secret|auth_token))\1\s*([:=])\s*(?!["']|\[REDACTED_|\$\{[A-Za-z_][A-Za-z0-9_]*\}(?=$|[\s,;}\]"']))([^\s"',;\]]{6,})"""
        ),
        r"""\1\2\1\3 [REDACTED_CREDENTIAL]""",
    ),
]


def redact_text(text: str, env: Mapping[str, str] | None = None) -> str:
    """Sanitizes text by replacing sensitive credentials and tokens with redaction tags."""
    if not text or not isinstance(text, str):
        return text

    sanitized = text
    for pattern, replacement in _CREDENTIAL_PATTERNS:
        sanitized = pattern.sub(replacement, sanitized)

    # Dynamically redact sensitive environment variable values if configured
    active_env = env if env is not None else os.environ
    env_secrets = [
        active_env.get("SLACK_BOT_TOKEN"),
        active_env.get("SLACK_SIGNING_SECRET"),
        active_env.get("ADMIN_PASSWORD"),
        active_env.get("OPENAI_API_KEY"),
        active_env.get("ANTHROPIC_API_KEY"),
        active_env.get("GEMINI_API_KEY"),
        active_env.get("MISTRAL_API_KEY"),
        active_env.get("GROQ_API_KEY"),
        active_env.get("META_API_KEY"),
        active_env.get("DEEPSEEK_API_KEY"),
        active_env.get("OPENROUTER_API_KEY"),
        active_env.get("COHERE_API_KEY"),
        active_env.get("PERPLEXITY_API_KEY"),
        active_env.get("TOGETHER_API_KEY"),
        active_env.get("AUDIT_HMAC_SECRET"),
    ]
    for secret in env_secrets:
        if secret and len(secret) > 5 and secret in sanitized:
            sanitized = sanitized.replace(secret, "[REDACTED_ENV_SECRET]")

    return sanitized


def _sanitize_obj(obj: Any) -> Any:
    """Recursively sanitizes strings within containers (tuple, list, dict)."""
    if isinstance(obj, str):
        return redact_text(obj)
    elif isinstance(obj, tuple):
        return tuple(_sanitize_obj(item) for item in obj)
    elif isinstance(obj, list):
        return [_sanitize_obj(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: _sanitize_obj(v) for k, v in obj.items()}
    return obj


class CredentialRedactionFilter(logging.Filter):
    """
    Logging filter that intercepts log records and scrubs any API tokens,
    Slack secrets, passwords, and private keys from the message, arguments,
    and exception tracebacks.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            # Uvicorn's AccessFormatter.formatMessage() unpacks 5 positional args directly
            if isinstance(record.msg, str):
                record.msg = redact_text(record.msg)
            record.args = _sanitize_obj(record.args)
        elif record.args and isinstance(record.msg, str):
            try:
                formatted = record.msg % record.args
                record.msg = redact_text(formatted)
                record.args = ()
            except (TypeError, ValueError):
                record.msg = redact_text(record.msg)
                record.args = _sanitize_obj(record.args)
        else:
            if record.msg is not None:
                if isinstance(record.msg, str):
                    record.msg = redact_text(record.msg)
                elif isinstance(record.msg, (dict, list, tuple)):
                    record.msg = _sanitize_obj(record.msg)
                else:
                    record.msg = redact_text(str(record.msg))
            if record.args:
                record.args = _sanitize_obj(record.args)
        if record.exc_info and not record.exc_text:
            try:
                record.exc_text = redact_text(logging.Formatter().formatException(record.exc_info))
            except Exception:  # noqa: BLE001
                record.exc_text = "[Failed to format exception traceback]"
        elif record.exc_text:
            record.exc_text = redact_text(record.exc_text)
        stack_text = getattr(record, "stack_text", None)
        if isinstance(stack_text, str) and stack_text:
            setattr(record, "stack_text", redact_text(stack_text))
        return True


def _attach_filter_to_logger(target_logger: logging.Logger, redaction_filter: CredentialRedactionFilter) -> None:
    if not any(isinstance(f, CredentialRedactionFilter) for f in target_logger.filters):
        target_logger.addFilter(redaction_filter)
    for handler in target_logger.handlers:
        if not any(isinstance(f, CredentialRedactionFilter) for f in handler.filters):
            handler.addFilter(redaction_filter)


def setup_credential_redaction_filters() -> None:
    """
    Attaches CredentialRedactionFilter to the root logger, third-party loggers with
    propagate=False (uvicorn*, httpx), and all of their existing handlers.
    """
    redaction_filter = CredentialRedactionFilter()
    _attach_filter_to_logger(logging.getLogger(), redaction_filter)
    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access", "httpx"):
        _attach_filter_to_logger(logging.getLogger(logger_name), redaction_filter)
