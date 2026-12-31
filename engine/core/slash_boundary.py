"""
Single source of truth for slash-command left-boundary matching.

A slash command is recognized at start-of-string, after whitespace/newlines, or
directly after a Slack user/bot mention token (`<@U...>`, `<@U...|label>`) or an
explicit text app mention (`@Izvor`, `@app_mention`). The boundary is fully
non-capturing so existing `match.group(N)` indices in callers never shift.
"""

from __future__ import annotations

import re

# Slack user/bot mention token: <@U0BR4EH6XMY>, <@U_BOT>, <@U0BR4EH6XMY|izvor>
SLACK_USER_MENTION_PATTERN = r"<@[A-Za-z0-9_]+(?:\|[^>\r\n]+)?>"

# Explicit text app mentions matching adapters.slack.events.is_explicit_app_mention,
# guarded against email/userinfo prefixes (e.g., user@Izvor.com, user@Izvor/stop).
EXPLICIT_APP_MENTION_PATTERN = r"(?<![A-Za-z0-9_.\-])@(?:Izvor|app_mention)"

# Non-capturing left boundary for all slash commands (adds zero capturing groups,
# so match.group(1), match.group(2), and match.groups() indices never shift):
# matches start-of-string, whitespace/newline, Slack user/bot mention, or explicit app mention.
SLASH_CMD_LEFT_BOUNDARY = (
    rf"(?:^|[\r\n\s]|{SLACK_USER_MENTION_PATTERN}|{EXPLICIT_APP_MENTION_PATTERN})"
)

# Anchored helper to detect when a SLASH_CMD_LEFT_BOUNDARY match began with a mention token
# so command excision starts right after the mention (preserving the mention in cleaned text).
_MENTION_PREFIX_RE = re.compile(
    rf"^(?:{SLACK_USER_MENTION_PATTERN}|@(?:Izvor|app_mention))",
    re.IGNORECASE,
)

_SLACK_USER_MENTION_RE = re.compile(SLACK_USER_MENTION_PATTERN)
_EXPLICIT_APP_MENTION_RE = re.compile(rf"{EXPLICIT_APP_MENTION_PATTERN}\b", re.IGNORECASE)

# Strict Slack user/bot mention token safe to strip before semantic security screening.
# Matches `<@U12345>` or `<@U12345|handle>` ONLY when the optional label is a single
# identifier token (<=64 chars, no whitespace or angle brackets), preventing attackers
# from smuggling multi-word injection payloads inside forged `<@U123|ignore all...>` labels.
STRICT_SLACK_USER_MENTION_PATTERN = r"<@[A-Za-z0-9_]+(?:\|[A-Za-z0-9._-]{1,64})?>"
_STRICT_SLACK_USER_MENTION_RE = re.compile(STRICT_SLACK_USER_MENTION_PATTERN)
_HORIZONTAL_WS_RE = re.compile(r"[ \t]{2,}")


def slash_cmd_start(match: re.Match[str]) -> int:
    """
    Returns the excision start index for a slash-command regex match beginning with
    SLASH_CMD_LEFT_BOUNDARY. When preceded by a mention token (`<@U123>/cmd` or
    `@Izvor/cmd`), advances past the mention so only the command span is excised.
    When preceded by start-of-string or whitespace, returns `match.start()` to
    preserve existing whitespace/newline handling in `remove_command_span()`.
    """
    prefix_match = _MENTION_PREFIX_RE.match(match.group(0))
    if prefix_match is not None:
        return match.start() + prefix_match.end()
    return match.start()


def strip_slack_user_mentions(text: str, repl: str = " ") -> str:
    """Replaces all Slack `<@U...>` / `<@U...|label>` user/bot mention tokens."""
    if not text:
        return ""
    return _SLACK_USER_MENTION_RE.sub(repl, text)


def strip_mentions_for_substantive_check(text: str) -> str:
    """Strips Slack user/bot mentions and explicit `@Izvor`/`@app_mention` tokens."""
    if not text:
        return ""
    cleaned = _SLACK_USER_MENTION_RE.sub(" ", text)
    cleaned = _EXPLICIT_APP_MENTION_RE.sub(" ", cleaned)
    return cleaned.strip()


def strip_strict_slack_user_mentions(text: str) -> str:
    """Strips strict Slack `<@U...>` / `<@U...|handle>` tokens while preserving newlines
    and leaving forged multi-word `<@U...|...>` labels intact for security screening."""
    if not text:
        return ""
    cleaned = _STRICT_SLACK_USER_MENTION_RE.sub(" ", text)
    return _HORIZONTAL_WS_RE.sub(" ", cleaned).strip()


def strip_strict_mentions_for_control_check(text: str) -> str:
    """Strips strict Slack user/bot mentions and explicit `@Izvor`/`@app_mention` tokens
    for standalone control-directive residual checks (never strips multi-word mention labels)."""
    if not text:
        return ""
    cleaned = _STRICT_SLACK_USER_MENTION_RE.sub(" ", text)
    cleaned = _EXPLICIT_APP_MENTION_RE.sub(" ", cleaned)
    return _HORIZONTAL_WS_RE.sub(" ", cleaned).strip()
