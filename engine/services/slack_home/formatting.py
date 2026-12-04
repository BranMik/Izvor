"""Shared Block Kit formatting helpers for Slack App Home headings."""

from __future__ import annotations

SECTION_DASH_COUNT = 4
AGENT_DASH_COUNT = 3
BLANK_LINE_PREFIX = "\u200b\n"


def format_section_title(
    title: str,
    *,
    dashes: int = SECTION_DASH_COUNT,
    bold: bool = True,
    leading_blank_line: bool = True,
) -> str:
    """Formats a section heading with symmetric inline dashes and optional blank spacer line."""
    bar = "─" * dashes
    line = f"{bar} {title} {bar}"
    if bold:
        line = f"*{line}*"
    if leading_blank_line:
        return f"{BLANK_LINE_PREFIX}{line}"
    return line


def format_agent_heading(username: str, agent_key: str) -> str:
    """Formats a debate agent roster heading surrounded by three dashes (no blank line)."""
    bar = "─" * AGENT_DASH_COUNT
    return f"*{bar} {username} {bar}* [{agent_key}]"

