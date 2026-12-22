"""
Generic, deterministic slash command type parsers.
These parsers handle parameter extraction and prompt cleaning driven entirely by
declarative metadata (arg_type, param_name) defined in SKILL.md files.
"""

import re
from typing import Any

from core.slash_boundary import (
    SLASH_CMD_LEFT_BOUNDARY,
    slash_cmd_start,
    strip_mentions_for_substantive_check,
)
from pipeline.entity_resolver import entity_resolver


def has_substantive_prompt(text: str | None) -> bool:
    """
    Returns True if text contains substantive prompt characters beyond Slack user/bot
    mentions (<@U...>, <@U...|label>), explicit app mentions (@Izvor/@app_mention),
    whitespace, or mention wrappers.
    """
    if not text:
        return False
    return bool(strip_mentions_for_substantive_check(text))


def remove_command_span(text: str, start: int, end: int) -> str:
    """
    Removes a command span [start, end] from text while strictly preserving
    surrounding prompt formatting, line breaks, code block indentation, and YAML spacing.
    """
    before = text[:start]
    after = text[end:]

    # If the command was on its own line, consume the trailing newline
    if (not before or before.endswith("\n")) and after.startswith("\n"):
        return before + after[1:]
    if before.endswith("\n") and (not after or after.startswith("\n")):
        return before[:-1] + after

    # Collapse double spaces created at excision boundary on the same line
    if before.endswith(" ") and after.startswith(" "):
        after = after.lstrip(" ")
    elif before and after and not before.endswith(("\n", " ", "\t")) and not after.startswith(("\n", " ", "\t")):
        return before + " " + after

    res = before + after
    if not res.strip():
        return ""
    if res.startswith(" "):
        res = res.lstrip(" ")
    if res.endswith(" "):
        res = res.rstrip(" ")
    return res


def parse_bare_flag(slash_cmd: str, text: str) -> tuple[bool, str]:
    """
    Detects if raw_text contains an explicit bare flag slash command with no arguments.
    Returns (matched: bool, cleaned_text: str).
    """
    if not text:
        return False, ""

    pattern = re.compile(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s!.,;?]|$)", re.IGNORECASE)
    match = pattern.search(text)
    if match:
        cleaned = remove_command_span(text, slash_cmd_start(match), match.end())
        return True, cleaned
    return False, text


def parse_int_or_off(
    slash_cmd: str,
    text: str,
    min_val: int | None = None,
    max_val: int | None = None,
) -> tuple[bool, int | str | None, str]:
    """
    Extracts an integer value, bracketed integer [5:int], or 'off' from a slash command.
    Enforces min_val and max_val bounds when specified.
    Returns (matched: bool, value: int | str | None, cleaned_text: str).
    """
    if not text:
        return False, None, ""

    pattern = re.compile(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}\s*[:=]?\s*(?:\[?(\d+)(?::(?:int|integer))?\]?|(off)\b)",
        re.IGNORECASE,
    )
    match = pattern.search(text)
    if match:
        if match.group(2) and match.group(2).lower() == "off":
            val: int | str | None = "off"
        else:
            raw_int = int(match.group(1))
            val = raw_int
            if min_val is not None:
                val = max(min_val, val)
            if max_val is not None:
                val = min(max_val, val)
        cleaned = remove_command_span(text, slash_cmd_start(match), match.end())
        return True, val, cleaned

    # Fallback: check if command was specified without arguments (e.g. /rounds)
    bare_pattern = re.compile(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)", re.IGNORECASE)
    bare_match = bare_pattern.search(text)
    if bare_match:
        cleaned = remove_command_span(text, slash_cmd_start(bare_match), bare_match.end())
        return True, None, cleaned

    return False, None, text


def parse_agent_list(slash_cmd: str, text: str) -> tuple[bool, list[str], bool, str]:
    """
    Extracts agent keys from text for commands like /exclude or /include,
    supporting /<cmd> [Agent1] [Agent2]... or /<cmd> off.
    Strictly whitespace-separated, deterministic instruction parsing.
    Returns (matched: bool, agents: list[str], is_off: bool, cleaned_text: str).
    """
    if not text:
        return False, [], False, ""

    off_pattern = re.compile(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}\s*[:=]?\s*off\b", re.IGNORECASE)
    cleaned_text = text
    is_off = False
    matched_cmd = False

    off_match = off_pattern.search(cleaned_text)
    if off_match:
        is_off = True
        matched_cmd = True
        cleaned_text = remove_command_span(cleaned_text, slash_cmd_start(off_match), off_match.end())
        return True, [], is_off, cleaned_text

    agents: list[str] = []

    while True:
        cmd_match = re.search(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)", cleaned_text, re.IGNORECASE)
        if not cmd_match:
            break

        matched_cmd = True
        start_idx = slash_cmd_start(cmd_match)
        curr_idx = cmd_match.end()

        # Consume optional : or = and spaces immediately following slash_cmd
        delim_match = re.match(r"[ \t]*[:=]?[ \t]*", cleaned_text[curr_idx:])
        if delim_match:
            curr_idx += delim_match.end()

        matched_tokens_span_end = curr_idx
        remainder = cleaned_text[curr_idx:]

        offset = 0
        while offset < len(remainder):
            if offset > 0:
                ws_match = re.match(r"[ \t]+", remainder[offset:])
                if not ws_match:
                    break
                ws_len = ws_match.end()
            else:
                ws_len = 0

            t_match = re.match(r"(/?\[[^\]\r\n]+\]|[a-zA-Z0-9_\-]+)", remainder[offset + ws_len :])
            if not t_match:
                break

            token = t_match.group(1)
            clean_token = token.strip("/[]")
            is_bracketed = (token.startswith("[") and token.endswith("]")) or (
                token.startswith("/[") and token.endswith("]")
            )
            resolved = entity_resolver.resolve_agent_name(clean_token, strict=not is_bracketed)
            if resolved:
                if resolved not in agents:
                    agents.append(resolved)
                offset += ws_len + t_match.end()
                matched_tokens_span_end = curr_idx + offset
            elif is_bracketed:
                offset += ws_len + t_match.end()
                matched_tokens_span_end = curr_idx + offset
            else:
                # Word does not resolve to an agent. Stop argument parsing.
                break

        cleaned_text = remove_command_span(cleaned_text, start_idx, matched_tokens_span_end)

    return matched_cmd, agents, is_off, cleaned_text


def parse_file_target(
    slash_cmd: str,
    text: str,
    available_files: list[dict[str, Any]] | None = None,
) -> tuple[bool, str | None, str]:
    """
    Detects if the user prompt requests reading an attached Slack file via slash command.
    Returns (matched: bool, target_filename: str | None, cleaned_text: str).
    """
    if not text:
        return False, None, ""

    cmd_pattern = re.compile(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?![a-zA-Z0-9_-])(?:\s*[:=]\s*(\S+)|\s+\[([^\]]+)\]|\s+\(([^)]+)\)|\s+([\w\-.]+\.[a-zA-Z0-9]+))?",
        re.IGNORECASE,
    )

    match = cmd_pattern.search(text)
    if match:
        target = next((g for g in match.groups() if g is not None), None)
        target_filename = target.strip("[]():,; \t") if target else None
        cleaned = remove_command_span(text, slash_cmd_start(match), match.end())
        return True, target_filename, cleaned

    return False, None, text


def parse_token(slash_cmd: str, text: str) -> tuple[bool, str | None, str]:
    """
    Extracts a single identifier argument or 'all' (e.g. /revoke max_words, /revoke all).
    Returns (matched: bool, target: str | None, cleaned_text: str).
    """
    if not text:
        return False, None, ""

    pattern = re.compile(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?![a-zA-Z0-9_-])\s*[:=]?\s*(?:/?\[?([a-zA-Z0-9_-]+)\]?|(all)\b)?",
        re.IGNORECASE,
    )
    match = pattern.search(text)
    if match:
        target_candidate = match.group(1) or match.group(2)
        target = target_candidate.strip().lower() if target_candidate else None
        cleaned = remove_command_span(text, slash_cmd_start(match), match.end())
        return True, target, cleaned

    return False, None, text


def parse_single_agent_directive(slash_cmd: str, text: str) -> tuple[bool, str | None, bool, str]:
    """
    Extracts a single agent target for commands like /first [Agent] or /open_debate [Agent].
    Supports /cmd [Agent], /cmd /[Agent], /cmd: [Agent], /cmd: Agent, /cmd Agent.
    Unbracketed targets require strict exact username matching; bracketed targets allow aliases/prefixes.
    Returns (matched: bool, agent: str | None, is_resolved: bool, cleaned_text: str).
    """
    if not text:
        return False, None, False, ""

    cmd_match = re.search(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)", text, re.IGNORECASE)
    if not cmd_match:
        return False, None, False, text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    has_explicit_delim = bool(delim_match and (":" in delim_match.group(0) or "=" in delim_match.group(0)))
    if delim_match:
        curr_idx += delim_match.end()

    remainder = text[curr_idx:]
    t_match = re.match(
        r"(/?\[[^\]\r\n]+\]|<@[A-Za-z0-9_]+>|@[a-zA-Z0-9_-]+|[a-zA-Z0-9_\-]+)",
        remainder,
    )

    if not t_match:
        cleaned_text = remove_command_span(text, start_idx, curr_idx)
        return True, None, False, cleaned_text

    raw_token = t_match.group(1)
    clean_token = raw_token.strip("/[]@<> \t")
    is_bracketed = (
        (raw_token.startswith("[") or raw_token.startswith("/[")) and raw_token.endswith("]")
    ) or raw_token.startswith(("@", "<@"))

    resolved = entity_resolver.resolve_agent_name(clean_token, strict=not is_bracketed)

    if resolved or is_bracketed or has_explicit_delim:
        matched_span_end = curr_idx + t_match.end()
        target = resolved or clean_token
        cleaned_text = remove_command_span(text, start_idx, matched_span_end)
        return True, target, bool(resolved), cleaned_text

    # The token is an ordinary word not intended as an agent target
    cleaned_text = remove_command_span(text, start_idx, cmd_match.end())
    return True, None, False, cleaned_text


def parse_grant_skill(slash_cmd: str, text: str) -> tuple[bool, str, list[str], str]:
    """
    Extracts skill name and agent targets for /grant_skill <skill> /[Agent1] /[Agent2].
    Strictly whitespace-separated, deterministic instruction parsing.
    Returns (matched: bool, skill_name: str, agents_list: list[str], cleaned_text: str).
    """
    if not text:
        return False, "", [], ""

    cmd_match = re.search(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)", text, re.IGNORECASE)
    if not cmd_match:
        return False, "", [], text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    if delim_match:
        curr_idx += delim_match.end()

    matched_tokens_span_end = curr_idx
    remainder = text[curr_idx:]

    offset = 0
    tokens: list[str] = []

    while offset < len(remainder):
        if offset > 0:
            ws_match = re.match(r"[ \t]+", remainder[offset:])
            if not ws_match:
                break
            ws_len = ws_match.end()
        else:
            ws_len = 0

        t_match = re.match(
            r"(/?\[[^\]\r\n]+\]|<@[A-Za-z0-9_]+>|@[a-zA-Z0-9_-]+|[a-zA-Z0-9_-]+)",
            remainder[offset + ws_len :],
        )
        if not t_match:
            break

        raw_token = t_match.group(1)
        token_clean = raw_token.strip("/[]@<>\t ")
        is_bracketed = (
            (raw_token.startswith("[") or raw_token.startswith("/["))
            and raw_token.endswith("]")
            or raw_token.startswith(("@", "<@"))
        )

        if not tokens:
            tokens.append(token_clean)
            offset += ws_len + t_match.end()
            matched_tokens_span_end = curr_idx + offset
        else:
            is_agent = bool(entity_resolver.resolve_agent_name(token_clean, strict=not is_bracketed))
            is_first_agent = len(tokens) == 1 and token_clean.lower() not in ("and", "&", "to", "for", "with", "please")
            if is_bracketed or is_agent or is_first_agent:
                tokens.append(token_clean)
                offset += ws_len + t_match.end()
                matched_tokens_span_end = curr_idx + offset
            else:
                break

    skill_name = tokens[0] if tokens else ""
    agents_list = tokens[1:] if len(tokens) > 1 else []
    cleaned_text = remove_command_span(text, start_idx, matched_tokens_span_end)
    return True, skill_name, agents_list, cleaned_text


def parse_list(slash_cmd: str, text: str, known_items: set[str] | None = None) -> tuple[bool, list[str], str]:
    """
    Extracts a list of items for commands like /grant_skill_for_all [skill1] [skill2] or /revoke_skill_for_all.
    Strictly whitespace-separated, deterministic instruction parsing.
    Returns (matched: bool, items_list: list[str], cleaned_text: str).
    """
    if not text:
        return False, [], ""

    cmd_match = re.search(rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?=[\s:=]|$)", text, re.IGNORECASE)
    if not cmd_match:
        return False, [], text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    if delim_match:
        curr_idx += delim_match.end()

    matched_tokens_span_end = curr_idx
    remainder = text[curr_idx:]

    offset = 0
    items_list: list[str] = []

    while offset < len(remainder):
        if offset > 0:
            ws_match = re.match(r"[ \t]+", remainder[offset:])
            if not ws_match:
                break
            ws_len = ws_match.end()
        else:
            ws_len = 0

        t_match = re.match(
            r"(/?\[[^\]\r\n]+\]|[a-zA-Z0-9_-]+)",
            remainder[offset + ws_len :],
        )
        if not t_match:
            break

        raw_token = t_match.group(1)
        token_clean = raw_token.strip("/[]")
        rem_after_token = remainder[offset + ws_len + t_match.end() :].strip()
        is_known = known_items and (token_clean.lower() in known_items or token_clean.lower() == "all")
        is_last_token = not rem_after_token

        if is_known or (offset == 0 and is_last_token):
            items_list.append(token_clean)
            offset += ws_len + t_match.end()
            matched_tokens_span_end = curr_idx + offset
        else:
            break

    cleaned_text = remove_command_span(text, start_idx, matched_tokens_span_end)
    return True, items_list, cleaned_text


def parse_token_list(
    slash_cmd: str,
    text: str,
    allowed_tokens: set[str] | None = None,
    max_tokens: int = 2,
) -> tuple[bool, list[str], str]:
    """
    Extracts up to `max_tokens` whitespace-separated option tokens following a slash command
    on the same line (e.g. `/usage week detailed`, `/usage [month] [detailed]`, `/usage: day`).
    Stops at newlines, Slack mentions (<@...>), another slash command (/...), or resolved agent tags.
    """
    if not text:
        return False, [], ""

    cmd_match = re.search(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?![a-zA-Z0-9_-])",
        text,
        re.IGNORECASE,
    )
    if not cmd_match:
        return False, [], text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    if delim_match:
        curr_idx += delim_match.end()

    matched_end = cmd_match.end()
    remainder = text[curr_idx:]
    normalized_allowed = {t.strip().lower() for t in allowed_tokens} if allowed_tokens else None

    tokens: list[str] = []
    offset = 0
    limit = max(1, int(max_tokens))

    while offset < len(remainder) and len(tokens) < limit:
        if offset > 0:
            ws_match = re.match(r"[ \t]+", remainder[offset:])
            if not ws_match:
                break
            ws_len = ws_match.end()
        else:
            ws_len = 0

        slice_rem = remainder[offset + ws_len :]
        if not slice_rem or slice_rem[0] in ("\r", "\n", "/") or slice_rem.startswith("<@"):
            break

        t_match = re.match(r"(\[[^\]\r\n]+\]|[a-zA-Z0-9_-]+)", slice_rem)
        if not t_match:
            break

        raw_token = t_match.group(1)
        is_bracketed = raw_token.startswith("[") and raw_token.endswith("]")
        clean_token = raw_token.strip("[]").strip().lower()
        if not clean_token:
            break

        # Do not swallow agent tags (e.g., `/usage [AgentUsername]`) as invalid command flags
        is_known_allowed = bool(normalized_allowed and clean_token in normalized_allowed)
        if not is_known_allowed:
            if is_bracketed or entity_resolver.resolve_agent_name(clean_token, strict=True):
                break

        tokens.append(clean_token)
        offset += ws_len + t_match.end()
        matched_end = curr_idx + offset

    cleaned = remove_command_span(text, start_idx, matched_end)
    return True, tokens, cleaned


def parse_workflow_target(
    slash_cmd: str,
    text: str,
    known_workflows: list[Any] | None = None,
) -> tuple[bool, str | None, str]:
    """
    Extracts a workflow target (slug, ID, or display name) from a slash command.
    Supports bracketed [Name], quoted "Name"/'Name', and unbracketed known workflow
    display names (longest-first, case-insensitive) followed by an optional inline prompt.
    Returns (matched: bool, target: str | None, cleaned_text: str).
    """
    if not text:
        return False, None, ""

    cmd_match = re.search(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?![a-zA-Z0-9_-])",
        text,
        re.IGNORECASE,
    )
    if not cmd_match:
        return False, None, text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    # Consume optional same-line delimiter (never crossing newlines)
    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    if delim_match:
        curr_idx += delim_match.end()

    remainder = text[curr_idx:]

    # 1. Empty, newline, slash command, or mention → no target
    if not remainder or remainder[0] in ("\r", "\n", "/") or remainder.startswith("<@"):
        cleaned = remove_command_span(text, start_idx, curr_idx)
        return True, None, cleaned

    # 2. Bracketed [Name]
    bracket_match = re.match(r"^\[([^\]\r\n]+)\]", remainder)
    if bracket_match:
        target = bracket_match.group(1).strip()
        end = curr_idx + bracket_match.end()
        cleaned = remove_command_span(text, start_idx, end)
        return True, target, cleaned

    # 3. Quoted "Name" or 'Name'
    quote_match = re.match(r'^"([^"\r\n]+)"', remainder) or re.match(r"^'([^'\r\n]+)'", remainder)
    if quote_match:
        target = quote_match.group(1).strip()
        end = curr_idx + quote_match.end()
        cleaned = remove_command_span(text, start_idx, end)
        return True, target, cleaned

    # 4. Unbracketed known workflow name/id longest-first match
    if known_workflows:
        candidates: list[tuple[str, str]] = []
        for wf in known_workflows:
            wf_id = str(getattr(wf, "id", "") or "")
            wf_name = str(getattr(wf, "name", "") or "")
            if wf_id:
                candidates.append((wf_id, wf_id))
            if wf_name and wf_name != wf_id:
                candidates.append((wf_name, wf_name))
        # Sort by length descending for longest-first match
        candidates.sort(key=lambda c: len(c[0]), reverse=True)
        for cand_match, cand_orig in candidates:
            if not cand_match:
                continue
            pattern = re.compile(
                rf"^{re.escape(cand_match)}(?=$|[\s,;.!?])",
                re.IGNORECASE,
            )
            m = pattern.match(remainder)
            if m:
                target = cand_orig
                end = curr_idx + m.end()
                cleaned = remove_command_span(text, start_idx, end)
                return True, target, cleaned

    # 5. Single-token fallback (slug, reset token, or unknown slug)
    token_match = re.match(r"^([a-zA-Z0-9_-]+)", remainder)
    if token_match:
        target = token_match.group(1)
        end = curr_idx + token_match.end()
        cleaned = remove_command_span(text, start_idx, end)
        return True, target, cleaned

    # No recognizable target — strip just the command
    cleaned = remove_command_span(text, start_idx, curr_idx)
    return True, None, cleaned


_SMART_QUOTES = {"“": '"', "”": '"', "‘": "'", "’": "'"}


def parse_create_workflow_fixed(slash_cmd: str, text: str) -> tuple[bool, dict[str, Any] | None, str]:
    """
    Parses a /create_workflow_fixed command line into a structured definition.

    Syntax: /create_workflow_fixed <name> <Ag1> <Ag2> ...
    - <name>: single token, quoted ("Name", 'Name', “Name”, ‘Name’), or bracketed [Name].
    - <Agents>: whitespace- and/or comma-separated tokens, optionally bracketed [Ag] or /[Ag].

    Returns (matched, definition_dict | None, cleaned_text).
    The definition dict has keys: name, raw_agents, parse_error.
    Only the same line as the command is consumed; any text before the command
    (other than <@U...> mentions) or on subsequent lines remains in cleaned_text.
    """
    if not text:
        return False, None, ""

    cmd_match = re.search(
        rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(slash_cmd)}(?![a-zA-Z0-9_-])",
        text,
        re.IGNORECASE,
    )
    if not cmd_match:
        return False, None, text

    start_idx = slash_cmd_start(cmd_match)
    curr_idx = cmd_match.end()

    # Consume optional same-line delimiter (never crossing newlines)
    delim_match = re.match(r"[ \t]*[:=]?[ \t]*", text[curr_idx:])
    if delim_match:
        curr_idx += delim_match.end()

    # Everything remaining on this line only
    line_end = curr_idx
    while line_end < len(text) and text[line_end] not in ("\r", "\n"):
        line_end += 1
    line_remainder = text[curr_idx:line_end]

    definition: dict[str, Any] = {
        "name": None,
        "raw_agents": [],
        "parse_error": None,
    }

    # Parse the name (first token on the line)
    remainder = line_remainder.lstrip(" \t")
    if not remainder:
        cleaned = remove_command_span(text, start_idx, line_end)
        return True, definition, cleaned

    # Normalize smart quotes to ASCII for matching
    normalized = remainder
    for smart, ascii_q in _SMART_QUOTES.items():
        normalized = normalized.replace(smart, ascii_q)

    name: str | None = None
    consumed = 0

    # Bracketed [Name] — also matches empty []
    bracket_match = re.match(r"^\[([^\]\r\n]*)\]", normalized)
    if bracket_match:
        name = bracket_match.group(1).strip()
        consumed = bracket_match.end()
    else:
        # Quoted "Name" or 'Name' — also matches empty "" / ''
        quote_match = re.match(r'^"([^"\r\n]*)"', normalized) or re.match(r"^'([^'\r\n]*)'", normalized)
        if quote_match:
            name = quote_match.group(1).strip()
            consumed = quote_match.end()
        else:
            # Check for unterminated quote
            first_char = normalized[0]
            if first_char in ('"', "'"):
                # Find if there's a closing quote later
                closing = normalized.find(first_char, 1)
                if closing == -1:
                    definition["parse_error"] = "unterminated_quote"
                    cleaned = remove_command_span(text, start_idx, line_end)
                    return True, definition, cleaned
            # Unclosed bracket check
            if first_char == "[" and "]" not in normalized:
                definition["parse_error"] = "unclosed_bracket"
                cleaned = remove_command_span(text, start_idx, line_end)
                return True, definition, cleaned
            # Single unquoted token
            token_match = re.match(r"^([^\s,]+)", normalized)
            if token_match:
                name = token_match.group(1).strip()
                consumed = token_match.end()

    definition["name"] = name

    # Parse agents from the rest of the line
    rest = normalized[consumed:] if consumed else normalized
    raw_agents: list[dict[str, Any]] = []
    # Tokenize respecting bracketed spans: /[Multi Word Agent] stays as one token
    agent_tokens: list[str] = []
    i = 0
    rest_stripped = rest.lstrip(" \t")
    while i < len(rest_stripped):
        if rest_stripped[i] in (" ", "\t", ","):
            i += 1
            continue
        # Atomic Slack <...> token (covers <@U...>, <!channel>, <http://...|label with spaces>)
        if rest_stripped[i] == "<":
            close_idx = rest_stripped.find(">", i + 1)
            if close_idx != -1:
                agent_tokens.append(rest_stripped[i : close_idx + 1])
                i = close_idx + 1
                continue
        # Check for bracketed token (possibly with leading /)
        bracket_start = i
        if rest_stripped[i] == "/" and i + 1 < len(rest_stripped) and rest_stripped[i + 1] == "[":
            close_idx = rest_stripped.find("]", i + 2)
            if close_idx != -1:
                agent_tokens.append(rest_stripped[bracket_start : close_idx + 1])
                i = close_idx + 1
                continue
            else:
                # Unclosed /[ — abort immediately to prevent infinite loop
                definition["parse_error"] = "unclosed_bracket"
                cleaned = remove_command_span(text, start_idx, line_end)
                return True, definition, cleaned
        elif rest_stripped[i] == "[":
            close_idx = rest_stripped.find("]", i + 1)
            if close_idx != -1:
                agent_tokens.append(rest_stripped[i : close_idx + 1])
                i = close_idx + 1
                continue
            else:
                # Unclosed [ — abort immediately to prevent infinite loop
                definition["parse_error"] = "unclosed_bracket"
                cleaned = remove_command_span(text, start_idx, line_end)
                return True, definition, cleaned
        # Plain token: read until whitespace, comma, or bracket start
        j = i
        while j < len(rest_stripped) and rest_stripped[j] not in (" ", "\t", ",", "[") and not (
            rest_stripped[j] == "/" and j + 1 < len(rest_stripped) and rest_stripped[j + 1] == "["
        ):
            j += 1
        if j > i:
            agent_tokens.append(rest_stripped[i:j])
        elif j == i:
            # Defensive: guarantee strictly positive progress to prevent infinite loop
            j = i + 1
            agent_tokens.append(rest_stripped[i:j])
        i = j

    for tok in agent_tokens:
        if not tok:
            continue
        is_slack_token = tok.startswith("<") and tok.endswith(">")
        bracketed = False
        clean = tok
        bracket_m = re.match(r"^/?\[([^\]\r\n]+)\]$", tok)
        if bracket_m:
            clean = bracket_m.group(1).strip()
            bracketed = True
        else:
            clean = tok.strip("/")
        raw_agents.append({
            "raw": tok,
            "clean": clean,
            "bracketed": bracketed,
            "is_slack_token": is_slack_token,
        })
    definition["raw_agents"] = raw_agents

    cleaned = remove_command_span(text, start_idx, line_end)
    return True, definition, cleaned


def strip_all_slash_commands(text: str) -> str:
    """
    Dynamically strips all registered slash commands and their arguments
    from raw text using triggers from the skill registry while preserving
    prompt indentation and formatting.
    """
    if not text:
        return ""

    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()

    cleaned = text
    # Sort triggers by length descending to match longer commands first
    for trigger, (skill_def, trg_cfg) in sorted(
        skill_registry.get_slash_triggers().items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        arg_type = trg_cfg.get("arg_type")
        if arg_type in ("int", "int_or_off", "integer"):
            _, _, cleaned = parse_int_or_off(trigger, cleaned)
        elif arg_type == "grant_skill" or skill_def.name in ("grant_skill", "revoke_skill"):
            _, _, _, cleaned = parse_grant_skill(trigger, cleaned)
        elif arg_type == "agent_list":
            _, _, _, cleaned = parse_agent_list(trigger, cleaned)
        elif arg_type in ("agent_token", "agent"):
            _, _, _, cleaned = parse_single_agent_directive(trigger, cleaned)
        elif arg_type in ("file_target", "file"):
            _, _, cleaned = parse_file_target(trigger, cleaned)
        elif arg_type in ("flag", "none", None):
            _, cleaned = parse_bare_flag(trigger, cleaned)
        elif arg_type in ("token", "str"):
            _, _, cleaned = parse_token(trigger, cleaned)
        elif arg_type == "token_list":
            raw_allowed = trg_cfg.get("allowed_tokens")
            allowed_set = {str(t).strip().lower() for t in raw_allowed} if isinstance(raw_allowed, list) else None
            max_toks = int(trg_cfg.get("max_tokens", 2))
            _, _, cleaned = parse_token_list(trigger, cleaned, allowed_tokens=allowed_set, max_tokens=max_toks)
        elif arg_type == "workflow_target":
            known_wfs = None
            try:
                from config_store.agent_settings import settings_manager

                known_wfs = settings_manager.workflow_manager.list_workflows()
            except Exception:  # noqa: BLE001
                known_wfs = None
            _, _, cleaned = parse_workflow_target(trigger, cleaned, known_workflows=known_wfs)
        elif arg_type == "list":
            _, _, cleaned = parse_list(trigger, cleaned)
        elif arg_type == "workflow_fixed_def":
            _, _, cleaned = parse_create_workflow_fixed(trigger, cleaned)
        else:
            pattern = re.compile(
                rf"{SLASH_CMD_LEFT_BOUNDARY}{re.escape(trigger)}(?=[\s:=]|$)(?:\s*[:=]?\s*[^\s/]+)?",
                re.IGNORECASE,
            )
            m = pattern.search(cleaned)
            if m:
                cleaned = remove_command_span(cleaned, slash_cmd_start(m), m.end())

    return cleaned
