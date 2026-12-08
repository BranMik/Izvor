"""
Action handler for the list_workflows skill.
Executes deterministically (zero LLM calls) when /list_workflows, /list-workflows, or /workflows is parsed.
Formats a workflow preset catalog across scopes (all, active, system, custom) with an optional
detailed flag, chunks output to stay under Slack's truncation limit, posts each chunk as a
system message, and halts further agent invocation.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Literal

from core.slack_security import sanitize_slack_broadcast_mentions

logger = logging.getLogger(__name__)

WorkflowScope = Literal["all", "active", "system", "custom"]

_VALID_SCOPES: frozenset[str] = frozenset({"all", "active", "system", "custom"})
_DETAIL_ALIASES: frozenset[str] = frozenset({"detailed", "detail", "details"})

MAX_CHUNK_CHARS = 3400

_USAGE_HINT = (
    "_Usage: /list_workflows (all | active | system | custom) (detailed) "
    "• Admin thread switch: /select_workflow <id|off>_"
)
_DIVIDER = "━" * 30


def parse_list_workflows_args(
    raw_args: list[str] | None,
) -> tuple[WorkflowScope, bool, list[str]]:
    """
    Parses optional /list_workflows argument tokens into ``(scope, detailed, invalid_tokens)``.
    Bare /list_workflows defaults to ``("all", False)``. Order-independent.
    """
    scope: WorkflowScope = "all"
    saw_scope = False
    detailed = False
    invalid_tokens: list[str] = []

    for raw in raw_args or []:
        tok = str(raw).strip().strip("[]").lower()
        if not tok:
            continue
        if tok in _VALID_SCOPES:
            if saw_scope:
                invalid_tokens.append(tok)
            else:
                scope = tok  # type: ignore[assignment]
                saw_scope = True
        elif tok in _DETAIL_ALIASES:
            detailed = True
        else:
            invalid_tokens.append(tok)

    return scope, detailed, invalid_tokens


def clean_workflow_description(raw_desc: str, max_chars: int = 240) -> str:
    """
    Strips internal system boilerplate, neutralizes broadcast mentions and Slack link tokens,
    converts angle-bracket tags to backticks, strips stray angle brackets, collapses whitespace,
    and truncates cleanly.
    """
    desc = str(raw_desc or "")
    # Strip internal system boilerplate prefix
    desc = re.sub(r"^\s*\[DO NOT DELETE OR MODIFY[^\]]*\]\s*", "", desc, flags=re.IGNORECASE)
    # Neutralize broadcast mentions FIRST (covers labeled forms like <!channel|channel>)
    desc = sanitize_slack_broadcast_mentions(desc)
    # Collapse Slack link tokens <url|label> to plain label text
    desc = re.sub(r"<([^<>|]+)\|([^<>]+)>", r"\2", desc)
    # Convert simple angle-bracket tags <tag> -> `tag`
    desc = re.sub(r"<([a-zA-Z0-9_:-]+)>", r"`\1`", desc)
    # Strip any remaining stray < and > so closing tags never survive raw
    desc = desc.replace("<", "").replace(">", "")
    # Collapse whitespace
    desc = re.sub(r"\s+", " ", desc).strip()
    if len(desc) > max_chars:
        truncated = desc[:max_chars]
        last_space = truncated.rfind(" ")
        if last_space > max_chars * 0.5:
            truncated = truncated[:last_space]
        desc = truncated.rstrip(".,;:!? ") + "..."
    return desc


def _get_thread_state_mgr(ctx: Any) -> Any:
    mgr = getattr(ctx, "thread_state_manager", None)
    if mgr is not None:
        return mgr
    try:
        from core.registry import get_thread_state_manager

        return get_thread_state_manager()
    except RuntimeError:
        return None


def _registry_thread_state_mgr() -> Any:
    try:
        from core.registry import get_thread_state_manager

        return get_thread_state_manager()
    except RuntimeError:
        return None


def _username_of(agent_key: str) -> str:
    from pipeline.entity_resolver import entity_resolver

    return entity_resolver.get_username(agent_key)


def _get_enabled_agents() -> set[str]:
    from config_store.agent_settings import settings_manager

    return set(settings_manager.get_enabled_agents())


def _mode_icon(mode: str) -> str:
    m = str(mode or "").lower()
    if m == "fixed":
        return "🔗"
    if m == "scatter_gather":
        return "📡"
    return "🥪"


def _mode_label(mode: str) -> str:
    m = str(mode or "").lower()
    if m == "fixed":
        return "Fixed Chain"
    if m == "scatter_gather":
        return "Scatter-Gather"
    return "Sandwich"


def _chain_summary(preset: Any) -> str:
    mode = str(getattr(preset, "mode", "") or "").lower()
    if mode == "fixed":
        chain = list((getattr(preset, "fixed_config", {}) or {}).get("chain", []))
        if chain:
            return f"{len(chain)} agent(s): " + ", ".join(f"`{_username_of(a)}`" for a in chain[:5]) + (
                f" +{len(chain) - 5} more" if len(chain) > 5 else ""
            )
        return "empty chain"
    sw = getattr(preset, "sandwich_config", {}) or {}
    start = list(sw.get("start_chain", []))
    end = list(sw.get("end_chain", []))
    parts: list[str] = []
    if start:
        parts.append("start: " + ", ".join(f"`{_username_of(a)}`" for a in start))
    if end:
        parts.append("end: " + ", ".join(f"`{_username_of(a)}`" for a in end))
    return " | ".join(parts) if parts else "no chains configured"


def _active_context_label(
    channel_id: str,
    thread_ts: str,
    thread_state_mgr: Any = None,
) -> tuple[str, str, str]:
    """Returns (icon, label, workflow_id) for the active thread/workspace workflow context."""
    from config_store.agent_settings import settings_manager

    tsm = thread_state_mgr or _registry_thread_state_mgr()
    if tsm is not None and channel_id and thread_ts:
        snap = tsm.get_workflow_snapshot(channel_id, thread_ts)
        if snap:
            wid = str(snap.get("workflow_id") or "default")
            name = _human_workflow_name(wid)
            if snap.get("source") == "thread_override":
                return "🔒", f"Thread Override: {name}", wid
            return "📌", f"Thread Snapshot: {name}", wid
    wid = str(settings_manager.get_active_workflow_id() or "default")
    return "⭐", f"Workspace Default: {_human_workflow_name(wid)}", wid


def _human_workflow_name(workflow_id: str | None) -> str:
    if not workflow_id:
        return "default"
    try:
        from config_store.agent_settings import settings_manager

        preset = settings_manager.workflow_manager.get_workflow(workflow_id)
        if preset and preset.name:
            return clean_workflow_description(preset.name, max_chars=120)
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[LIST WORKFLOWS] Failed to resolve workflow name for '{workflow_id}': {exc}")
    return str(workflow_id)


class _Section:
    __slots__ = ("heading", "entries")

    def __init__(self, heading: str | None, entries: list[list[str]] | None = None) -> None:
        self.heading = heading
        self.entries: list[list[str]] = entries if entries is not None else []


def _format_workflow_entry(
    preset: Any,
    tier: str,
    *,
    detailed: bool,
    active_wid: str,
    enabled: set[str],
    source_label: str,
) -> list[str]:
    """Formats one atomic workflow entry. Zero square brackets in output."""
    wid = str(getattr(preset, "id", "") or "")
    name = clean_workflow_description(str(getattr(preset, "name", "") or wid), max_chars=120)
    mode = str(getattr(preset, "mode", "") or "sandwich").lower()
    icon = _mode_icon(mode)
    label = _mode_label(mode)
    summary = _chain_summary(preset)

    badges: list[str] = []
    if wid == active_wid:
        if source_label == "Thread Override":
            badges.append("🔒 Thread Override")
        elif source_label == "Thread Snapshot":
            badges.append("📌 Thread Snapshot")
        else:
            badges.append("⭐ Workspace Default")

    header = f"• {icon} *{name}* — `{wid}` ({label}, {summary}"
    if badges:
        header += f", {', '.join(badges)}"
    header += ")"

    lines = [header]

    if detailed:
        # Resolved agent chain with workspace status markers
        mode_n = mode
        if mode_n == "fixed":
            chain = list((getattr(preset, "fixed_config", {}) or {}).get("chain", []))
            if chain:
                markers = ", ".join(
                    f"{'🟢' if a in enabled else '🔴 OFF'} `{_username_of(a)}`" for a in chain
                )
                lines.append(f"   ↳ Chain: {markers}")
        else:
            sw = getattr(preset, "sandwich_config", {}) or {}
            start = list(sw.get("start_chain", []))
            end = list(sw.get("end_chain", []))
            if start:
                markers = ", ".join(
                    f"{'🟢' if a in enabled else '🔴 OFF'} `{_username_of(a)}`" for a in start
                )
                lines.append(f"   ↳ Start: {markers}")
            if end:
                markers = ", ".join(
                    f"{'🟢' if a in enabled else '🔴 OFF'} `{_username_of(a)}`" for a in end
                )
                lines.append(f"   ↳ End: {markers}")
        desc = clean_workflow_description(str(getattr(preset, "description", "") or ""))
        if desc:
            lines.append(f"   ↳ _{desc}_")

    return lines


def _build_sections(
    *,
    scope: WorkflowScope,
    detailed: bool,
    channel_id: str,
    thread_ts: str,
    thread_state_mgr: Any = None,
) -> tuple[list[_Section], str]:
    """Builds structured sections. Returns (sections, active_context_header)."""
    from config_store.agent_settings import settings_manager

    wm = settings_manager.workflow_manager
    all_presets = wm.list_workflows()
    enabled = _get_enabled_agents()
    icon, ctx_label, active_wid = _active_context_label(channel_id, thread_ts, thread_state_mgr)

    if ctx_label.startswith("Thread Override"):
        source_label = "Thread Override"
    elif ctx_label.startswith("Thread Snapshot"):
        source_label = "Thread Snapshot"
    else:
        source_label = "Workspace Default"

    header = f"{icon} *{ctx_label}*"

    sections: list[_Section] = []

    def _entry_for(p: Any) -> list[str]:
        tier = wm.get_workflow_tier(str(getattr(p, "id", "")))
        return _format_workflow_entry(
            p, tier, detailed=detailed, active_wid=active_wid,
            enabled=enabled, source_label=source_label,
        )

    if scope == "active":
        sec = _Section("*🎯 ACTIVE WORKFLOW:*")
        for p in all_presets:
            if str(getattr(p, "id", "")) == active_wid:
                sec.entries.append(_entry_for(p))
                break
        else:
            sec.entries.append([f"_(Active workflow `{active_wid}` not found in preset catalog)_"])
        sections.append(sec)
    elif scope == "system":
        sec = _Section("*🔒 Built-in System Workflows:*")
        for p in all_presets:
            if wm.get_workflow_tier(str(getattr(p, "id", ""))) == "system":
                sec.entries.append(_entry_for(p))
        if not sec.entries:
            sec.entries.append(["_(No system workflows found)_"])
        sections.append(sec)
    elif scope == "custom":
        sec = _Section("*🛠️ Custom Workflows:*")
        for p in all_presets:
            if wm.get_workflow_tier(str(getattr(p, "id", ""))) == "custom":
                sec.entries.append(_entry_for(p))
        if not sec.entries:
            sec.entries.append(["_(No custom workflows found)_"])
        sections.append(sec)
    else:  # all
        sys_sec = _Section("*🔒 Built-in System Workflows:*")
        for p in all_presets:
            if wm.get_workflow_tier(str(getattr(p, "id", ""))) == "system":
                sys_sec.entries.append(_entry_for(p))
        if sys_sec.entries:
            sections.append(sys_sec)

        cust_sec = _Section("*🛠️ Custom Workflows:*")
        for p in all_presets:
            if wm.get_workflow_tier(str(getattr(p, "id", ""))) == "custom":
                cust_sec.entries.append(_entry_for(p))
        if cust_sec.entries:
            sections.append(cust_sec)

        if not sections:
            sections.append(_Section(None, [["_(No workflow presets available)_"]]))

    return sections, header


def _flatten_to_blocks(sections: list[_Section]) -> list[tuple[str | None, list[str]]]:
    blocks: list[tuple[str | None, list[str]]] = []
    for sec in sections:
        if not sec.entries:
            continue
        if sec.heading:
            blocks.append((sec.heading, [sec.heading]))
        for entry in sec.entries:
            blocks.append((sec.heading, entry))
    return blocks


def format_list_workflows_messages(
    *,
    scope: WorkflowScope,
    detailed: bool,
    channel_id: str = "",
    thread_ts: str = "",
    thread_state_mgr: Any = None,
) -> list[str]:
    """
    Pure formatting & chunking helper. Returns a list of Slack mrkdwn message strings.
    Every chunk is guaranteed <= MAX_CHUNK_CHARS. Workflow entries are never split.
    """
    sections, header_base = _build_sections(
        scope=scope,
        detailed=detailed,
        channel_id=channel_id,
        thread_ts=thread_ts,
        thread_state_mgr=thread_state_mgr,
    )

    blocks = _flatten_to_blocks(sections)

    # Single-message fast path
    single_lines: list[str] = [header_base, _DIVIDER]
    for heading, entry_lines in blocks:
        if heading and entry_lines[0] == heading:
            single_lines.append("")
        single_lines.extend(entry_lines)
    single_lines.append(_DIVIDER)
    single_lines.append(_USAGE_HINT)
    single_text = "\n".join(single_lines)

    if len(single_text) <= MAX_CHUNK_CHARS:
        return [single_text]

    # Multi-message atomic packer
    part_suffix_example = " (Part 99/99)"
    overhead = len(header_base) + len(part_suffix_example) + len("\n" + _DIVIDER + "\n") * 2 + len(_USAGE_HINT) + 80
    body_budget = MAX_CHUNK_CHARS - overhead
    if body_budget < 200:
        body_budget = 200

    chunks: list[list[tuple[str | None, list[str]]]] = []
    current: list[tuple[str | None, list[str]]] = []
    current_len = 0

    for block_idx, block in enumerate(blocks):
        heading, entry_lines = block
        is_heading = entry_lines[0] == heading and heading is not None
        block_text_len = sum(len(line) + 1 for line in entry_lines)

        # Heading lookahead: never orphan a heading at chunk tail
        if is_heading and current:
            next_block = blocks[block_idx + 1] if block_idx + 1 < len(blocks) else None
            next_len = sum(len(line) + 1 for line in next_block[1]) if next_block else 0
            if current_len + block_text_len + next_len > body_budget:
                chunks.append(current)
                current = []
                current_len = 0

        if current and current_len + block_text_len > body_budget:
            chunks.append(current)
            current = []
            current_len = 0

        current.append(block)
        current_len += block_text_len

    if current:
        chunks.append(current)

    total = len(chunks)
    messages: list[str] = []
    opened_sections: set[str] = set()

    for idx, chunk_blocks in enumerate(chunks, start=1):
        part_label = f" (Part {idx}/{total})" if total > 1 else ""
        header = f"{header_base}{part_label}"

        lines: list[str] = [header, _DIVIDER]
        chunk_headings_emitted: set[str] = set()

        for block_heading, entry_lines in chunk_blocks:
            if entry_lines[0] == block_heading and block_heading is not None:
                if block_heading in opened_sections:
                    title_text = block_heading.strip("*:").rstrip(":")
                    lines.append(f"*{title_text} (cont.):*")
                else:
                    lines.append(block_heading)
                    opened_sections.add(block_heading)
                chunk_headings_emitted.add(block_heading)
                lines.append("")
            else:
                if (
                    block_heading
                    and block_heading in opened_sections
                    and block_heading not in chunk_headings_emitted
                ):
                    title_text = block_heading.strip("*:").rstrip(":")
                    lines.append(f"*{title_text} (cont.):*")
                    chunk_headings_emitted.add(block_heading)
                    lines.append("")
                lines.extend(entry_lines)

        if idx == total:
            lines.append(_DIVIDER)
            lines.append(_USAGE_HINT)

        text = "\n".join(lines)
        if len(text) > MAX_CHUNK_CHARS:
            if idx == total:
                # Strip trailing divider/usage hint before slicing, re-attach only on final chunk
                while lines and lines[-1] in (_USAGE_HINT, _DIVIDER, ""):
                    lines.pop()
                text = "\n".join(lines)
            text = text[: MAX_CHUNK_CHARS - len(_USAGE_HINT) - 5].rstrip() + "\n" + _USAGE_HINT
        messages.append(text)

    return messages


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically formats the workflow catalog and halts further agent invocation."""
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")

    tsm = _get_thread_state_mgr(ctx)

    raw_args = (params or {}).get("args")
    scope, detailed, invalid_tokens = parse_list_workflows_args(
        raw_args if isinstance(raw_args, list) else None
    )

    if invalid_tokens:
        bad_str = ", ".join(f"`{t}`" for t in invalid_tokens)
        msg = f"⚠️ *Invalid `/list_workflows` option(s)*: {bad_str}.\n{_USAGE_HINT}"
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[LIST WORKFLOWS] Failed posting syntax hint to {channel_id}:{thread_ts}: {post_err}")
        return {"ok": False, "halted": True, "action": "list_workflows", "reason": "invalid_args"}

    messages = format_list_workflows_messages(
        scope=scope,
        detailed=detailed,
        channel_id=channel_id,
        thread_ts=thread_ts,
        thread_state_mgr=tsm,
    )

    for chunk_text in messages:
        try:
            await post_system_message(
                channel_id=channel_id,
                thread_ts=thread_ts,
                text=chunk_text,
            )
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[LIST WORKFLOWS] Failed posting chunk to {channel_id}:{thread_ts}: {post_err}")

    return {"ok": True, "halted": True, "action": "list_workflows", "chunks": len(messages)}
