"""
Action handler for the list_agents skill.
Executes deterministically (zero LLM calls) when /list_agents, /list-agents, or /agents is parsed.
Formats an agent roster across five scopes (thread, workflow, active, system, all)
with an optional detailed flag, chunks output to stay under Slack's truncation limit,
posts each chunk as a system message, and halts further agent invocation.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

AgentScope = Literal["thread", "workflow", "active", "system", "all"]

_VALID_SCOPES: frozenset[str] = frozenset({"thread", "workflow", "active", "system", "all"})
_DETAIL_ALIASES: frozenset[str] = frozenset({"detailed", "detail", "details"})

MAX_DETAILED_AGENTS_PER_MESSAGE = 10
MAX_CHUNK_CHARS = 3400

_USAGE_HINT = "_Usage: /list_agents (thread | workflow | active | system | all) (detailed)_"
_DIVIDER = "━" * 30


def parse_list_agents_args(
    raw_args: list[str] | None,
) -> tuple[AgentScope, bool, list[str]]:
    """
    Parses optional /list_agents argument tokens into ``(scope, detailed, invalid_tokens)``.
    Bare /list_agents defaults to ``("thread", False)``. Order-independent.
    """
    scope: AgentScope = "thread"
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


def extract_first_sentence(text: str, max_chars: int = 240) -> str:
    """
    Extracts the first sentence from text, normalizing whitespace, sanitizing angle-bracket
    tag literals into backticked form (so Slack mrkdwn does not swallow them), and capping length.
    """
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    # Split on sentence-ending punctuation followed by space or end
    match = re.match(r"^(.+?[.!?](?:\s|$))", cleaned)
    sentence = match.group(1).strip() if match else cleaned
    # Sanitize XML-like tag literals: <target_message_to_verify> -> `target_message_to_verify`
    sentence = re.sub(r"<([a-zA-Z0-9_:-]+)>", r"`\1`", sentence)
    if len(sentence) > max_chars:
        truncated = sentence[:max_chars]
        last_space = truncated.rfind(" ")
        if last_space > max_chars * 0.5:
            truncated = truncated[:last_space]
        sentence = truncated.rstrip(".,;:!? ") + "..."
    return sentence


def extract_agent_description(
    agent_key: str,
    *,
    is_system: bool = False,
    personas_dir: Path | None = None,
    system_agents_dir: Path | None = None,
) -> str:
    """
    Dynamically reads the persona/system prompt file on disk and extracts a 1-sentence objective.
    Priority: <cognitive_objective> / <task_objective> XML tag, then role= attribute, then first prose sentence.
    """
    if is_system:
        from config_store.integrity import SYSTEM_AGENT_PROMPT_FILES

        filenames = SYSTEM_AGENT_PROMPT_FILES.get(agent_key, (f"{agent_key}.md",))
        base_dir = system_agents_dir
    else:
        filenames = (f"{agent_key}.md",)
        base_dir = personas_dir

    if base_dir is None:
        return "No description available."

    for fname in filenames:
        fpath = base_dir / fname
        if not fpath.is_file():
            continue
        try:
            raw = fpath.read_text(encoding="utf-8")
        except OSError:
            continue

        # 1. XML objective tags
        tag_pattern = r"<(?:cognitive_objective|task_objective)>([\s\S]*?)</(?:cognitive_objective|task_objective)>"
        tag_match = re.search(tag_pattern, raw, re.IGNORECASE)
        if tag_match:
            sentence = extract_first_sentence(tag_match.group(1))
            if sentence:
                return sentence

        # 2. role= attribute from <agent_specification> or <system_agent_specification>
        role_match = re.search(r'<agent_specification[^>]*\srole="([^"]+)"', raw, re.IGNORECASE)
        if not role_match:
            role_match = re.search(r'<system_agent_specification[^>]*\srole="([^"]+)"', raw, re.IGNORECASE)
        if role_match:
            role_val = role_match.group(1).strip()
            if role_val:
                return extract_first_sentence(f"Acts as {role_val}.")

        # 3. First non-heading, non-XML prose sentence
        for line in raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("<"):
                continue
            sentence = extract_first_sentence(stripped)
            if sentence:
                return sentence

    return "No description available."


def _get_thread_state_mgr(ctx: Any) -> Any:
    """Returns thread_state_manager from ctx or registry, with graceful None fallback."""
    mgr = getattr(ctx, "thread_state_manager", None)
    if mgr is not None:
        return mgr
    try:
        from core.registry import get_thread_state_manager

        return get_thread_state_manager()
    except RuntimeError:
        return None


def _registry_thread_state_mgr() -> Any:
    """Best-effort registry lookup for direct helper calls without ctx."""
    try:
        from core.registry import get_thread_state_manager

        return get_thread_state_manager()
    except RuntimeError:
        return None


def _resolve_workflow(
    channel_id: str,
    thread_ts: str,
    thread_state_mgr: Any = None,
) -> tuple[dict[str, Any], str]:
    """Returns (workflow_config_dict, source_label). Thread override > thread snapshot > workspace default."""
    from config_store.agent_settings import settings_manager

    tsm = thread_state_mgr or _registry_thread_state_mgr()
    if tsm is not None:
        snap = tsm.get_workflow_snapshot(channel_id, thread_ts)
        if snap:
            if snap.get("source") == "thread_override":
                return dict(snap), "Thread Override"
            return dict(snap), "Thread Snapshot"
    return settings_manager.get_workflow_snapshot(), "Workspace Default"


def _get_enabled_agents() -> set[str]:
    from config_store.agent_settings import settings_manager

    return set(settings_manager.get_enabled_agents())


def _get_agents_config() -> dict[str, Any]:
    from config_store.agent_settings import settings_manager

    return dict(settings_manager.agents_config or {})


def _get_system_agents_config() -> dict[str, Any]:
    from config_store.agent_settings import settings_manager

    return dict(settings_manager.system_agents_config or {})


def _get_agent_sources() -> dict[str, str]:
    from config_store.agent_settings import settings_manager

    return dict(settings_manager.get_agent_sources())


def _username_of(agent_key: str) -> str:
    from pipeline.entity_resolver import entity_resolver

    return entity_resolver.get_username(agent_key)


def _displayname_of(agent_key: str, agents_cfg: dict[str, Any]) -> str:
    cfg = agents_cfg.get(agent_key, {})
    if isinstance(cfg, dict):
        dn = str(cfg.get("displayname") or "").strip()
        if dn:
            return dn
    return _username_of(agent_key)


def _model_of(agent_key: str, agents_cfg: dict[str, Any]) -> str:
    cfg = agents_cfg.get(agent_key, {})
    if isinstance(cfg, dict):
        return str(cfg.get("model") or "unknown")
    return "unknown"


def _output_of(agent_key: str, agents_cfg: dict[str, Any]) -> str:
    cfg = agents_cfg.get(agent_key, {})
    if isinstance(cfg, dict):
        return "short" if cfg.get("is_short_output") else "standard"
    return "standard"


def _skills_of(agent_key: str, agents_cfg: dict[str, Any]) -> list[str]:
    from config_store.agent_settings import settings_manager

    base = settings_manager.get_agent_skills(agent_key)
    cfg = agents_cfg.get(agent_key, {})
    if isinstance(cfg, dict) and isinstance(cfg.get("skills"), list):
        base = [str(s).strip() for s in cfg["skills"] if isinstance(s, str) and s.strip()]
    return list(dict.fromkeys(base))


def _thread_excluded_included(
    channel_id: str,
    thread_ts: str,
    thread_state_mgr: Any = None,
) -> tuple[list[str], list[str]]:
    """Returns (excluded_keys, included_keys) resolved to internal agent keys."""
    tsm = thread_state_mgr or _registry_thread_state_mgr()
    if tsm is None:
        return [], []
    from pipeline.entity_resolver import entity_resolver

    excluded = [
        entity_resolver.resolve_internal_key(str(a)) or str(a)
        for a in tsm.get_excluded_agents(channel_id, thread_ts)
    ]
    included = [
        entity_resolver.resolve_internal_key(str(a)) or str(a)
        for a in tsm.get_included_agents(channel_id, thread_ts)
    ]
    return excluded, included


def _thread_granted_skills(
    channel_id: str,
    thread_ts: str,
    agent_key: str,
) -> list[str]:
    """Returns thread-granted skills for a specific agent (marked with ' (thread)')."""
    try:
        from services.thread_skills_store import thread_skills_manager

        active_agent = thread_skills_manager.get_active_agent_skills(channel_id, thread_ts, agent_key)
        active_thread = thread_skills_manager.get_active_skills(channel_id, thread_ts)
        granted = list(dict.fromkeys(list(active_thread) + list(active_agent)))
        return granted
    except Exception:  # noqa: BLE001
        return []


def _phase_lists(
    workflow: dict[str, Any],
    enabled: set[str],
    *,
    filter_disabled: bool = True,
) -> list[tuple[str, list[str]]]:
    """
    Computes operational phase lists matching SandwichOrchestrator.build_initial_sequence.
    When filter_disabled=True, fixed-chain members not in `enabled` are omitted.
    """
    mode = str(workflow.get("mode") or "sandwich").lower()
    sandwich = workflow.get("sandwich_config") or {}
    fixed_cfg = workflow.get("fixed_config") or {}

    if mode == "fixed":
        raw_chain = list(fixed_cfg.get("chain") or [])
        if raw_chain:
            chain = [a for a in raw_chain if a in enabled] if filter_disabled else list(raw_chain)
        else:
            chain = sorted(enabled)
        return [("Fixed Chain", chain)]

    start = [a for a in (sandwich.get("start_chain") or []) if a in enabled]
    end = [a for a in (sandwich.get("end_chain") or []) if a in enabled]
    start_set = set(start)
    end_set = set(end)
    middle = [a for a in sorted(enabled) if a not in start_set and a not in end_set]

    if mode == "scatter_gather":
        phases: list[tuple[str, list[str]]] = []
        if start:
            phases.append(("Parallel Specialists", start))
        if middle:
            phases.append(("Middle Pool (Flexible)", middle))
        if end:
            phases.append(("Synthesis Agent", end))
        return phases or [("Enabled Agents", sorted(enabled))]

    # sandwich
    phases = []
    if start:
        phases.append(("Start Chain", start))
    if middle:
        phases.append(("Middle Pool (Flexible)", middle))
    if end:
        phases.append(("End Chain", end))
    return phases or [("Enabled Agents", sorted(enabled))]


def _format_agent_line(
    agent_key: str,
    agents_cfg: dict[str, Any],
    *,
    is_system: bool,
    detailed: bool,
    enabled_set: set[str],
    excluded: list[str],
    included: list[str],
    channel_id: str = "",
    thread_ts: str = "",
    sources: dict[str, str] | None = None,
) -> list[str]:
    """Formats one atomic agent entry (1 line compact, 3 lines detailed). Zero square brackets."""
    username = _username_of(agent_key)
    displayname = _displayname_of(agent_key, agents_cfg)
    icon = "⚙️" if is_system else ("🟢" if agent_key in enabled_set else "🔴")

    badges: list[str] = []
    if not is_system and agent_key not in enabled_set:
        badges.append("OFF")
    if agent_key in excluded:
        badges.append("⛔ excluded in thread")
    if agent_key in included:
        badges.append("➕ included in thread")

    # Provenance badge (detailed mode only) — rendered inside (...) without brackets
    if detailed and sources:
        prov = sources.get(agent_key, "base")
        if prov == "custom_override":
            badges.append("Custom Override")
        elif prov == "custom":
            badges.append("Custom")

    header = f"• {icon} `{username}`"
    if displayname and displayname != username:
        header += f" — _{displayname}_"
    if badges:
        header += f"  ({', '.join(badges)})"

    lines = [header]

    if detailed:
        if is_system:
            sys_cfg = agents_cfg.get(agent_key, {})
            if isinstance(sys_cfg, dict):
                model = str(sys_cfg.get("model") or "")
                output = "short" if sys_cfg.get("is_short_output") else "standard"
                skills = [str(s) for s in (sys_cfg.get("skills") or []) if isinstance(s, str) and s.strip()]
            else:
                model = ""
                output = "standard"
                skills = []
        else:
            model = _model_of(agent_key, agents_cfg)
            output = _output_of(agent_key, agents_cfg)
            skills = _skills_of(agent_key, agents_cfg)
            if channel_id and thread_ts:
                granted = _thread_granted_skills(channel_id, thread_ts, agent_key)
                for g in granted:
                    if g not in skills:
                        skills.append(f"{g} (thread)")

        skills_str = ", ".join(f"`{s}`" for s in skills) if skills else "none"
        model_str = f"`{model}`" if model else "unknown"
        lines.append(f"   ↳ Model: {model_str} | Output: `{output}` | Skills: {skills_str}")

        from config_store.agent_settings import settings_manager

        if is_system:
            desc = extract_agent_description(
                agent_key,
                is_system=True,
                system_agents_dir=settings_manager.active_system_agents_dir,
            )
        else:
            desc = extract_agent_description(
                agent_key,
                is_system=False,
                personas_dir=settings_manager.active_personas_dir,
            )
        lines.append(f"   ↳ _{desc}_")

    return lines


def _human_workflow_name(workflow_id: str | None) -> str:
    """Resolves a human-readable workflow preset name, falling back to the raw id."""
    if not workflow_id:
        return "default"
    try:
        from config_store.agent_settings import settings_manager

        preset = settings_manager.workflow_manager.get_workflow(workflow_id)
        if preset and preset.name:
            return preset.name
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[LIST AGENTS] Failed to resolve workflow name for '{workflow_id}': {exc}")
    return str(workflow_id)


# ---------------------------------------------------------------------------
# Structured section model
# ---------------------------------------------------------------------------


class _Section:
    """A named section containing atomic entries (each entry = list of lines for one agent or a notice)."""

    __slots__ = ("heading", "entries")

    def __init__(self, heading: str | None, entries: list[list[str]] | None = None) -> None:
        self.heading = heading
        self.entries: list[list[str]] = entries if entries is not None else []


def _build_sections(
    *,
    scope: AgentScope,
    detailed: bool,
    channel_id: str,
    thread_ts: str,
    thread_state_mgr: Any = None,
) -> tuple[list[_Section], str, str, str]:
    """Builds structured sections plus header info. Returns (sections, title, src_info, workflow_name)."""
    from config_store.agent_settings import settings_manager

    agents_cfg = _get_agents_config()
    sys_cfg = _get_system_agents_config()
    enabled = _get_enabled_agents()
    sources = _get_agent_sources()
    excluded, included = _thread_excluded_included(channel_id, thread_ts, thread_state_mgr)
    workflow, source_label = _resolve_workflow(channel_id, thread_ts, thread_state_mgr)

    workflow_id = str(workflow.get("workflow_id") or settings_manager.get_active_workflow_id() or "default")
    workflow_name = _human_workflow_name(workflow_id)
    mode = str(workflow.get("mode") or "sandwich").lower()

    scope_titles: dict[str, str] = {
        "thread": "🧵 *THREAD AGENTS*",
        "workflow": "📋 *WORKFLOW AGENTS*",
        "active": "🟢 *ACTIVE AGENTS*",
        "system": "⚙️ *SYSTEM AGENTS*",
        "all": "👥 *ALL AGENTS*",
    }
    title = scope_titles.get(scope, "👥 *AGENTS*")
    src_info = (
        f" | Source: `{source_label}` | Workflow: `{workflow_name}` ({mode})"
        if scope in ("thread", "workflow")
        else ""
    )

    sections: list[_Section] = []

    if scope == "thread":
        phases = _phase_lists(workflow, enabled, filter_disabled=True)
        seen: set[str] = set()
        for phase_name, members in phases:
            active = [a for a in members if a not in excluded and a not in seen]
            seen.update(active)
            if active:
                sec = _Section(f"*{phase_name}:*")
                for ak in active:
                    sec.entries.append(
                        _format_agent_line(
                            ak, agents_cfg, is_system=False, detailed=detailed,
                            enabled_set=enabled, excluded=excluded, included=included,
                            channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                        )
                    )
                sections.append(sec)
        extra_included = [a for a in included if a not in seen]
        if extra_included:
            sec = _Section("*➕ Included in Thread:*")
            for ak in extra_included:
                sec.entries.append(
                    _format_agent_line(
                        ak, agents_cfg, is_system=False, detailed=detailed,
                        enabled_set=enabled, excluded=excluded, included=included,
                        channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                    )
                )
            sections.append(sec)
        if excluded:
            excl_names = ", ".join(f"`{_username_of(a)}`" for a in excluded)
            sections.append(_Section(None, [[f"⛔ Excluded in Thread: {excl_names}"]]))
        # Empty-thread fallback
        has_agents = any(sec.heading is not None and sec.entries for sec in sections)
        if not has_agents:
            sections.append(_Section(None, [["_(No agents available in this thread)_"]]))

    elif scope == "workflow":
        phases = _phase_lists(workflow, set(agents_cfg.keys()), filter_disabled=False)
        for phase_name, members in phases:
            if not members:
                continue
            sec = _Section(f"*{phase_name}:*")
            for ak in members:
                sec.entries.append(
                    _format_agent_line(
                        ak, agents_cfg, is_system=False, detailed=detailed,
                        enabled_set=enabled, excluded=excluded, included=included,
                        channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                    )
                )
            sections.append(sec)
        if included:
            inc_names = ", ".join(f"`{_username_of(a)}`" for a in included)
            sections.append(_Section(None, [[f"➕ Also active in thread: {inc_names}"]]))

    elif scope == "active":
        members = sorted(enabled, key=lambda k: _username_of(k).lower())
        sec = _Section("*Active Debate Agents:*")
        for ak in members:
            sec.entries.append(
                _format_agent_line(
                    ak, agents_cfg, is_system=False, detailed=detailed,
                    enabled_set=enabled, excluded=excluded, included=included,
                    channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                )
            )
        if not members:
            sec.entries.append(["_(No agents currently enabled)_"])
        sections.append(sec)

    elif scope == "system":
        members = sorted(
            sys_cfg.keys(),
            key=lambda k: str(sys_cfg[k].get("username", k)).lower() if isinstance(sys_cfg[k], dict) else k.lower(),
        )
        sec = _Section("*⚙️ System Agents:*")
        for ak in members:
            sec.entries.append(
                _format_agent_line(
                    ak, sys_cfg, is_system=True, detailed=detailed,
                    enabled_set=set(), excluded=[], included=[],
                    channel_id=channel_id, thread_ts=thread_ts, sources=None,
                )
            )
        if not members:
            sec.entries.append(["_(No system agents configured)_"])
        sections.append(sec)

    elif scope == "all":
        members = sorted(agents_cfg.keys(), key=lambda k: _username_of(k).lower())
        debate_sec = _Section("*Debate Agents:*")
        for ak in members:
            debate_sec.entries.append(
                _format_agent_line(
                    ak, agents_cfg, is_system=False, detailed=detailed,
                    enabled_set=enabled, excluded=excluded, included=included,
                    channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                )
            )
        if not members:
            debate_sec.entries.append(["_(No debate agents configured)_"])
        sections.append(debate_sec)

        sys_members = sorted(
            sys_cfg.keys(),
            key=lambda k: str(sys_cfg[k].get("username", k)).lower() if isinstance(sys_cfg[k], dict) else k.lower(),
        )
        sys_sec = _Section("*⚙️ System Agents:*")
        for ak in sys_members:
            sys_sec.entries.append(
                _format_agent_line(
                    ak, sys_cfg, is_system=True, detailed=detailed,
                    enabled_set=set(), excluded=[], included=[],
                    channel_id=channel_id, thread_ts=thread_ts, sources=None,
                )
            )
        sections.append(sys_sec)

    return sections, title, src_info, workflow_name


def _flatten_to_blocks(sections: list[_Section]) -> list[tuple[str | None, list[str]]]:
    """
    Flattens structured sections into atomic blocks: (section_heading_or_None, entry_lines).
    Each block is indivisible — a heading block or one agent's full entry.
    """
    blocks: list[tuple[str | None, list[str]]] = []
    for sec in sections:
        if not sec.entries:
            continue
        if sec.heading:
            blocks.append((sec.heading, [sec.heading]))
        for entry in sec.entries:
            blocks.append((sec.heading, entry))
    return blocks


def _count_agents(blocks: list[tuple[str | None, list[str]]], detailed: bool) -> int:
    """Counts agent entries (non-heading blocks)."""
    count = 0
    for _, lines in blocks:
        if lines[0].startswith("*") and lines[0].endswith(":*"):
            continue  # heading block
        count += 1
    return count


def format_list_agents_messages(
    *,
    scope: AgentScope,
    detailed: bool,
    channel_id: str = "",
    thread_ts: str = "",
    thread_state_mgr: Any = None,
) -> list[str]:
    """
    Pure formatting & chunking helper. Returns a list of Slack mrkdwn message strings.
    Every chunk is guaranteed <= MAX_CHUNK_CHARS. Agent entries are never split across chunks.
    """
    sections, title, src_info, _workflow_name = _build_sections(
        scope=scope,
        detailed=detailed,
        channel_id=channel_id,
        thread_ts=thread_ts,
        thread_state_mgr=thread_state_mgr,
    )

    blocks = _flatten_to_blocks(sections)
    total_agents = _count_agents(blocks, detailed)

    header_base = title + src_info

    # Single-message fast path: try to fit everything in one message
    single_lines: list[str] = [header_base, _DIVIDER]
    for heading, entry_lines in blocks:
        if heading and entry_lines[0] == heading:
            single_lines.append("")
        single_lines.extend(entry_lines)
    single_lines.append(_DIVIDER)
    single_lines.append(_USAGE_HINT)
    single_text = "\n".join(single_lines)

    needs_chunking = (
        detailed and total_agents > MAX_DETAILED_AGENTS_PER_MESSAGE
    ) or len(single_text) > MAX_CHUNK_CHARS

    if not needs_chunking:
        return [single_text]

    # Multi-message atomic packer with overhead accounting
    part_suffix_example = " (Part 99/99)"
    overhead = len(header_base) + len(part_suffix_example) + len("\n" + _DIVIDER + "\n") * 2 + len(_USAGE_HINT) + 10
    body_budget = MAX_CHUNK_CHARS - overhead
    if body_budget < 200:
        body_budget = 200

    # Pack blocks into chunks with heading lookahead (never orphan a heading at a chunk tail)
    chunks: list[list[tuple[str | None, list[str]]]] = []
    current: list[tuple[str | None, list[str]]] = []
    current_len = 0
    current_agents = 0

    for block_idx, block in enumerate(blocks):
        heading, entry_lines = block
        is_heading = entry_lines[0] == heading and heading is not None
        block_text_len = sum(len(line) + 1 for line in entry_lines)
        block_agents = 0 if is_heading else 1

        # Heading lookahead: if this is a heading block, check that the next entry also fits
        if is_heading and current:
            next_block = blocks[block_idx + 1] if block_idx + 1 < len(blocks) else None
            next_len = sum(len(line) + 1 for line in next_block[1]) if next_block else 0
            next_agents = 0 if (next_block and next_block[1][0] == next_block[0] and next_block[0]) else 1
            if (
                current_len + block_text_len + next_len > body_budget
                or (detailed and current_agents + block_agents + next_agents > MAX_DETAILED_AGENTS_PER_MESSAGE)
            ):
                # Flush current chunk before the heading so the heading is not orphaned
                chunks.append(current)
                current = []
                current_len = 0
                current_agents = 0

        if current and (
            current_len + block_text_len > body_budget
            or (detailed and current_agents + block_agents > MAX_DETAILED_AGENTS_PER_MESSAGE)
        ):
            chunks.append(current)
            current = []
            current_len = 0
            current_agents = 0

        current.append(block)
        current_len += block_text_len
        current_agents += block_agents

    if current:
        chunks.append(current)

    # Render chunks — track which sections have been opened across chunks for (cont.) headings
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
                # Heading block — emit full heading (first time) or (cont.) if section already opened
                if block_heading in opened_sections:
                    title_text = block_heading.strip("*:").rstrip(":")
                    lines.append(f"*{title_text} (cont.):*")
                else:
                    lines.append(block_heading)
                    opened_sections.add(block_heading)
                chunk_headings_emitted.add(block_heading)
                lines.append("")
            else:
                # Entry block — if its section was opened in a previous chunk but this chunk has no heading yet, emit (cont.)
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
        # Hard guarantee: never exceed MAX_CHUNK_CHARS (should not happen with proper budgeting)
        if len(text) > MAX_CHUNK_CHARS:
            text = text[: MAX_CHUNK_CHARS - len(_USAGE_HINT) - 5].rstrip() + "\n" + _USAGE_HINT
        messages.append(text)

    return messages


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically formats the agent roster and halts further agent invocation."""
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")

    tsm = _get_thread_state_mgr(ctx)

    raw_args = (params or {}).get("args")
    scope, detailed, invalid_tokens = parse_list_agents_args(
        raw_args if isinstance(raw_args, list) else None
    )

    if invalid_tokens:
        bad_str = ", ".join(f"`{t}`" for t in invalid_tokens)
        msg = (
            f"⚠️ *Invalid `/list_agents` option(s)*: {bad_str}.\n"
            f"{_USAGE_HINT}"
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[LIST AGENTS] Failed posting syntax hint to {channel_id}:{thread_ts}: {post_err}")
        return {"ok": True, "halted": True, "action": "list_agents"}

    messages = format_list_agents_messages(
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
            logger.warning(f"[LIST AGENTS] Failed posting chunk to {channel_id}:{thread_ts}: {post_err}")

    return {"ok": True, "halted": True, "action": "list_agents"}
