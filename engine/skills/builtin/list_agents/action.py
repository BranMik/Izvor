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
    """Extracts the first sentence from text, normalizing whitespace and capping length."""
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip()
    if not cleaned:
        return ""
    # Split on sentence-ending punctuation followed by space or end
    match = re.match(r"^(.+?[.!?](?:\s|$))", cleaned)
    sentence = match.group(1).strip() if match else cleaned
    if len(sentence) > max_chars:
        truncated = sentence[:max_chars]
        # Cut at last word boundary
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


def _resolve_workflow(
    channel_id: str,
    thread_ts: str,
) -> tuple[dict[str, Any], str]:
    """Returns (workflow_config_dict, source_label). Thread snapshot takes priority."""
    from config_store.agent_settings import settings_manager

    tsm = _get_thread_state_mgr_from_args(channel_id, thread_ts)
    if tsm is not None:
        snap = tsm.get_workflow_snapshot(channel_id, thread_ts)
        if snap:
            return dict(snap), "Thread Snapshot"
    return settings_manager.get_workflow_snapshot(), "Workspace Default"


def _get_thread_state_mgr_from_args(channel_id: str, thread_ts: str) -> Any:
    """Best-effort thread state manager lookup for workflow snapshot resolution."""
    try:
        from core.registry import get_thread_state_manager

        return get_thread_state_manager()
    except RuntimeError:
        return None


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
) -> tuple[list[str], list[str]]:
    """Returns (excluded_keys, included_keys) resolved to internal agent keys."""
    tsm = _get_thread_state_mgr_from_args(channel_id, thread_ts)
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


def _phase_lists(workflow: dict[str, Any], enabled: set[str]) -> list[tuple[str, list[str]]]:
    """Computes operational phase lists matching SandwichOrchestrator.build_initial_sequence."""
    mode = str(workflow.get("mode") or "sandwich").lower()
    sandwich = workflow.get("sandwich_config") or {}
    fixed_cfg = workflow.get("fixed_config") or {}

    if mode == "fixed":
        chain = list(fixed_cfg.get("chain") or [])
        if not chain:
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
    """Formats one agent entry (1 line compact, 3 lines detailed). Zero square brackets."""
    username = _username_of(agent_key)
    displayname = _displayname_of(agent_key, agents_cfg)
    icon = "⚙️" if is_system else ("🟢" if agent_key in enabled_set else "🔴")

    badges: list[str] = []
    if not is_system and agent_key not in enabled_set:
        badges.append("🔴 OFF")
    if agent_key in excluded:
        badges.append("⛔ excluded in thread")
    if agent_key in included:
        badges.append("➕ included in thread")

    header = f"• {icon} `{username}`"
    if displayname and displayname != username:
        header += f" — _{displayname}_"
    if badges:
        header += f"  ({', '.join(badges)})"

    # Provenance badge for detailed mode
    if detailed and sources:
        prov = sources.get(agent_key, "base")
        if prov != "base":
            label = "Custom Override" if prov == "custom_override" else "Custom"
            header += f"  [{label}]".replace("[", "").replace("]", "")
            # Actually use a safe badge without brackets
            header = header.rstrip()

    lines = [header]

    if detailed:
        if is_system:
            model = ""
            output = "standard"
            skills: list[str] = []
            sys_cfg = agents_cfg.get(agent_key, {})
            if isinstance(sys_cfg, dict):
                model = str(sys_cfg.get("model") or "")
                skills = [str(s) for s in (sys_cfg.get("skills") or []) if isinstance(s, str) and s.strip()]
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


def format_list_agents_messages(
    *,
    scope: AgentScope,
    detailed: bool,
    channel_id: str = "",
    thread_ts: str = "",
) -> list[str]:
    """
    Pure formatting & chunking helper. Returns a list of Slack mrkdwn message strings.
    """
    from config_store.agent_settings import settings_manager

    agents_cfg = _get_agents_config()
    sys_cfg = _get_system_agents_config()
    enabled = _get_enabled_agents()
    sources = _get_agent_sources()
    excluded, included = _thread_excluded_included(channel_id, thread_ts)
    workflow, source_label = _resolve_workflow(channel_id, thread_ts)

    workflow_name = str(workflow.get("workflow_id") or settings_manager.get_active_workflow_id() or "default")
    mode = str(workflow.get("mode") or "sandwich").lower()

    sections: list[tuple[str, list[str]]] = []  # (section_heading, [entry_lines])

    if scope == "thread":
        phases = _phase_lists(workflow, enabled)
        seen: set[str] = set()
        for phase_name, members in phases:
            active = [a for a in members if a not in excluded and a not in seen]
            seen.update(active)
            if active:
                lines: list[str] = [f"*{phase_name}:*"]
                for ak in active:
                    lines.extend(
                        _format_agent_line(
                            ak, agents_cfg, is_system=False, detailed=detailed,
                            enabled_set=enabled, excluded=excluded, included=included,
                            channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                        )
                    )
                sections.append((phase_name, lines))
        # Included agents not already present
        extra_included = [a for a in included if a not in seen]
        if extra_included:
            lines = ["*➕ Included in Thread:*"]
            for ak in extra_included:
                lines.extend(
                    _format_agent_line(
                        ak, agents_cfg, is_system=False, detailed=detailed,
                        enabled_set=enabled, excluded=excluded, included=included,
                        channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                    )
                )
            sections.append(("Included", lines))
        # Excluded summary
        if excluded:
            excl_names = ", ".join(f"`{_username_of(a)}`" for a in excluded)
            sections.append(("Excluded", [f"⛔ Excluded in Thread: {excl_names}"]))

    elif scope == "workflow":
        phases = _phase_lists(workflow, set(agents_cfg.keys()))
        for phase_name, members in phases:
            if not members:
                continue
            lines = [f"*{phase_name}:*"]
            for ak in members:
                lines.extend(
                    _format_agent_line(
                        ak, agents_cfg, is_system=False, detailed=detailed,
                        enabled_set=enabled, excluded=excluded, included=included,
                        channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                    )
                )
            sections.append((phase_name, lines))
        if included:
            inc_names = ", ".join(f"`{_username_of(a)}`" for a in included)
            sections.append(("Thread Includes", [f"➕ Also active in thread: {inc_names}"]))

    elif scope == "active":
        members = sorted(enabled, key=lambda k: _username_of(k).lower())
        lines = []
        for ak in members:
            lines.extend(
                _format_agent_line(
                    ak, agents_cfg, is_system=False, detailed=detailed,
                    enabled_set=enabled, excluded=excluded, included=included,
                    channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                )
            )
        sections.append(("Active Debate Agents", lines or ["_(No agents currently enabled)_"]))

    elif scope == "system":
        members = sorted(sys_cfg.keys(), key=lambda k: str(sys_cfg[k].get("username", k)).lower() if isinstance(sys_cfg[k], dict) else k.lower())
        lines = []
        for ak in members:
            lines.extend(
                _format_agent_line(
                    ak, sys_cfg, is_system=True, detailed=detailed,
                    enabled_set=set(), excluded=[], included=[],
                    channel_id=channel_id, thread_ts=thread_ts, sources=None,
                )
            )
        sections.append(("System Agents", lines or ["_(No system agents configured)_"]))

    elif scope == "all":
        members = sorted(agents_cfg.keys(), key=lambda k: _username_of(k).lower())
        lines = []
        for ak in members:
            lines.extend(
                _format_agent_line(
                    ak, agents_cfg, is_system=False, detailed=detailed,
                    enabled_set=enabled, excluded=excluded, included=included,
                    channel_id=channel_id, thread_ts=thread_ts, sources=sources,
                )
            )
        sections.append(("Debate Agents", lines or ["_(No debate agents configured)_"]))
        sys_members = sorted(sys_cfg.keys(), key=lambda k: str(sys_cfg[k].get("username", k)).lower() if isinstance(sys_cfg[k], dict) else k.lower())
        sys_lines = []
        for ak in sys_members:
            sys_lines.extend(
                _format_agent_line(
                    ak, sys_cfg, is_system=True, detailed=detailed,
                    enabled_set=set(), excluded=[], included=[],
                    channel_id=channel_id, thread_ts=thread_ts, sources=None,
                )
            )
        sections.append(("⚙️ System Agents", sys_lines))

    # Build header
    scope_titles: dict[str, str] = {
        "thread": "🧵 *THREAD AGENTS*",
        "workflow": "📋 *WORKFLOW AGENTS*",
        "active": "🟢 *ACTIVE AGENTS*",
        "system": "⚙️ *SYSTEM AGENTS*",
        "all": "👥 *ALL AGENTS*",
    }
    title = scope_titles.get(scope, "👥 *AGENTS*")
    src_info = f" | Source: `{source_label}` | Workflow: `{workflow_name}` ({mode})" if scope in ("thread", "workflow") else ""

    # Count total agent entries for chunking decision
    total_agents = sum(
        max(0, len(lines) // (3 if detailed else 1)) for _, lines in sections
    )
    needs_chunking = detailed and (total_agents > MAX_DETAILED_AGENTS_PER_MESSAGE)

    # Flatten sections into a list of blocks (each block = list of lines for one agent or a standalone line)
    blocks: list[list[str]] = []
    for heading, lines in sections:
        if not lines:
            continue
        # First line is the heading
        blocks.append([lines[0]])
        entry_lines = lines[1:]
        entry_size = 3 if detailed else 1
        for i in range(0, len(entry_lines), entry_size):
            blocks.append(entry_lines[i : i + entry_size])

    if not needs_chunking:
        all_lines = [title + src_info, "━" * 30]
        for heading, lines in sections:
            if not lines:
                continue
            if lines[0].startswith("*") or lines[0].startswith("⛔") or lines[0].startswith("➕"):
                all_lines.append("")
            all_lines.extend(lines)
        all_lines.append("━" * 30)
        all_lines.append(_USAGE_HINT)
        text = "\n".join(all_lines)
        # Safety: if still too long, truncate hard
        if len(text) > MAX_CHUNK_CHARS:
            text = text[: MAX_CHUNK_CHARS - 50] + "\n...\n" + _USAGE_HINT
        return [text]

    # Chunking path: split blocks into messages
    chunks: list[list[str]] = []
    current: list[str] = []
    current_len = 0
    current_agent_count = 0

    header_base = title + src_info

    for block in blocks:
        block_text = "\n".join(block)
        block_len = len(block_text) + 1  # +1 for newline
        is_heading = block[0].startswith("*") or block[0].startswith("⛔") or block[0].startswith("➕")
        block_agents = 0 if is_heading else 1

        if current and (
            current_len + block_len > MAX_CHUNK_CHARS
            or current_agent_count + block_agents > MAX_DETAILED_AGENTS_PER_MESSAGE
        ):
            chunks.append(current)
            current = []
            current_len = 0
            current_agent_count = 0

        current.extend(block)
        current_len += block_len
        current_agent_count += block_agents

    if current:
        chunks.append(current)

    total = len(chunks)
    messages: list[str] = []
    for idx, chunk_lines in enumerate(chunks, start=1):
        part_label = f" (Part {idx}/{total})" if total > 1 else ""
        header = f"{header_base}{part_label}"
        body = "\n".join(chunk_lines)
        footer = _USAGE_HINT if idx == total else ""
        text = f"{header}\n{'━' * 30}\n{body}"
        if footer:
            text += f"\n{'━' * 30}\n{footer}"
        messages.append(text)

    return messages


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically formats the agent roster and halts further agent invocation."""
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")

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
