"""
Action handler for the create_workflow_fixed skill.
Admin-only. Creates a named custom fixed-mode workflow preset, persists it to
disk, sets it as the workspace-wide default, and activates it immediately without
restart. Strictly command-only — any trailing prompt text aborts with zero mutations.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from core.slack_security import sanitize_slack_broadcast_mentions
from pipeline.directive_parser.slash_parser import has_substantive_prompt

logger = logging.getLogger(__name__)

_RESERVED_RESET_TOKENS = frozenset({"off", "default", "reset", "clear", "none"})


def _sanitize_inline_token(text: str) -> str:
    """Neutralizes Slack broadcast mentions, link tokens, angle brackets, backticks, and brackets."""
    out = sanitize_slack_broadcast_mentions(str(text or ""))
    out = out.replace("`", "")
    out = re.sub(r"<([^<>|]+)\|([^<>]+)>", r"\2", out)
    out = out.replace("<", "").replace(">", "")
    out = out.replace("[", "").replace("]", "")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _format_inline_token(raw: str) -> str:
    """Sanitize a token for inline backtick rendering, avoiding empty backticks."""
    sanitized = _sanitize_inline_token(raw)
    if not sanitized or sanitized == "/":
        return "(empty)"
    return sanitized


def _username_of(agent_key: str) -> str:
    from pipeline.entity_resolver import entity_resolver

    return entity_resolver.get_username(agent_key)


def _get_thread_state_mgr(ctx: Any) -> Any:
    mgr = getattr(ctx, "thread_state_manager", None)
    if mgr is not None:
        return mgr
    from core.registry import get_thread_state_manager

    return get_thread_state_manager()


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Creates, persists, and activates a fixed-mode workflow preset (admin-gated centrally)."""
    from core.models import REQUIRED_DEFAULT_WORKFLOW_IDS, OrchestrationMode
    from config_store.agent_settings import settings_manager
    from pipeline.entity_resolver import entity_resolver
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")
    raw_text_cleaned = getattr(ctx, "raw_text_cleaned", "") or ""

    tsm = _get_thread_state_mgr(ctx)
    wm = settings_manager.workflow_manager

    async def _post(msg: str) -> None:
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[CREATE WORKFLOW FIXED] Failed posting to {channel_id}:{thread_ts}: {post_err}")

    def _abort(reason: str) -> dict[str, Any]:
        return {"ok": False, "halted": True, "action": "create_workflow_fixed", "reason": reason}

    # 1. Command-only check
    if has_substantive_prompt(raw_text_cleaned):
        await _post(
            "⚠️ *Command-only directive.* `/create_workflow_fixed` does not accept any prompt text. "
            "Remove all text after the agent chain and try again."
        )
        return _abort("extra_prompt_text")
    other_actions = [a for a in getattr(ctx, "actions", []) if getattr(a, "name", "") != "create_workflow_fixed"]
    if other_actions:
        await _post(
            "⚠️ *Command-only directive.* `/create_workflow_fixed` cannot be combined with other directives. "
            "Run it on its own line."
        )
        return _abort("extra_prompt_text")
    if getattr(ctx, "modifiers", None):
        await _post(
            "⚠️ *Command-only directive.* `/create_workflow_fixed` does not accept modifiers. "
            "Run it on its own line."
        )
        return _abort("extra_prompt_text")

    # 2. Extract parsed definition
    wf_def = (params or {}).get("workflow_def") or {}
    if not isinstance(wf_def, dict):
        wf_def = {}

    parse_error = wf_def.get("parse_error")
    if parse_error == "unterminated_quote":
        await _post("⚠️ *Syntax error:* Unterminated quote in workflow name.")
        return _abort("syntax_error")
    if parse_error == "unclosed_bracket":
        await _post("⚠️ *Syntax error:* Unclosed bracket in workflow name or agent list.")
        return _abort("syntax_error")

    clean_name = str(wf_def.get("name") or "").strip()
    raw_agents = wf_def.get("raw_agents") or []
    if not isinstance(raw_agents, list):
        raw_agents = []

    # 3. Workflow name validation
    if not clean_name:
        await _post("⚠️ *Missing workflow name.*\n_Usage: /create_workflow_fixed <name> <Ag1> <Ag2> ..._")
        return _abort("missing_name")
    if len(clean_name) > 80:
        await _post("⚠️ *Invalid workflow name:* name must be 80 characters or fewer.")
        return _abort("invalid_name")
    if re.search(r"[<>`\[\]]|@(?:channel|here|everyone)\b", clean_name, re.IGNORECASE) or any(ord(ch) < 32 for ch in clean_name):
        await _post(
            "⚠️ *Invalid workflow name:* names cannot contain `<`, `>`, square brackets, backticks, control characters, "
            "or Slack broadcast mentions (`@channel`, `@here`, `@everyone`)."
        )
        return _abort("invalid_name")
    if not re.search(r"[a-zA-Z0-9]", clean_name):
        await _post("⚠️ *Invalid workflow name:* name must contain at least one alphanumeric character.")
        return _abort("invalid_name")

    from config_store.workflow_manager import slugify

    wf_slug = slugify(clean_name)
    if wf_slug.lower() in _RESERVED_RESET_TOKENS:
        await _post(
            f"⚠️ *Reserved name:* `{_sanitize_inline_token(clean_name)}` collides with a `/select_workflow` reset token "
            "(`off`, `default`, `reset`, `clear`, `none`). Choose a different name."
        )
        return _abort("reserved_name")
    if entity_resolver.resolve_agent_name(clean_name, strict=True):
        await _post(
            f"⚠️ *Name matches an agent:* `{_sanitize_inline_token(clean_name)}` is an existing agent username. "
            "Provide a distinct workflow name as the first argument."
        )
        return _abort("name_matches_agent")
    if (
        wf_slug in REQUIRED_DEFAULT_WORKFLOW_IDS
        or wm.get_workflow_tier(wf_slug) == "system"
        or (wm.engine_workflows_dir / f"{wf_slug}.json").exists()
    ):
        await _post(
            f"⚠️ *Reserved system workflow:* `{_sanitize_inline_token(wf_slug)}` is a built-in system default and cannot be overwritten."
        )
        return _abort("reserved_system_workflow")
    if wm.get_workflow(wf_slug) is not None:
        await _post(
            f"⚠️ *Workflow already exists:* a preset with slug `{_sanitize_inline_token(wf_slug)}` already exists. Choose a different name."
        )
        return _abort("workflow_already_exists")
    for p in wm.list_workflows():
        pid = str(getattr(p, "id", "") or "")
        pname = str(getattr(p, "name", "") or "").strip()
        if pid.lower() == wf_slug.lower() or (pname and pname.lower() == clean_name.lower()):
            await _post(
                f"⚠️ *Workflow already exists:* a preset named `{_sanitize_inline_token(pname or pid)}` already exists. Choose a different name."
            )
            return _abort("workflow_already_exists")

    # 4. Agent list validation
    if not raw_agents:
        await _post("⚠️ *Missing agents.*\n_Usage: /create_workflow_fixed <name> <Ag1> <Ag2> ..._")
        return _abort("missing_agents")

    known_debate_keys = set((settings_manager.agents_config or {}).keys())
    unknown_tokens: list[str] = []
    system_agent_tokens: list[str] = []
    ambiguous_tokens: list[tuple[str, list[str]]] = []
    duplicate_agents: list[str] = []
    seen_keys: set[str] = set()
    resolved_keys: list[str] = []

    for item in raw_agents:
        if not isinstance(item, dict):
            continue
        raw = str(item.get("raw") or "")
        clean = str(item.get("clean") or "")
        is_slack_token = bool(item.get("is_slack_token"))
        bracketed = bool(item.get("bracketed"))
        if is_slack_token or not clean or (not bracketed and re.search(r"[<>`\"'?!;]", raw)):
            unknown_tokens.append(raw or clean)
            continue
        candidates = entity_resolver.resolve_candidates(clean, strict=False)
        debate_cands = [c for c in candidates if c in known_debate_keys]
        system_cands = [c for c in candidates if c not in known_debate_keys]
        if len(debate_cands) == 0:
            if system_cands:
                system_agent_tokens.append(raw or clean)
            else:
                unknown_tokens.append(raw or clean)
        elif len(debate_cands) > 1:
            ambiguous_tokens.append((raw or clean, [_username_of(c) for c in debate_cands]))
        else:
            key = debate_cands[0]
            if key in seen_keys:
                duplicate_agents.append(_username_of(key))
            else:
                seen_keys.add(key)
                resolved_keys.append(key)

    if unknown_tokens or system_agent_tokens or ambiguous_tokens or duplicate_agents:
        parts: list[str] = ["⚠️ *Invalid agent(s) in workflow chain:*"]
        if unknown_tokens:
            avail = ", ".join(f"`{_username_of(k)}`" for k in sorted(known_debate_keys)) or "(none)"
            parts.append(f"• Unrecognized: {', '.join(f'`{_format_inline_token(t)}`' for t in unknown_tokens)}")
            parts.append(f"  _Available debate agents: {avail}_")
        if system_agent_tokens:
            parts.append(f"• System agents not allowed in chains: {', '.join(f'`{_format_inline_token(t)}`' for t in system_agent_tokens)}")
        if ambiguous_tokens:
            for raw_t, cands in ambiguous_tokens:
                parts.append(f"• Ambiguous `{_format_inline_token(raw_t)}` → {', '.join(f'`{c}`' for c in cands)}")
        if duplicate_agents:
            parts.append(f"• Duplicate agent(s): {', '.join(f'`{_format_inline_token(d)}`' for d in duplicate_agents)}")
        parts.append("_This is a command-only directive — no changes were made._")
        await _post("\n".join(parts))
        return _abort("invalid_agents")

    # 5. Defensive guard: never persist a workflow with an empty chain
    if not resolved_keys:
        await _post("⚠️ *Missing agents.*\n_Usage: /create_workflow_fixed <name> <Ag1> <Ag2> ..._")
        return _abort("missing_agents")

    # 6. Atomic persist, live default activation, rollback & audit
    saved = wm.save_workflow(
        name=clean_name,
        mode=OrchestrationMode.FIXED.value,
        fixed_config={"chain": resolved_keys},
    )
    applied = settings_manager.apply_workflow(saved.id, save=True)
    if not applied:
        wm.delete_workflow(saved.id)
        await _post(
            f"⚠️ *Failed to activate workflow:* could not apply `{_sanitize_inline_token(saved.id)}` as the workspace default. "
            "The preset was rolled back."
        )
        return _abort("apply_failed")

    # Activate immediately on current thread
    tsm.clear_workflow_snapshot(channel_id, thread_ts)
    tsm.clear_remaining_agents(channel_id, thread_ts)
    tsm.clear_round_sequence(channel_id, thread_ts)
    # DEEP-227 (T-3.1): creating+activating a fixed workflow resets thread topology -> drop any resumable /stop snapshot
    tsm.clear_stop_snapshot(channel_id, thread_ts)

    # Audit event
    try:
        from services.audit_logger import log_audit_event_async

        await log_audit_event_async(
            event_type="WORKFLOW_PRESET_MUTATION",
            actor={
                "type": "slack_admin",
                "id": str(getattr(inp, "user_id", "") or "unknown"),
            },
            action="create_workflow_fixed",
            target=f"workflow:{saved.id}",
            details={
                "workflow_id": saved.id,
                "name": clean_name,
                "mode": OrchestrationMode.FIXED.value,
                "chain": resolved_keys,
                "set_as_default": True,
                "channel_id": channel_id,
                "thread_ts": thread_ts,
            },
            severity="INFO",
            status="SUCCESS",
        )
    except Exception as audit_err:  # noqa: BLE001
        logger.warning(f"[CREATE WORKFLOW FIXED] Failed emitting audit event: {audit_err}")

    enabled_agents = set(settings_manager.get_enabled_agents())
    chain_str = ", ".join(f"`{_username_of(a)}`" for a in resolved_keys)
    safe_name = _sanitize_inline_token(clean_name).replace("*", "")

    disabled = [a for a in resolved_keys if a not in enabled_agents]
    warning_line = ""
    if disabled:
        disabled_str = ", ".join(f"`{_username_of(a)}`" for a in disabled)
        warning_line = f"\n⚠️ *Warning:* The following chain agent(s) are currently OFF in App Home: {disabled_str}."

    msg = (
        f"✅ *Fixed workflow created and activated*: *{safe_name}* (`{saved.id}`) — mode: `fixed`.\n"
        f"Chain: {chain_str}{warning_line}\n"
        "_Set as the workspace-wide default. Active immediately — no restart needed._"
    )
    await _post(msg)

    return {
        "ok": True,
        "halted": True,
        "action": "create_workflow_fixed",
        "workflow_id": saved.id,
        "chain": resolved_keys,
    }
