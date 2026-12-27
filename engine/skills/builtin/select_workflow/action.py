"""
Action handler for the select_workflow skill.
Admin-only. Applies a workflow preset strictly to the current Slack thread via a
thread_override snapshot (never mutating workspace App Home / agent_settings / agent_state.json).
Supports standalone (confirm & halt) and inline (confirm & continue) usage.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from core.slack_security import sanitize_slack_broadcast_mentions
from pipeline.directive_parser.slash_parser import has_substantive_prompt

logger = logging.getLogger(__name__)

_RESET_TOKENS = frozenset({"off", "default", "reset", "clear", "none"})


def _sanitize_inline_token(text: str) -> str:
    """Neutralizes Slack broadcast mentions, link tokens, angle brackets, and backticks."""
    out = sanitize_slack_broadcast_mentions(str(text or ""))
    out = out.replace("`", "")
    out = re.sub(r"<([^<>|]+)\|([^<>]+)>", r"\2", out)
    out = out.replace("<", "").replace(">", "")
    out = re.sub(r"\s+", " ", out).strip()
    return out


def resolve_workflow_preset(
    raw_target: str,
    workflows: list[Any],
) -> Any | None:
    """
    Resolves a raw target string to a WorkflowPreset via exact case-insensitive match
    on preset.id, slugify(raw_target) == preset.id.lower(), or exact case-insensitive
    match on preset.name.strip(). Fails closed (None) otherwise.
    """
    from config_store.workflow_manager import slugify

    target = str(raw_target or "").strip()
    if not target:
        return None
    target_lower = target.lower()
    target_slug = slugify(target).lower()

    for preset in workflows:
        pid = str(getattr(preset, "id", "") or "")
        pname = str(getattr(preset, "name", "") or "").strip()
        if pid.lower() == target_lower:
            return preset
        if pid.lower() == target_slug:
            return preset
        if pname and pname.lower() == target_lower:
            return preset
    return None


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
    """Applies or clears a thread-local workflow override (admin-gated centrally)."""
    from config_store.agent_settings import settings_manager
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")
    raw_text_cleaned = getattr(ctx, "raw_text_cleaned", "") or ""

    tsm = _get_thread_state_mgr(ctx)
    wm = settings_manager.workflow_manager
    all_workflows = wm.list_workflows()

    raw_target = str((params or {}).get("workflow") or "").strip()

    # Missing target
    if not raw_target:
        available = ", ".join(f"`{p.id}`" for p in all_workflows) or "(none)"
        msg = (
            "⚠️ *Missing workflow target.*\n"
            f"_Usage: /select_workflow <id|name|off> • Available: {available} • See /list_workflows_"
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[SELECT WORKFLOW] Failed posting usage to {channel_id}:{thread_ts}: {post_err}")
        return {"ok": False, "halted": True, "action": "select_workflow", "reason": "missing_workflow"}

    # Reset token
    if raw_target.lower() in _RESET_TOKENS:
        tsm.clear_workflow_snapshot(channel_id, thread_ts)
        # Also clear stale remaining_agents and round_sequence so the next round picks up the workspace default
        tsm.clear_remaining_agents(channel_id, thread_ts)
        tsm.clear_round_sequence(channel_id, thread_ts)
        # DEEP-227 (T-3.1): mutating thread workflow topology invalidates any resumable /stop snapshot
        tsm.clear_stop_snapshot(channel_id, thread_ts)
        default_wid = str(settings_manager.get_active_workflow_id() or "default")
        default_name = default_wid
        dp = wm.get_workflow(default_wid)
        if dp and dp.name:
            default_name = dp.name
        safe_default_name = _sanitize_inline_token(default_name).replace("*", "")
        msg = (
            f"🔄 *Thread workflow override cleared.* Reverted to workspace default: *{safe_default_name}* (`{default_wid}`).\n"
            "_App Home settings unchanged._"
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[SELECT WORKFLOW] Failed posting reset confirmation: {post_err}")
        halted = not has_substantive_prompt(raw_text_cleaned)
        return {"ok": True, "halted": halted, "action": "select_workflow", "reset": True}

    # Resolve preset (fail closed)
    preset = resolve_workflow_preset(raw_target, all_workflows)
    if preset is None:
        available = ", ".join(f"`{p.id}`" for p in all_workflows) or "(none)"
        msg = (
            f"⚠️ *Unknown workflow*: `{_sanitize_inline_token(raw_target)}`.\n"
            f"_Available: {available} • See /list_workflows_"
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[SELECT WORKFLOW] Failed posting unknown error: {post_err}")
        return {"ok": False, "halted": True, "action": "select_workflow", "reason": "unknown_workflow"}

    # Build & persist thread override snapshot
    snapshot = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    tsm.set_workflow_snapshot(channel_id, thread_ts, snapshot)
    # Clear stale remaining_agents and round_sequence so the new workflow chain takes effect
    tsm.clear_remaining_agents(channel_id, thread_ts)
    tsm.clear_round_sequence(channel_id, thread_ts)
    # DEEP-227 (T-3.1): switching the thread workflow invalidates any resumable /stop snapshot
    tsm.clear_stop_snapshot(channel_id, thread_ts)

    enabled = set(settings_manager.get_enabled_agents())
    mode = str(snapshot.get("mode") or "sandwich").lower()
    if mode == "fixed":
        chain = list((snapshot.get("fixed_config") or {}).get("chain", []))
    else:
        sw = snapshot.get("sandwich_config") or {}
        chain = list(sw.get("start_chain", [])) + list(sw.get("end_chain", []))

    chain_str = ", ".join(f"`{_username_of(a)}`" for a in chain) if chain else "(empty)"

    disabled = [a for a in chain if a not in enabled]
    warning_line = ""
    if disabled:
        disabled_str = ", ".join(f"`{_username_of(a)}`" for a in disabled)
        warning_line = f"\n⚠️ *Warning*: The following chain agent(s) are currently OFF in App Home: {disabled_str}."

    safe_name = _sanitize_inline_token(preset.name).replace("*", "")
    msg = (
        f"🔒 *Thread workflow override set*: *{safe_name}* (`{preset.id}`) — mode: `{mode}`.\n"
        f"Chain: {chain_str}{warning_line}\n"
        "_Applies to this thread only. App Home / agent_settings / agent_state.json unchanged._"
    )
    try:
        await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
    except Exception as post_err:  # noqa: BLE001
        logger.warning(f"[SELECT WORKFLOW] Failed posting confirmation: {post_err}")

    halted = not has_substantive_prompt(raw_text_cleaned)
    return {"ok": True, "halted": halted, "action": "select_workflow", "workflow_id": preset.id}
