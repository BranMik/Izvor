"""
Action handler for the revoke_constraint skill.
Executes when /revoke_constraint [target] is parsed.
Revokes designated thread constraints or all constraints.
"""

import logging
from typing import Any

logger = logging.getLogger(__name__)


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any] | None:
    from core.registry import get_thread_state_manager
    from services.slack import post_system_message

    thread_state_manager = getattr(ctx, "thread_state_manager", None) or get_thread_state_manager()

    params = params or {}
    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")

    target = str(params.get("target", "")).strip().lower()

    logger.info(
        f"[REVOKE CONSTRAINT ACTION] Revoking '{target}' for thread {channel_id}:{thread_ts}"
    )

    msg = ""
    if not target or target in ("all", "everything"):
        thread_state_manager.revoke_all(channel_id, thread_ts)
        msg = "🗑️ *Revoked all thread constraints* (word limits, thread language, inclusions, exclusions, and workflow override) for this thread."
    elif target in ("max_words", "max-words", "maxwords"):
        thread_state_manager.clear_max_words(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: `max_words` cleared for this thread."
    elif target in ("min_words", "min-words", "minwords"):
        thread_state_manager.clear_min_words(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: `min_words` cleared for this thread."
    elif target in ("scribe_max_words", "scribe-max-words", "scribemaxwords"):
        thread_state_manager.clear_scribe_max_words(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: `scribe_max_words` cleared for this thread."
    elif target in ("scribe_min_words", "scribe-min-words", "scribeminwords"):
        thread_state_manager.clear_scribe_min_words(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: `scribe_min_words` cleared for this thread."
    elif target in ("exclude", "exclude_agents", "excluded"):
        thread_state_manager.clear_excluded_agents(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: Agent exclusions cleared for this thread."
    elif target in ("include", "include_agents", "included"):
        thread_state_manager.clear_included_agents(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: Forced agent inclusions cleared for this thread."
    elif target in ("language", "lang"):
        thread_state_manager.clear_language(channel_id, thread_ts)
        msg = "🗑️ *Revoked thread language*: Thread language cleared."
    elif target in ("modifiers", "modifier"):
        thread_state_manager.clear_format_modifiers(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: `format_modifiers` cleared for this thread."
    elif target in ("workflow", "workflows", "select_workflow", "select-workflow"):
        thread_state_manager.clear_workflow_snapshot(channel_id, thread_ts)
        thread_state_manager.clear_remaining_agents(channel_id, thread_ts)
        thread_state_manager.clear_round_sequence(channel_id, thread_ts)
        # DEEP-227 (T-3.1): revoking the workflow mutates thread topology -> drop any resumable /stop snapshot
        thread_state_manager.clear_stop_snapshot(channel_id, thread_ts)
        msg = "🗑️ *Revoked constraint*: Thread workflow override cleared. Reverted to workspace default."
    else:
        # Per-key modifier revocation: if target matches a key in existing format modifiers,
        # remove only that key while leaving sibling modifiers intact. A registered
        # prompt_modifier skill that is not currently active gets a clean confirmation
        # instead of an "Unknown Revoke Target" error.
        existing_mods = thread_state_manager.get_format_modifiers(channel_id, thread_ts)
        if isinstance(existing_mods, dict) and target in existing_mods:
            del existing_mods[target]
            if existing_mods:
                thread_state_manager.set_format_modifiers(channel_id, thread_ts, existing_mods)
            else:
                thread_state_manager.clear_format_modifiers(channel_id, thread_ts)
            msg = f"🗑️ *Revoked constraint*: modifier `{target}` removed for this thread."
        else:
            is_registered_mod_skill = False
            try:
                from core.registry import get_skill_registry

                skill_registry = get_skill_registry()
                sk = (
                    skill_registry.resolve_skill(target)
                    if hasattr(skill_registry, "resolve_skill")
                    else skill_registry.get(target)
                )
                is_registered_mod_skill = bool(sk and getattr(sk, "scope", "") == "prompt_modifier")
            except (AttributeError, KeyError, TypeError, ValueError):
                is_registered_mod_skill = False
            if is_registered_mod_skill:
                msg = f"🗑️ *Revoked constraint*: modifier `{target}` was not active on this thread."
            else:
                logger.warning(f"[REVOKE CONSTRAINT ACTION] Unknown revoke target '{target}' for thread {channel_id}:{thread_ts}")
                msg = f"⚠️ *Unknown Revoke Target*: `{target}`. Available: `max_words`, `min_words`, `scribe_max_words`, `scribe_min_words`, `exclude`, `include`, `language`, `modifiers`, a specific modifier name, `workflow`, `all`."

    if channel_id and thread_ts and msg:
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[REVOKE CONSTRAINT ACTION] Failed to post confirmation to {channel_id}:{thread_ts}: {exc}")

    return {"ok": True, "halted": True, "action": "revoke_constraint"}
