"""
Directive Handlers for Stage 1 Validation.
Processes administrative slash directives (/grant_skill, /revoke_skill, /rounds, /exclude, /include, etc.).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from core.models import INT_MODIFIER_BOUNDS, coerce_int_modifier
from config_store.agent_settings import get_agents_config
from orchestration.thread_state import thread_state_manager
from pipeline.directive_parser.slash_parser import has_substantive_prompt

if TYPE_CHECKING:
    from orchestration.turn_pipeline import TurnContext

logger = logging.getLogger(__name__)

_COMMAND_ONLY_EXCLUSIVE_ACTIONS: frozenset[str] = frozenset({"create_workflow_fixed"})


async def _execute_registered_action(
    ctx: TurnContext,
    act: Any,
    skill_registry: Any,
    post_sys_msg_fn: Any,
) -> dict[str, Any] | None:
    """Dispatch a single registered action handler with audit logging and halted check."""
    sk = None
    try:
        sk = (
            skill_registry.resolve_skill(act.name)
            if hasattr(skill_registry, "resolve_skill")
            else skill_registry.get(act.name)
        )
        if sk and sk.action_handler:
            if sk.triggers.get("auto_detect", False) is False and getattr(act, "origin", "slash") != "slash":
                logger.warning(
                    f"[VALIDATION] Refusing to execute privileged action '{act.name}' because origin is '{getattr(act, 'origin', 'unknown')}'"
                )
                return None
            act_res: dict[str, Any] | None = await sk.action_handler(ctx, act.params)
            is_admin_act = bool(getattr(sk, "requires_admin", False))
            act_ok = not (isinstance(act_res, dict) and act_res.get("ok") is False)
            if is_admin_act:
                _log_admin_directive_audit(
                    ctx,
                    sk.name,
                    details=act.params or {},
                    status="SUCCESS" if act_ok else "FAILURE",
                )
            return act_res
    except Exception as e:  # noqa: BLE001 - Isolate each skill action failure
        logger.error(f"[VALIDATION] Error executing skill action handler '{act.name}': {e}")
        if sk and getattr(sk, "requires_admin", False):
            _log_admin_directive_audit(ctx, sk.name, details=act.params or {}, status="FAILURE")
        if not has_substantive_prompt(ctx.raw_text_cleaned):
            await post_sys_msg_fn(
                f"⚠️ Error executing `/{act.name}`: command failed. Check logs for details."
            )
            return {"ok": False, "halted": True, "action": act.name, "error": str(e)}
    return None


def get_example_agent_display(default: str = "AgentName") -> str:
    """Returns an example agent username (preferring username so unbracketed slash examples work verbatim)."""
    agents = get_agents_config()
    for cfg in agents.values():
        if isinstance(cfg, dict):
            name = cfg.get("username") or cfg.get("displayname")
            if name:
                return str(name)
    return default


def get_example_agent_usernames(count: int = 3) -> str:
    """Returns comma-separated quoted example agent usernames."""
    agents = get_agents_config()
    usernames: list[str] = []
    for k, cfg in agents.items():
        if isinstance(cfg, dict) and cfg.get("username"):
            usernames.append(str(cfg["username"]))
        else:
            usernames.append(str(k))
        if len(usernames) >= count:
            break
    if not usernames:
        return "'AgentName'"
    return ", ".join(f"'{u}'" for u in usernames)


async def require_directive_admin(
    ctx: TurnContext,
    directive_name: str,
    post_sys_msg: Any,
    details: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """
    Enforces that only authorized Slack Workspace Administrators can execute
    privileged directives (e.g. granting/revoking thread skills or constraints).
    Logs audit events and emits system error messages ONLY on unauthorized attempts;
    successful execution audits must be emitted after action completion.
    """
    from core.config import is_slack_admin
    from services.audit_logger import log_audit_event

    user_id = getattr(ctx.input, "user_id", None)
    if not is_slack_admin(user_id):
        logger.warning(
            f"[VALIDATION] Non-admin user '{user_id}' attempted to execute privileged directive '/{directive_name}'"
        )
        try:
            log_audit_event(
                event_type="UNAUTHORIZED_DIRECTIVE_ATTEMPT",
                actor={"type": "slack_user", "id": user_id or "unknown"},
                action=directive_name,
                target=f"{ctx.input.channel_id}:{ctx.input.thread_ts}",
                details=details or {},
                severity="CRITICAL",
                status="BLOCKED",
            )
        except Exception as ae:  # noqa: BLE001
            logger.error(f"[VALIDATION] Failed to emit audit event for unauthorized directive: {ae}")

        try:
            await post_sys_msg(
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
                text=f"⛔ *Permission Denied*: Only workspace administrators can execute `/{directive_name}`.",
            )
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[VALIDATION] Failed delivering unauthorized directive notice: {post_err}")
        return {"ok": False, "halted": True, "action": directive_name, "reason": "unauthorized"}

    return None


def _log_admin_directive_audit(
    ctx: TurnContext,
    directive_name: str,
    details: dict[str, Any] | None = None,
    *,
    status: str = "SUCCESS",
) -> None:
    """Records ADMIN_DIRECTIVE_EXECUTED after directive execution finishes."""
    from services.audit_logger import log_audit_event

    user_id = getattr(ctx.input, "user_id", None)
    try:
        log_audit_event(
            event_type="ADMIN_DIRECTIVE_EXECUTED",
            actor={"type": "slack_admin", "id": user_id or "unknown"},
            action=directive_name,
            target=f"{ctx.input.channel_id}:{ctx.input.thread_ts}",
            details=details or {},
            severity="WARNING",
            status=status,
        )
    except Exception as ae:  # noqa: BLE001
        logger.error(f"[VALIDATION] Failed to emit admin directive audit event: {ae}")


async def handle_slash_directives(
    ctx: TurnContext,
    directives: Any,
    post_sys_msg: Any,
) -> dict[str, Any] | None:
    """
    Executes administrative slash directives and persistent modifier settings.
    Returns a result dict if the turn should halt, or None to continue validation.
    """
    async def _safe_post_sys_msg(text: str) -> None:
        try:
            await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=text)
        except Exception as post_err:  # noqa: BLE001
            logger.error(f"[VALIDATION] Failed posting directive system message: {post_err}")

    # Check for stop_discussion action
    if directives.is_stop or any(a.name == "stop_discussion" for a in ctx.actions):
        logger.info(f"[ROUTER] Stop action triggered for thread {ctx.thread_key}.")
        thread_state_manager.request_stop(ctx.input.channel_id, ctx.input.thread_ts)
        return {"ok": True, "halted": True, "action": "stop_discussion"}

    thread_state_manager.clear_stop(ctx.input.channel_id, ctx.input.thread_ts)

    # Centralized declarative admin gate for all directive actions
    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()

    validated_actions = []
    for act in list(ctx.actions or []):
        sk = (
            skill_registry.resolve_skill(act.name)
            if hasattr(skill_registry, "resolve_skill")
            else skill_registry.get(act.name)
        )
        if sk and getattr(sk, "requires_admin", False) is True:
            if getattr(act, "origin", "slash") != "slash":
                logger.warning(
                    f"[VALIDATION] Refusing to execute inferred admin-required action '{act.name}' (origin='{getattr(act, 'origin', 'unknown')}')"
                )
                continue
            admin_check = await require_directive_admin(
                ctx,
                directive_name=sk.name,
                post_sys_msg=post_sys_msg,
                details=act.params or {},
            )
            if admin_check:
                return admin_check
        validated_actions.append(act)
    ctx.actions = validated_actions

    # Plan 293: slash-origin /continue or /resume combined with other directives in the same
    # message (e.g. "/grant_skill_for_all document_reader /resume") must not halt early below.
    has_resume_action = any(
        a.name == "continue_discussion" and getattr(a, "origin", "slash") == "slash" for a in ctx.actions
    )

    # Pre-dispatch exclusive command-only actions (e.g. create_workflow_fixed) before any
    # mutating inline directive so they abort cleanly with zero side-effects when combined
    # with other directives, modifiers, or prompt text.
    pre_dispatched_ids: set[int] = set()
    for act in ctx.actions:
        if (
            getattr(act, "name", "") in _COMMAND_ONLY_EXCLUSIVE_ACTIONS
            and getattr(act, "origin", "slash") == "slash"
        ):
            pre_dispatched_ids.add(id(act))
            act_res = await _execute_registered_action(ctx, act, skill_registry, _safe_post_sys_msg)
            if act_res and isinstance(act_res, dict) and act_res.get("halted"):
                return act_res

    # Process /forget_thread action (strictly slash-only + admin-only GDPR erasure)
    raw_forget_acts = [
        a
        for a in (getattr(directives, "actions", None) or [])
        if getattr(a, "name", "") in ("forget_thread", "forget-thread")
    ]
    if any(getattr(a, "origin", "slash") != "slash" for a in raw_forget_acts) and not any(
        getattr(a, "origin", "slash") == "slash" for a in ctx.actions if a.name in ("forget_thread", "forget-thread")
    ):
        logger.warning(f"[VALIDATION] Blocked inferred /forget_thread directive in {ctx.input.channel_id}:{ctx.input.thread_ts}")

    forget_act = next(
        (
            a
            for a in ctx.actions
            if a.name in ("forget_thread", "forget-thread") and getattr(a, "origin", "slash") == "slash"
        ),
        None,
    )
    if forget_act:
        import asyncio

        from services.retention_service import execute_gdpr_thread_erasure

        admin_check = await require_directive_admin(
            ctx,
            directive_name="forget_thread",
            post_sys_msg=post_sys_msg,
            details=forget_act.params or {},
        )
        if admin_check:
            return admin_check

        caller_task = getattr(ctx, "current_task", None) or asyncio.current_task()
        result = await execute_gdpr_thread_erasure(
            ctx.input.channel_id,
            ctx.input.thread_ts,
            actor={"type": "user", "id": getattr(ctx.input, "user_id", None) or "unknown"},
            caller_task=caller_task,
        )

        if result.is_complete:
            try:
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text=(
                        "🧹 *Thread Data Forgotten (GDPR Purge)*: All persisted histories, notes, "
                        "downloads, and memory caches for this channel thread have been permanently deleted."
                    ),
                )
            except Exception as pe:  # noqa: BLE001
                logger.warning(f"[VALIDATION] Failed delivering GDPR forget notice: {pe}")
            return {
                "ok": True,
                "halted": True,
                "action": "forget_thread",
                "status": "forgotten",
                "deleted": result.deleted,
                "errors": {},
            }
        else:
            failed_steps = ", ".join(f"`{k}`" for k in sorted(result.errors))
            try:
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text=(
                        "⚠️ *Partial Thread Data Erasure (GDPR Purge Incomplete)*: Database rows were purged, "
                        f"but cleanup failed for: {failed_steps}. Check server logs and the audit trail, "
                        "then retry `/forget_thread` or `DELETE /api/threads/{channel_id}/{thread_ts}`."
                    ),
                )
            except Exception as pe:  # noqa: BLE001
                logger.warning(f"[VALIDATION] Failed delivering partial GDPR notice: {pe}")
            return {
                "ok": False,
                "halted": True,
                "action": "forget_thread",
                "status": "partial",
                "deleted": result.deleted,
                "errors": result.errors,
            }

    # Process /grant_skill_for_all action
    grant_act = next((a for a in ctx.actions if a.name in ("grant_skill_for_all", "grant_for_all")), None)
    if grant_act and getattr(grant_act, "origin", "slash") == "slash":
        from config_store.app_settings import app_settings_manager
        from services.thread_skills_store import thread_skills_manager
        from core.registry import get_skill_registry

        skill_registry = get_skill_registry()

        requested_skills = grant_act.params.get("skills", [])
        if not requested_skills:
            msg = "⚠️ *Missing Skills*: Please specify at least one skill to grant for all agents.\n_Example: `/grant_skill_for_all web_research rag`_"
            await _safe_post_sys_msg(msg)
            return {"ok": True, "halted": True, "action": "grant_skill_for_all"}
        else:
            known_agent_skills = {s.name for s in skill_registry.get_agent_skills()}
            valid_skills = [s for s in requested_skills if s in known_agent_skills]
            invalid_skills = [s for s in requested_skills if s not in known_agent_skills]

            lines = []
            if invalid_skills:
                avail = ", ".join(f"`{s}`" for s in sorted(known_agent_skills))
                lines.append(
                    f"⚠️ *Unknown or non-agent skill(s)*: {', '.join(f'`{s}`' for s in invalid_skills)}.\n_Available agent skills: {avail}_"
                )

            if valid_skills:
                try:
                    active_skills, _exp_ts = thread_skills_manager.grant_skills(
                        ctx.input.channel_id,
                        ctx.input.thread_ts,
                        valid_skills,
                        actor_user_id=getattr(ctx.input, "user_id", None),
                    )
                    _log_admin_directive_audit(
                        ctx, "grant_skill_for_all", details={"skills": valid_skills}, status="SUCCESS"
                    )
                except Exception as ge:  # noqa: BLE001
                    _log_admin_directive_audit(
                        ctx,
                        "grant_skill_for_all",
                        details={"skills": valid_skills, "error": str(ge)[:200]},
                        status="FAILURE",
                    )
                    await _safe_post_sys_msg(
                        "⚠️ *Failed to grant thread-global skills*: command failed. Check logs for details."
                    )
                    return {"ok": False, "halted": True, "action": "grant_skill_for_all", "error": str(ge)[:200]}
                ttl_hours = app_settings_manager.get_thread_skill_expiration_time()
                skills_str = ", ".join(f"`{s}`" for s in valid_skills)
                active_str = ", ".join(f"`{s}`" for s in active_skills)
                lines.append(
                    f"🌐 *Thread-Global Skills Granted*\n"
                    f"Added {skills_str} for all agents in this thread for *{ttl_hours:.1f} hours*.\n"
                    f"Currently active in thread: {active_str}"
                )

            if lines:
                await _safe_post_sys_msg("\n\n".join(lines))

            if (not valid_skills or not has_substantive_prompt(ctx.raw_text_cleaned)) and not has_resume_action:
                return {"ok": True, "halted": True, "action": "grant_skill_for_all"}

    # Process /grant_skill action
    grant_skill_act = next((a for a in ctx.actions if a.name == "grant_skill"), None)
    if grant_skill_act and getattr(grant_skill_act, "origin", "slash") == "slash":
        from config_store.app_settings import app_settings_manager
        from services.thread_skills_store import thread_skills_manager
        from core.registry import get_skill_registry
        from pipeline.entity_resolver import entity_resolver

        skill_registry = get_skill_registry()

        requested_skill = grant_skill_act.params.get("skill")
        requested_agents = grant_skill_act.params.get("agents", [])

        if not requested_skill and grant_skill_act.params.get("skills"):
            requested_skill = grant_skill_act.params["skills"][0]

        example_ag = get_example_agent_display("AgentName")
        if not requested_skill and not requested_agents:
            msg = (
                "⚠️ *Missing Parameters*: Please specify a skill and at least one agent.\n"
                f"_Example: `/grant_skill web_research {example_ag}` or `/grant_skill [web_research] [{example_ag}]`_"
            )
            await _safe_post_sys_msg(msg)
            return {"ok": True, "halted": True, "action": "grant_skill"}

        if not requested_skill:
            msg = (
                "⚠️ *Missing Skill*: Please specify a skill to grant.\n"
                f"_Example: `/grant_skill web_research {example_ag}`_"
            )
            await _safe_post_sys_msg(msg)
            return {"ok": True, "halted": True, "action": "grant_skill"}

        if not requested_agents:
            msg = (
                f"⚠️ *Missing Agent*: Please specify at least one agent to grant `{requested_skill}` to.\n"
                f"_Example: `/grant_skill {requested_skill} {example_ag}`_"
            )
            await _safe_post_sys_msg(msg)
            return {"ok": True, "halted": True, "action": "grant_skill"}

        known_agent_skills = {s.name for s in skill_registry.get_agent_skills()}
        is_valid_skill = requested_skill in known_agent_skills

        resolved_agents: list[str] = []
        unresolved_agents: list[str] = []
        for ag in requested_agents:
            candidates = entity_resolver.resolve_candidates(ag)
            if candidates:
                resolved_agents.extend(candidates)
            else:
                unresolved_agents.append(ag)
        resolved_agents = list(dict.fromkeys(resolved_agents))

        lines = []
        if not is_valid_skill:
            avail = ", ".join(f"`{s}`" for s in sorted(known_agent_skills))
            lines.append(f"⚠️ *Unknown or non-agent skill*: `{requested_skill}`.\n_Available agent skills: {avail}_")

        if unresolved_agents:
            registered_agents = list(entity_resolver._get_agents_map().keys())
            avail_ag = ", ".join(
                f"`{u}`" for u in sorted(entity_resolver.get_username(a) for a in registered_agents)
            )
            lines.append(
                f"⚠️ *Unknown agent(s)*: {', '.join(f'`{a}`' for a in unresolved_agents)}.\n_Available agents: {avail_ag}_"
            )

        if is_valid_skill and resolved_agents:
            try:
                thread_skills_manager.grant_agent_skills(
                    ctx.input.channel_id,
                    ctx.input.thread_ts,
                    requested_skill,
                    resolved_agents,
                    actor_user_id=getattr(ctx.input, "user_id", None),
                )
                _log_admin_directive_audit(
                    ctx,
                    "grant_skill",
                    details={"skill": requested_skill, "agents": resolved_agents},
                    status="SUCCESS",
                )
            except Exception as ge:  # noqa: BLE001
                _log_admin_directive_audit(
                    ctx,
                    "grant_skill",
                    details={"skill": requested_skill, "agents": resolved_agents, "error": str(ge)[:200]},
                    status="FAILURE",
                )
                await _safe_post_sys_msg(
                    "⚠️ *Failed to grant agent skill*: command failed. Check logs for details."
                )
                return {"ok": False, "halted": True, "action": "grant_skill", "error": str(ge)[:200]}
            ttl_hours = app_settings_manager.get_thread_skill_expiration_time()
            agents_str = ", ".join(f"`{entity_resolver.get_username(a)}`" for a in resolved_agents)
            lines.append(
                f"🎯 *Agent Skill Granted*\n"
                f"Granted `{requested_skill}` to {agents_str} in this thread for *{ttl_hours:.1f} hours*."
            )

        if lines:
            await _safe_post_sys_msg("\n\n".join(lines))

        if (not (is_valid_skill and resolved_agents) or not has_substantive_prompt(ctx.raw_text_cleaned)) and not has_resume_action:
            return {"ok": True, "halted": True, "action": "grant_skill"}

    # Process /revoke_skill_for_all action
    revoke_act = next((a for a in ctx.actions if a.name in ("revoke_skill_for_all", "revoke_for_all")), None)
    if revoke_act and getattr(revoke_act, "origin", "slash") == "slash":
        from services.thread_skills_store import thread_skills_manager

        skills_to_revoke = revoke_act.params.get("skills", [])
        if not skills_to_revoke:
            msg = "⚠️ *Missing Parameters*: Please specify skills to revoke or `all`.\n_Example: `/revoke_skill_for_all web_research` or `/revoke_skill_for_all all`_"
            await _safe_post_sys_msg(msg)
            return {"ok": True, "halted": True, "action": "revoke_skill_for_all"}
        else:
            try:
                remaining = thread_skills_manager.revoke_skills(
                    ctx.input.channel_id,
                    ctx.input.thread_ts,
                    skills_to_revoke,
                    actor_user_id=getattr(ctx.input, "user_id", None),
                )
                _log_admin_directive_audit(
                    ctx, "revoke_skill_for_all", details={"skills": skills_to_revoke}, status="SUCCESS"
                )
            except Exception as re:  # noqa: BLE001
                _log_admin_directive_audit(
                    ctx,
                    "revoke_skill_for_all",
                    details={"skills": skills_to_revoke, "error": str(re)[:200]},
                    status="FAILURE",
                )
                await _safe_post_sys_msg(
                    "⚠️ *Failed to revoke thread-global skills*: command failed. Check logs for details."
                )
                return {"ok": False, "halted": True, "action": "revoke_skill_for_all", "error": str(re)[:200]}
            if not remaining or any(s.lower() == "all" for s in skills_to_revoke):
                msg = "🗑️ *Revoked all thread-global skills* for this thread."
            else:
                rem_str = ", ".join(f"`{s}`" for s in remaining)
                msg = f"🗑️ *Revoked specified thread-global skills*. Remaining active in thread: {rem_str}"
            await _safe_post_sys_msg(msg)
            if not has_substantive_prompt(ctx.raw_text_cleaned) and not has_resume_action:
                return {"ok": True, "halted": True, "action": "revoke_skill_for_all"}

    # Check if user prompt attempts to refer to an expired thread skill
    from services.thread_skills_store import thread_skills_manager

    expired_skills = thread_skills_manager.get_expired_skills(ctx.input.channel_id, ctx.input.thread_ts)
    if expired_skills and ctx.raw_text_cleaned:
        mentioned_expired = [
            s
            for s in expired_skills
            if s.lower() in ctx.raw_text_cleaned.lower() or s.replace("_", " ").lower() in ctx.raw_text_cleaned.lower()
        ]
        if mentioned_expired:
            exp_str = ", ".join(f"`{s}`" for s in mentioned_expired)
            exp_msg = (
                f"⚠️ *Expired Global Skill*: The thread-global skill {exp_str} has expired.\n"
                f"Run `/grant_skill_for_all {mentioned_expired[0]}` in this thread to re-enable access for all agents."
            )
            await _safe_post_sys_msg(exp_msg)

    # Execute any registered orchestrator action handlers (isolate failures per action)
    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()
    # Plan 299 (T-2.5): a standalone /rounds N on a stopped thread returns a halt to preserve
    # the stop_snapshot — defer that halt until the persistent-modifier blocks below
    # (/max_words, /min_words, /exclude, /include, format modifiers) have been applied, so a
    # combined "/rounds 3 /max_words 50" persists BOTH values before halting cleanly.
    deferred_halt_res: dict[str, Any] | None = None
    for act in ctx.actions:
        if id(act) in pre_dispatched_ids:
            continue
        act_res = await _execute_registered_action(ctx, act, skill_registry, _safe_post_sys_msg)
        if act_res and isinstance(act_res, dict) and act_res.get("halted"):
            if act_res.get("action") == "rounds" and deferred_halt_res is None:
                deferred_halt_res = act_res
                continue
            return act_res

    # Update persistent word limits and off toggles
    from core.config import is_slack_admin
    from services.audit_logger import log_audit_event

    is_admin = is_slack_admin(getattr(ctx.input, "user_id", None))

    attempted_off = bool(
        (ctx.modifiers or {}).get("max_words") == "off"
        or (ctx.modifiers or {}).get("min_words") == "off"
        or (ctx.modifiers or {}).get("scribe_max_words") == "off"
        or (ctx.modifiers or {}).get("scribe_min_words") == "off"
        or any(a.name == "exclude_agents" and a.params.get("off") for a in ctx.actions)
        or any(a.name == "include_agents" and a.params.get("off") for a in ctx.actions)
        or any(a.name in ("scribe_max_words", "scribe_min_words") and a.params.get("words") == "off" for a in ctx.actions)
    )
    if attempted_off and not is_admin:
        logger.warning(f"[SECURITY] Non-admin '{ctx.input.user_id}' denied from turning off directives on {ctx.thread_key}")
        try:
            log_audit_event(
                event_type="UNAUTHORIZED_DIRECTIVE_ATTEMPT",
                actor={"type": "slack_user", "id": getattr(ctx.input, "user_id", None) or "unknown"},
                action="directive_off_toggle",
                target=f"{ctx.input.channel_id}:{ctx.input.thread_ts}",
                details={"modifiers": dict(ctx.modifiers or {})},
                severity="CRITICAL",
                status="BLOCKED",
            )
        except Exception as ae:  # noqa: BLE001
            logger.error(f"[VALIDATION] Failed emitting audit for unauthorized off toggle: {ae}")
        msg = "⚠️ *Permission Denied*: Only Slack administrators are authorized to turn off safety or constraint directives."
        try:
            await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[VALIDATION] Failed delivering unauthorized off notice: {post_err}")
        return {"ok": False, "halted": True, "error": "admin_required"}

    max_words_val = (ctx.modifiers or {}).get("max_words")
    if max_words_val == "off":
        if isinstance(ctx.modifiers, dict):
            ctx.modifiers.pop("max_words", None)
        if is_admin:
            thread_state_manager.clear_max_words(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "max_words_off", details={"constraint": "max_words"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off max_words")
    else:
        min_b, max_b = INT_MODIFIER_BOUNDS["max_words"]
        coerced = coerce_int_modifier(max_words_val, min_b, max_b) if max_words_val is not None else None
        if coerced is not None:
            thread_state_manager.set_max_words(ctx.input.channel_id, ctx.input.thread_ts, coerced)

    min_words_val = (ctx.modifiers or {}).get("min_words")
    if min_words_val == "off":
        if isinstance(ctx.modifiers, dict):
            ctx.modifiers.pop("min_words", None)
        if is_admin:
            thread_state_manager.clear_min_words(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "min_words_off", details={"constraint": "min_words"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off min_words")
    else:
        min_b, max_b = INT_MODIFIER_BOUNDS["min_words"]
        coerced = coerce_int_modifier(min_words_val, min_b, max_b) if min_words_val is not None else None
        if coerced is not None:
            thread_state_manager.set_min_words(ctx.input.channel_id, ctx.input.thread_ts, coerced)

    scribe_max_val = (ctx.modifiers or {}).get("scribe_max_words")
    if scribe_max_val is None:
        for act in ctx.actions:
            if act.name == "scribe_max_words":
                scribe_max_val = act.params.get("words")
                break
    if scribe_max_val == "off":
        if isinstance(ctx.modifiers, dict):
            ctx.modifiers.pop("scribe_max_words", None)
        if is_admin:
            thread_state_manager.clear_scribe_max_words(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "scribe_max_words_off", details={"constraint": "scribe_max_words"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off scribe_max_words")
    else:
        min_b, max_b = INT_MODIFIER_BOUNDS["scribe_max_words"]
        coerced = coerce_int_modifier(scribe_max_val, min_b, max_b) if scribe_max_val is not None else None
        if coerced is not None:
            thread_state_manager.set_scribe_max_words(ctx.input.channel_id, ctx.input.thread_ts, coerced)

    scribe_min_val = (ctx.modifiers or {}).get("scribe_min_words")
    if scribe_min_val is None:
        for act in ctx.actions:
            if act.name == "scribe_min_words":
                scribe_min_val = act.params.get("words")
                break
    if scribe_min_val == "off":
        if isinstance(ctx.modifiers, dict):
            ctx.modifiers.pop("scribe_min_words", None)
        if is_admin:
            thread_state_manager.clear_scribe_min_words(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "scribe_min_words_off", details={"constraint": "scribe_min_words"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off scribe_min_words")
    else:
        min_b, max_b = INT_MODIFIER_BOUNDS["scribe_min_words"]
        coerced = coerce_int_modifier(scribe_min_val, min_b, max_b) if scribe_min_val is not None else None
        if coerced is not None:
            thread_state_manager.set_scribe_min_words(ctx.input.channel_id, ctx.input.thread_ts, coerced)

    def _normalize_agent_refs(raw_agents: list[str]) -> list[str]:
        from pipeline.entity_resolver import entity_resolver

        normalized: list[str] = []
        for ag in raw_agents:
            canon = entity_resolver.resolve_internal_key(str(ag))
            if canon and canon not in normalized:
                normalized.append(canon)
        return normalized

    exclude_off = any(a.name == "exclude_agents" and a.params.get("off") for a in ctx.actions)
    if exclude_off:
        if is_admin:
            thread_state_manager.clear_excluded_agents(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "exclude_off", details={"constraint": "exclude"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off agent exclusions")
    elif ctx.excluded_agents:
        for ag in _normalize_agent_refs(ctx.excluded_agents):
            thread_state_manager.add_excluded_agent(ctx.input.channel_id, ctx.input.thread_ts, ag)

    include_off = any(a.name == "include_agents" and a.params.get("off") for a in ctx.actions)
    if include_off:
        if is_admin:
            thread_state_manager.clear_included_agents(ctx.input.channel_id, ctx.input.thread_ts)
            _log_admin_directive_audit(ctx, "include_off", details={"constraint": "include"}, status="SUCCESS")
        else:
            logger.warning(f"[VALIDATION] Non-admin '{ctx.input.user_id}' attempted to turn off agent inclusions")
    elif ctx.included_agents:
        for ag in _normalize_agent_refs(ctx.included_agents):
            thread_state_manager.add_included_agent(ctx.input.channel_id, ctx.input.thread_ts, ag)

    # Persist custom format modifiers into thread state (strictly verified prompt modifier skills only)
    from pipeline.directive_parser.parser import sanitize_modifier_value

    registered_mod_skills: dict[str, Any] = {
        s.name: s
        for s in skill_registry.list_skills()
        if getattr(s, "scope", "") == "prompt_modifier" and getattr(s, "instructions", "")
    }
    custom_mods: dict[str, Any] = {}
    for k, v in (ctx.modifiers or {}).items():
        if k in (
            "max_words",
            "min_words",
            "history",
            "file_use",
            "target_file",
            "excluded_agents",
            "included_agents",
            "scribe_max_words",
            "scribe_min_words",
            "language",
        ):
            continue
        if k not in registered_mod_skills:
            continue
        sk = registered_mod_skills[k]
        if getattr(sk, "requires_admin", False):
            # Admin-gated modifiers are only honored from an explicit slash command — never
            # from LLM-inferred or injected modifiers, even for admin callers.
            if k not in getattr(directives, "explicit_slash_modifiers", set()):
                logger.warning(
                    f"[VALIDATION] Refusing admin-required prompt modifier '{k}' without explicit slash origin "
                    f"on {ctx.input.channel_id}:{ctx.input.thread_ts}"
                )
                try:
                    log_audit_event(
                        event_type="UNAUTHORIZED_DIRECTIVE_ATTEMPT",
                        actor={"type": "slack_user", "id": getattr(ctx.input, "user_id", None) or "unknown"},
                        action=k,
                        target=f"{ctx.input.channel_id}:{ctx.input.thread_ts}",
                        details={"modifier": k, "origin": "non_slash_modifier"},
                        severity="CRITICAL",
                        status="BLOCKED",
                    )
                except Exception as ae:  # noqa: BLE001
                    logger.error(f"[VALIDATION] Failed emitting audit for non-slash admin modifier: {ae}")
                continue
            admin_check = await require_directive_admin(
                ctx,
                k,
                _safe_post_sys_msg,
                details={"modifier": k, "origin": "slash_modifier"},
            )
            if admin_check is not None:
                continue
        sanitized = sanitize_modifier_value(v)
        if sanitized is None:
            logger.warning(f"[VALIDATION] Dropping non-primitive/invalid modifier value for key '{k}'")
            continue
        custom_mods[k] = sanitized
    if custom_mods and not ctx.input.is_bot_trigger:
        existing_mods = thread_state_manager.get_format_modifiers(ctx.input.channel_id, ctx.input.thread_ts)
        if isinstance(existing_mods, dict):
            existing_mods.update(custom_mods)
        else:
            existing_mods = dict(custom_mods)
        thread_state_manager.set_format_modifiers(ctx.input.channel_id, ctx.input.thread_ts, existing_mods)

    if deferred_halt_res is not None:
        # Plan 299 (T-2.5): every sibling modifier has been persisted — now honor the deferred
        # /rounds halt (the confirmation notice was already posted by the rounds action).
        return deferred_halt_res

    # If user message only contained directive toggles and no discussion prompt, halt cleanly
    is_pure_toggle = bool(
        (
            max_words_val == "off"
            or min_words_val == "off"
            or scribe_max_val == "off"
            or scribe_min_val == "off"
            or exclude_off
            or include_off
        )
        and not has_substantive_prompt(ctx.raw_text_cleaned)
        and not has_resume_action
    )
    if is_pure_toggle:
        msg = "⚙️ *Thread Configuration Updated*: Requested directive constraints have been turned off for this thread."
        await _safe_post_sys_msg(msg)
        return {"ok": True, "halted": True, "action": "directive_toggle"}

    # Plan 293: /continue or /resume (slash-origin continue_discussion) restores the persisted
    # /stop snapshot after all grants/exclusions/inclusions/modifiers above have been persisted,
    # then resumes the discussion from the interrupted speaker.
    if has_resume_action:
        from core.slash_boundary import strip_slack_user_mentions
        from pipeline.entity_resolver import entity_resolver

        snapshot = thread_state_manager.get_stop_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
        if snapshot is None:
            await _safe_post_sys_msg(
                "ℹ️ *Nothing to Resume*: There is no stopped discussion to continue in this thread."
            )
            return {"ok": True, "halted": True, "action": "continue_discussion", "reason": "no_stop_snapshot"}

        effective_excluded = {
            entity_resolver.resolve_internal_key(str(a)) or str(a)
            for a in thread_state_manager.get_excluded_agents(ctx.input.channel_id, ctx.input.thread_ts)
        }
        resume_remaining = [
            a for a in (snapshot.get("remaining_agents") or []) if a and a not in effective_excluded
        ]
        for ag in _normalize_agent_refs(ctx.included_agents):
            if ag not in resume_remaining:
                resume_remaining.append(ag)

        # DEEP-227 (T-3.1): a /rounds N issued after /stop zeroes thread_sessions.rounds at
        # stop time, so a live rounds value > 0 proves an explicit post-stop /rounds directive
        # and must win over the pre-stop snapshotted rounds.
        live_rounds = int(thread_state_manager.get_rounds(ctx.input.channel_id, ctx.input.thread_ts) or 0)
        restored_rounds = live_rounds if live_rounds > 0 else int(snapshot.get("rounds", 0) or 0)
        if not resume_remaining and restored_rounds > 1:
            # Multi-round wraparound: the stopped round was exhausted, so resume from the
            # snapshotted round sequence with one round left.
            restored_rounds -= 1
            resume_remaining = [
                a for a in (snapshot.get("round_sequence") or []) if a and a not in effective_excluded
            ]

        if not resume_remaining:
            thread_state_manager.clear_stop_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
            await _safe_post_sys_msg(
                "⚠️ *Cannot Resume*: All remaining agents in the stopped discussion are currently excluded."
            )
            return {"ok": True, "halted": True, "action": "continue_discussion", "reason": "all_agents_excluded"}

        restored_prompt = (
            snapshot.get("active_prompt")
            or thread_state_manager.get_initial_prompt(ctx.input.channel_id, ctx.input.thread_ts)
            or ""
        )
        extra_guidance = ""
        if has_substantive_prompt(ctx.raw_text_cleaned):
            extra_guidance = strip_slack_user_mentions(ctx.raw_text_cleaned).strip()
            if extra_guidance:
                restored_prompt = f"{restored_prompt}\n\n[User Continuation Guidance]: {extra_guidance}"

        first_agent, remaining_after = thread_state_manager.restore_stop_snapshot(
            ctx.input.channel_id,
            ctx.input.thread_ts,
            snapshot=snapshot,
            resume_remaining=resume_remaining,
            restored_prompt=restored_prompt,
            restored_rounds=restored_rounds,
        )

        # Plan 299 (T-3.1): mark the resumed speaker in-flight BEFORE any Slack I/O so a
        # /stop landing during the resume notice still captures first_agent first in
        # pop_in_flight_agents (validation.py re-marks idempotently on the bypass path).
        thread_state_manager.mark_agent_in_flight(
            ctx.input.channel_id, ctx.input.thread_ts, first_agent
        )

        ctx.resumed_from_stop = True
        ctx.agent_key = first_agent
        ctx.prompt = restored_prompt
        ctx.raw_text_cleaned = restored_prompt

        # DEEP-224 (T-2.3): when /continue resumes a Gather (end_chain) speaker in a
        # SCATTER_GATHER workflow, the resumed turn must run with the synthesis prompt and
        # (when further turns remain) defer the round decrement to the unified scatter-gather
        # driver (otherwise PostRecordStage resets remaining_agents to round_seq prematurely
        # and Round 2's start_chain[0] opener gets scattered concurrently with the specialists).
        import dataclasses

        from core.models import OrchestrationMode
        from config_store.agent_settings import get_orchestration_mode, get_sandwich_config
        from prompts.builder import render_prompt_template

        resume_wf_snap = thread_state_manager.get_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
        resume_mode = resume_wf_snap.get("mode") if resume_wf_snap else get_orchestration_mode()
        if resume_mode in (OrchestrationMode.SCATTER_GATHER, "scatter_gather"):
            resume_sandwich = resume_wf_snap.get("sandwich_config") if resume_wf_snap else get_sandwich_config()
            resume_end_chain = (
                resume_sandwich.get("end_chain", []) if isinstance(resume_sandwich, dict) else []
            )
            if first_agent in resume_end_chain:
                synthesis_prompt = render_prompt_template(
                    "turn_directives", "scatter_gather_synthesis_prompt"
                )
                # Plan 299 (T-2.1): defer the round decrement ONLY when the resumed Gather
                # turn is not the final turn of the final round — otherwise PostRecordStage
                # skips clear_rounds()/clear_round_execution_state() forever, leaving
                # status='active' with rounds=1 and ephemeral round state uncleaned.
                if bool(remaining_after) or restored_rounds > 1:
                    ctx.input = dataclasses.replace(ctx.input, defer_round_decrement=True)
                # Preserve any /continue guidance the user appended — the synthesis prompt
                # would otherwise overwrite the [User Continuation Guidance] block above.
                gather_prompt = (
                    synthesis_prompt
                    if not extra_guidance
                    else f"{synthesis_prompt}\n\n[User Continuation Guidance]: {extra_guidance}"
                )
                ctx.prompt = gather_prompt
                ctx.raw_text_cleaned = gather_prompt
        ctx.was_explicit_target = False
        ctx.is_custom_flow = bool(snapshot.get("custom_flow"))
        ctx.is_open_debate = bool(snapshot.get("open_debate"))
        ctx.is_pure_skill_task = bool(snapshot.get("is_pure_skill_task"))
        file_context = snapshot.get("file_context")
        if file_context is not None:
            restored_fc = dict(file_context)
            authorized = restored_fc.get("authorized_agents")
            if isinstance(authorized, list):
                restored_fc["authorized_agents"] = set(authorized)
            ctx.file_context = restored_fc
        ctx.thread_language = (
            thread_state_manager.get_language(ctx.input.channel_id, ctx.input.thread_ts) or "English"
        )

        first_display = entity_resolver.get_username(first_agent)
        await _safe_post_sys_msg(
            f"▶️ *Resuming Discussion*: Continuing from *{first_display}* ({len(remaining_after)} remaining in queue)."
        )
        return None

    return None
