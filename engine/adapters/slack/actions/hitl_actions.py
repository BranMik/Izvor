import logging
from typing import Any

from fastapi import BackgroundTasks, Response

from core.config import is_slack_admin
from core.registry import active_thread_scope
from core.security_utils import is_tool_error_payload, wrap_untrusted_content
from core.thread_locks import (
    _SIBLING_RESUME_LOCKS as _SIBLING_RESUME_LOCKS,
    _SIBLING_RESUME_LOCKS_MAX as _SIBLING_RESUME_LOCKS_MAX,
    get_sibling_resume_lock,
    reset_sibling_resume_locks as reset_sibling_resume_locks,
)
from services.audit_logger import log_audit_event_async
from services.hitl import compute_args_hash
from services.slack import (
    post_ephemeral_to_slack,
    post_message_to_slack,
    update_slack_message,
)

logger = logging.getLogger("IzvorBackend.SlackInteractivity.HITL")

# DA1-08 (DEEP-212): per-thread locks serialize sibling checkpoint resumptions so clicking
# Approve on two scatter-gather branch cards simultaneously never cancels a running sibling.
# DEEP-230 (T-2.6): the registry now lives in L1 core.thread_locks (single source of truth);
# the names above are re-exported here for existing callers/tests.


async def _update_orphaned_hitl_message(chk: Any, text: str) -> None:
    """DA1-13 (DEEP-221): best-effort update of a HITL pause status message left orphaned."""
    if chk is None or chk.pause_reason != "hitl":
        return
    mid_ts = getattr(chk, "intermediate_msg_ts", None)
    if not mid_ts:
        return
    try:
        await update_slack_message(channel_id=chk.channel_id, ts=mid_ts, text=text)
    except Exception as upd_err:  # noqa: BLE001
        logger.debug(f"[HITL] Failed updating orphaned intermediate message {mid_ts}: {upd_err}")


async def _execute_and_resume_hitl_approval(req: Any, user_id: str) -> None:
    """Executes the pre-approved HITL tool deterministically in background and resumes the calling agent."""
    with active_thread_scope(getattr(req, "channel_id", None), getattr(req, "thread_ts", None)):
        await _execute_and_resume_hitl_approval_in_scope(req, user_id)


async def _execute_and_resume_hitl_approval_in_scope(req: Any, user_id: str) -> None:
    from config_store.agent_settings import settings_manager
    from services.thread_skills_store import thread_skills_manager
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from skills.registry import skill_registry

    channel_id = req.channel_id
    thread_ts = req.thread_ts
    agent_name = req.agent_name
    fn_name = req.fn_name
    fn_args = req.fn_args
    # DEEP-323 (T-3.4): fail closed on non-object tool arguments before any .get()/.keys() access.
    if fn_args is None:
        fn_args = {}
    if not isinstance(fn_args, dict):
        logger.error(
            f"[HITL] Non-object tool arguments for '{fn_name}' ({type(fn_args).__name__}); aborting approved tool execution."
        )
        # R3-3 / DEEP-323: abandon the paired ACTIVE TurnCheckpoint so it is not stranded
        # until the 600s TTL instead of being cleaned up immediately.
        try:
            from services.turn_checkpoint_store import turn_checkpoint_store

            bad_chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(
                req.request_id, include_expired=True
            )
            if bad_chk is not None:
                turn_checkpoint_store.mark_abandoned(bad_chk.checkpoint_id)
                # Plan 299 (T-3.2): update the orphaned Slack intermediate message so the
                # paused HITL card is not left stranded after the invalid-arguments abort.
                await _update_orphaned_hitl_message(
                    bad_chk, "_⚠️ Tool execution aborted (invalid arguments)._"
                )
        except Exception as chk_err:  # noqa: BLE001
            logger.error(f"[HITL] Failed abandoning paired checkpoint for non-object fn_args: {chk_err}")
        # Plan 299 (T-2.2): close the APPROVED row so it never locks out Continue Sequence.
        from services.hitl import expire_hitl_request

        expire_hitl_request(req.request_id)
        return

    logger.info(
        f"[HITL] Auto-executing approved tool '{fn_name}' for agent '{agent_name}' in {(channel_id, thread_ts)}"
    )

    # DA1-07 (DEEP-311): resolve the thread's initiator principal up front — the approver/admin
    # clicker (user_id) is only the actor for audits/notices, never the principal of the resumed turn.
    principal_user_id = (
        getattr(req, "initiator_user_id", None)
        or thread_state_manager.get_initiator_user_id(channel_id, thread_ts)
    )

    # 1. Resolve agent skills + thread-granted skills + global skills, enforced against caller admin rights
    agents_map = settings_manager.get_agents_config()
    agent_cfg = agents_map.get(agent_name) or settings_manager.system_agents_config.get(agent_name, {})
    agent_skills = list(agent_cfg.get("skills", []))
    global_skills = skill_registry.get_global_skills()
    thread_skills = thread_skills_manager.get_active_skills(channel_id, thread_ts)
    active_agent_skills = thread_skills_manager.get_active_agent_skills(channel_id, thread_ts, agent_name)
    # Plan 299 (T-3.3): include per-agent expired skills so an expired /grant_skill
    # emits WARNING SKILL_EXPIRED instead of CRITICAL SECURITY_POLICY_VIOLATION.
    expired_skills = list(
        dict.fromkeys(
            list(thread_skills_manager.get_expired_skills(channel_id, thread_ts))
            + list(thread_skills_manager.get_expired_agent_skills(channel_id, thread_ts, agent_name))
        )
    )
    ttl_hours = thread_skills_manager.get_ttl_seconds() / 3600.0
    candidate_skills = list(dict.fromkeys(agent_skills + global_skills + thread_skills + active_agent_skills))
    effective_skills = skill_registry.filter_skills_for_caller(
        candidate_skills,
        is_admin=is_slack_admin(principal_user_id),
        thread_granted_skills=set(thread_skills) | set(active_agent_skills),
    )

    # 2. Fetch checkpoint first so we can verify generation and thread token_mapping into tool execution
    from services.turn_checkpoint_store import turn_checkpoint_store
    from orchestration.agent_router import continue_discussion_from_turn_result

    chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(req.request_id)
    # The checkpoint's own initiator principal wins over the request/thread fallback.
    principal_user_id = (getattr(chk, "initiator_user_id", None) if chk else None) or principal_user_id
    claim_held = False
    if chk is not None and chk.status in ("ACTIVE", "PENDING"):
        # DA-201: claim the checkpoint BEFORE consuming the approval or executing the tool,
        # so a concurrent stop/supersede cannot strand an executed tool with an abandoned checkpoint.
        if not turn_checkpoint_store.claim_for_resume(chk.checkpoint_id):
            logger.info(
                f"[HITL] Checkpoint '{chk.checkpoint_id}' already claimed by another handler; "
                f"skipping approved tool '{fn_name}' execution."
            )
            # Plan 299 (T-2.2): a losing duplicate-click handler must NEVER invalidate a live
            # winning handler's APPROVED row — expire only when no live RESUMING checkpoint
            # holds the claim (checkpoint missing or in a non-RESUMING status).
            from services.hitl import expire_hitl_request

            latest_chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(
                req.request_id, include_expired=True, include_resuming=True
            )
            if latest_chk is None or latest_chk.status != "RESUMING":
                expire_hitl_request(req.request_id)
            return
        claim_held = True
    claim_handed_off = False
    # DA1-11 (DEEP-217): mark the claim live for the whole approval execution + resume window.
    if chk is not None and claim_held:
        turn_checkpoint_store.mark_claim_live(chk.checkpoint_id)
    try:
        if thread_state_manager.is_stopped(channel_id, thread_ts):
            logger.info(
                f"[HITL] Thread {channel_id}:{thread_ts} was stopped; skipping approved tool '{fn_name}' execution."
            )
            if chk is not None:
                turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
                await _update_orphaned_hitl_message(chk, "_⏹️ Request cancelled (thread stopped)._")
                claim_handed_off = True
            # Plan 299 (T-2.2): close the APPROVED row so the aborted approval never locks out
            # Continue Sequence (Schema v18: DENIED + expires_at in the past).
            from services.hitl import expire_hitl_request

            expire_hitl_request(req.request_id)
            return
        if chk is not None:
            current_gen = thread_state_manager.get_generation(channel_id, thread_ts)
            chk_gen = getattr(chk, "my_generation", None)
            if chk_gen is not None and chk_gen != current_gen:
                logger.info(
                    f"[HITL] Checkpoint '{chk.checkpoint_id}' generation ({chk_gen}) "
                    f"is superseded by thread generation ({current_gen}). Skipping approved tool execution."
                )
                turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
                await _update_orphaned_hitl_message(chk, "_⏹️ Superseded by a newer message._")
                claim_handed_off = True
                # Plan 299 (T-2.2): close the APPROVED row on supersession as well.
                from services.hitl import expire_hitl_request

                expire_hitl_request(req.request_id)
                return

        active_token_mapping: dict[str, str] = dict(chk.token_mapping or {}) if chk else {}

        # 3. Mark approval consumed BEFORE execution (fail-closed) & execute tool deterministically
        try:
            from core.domain import ToolPrincipal
            from orchestration.stages.tool_loop_runner import (
                _should_unmask_tool_args,
                _unmask_argument_values,
            )
            from services.hitl import consume_tool_approval_async

            principal = ToolPrincipal(kind="agent", id=agent_name)
            consumed = await consume_tool_approval_async(channel_id, thread_ts, fn_name, fn_args, agent_name=agent_name)
            if not consumed:
                logger.warning(
                    f"[HITL] Approval consumption failed or expired for '{fn_name}' in {(channel_id, thread_ts)} "
                    f"(request_id={getattr(req, 'request_id', None)})."
                )
                if chk is not None:
                    # DAR-05: release/abandon the held claim so failed consumption never strands RESUMING
                    turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
                    claim_handed_off = True
                await log_audit_event_async(
                    event_type="HITL_CONSUMPTION_FAILED",
                    actor={"type": "slack_user", "id": user_id or "unknown"},
                    action="execute_approved_tool",
                    target=f"{channel_id}:{thread_ts}:{fn_name}",
                    details={"request_id": getattr(req, "request_id", None), "agent": agent_name},
                    severity="CRITICAL",
                    status="BLOCKED",
                )
                try:
                    await post_message_to_slack(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        text=(
                            f"⚠️ Approval for `{fn_name}` could not be consumed (it may have expired or already been used). "
                            "Tool execution was aborted."
                        ),
                    )
                except Exception as post_err:  # noqa: BLE001
                    logger.error(f"[HITL] Failed posting consumption failure notice: {post_err}")
                return

            exec_fn_args = (
                _unmask_argument_values(fn_args, active_token_mapping)
                if (active_token_mapping and _should_unmask_tool_args(fn_name))
                else fn_args
            )
            doc_authorized_agents: set[str] | None = None
            if fn_name == "read_document":
                from services.local_tools import is_same_resource_document

                file_ctx = thread_state_manager.get_file_context(channel_id, thread_ts)
                if isinstance(file_ctx, dict) and file_ctx.get("authorized_agents") is not None:
                    req_rel_path = str(exec_fn_args.get("rel_path", "") or "") if isinstance(exec_fn_args, dict) else ""
                    if is_same_resource_document(req_rel_path, file_ctx):
                        # Plan 299 (T-1.3): canonicalize at ingress so the per-file ACL
                        # comparison in read_document is like-for-like internal keys.
                        from pipeline.entity_resolver import entity_resolver

                        doc_authorized_agents = {
                            entity_resolver.resolve_internal_key(str(a)) or str(a)
                            for a in file_ctx["authorized_agents"]
                        }
            tool_result = await skill_registry.execute_tool_async(
                fn_name,
                exec_fn_args,
                authorized_skills=effective_skills,
                expired_skills=expired_skills,
                ttl_hours=ttl_hours,
                agent_name=principal,
                token_mapping=active_token_mapping,
                authorized_agents=doc_authorized_agents,
            )
            if fn_name == "write_document" and not is_tool_error_payload(tool_result):
                # Plan 316 Phase 3: a successful HITL-approved write_document invalidates
                # stale cached document evidence (and a matching file_context). Failed
                # writes (error payloads or exceptions) must NOT invalidate valid cache.
                written_rel_path = (
                    str(exec_fn_args.get("rel_path", "") or "") if isinstance(exec_fn_args, dict) else ""
                )
                thread_state_manager.invalidate_document_evidence(
                    channel_id, thread_ts, rel_path=written_rel_path or None
                )
        except Exception as e:  # noqa: BLE001 - Resilient tool execution error capture
            logger.error(f"[HITL] Error executing tool '{fn_name}': {e}", exc_info=True)
            tool_result = f"Error executing tool '{fn_name}': {e}"

        if chk is not None and active_token_mapping:
            chk.token_mapping = dict(active_token_mapping)

        # 4. Post tool execution result to Slack thread so all participants have visibility
        from services.security.guardrail import guardrail_service

        raw_tool_str = str(tool_result)
        screening = await guardrail_service.screen_untrusted_tool_output(fn_name, raw_tool_str)
        screened_tool_result = screening.sanitized_content

        display_res = screened_tool_result
        # Unmask PII for human Slack readers when strict privacy mode is on
        from config_store.system_settings import system_settings_manager

        if system_settings_manager.is_strict_privacy_mode_enabled() and active_token_mapping:
            from services.security.pii_masker import pii_masker

            display_res = pii_masker.unmask(display_res, active_token_mapping)
        # Escape triple backticks to prevent code-fence breakout, then truncate
        display_res = display_res.replace("```", "'''")
        if len(display_res) > 2000:
            display_res = display_res[:2000] + "\n... [truncated]"

        try:
            await post_message_to_slack(
                channel_id=channel_id,
                thread_ts=thread_ts,
                text=f"🛠️ *Tool `{fn_name}` executed following approval by <@{user_id}>:*\n```{display_res}```",
                username="Panel System",
            )
        except Exception as e:  # noqa: BLE001 - Slack notification delivery boundary
            logger.error(f"[HITL] Failed to post tool result to Slack: {e}")

        # 5. Resume the calling agent with the result context
        if not chk:
            logger.warning(
                f"[HITL] No checkpoint found matching request_id '{req.request_id}' in {(channel_id, thread_ts)}. "
                f"Falling back to fresh continuation turn."
            )

        pipeline = TurnPipeline()

        async def _run_fallback() -> None:
            """Injects the executed tool result via a fresh turn (no checkpoint involved)."""
            from pipeline.entity_resolver import format_nomination

            safe_tool_result = wrap_untrusted_content(screened_tool_result)
            resume_prompt = (
                f"{format_nomination(agent_name)} Tool '{fn_name}' execution was approved by <@{user_id}>.\n"
                f"Tool Result:\n{safe_tool_result}\n\n"
                f"Please analyze this result and provide your response to continue the discussion."
            )
            ctx = TurnContext(
                channel_id=channel_id,
                thread_ts=thread_ts,
                raw_text=resume_prompt,
                user_id=principal_user_id,
                is_bot_trigger=True,
                was_explicit_target=True,
                target_agent_override=agent_name,
            )
            turn_res = await pipeline.run(ctx)
            await continue_discussion_from_turn_result(
                channel_id=channel_id,
                thread_ts=thread_ts,
                turn_res=turn_res,
                user_id=principal_user_id,
            )

        if chk and claim_held:

            async def _run_resumption() -> None:
                # DA1-08 (DEEP-212) + Plan 299 (T-2.4): the per-thread sibling-resume lock wraps
                # ONLY the checkpoint resume and the resulting state checks — never the Slack
                # compensation posts or the multi-turn continue_discussion_from_turn_result below —
                # so execute_gdpr_thread_erasure never blocks indefinitely behind a live discussion.
                async with get_sibling_resume_lock(channel_id, thread_ts):
                    turn_res = await pipeline.resume_from_checkpoint(
                        checkpoint=chk,
                        tool_result=screened_tool_result,
                        user_id=principal_user_id,
                        claim_held=True,
                        tool_result_already_screened=True,
                    )
                    if not isinstance(turn_res, dict) or turn_res.get("reason") == "checkpoint_already_claimed":
                        return
                    reason = turn_res.get("reason")
                    needs_compensation = bool(turn_res.get("cancelled")) and reason in ("superseded", "stopped")
                    is_terminal = bool(
                        turn_res.get("is_completed") or turn_res.get("halted") or turn_res.get("cancelled")
                    )
                    # DA1-08 (DEEP-212): while sibling branches are still paused, wait for their
                    # cards to resolve — the last sibling advances the remaining chain itself.
                    siblings_paused = bool(turn_res.get("waiting_sibling_checkpoints"))
                if needs_compensation:
                    # DA-201 / DAR-05 compensation: approval was consumed and the tool executed,
                    # but a concurrent interrupt/supersede abandoned the checkpoint during resume.
                    await log_audit_event_async(
                        event_type="HITL_TOOL_EXECUTED_CHECKPOINT_ABANDONED",
                        actor={"type": "slack_user", "id": user_id or "unknown"},
                        action="execute_approved_tool",
                        target=f"{channel_id}:{thread_ts}:{fn_name}",
                        details={
                            "request_id": getattr(req, "request_id", None),
                            "agent": agent_name,
                            "checkpoint_id": chk.checkpoint_id,
                            "reason": reason,
                        },
                        severity="CRITICAL",
                        status="DEGRADED",
                    )
                    if reason == "stopped":
                        try:
                            await post_message_to_slack(
                                channel_id=channel_id,
                                thread_ts=thread_ts,
                                text=(
                                    f"⚠️ Tool `{fn_name}` was executed following approval, but the thread was "
                                    "stopped before the turn could resume. No follow-up agent turn will run."
                                ),
                            )
                        except Exception as post_err:  # noqa: BLE001
                            logger.error(f"[HITL] Failed posting stopped-resume compensation notice: {post_err}")
                        return
                    try:
                        await post_message_to_slack(
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            text=(
                                f"⚠️ Tool `{fn_name}` was executed following approval, but the thread was "
                                f"interrupted/superseded before the turn could resume ({reason}). "
                                "Re-injecting the tool result in a fresh turn."
                            ),
                        )
                    except Exception as post_err:  # noqa: BLE001
                        logger.error(f"[HITL] Failed posting superseded-resume compensation notice: {post_err}")
                    await _run_fallback()
                    return
                if is_terminal:
                    return
                if siblings_paused:
                    logger.info(
                        f"[HITL] Turn for {agent_name} in {(channel_id, thread_ts)} finished but sibling "
                        "checkpoints are still paused; not continuing the discussion yet."
                    )
                    return
                await continue_discussion_from_turn_result(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    turn_res=turn_res,
                    user_id=principal_user_id,
                    accumulated_history=chk.accumulated_history,
                )

            thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, _run_resumption())
            claim_handed_off = True
        else:
            if not chk:
                logger.warning(
                    f"[HITL] No checkpoint found matching request_id '{req.request_id}' in {(channel_id, thread_ts)}. "
                    f"Falling back to fresh continuation turn."
                )
            thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, _run_fallback())
    finally:
        if claim_held and not claim_handed_off and chk is not None:
            turn_checkpoint_store.release_claim(chk.checkpoint_id)
        if chk is not None and claim_held:
            turn_checkpoint_store.unmark_claim_live(chk.checkpoint_id)


async def _resume_hitl_denial(req: Any, user_id: str) -> None:
    """Notifies the calling agent that the requested tool was denied by human supervisor and resumes discussion."""
    import json
    from orchestration.agent_router import continue_discussion_from_turn_result
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from services.turn_checkpoint_store import turn_checkpoint_store

    channel_id = req.channel_id
    thread_ts = req.thread_ts
    agent_name = req.agent_name
    fn_name = req.fn_name

    logger.info(
        f"[HITL] Resuming discussion with denial notification for agent '{agent_name}' in {(channel_id, thread_ts)}"
    )

    chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(req.request_id)
    # DA1-07 (DEEP-311): resumed turn runs as the thread initiator, not the denying admin.
    principal_user_id = (
        (getattr(chk, "initiator_user_id", None) if chk else None)
        or getattr(req, "initiator_user_id", None)
        or thread_state_manager.get_initiator_user_id(channel_id, thread_ts)
    )
    pipeline = TurnPipeline()
    denial_result = json.dumps(
        {
            "status": "denied",
            "error": f"Tool '{fn_name}' execution was denied by human supervisor <@{user_id}>. Proceed with analysis without calling this tool.",
        }
    )

    if chk and chk.status in ("ACTIVE", "PENDING"):

        async def _run_denial_resumption() -> None:
            # DA1-08 (DEEP-212) + Plan 299 (T-2.4): the sibling-resume lock wraps ONLY the
            # checkpoint resume and the resulting state checks — never the multi-turn
            # continue_discussion_from_turn_result below — so a GDPR erasure never blocks
            # indefinitely behind a running discussion.
            async with get_sibling_resume_lock(channel_id, thread_ts):
                turn_res = await pipeline.resume_from_checkpoint(
                    checkpoint=chk,
                    tool_result=denial_result,
                    user_id=principal_user_id,
                )
                if not isinstance(turn_res, dict) or turn_res.get("reason") == "checkpoint_already_claimed":
                    return
                is_terminal = bool(
                    turn_res.get("is_completed") or turn_res.get("halted") or turn_res.get("cancelled")
                )
                # DA1-08 (DEEP-212): wait for sibling branch cards while any checkpoint is still paused.
                siblings_paused = bool(turn_res.get("waiting_sibling_checkpoints"))
            if is_terminal:
                return
            if siblings_paused:
                return
            await continue_discussion_from_turn_result(
                channel_id=channel_id,
                thread_ts=thread_ts,
                turn_res=turn_res,
                user_id=principal_user_id,
                accumulated_history=chk.accumulated_history,
            )

        thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, _run_denial_resumption())
    else:
        from pipeline.entity_resolver import format_nomination

        resume_prompt = (
            f"{format_nomination(agent_name)} Tool '{fn_name}' execution was denied by supervisor <@{user_id}>.\n"
            f"Please proceed with the discussion without calling or waiting for this tool."
        )
        ctx = TurnContext(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text=resume_prompt,
            user_id=principal_user_id,
            is_bot_trigger=True,
            was_explicit_target=True,
            target_agent_override=agent_name,
        )

        async def _run_denial_fallback() -> None:
            turn_res = await pipeline.run(ctx)
            await continue_discussion_from_turn_result(
                channel_id=channel_id,
                thread_ts=thread_ts,
                turn_res=turn_res,
                user_id=principal_user_id,
            )

        thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, _run_denial_fallback())


async def _handle_hitl_approve_tool(
    action: dict[str, Any],
    payload: dict[str, Any],
    user_id: str | None,
    background_tasks: BackgroundTasks,
    view_state: dict[str, Any],
) -> Response | None:
    val = action.get("value", "")
    from services.hitl import approve_hitl_request_async, get_pending_request

    req = get_pending_request(val)
    if req:
        if not user_id or (user_id != req.initiator_user_id and not is_slack_admin(user_id)):
            logger.warning(f"[HITL] User {user_id} unauthorized to approve request {val}.")
            await log_audit_event_async(
                event_type="HITL_UNAUTHORIZED_ATTEMPT",
                actor={"type": "slack_user", "id": user_id or "unknown"},
                action="hitl_approve_tool",
                target=f"{req.channel_id}:{req.thread_ts}:{req.fn_name}",
                details={"initiator": req.initiator_user_id},
                severity="CRITICAL",
            )
            channel_id = req.channel_id or payload.get("channel", {}).get("id") or ""
            if channel_id and user_id:
                background_tasks.add_task(
                    post_ephemeral_to_slack,
                    channel_id=channel_id,
                    user_id=user_id,
                    text="⚠️ *Permission Denied:* Only the thread initiator or a workspace admin can approve this action.",
                )
            return Response(status_code=403)

        approved_req = await approve_hitl_request_async(val)
        if approved_req:
            await log_audit_event_async(
                event_type="HITL_APPROVED",
                actor={"type": "slack_user", "id": user_id or "unknown"},
                action="hitl_approve_tool",
                target=f"{approved_req.channel_id}:{approved_req.thread_ts}:{approved_req.fn_name}",
                details={
                    "agent": approved_req.agent_name,
                    "skill": approved_req.skill_name,
                    # DA-308: never log raw tool args in audit records — hash + keys only
                    # R3-3: guard .keys() so a non-dict fn_args cannot raise AttributeError.
                    "args_keys": (
                        list(approved_req.fn_args.keys()) if isinstance(approved_req.fn_args, dict) else []
                    ),
                    "args_sha256": compute_args_hash(approved_req.fn_args),
                },
                severity="WARNING",
            )
            msg = payload.get("message", {})
            if msg and msg.get("ts"):
                background_tasks.add_task(
                    update_slack_message,
                    channel_id=approved_req.channel_id,
                    ts=msg["ts"],
                    text=f"✅ Approved execution of `{approved_req.fn_name}` by <@{user_id}>. Executing tool and resuming agent...",
                    blocks=[],
                )
            background_tasks.add_task(
                _execute_and_resume_hitl_approval,
                req=approved_req,
                user_id=user_id,
            )
        else:
            channel_id = req.channel_id or payload.get("channel", {}).get("id") or ""
            if channel_id and user_id:
                background_tasks.add_task(
                    post_ephemeral_to_slack,
                    channel_id=channel_id,
                    user_id=user_id,
                    text="⚠️ *Request Expired or Handled:* This approval request is either invalid, already processed, or has expired.",
                )
    else:
        # DEEP-225 (T-2.4) + R-2: the hitl_approvals row is gone/expired. ONLY when the request
        # is genuinely expired/missing (not APPROVED/DENIED/CONSUMED — those belong to a live
        # in-flight execution whose checkpoint a double-click/unauthorized click must never
        # sabotage) may we abandon the paired checkpoint and update orphaned messages.
        from services.hitl import get_hitl_request_status
        from services.turn_checkpoint_store import turn_checkpoint_store

        req_status = get_hitl_request_status(val)
        if req_status not in ("APPROVED", "DENIED", "CONSUMED"):
            orphan_chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(
                val, include_expired=True, include_abandoned=True
            )
            if orphan_chk is not None:
                if orphan_chk.status in ("PENDING", "ACTIVE"):
                    turn_checkpoint_store.mark_abandoned(orphan_chk.checkpoint_id)
                await _update_orphaned_hitl_message(orphan_chk, "_⏹️ Approval request expired; paused turn abandoned._")
                msg_ts = (payload.get("message") or {}).get("ts")
                if msg_ts:
                    background_tasks.add_task(
                        update_slack_message,
                        channel_id=orphan_chk.channel_id,
                        ts=msg_ts,
                        text="_⏹️ Approval request expired; paused turn abandoned._",
                        blocks=[],
                    )
        channel_id = payload.get("channel", {}).get("id") or ""
        if channel_id and user_id:
            background_tasks.add_task(
                post_ephemeral_to_slack,
                channel_id=channel_id,
                user_id=user_id,
                text="⚠️ *Request Expired or Handled:* This approval request is either invalid, already processed, or has expired.",
            )
    return None


async def _handle_hitl_deny_tool(
    action: dict[str, Any],
    payload: dict[str, Any],
    user_id: str | None,
    background_tasks: BackgroundTasks,
    view_state: dict[str, Any],
) -> Response | None:
    val = action.get("value", "")
    from services.hitl import deny_hitl_request_async, get_pending_request

    req = get_pending_request(val)
    if req:
        if not user_id or (user_id != req.initiator_user_id and not is_slack_admin(user_id)):
            logger.warning(f"[HITL] User {user_id} unauthorized to deny request {val}.")
            await log_audit_event_async(
                event_type="HITL_UNAUTHORIZED_ATTEMPT",
                actor={"type": "slack_user", "id": user_id or "unknown"},
                action="hitl_deny_tool",
                target=f"{req.channel_id}:{req.thread_ts}:{req.fn_name}",
                details={"initiator": req.initiator_user_id},
                severity="CRITICAL",
            )
            channel_id = req.channel_id or payload.get("channel", {}).get("id") or ""
            if channel_id and user_id:
                background_tasks.add_task(
                    post_ephemeral_to_slack,
                    channel_id=channel_id,
                    user_id=user_id,
                    text="⚠️ *Permission Denied:* Only the thread initiator or a workspace admin can deny this action.",
                )
            return Response(status_code=403)

        denied_req = await deny_hitl_request_async(val)
        if denied_req:
            await log_audit_event_async(
                event_type="HITL_DENIED",
                actor={"type": "slack_user", "id": user_id or "unknown"},
                action="hitl_deny_tool",
                target=f"{denied_req.channel_id}:{denied_req.thread_ts}:{denied_req.fn_name}",
                details={
                    "agent": denied_req.agent_name,
                    "skill": denied_req.skill_name,
                    # DA-308: never log raw tool args in audit records — hash + keys only
                    # R3-3: guard .keys() so a non-dict fn_args cannot raise AttributeError.
                    "args_keys": (
                        list(denied_req.fn_args.keys()) if isinstance(denied_req.fn_args, dict) else []
                    ),
                    "args_sha256": compute_args_hash(denied_req.fn_args),
                },
                severity="WARNING",
            )
            msg = payload.get("message", {})
            if msg and msg.get("ts"):
                background_tasks.add_task(
                    update_slack_message,
                    channel_id=denied_req.channel_id,
                    ts=msg["ts"],
                    text=f"❌ Denied execution of `{denied_req.fn_name}` by <@{user_id}>. Resuming agent...",
                    blocks=[],
                )
            background_tasks.add_task(
                _resume_hitl_denial,
                req=denied_req,
                user_id=user_id,
            )
        else:
            channel_id = req.channel_id or payload.get("channel", {}).get("id") or ""
            if channel_id and user_id:
                background_tasks.add_task(
                    post_ephemeral_to_slack,
                    channel_id=channel_id,
                    user_id=user_id,
                    text="⚠️ *Request Expired or Handled:* This denial request is either invalid, already processed, or has expired.",
                )
    else:
        # DEEP-225 (T-2.4) + R-2: the hitl_approvals row is gone/expired. ONLY when the request
        # is genuinely expired/missing (not APPROVED/DENIED/CONSUMED — those belong to a live
        # in-flight execution whose checkpoint a double-click/unauthorized click must never
        # sabotage) may we abandon the paired checkpoint and update orphaned messages.
        from services.hitl import get_hitl_request_status
        from services.turn_checkpoint_store import turn_checkpoint_store

        req_status = get_hitl_request_status(val)
        if req_status not in ("APPROVED", "DENIED", "CONSUMED"):
            orphan_chk = turn_checkpoint_store.get_checkpoint_by_hitl_request(
                val, include_expired=True, include_abandoned=True
            )
            if orphan_chk is not None:
                if orphan_chk.status in ("PENDING", "ACTIVE"):
                    turn_checkpoint_store.mark_abandoned(orphan_chk.checkpoint_id)
                await _update_orphaned_hitl_message(orphan_chk, "_⏹️ Denial request expired; paused turn abandoned._")
                msg_ts = (payload.get("message") or {}).get("ts")
                if msg_ts:
                    background_tasks.add_task(
                        update_slack_message,
                        channel_id=orphan_chk.channel_id,
                        ts=msg_ts,
                        text="_⏹️ Denial request expired; paused turn abandoned._",
                        blocks=[],
                    )
        channel_id = payload.get("channel", {}).get("id") or ""
        if channel_id and user_id:
            background_tasks.add_task(
                post_ephemeral_to_slack,
                channel_id=channel_id,
                user_id=user_id,
                text="⚠️ *Request Expired or Handled:* This denial request is either invalid, already processed, or has expired.",
            )
    return None
