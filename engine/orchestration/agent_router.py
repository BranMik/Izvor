import asyncio
import logging
from typing import Any, TYPE_CHECKING

import litellm

from agents import (
    calculate_thread_costs,
    record_thread_tokens,
    trigger_thread_notes_update,
    trigger_usage_update,
)
from core.llm_utils import execute_llm_with_retry
from core.models import OrchestrationMode
from core.registry import active_thread_scope
from orchestration.thread_state import thread_state_manager
from services.slack import (
    configure_fetch_thread_files,
    configure_fetch_thread_history,
    configure_post_agent_response,
    configure_post_system_message,
    fetch_thread_files,
    fetch_thread_history,
    post_agent_response,
    post_system_message,
    reset_fetch_thread_files,
    reset_fetch_thread_history,
    reset_post_agent_response,
    reset_post_system_message,
)

from .protocols import PipelineDeps, resolve_pipeline_deps
from .turn_pipeline import TurnContext, TurnPipeline

if TYPE_CHECKING:
    from orchestration.discussion_loop import DiscussionLoop

__all__ = [
    "_apply_convergence_stress_test_or_fast_forward",
    "configure_fetch_thread_files",
    "configure_fetch_thread_history",
    "configure_guardrail_checker",
    "configure_post_agent_response",
    "configure_post_system_message",
    "configure_router_deps",
    "configure_router_sleep_fn",
    "continue_discussion_from_turn_result",
    "get_router_deps",
    "orchestrate_discussion",
    "post_system_message",
    "process_and_respond",
    "reset_fetch_thread_files",
    "reset_fetch_thread_history",
    "reset_guardrail_checker",
    "reset_post_agent_response",
    "reset_post_system_message",
    "reset_router_deps",
    "reset_router_sleep_fn",
]

logger = logging.getLogger(__name__)

# Turn off verbose LiteLLM logging unless debugging
litellm.suppress_debug_info = True
litellm.drop_params = True

_router_sleep_fn_override: Any = None
_guardrail_checker_override: Any = None
_router_deps_override: PipelineDeps | None = None


def configure_router_deps(deps: PipelineDeps | None) -> None:
    """Configures an in-memory PipelineDeps override for agent_router."""
    global _router_deps_override
    _router_deps_override = deps


def get_router_deps() -> PipelineDeps | None:
    """Returns the currently configured PipelineDeps override, if any."""
    return _router_deps_override


def reset_router_deps() -> None:
    """Resets the in-memory PipelineDeps override."""
    global _router_deps_override
    _router_deps_override = None


def configure_guardrail_checker(checker: Any = None) -> None:
    """Configures an in-memory guardrail checker override for agent_router."""
    global _guardrail_checker_override
    _guardrail_checker_override = checker


def reset_guardrail_checker() -> None:
    """Resets the in-memory guardrail checker override for agent_router."""
    global _guardrail_checker_override
    _guardrail_checker_override = None


def configure_router_sleep_fn(fn: Any) -> None:
    """Configures an in-memory sleep function override for agent_router."""
    global _router_sleep_fn_override
    _router_sleep_fn_override = fn


def reset_router_sleep_fn() -> None:
    """Resets the in-memory sleep function override for agent_router."""
    global _router_sleep_fn_override
    _router_sleep_fn_override = None


def _apply_convergence_stress_test_or_fast_forward(
    channel_id: str,
    thread_ts: str,
    spoken_agents: set[str],
    consecutive_convergence_count: int,
    last_speaker: str,
    last_turn_converged: bool,
) -> tuple[list[str], int]:
    """
    Evaluates post-turn convergence state and returns (updated_remaining_agents, updated_consecutive_count).
    """
    from config_store.app_settings import is_convergence_fast_forward_enabled

    if thread_state_manager.is_custom_flow(channel_id, thread_ts) or not is_convergence_fast_forward_enabled():
        return thread_state_manager.get_remaining_agents(channel_id, thread_ts), 0

    from config_store.agent_settings import (
        get_sandwich_config,
        settings_manager,
    )
    from config_store.system_settings import (
        get_convergence_consecutive_threshold,
        is_dialectical_stress_test_enabled,
    )

    if last_turn_converged:
        consecutive_convergence_count += 1
        thread_state_manager.record_convergence_speaker(channel_id, thread_ts, last_speaker)
    else:
        consecutive_convergence_count = 0
        thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)

    excluded = set(thread_state_manager.get_excluded_agents(channel_id, thread_ts))

    raw_challenger = settings_manager.get_challenger_agent()
    challenger_key = raw_challenger if raw_challenger and raw_challenger not in excluded else None

    raw_arbitrator = settings_manager.get_arbitrator_agent()
    arbitrator_key = raw_arbitrator if raw_arbitrator and raw_arbitrator not in excluded else None
    arbitrator_name = (
        (settings_manager.get_agent(arbitrator_key) or {}).get("displayname")
        if arbitrator_key
        else None
    ) or "Arbitrator"
    threshold = get_convergence_consecutive_threshold()
    wf_snap = thread_state_manager.get_workflow_snapshot(channel_id, thread_ts)
    sandwich_cfg = (wf_snap.get("sandwich_config") if wf_snap else None) or get_sandwich_config() or {}
    end_chain = sandwich_cfg.get("end_chain", []) if isinstance(sandwich_cfg, dict) else []
    remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)

    mode = wf_snap.get("mode") if wf_snap else settings_manager.get_orchestration_mode()
    mode_val = mode.value if isinstance(mode, OrchestrationMode) else str(mode)
    is_sandwich = mode_val.lower() == OrchestrationMode.SANDWICH.value

    # Step 1 (Highest priority): Evaluate active Arbitrator verdict & Challenger->Arbitrator handoff
    # BEFORE checking small remaining pools so in-progress dialectical stress tests in Fixed / Open Debate modes are never abandoned.
    if is_dialectical_stress_test_enabled():
        if arbitrator_key and last_speaker == arbitrator_key:
            if last_turn_converged:
                # Verdict A — Consensus Defended/Patched: truncate remaining_agents to end_chain and prune middle remaining
                new_queue = [e for e in end_chain if e in remaining or e not in spoken_agents]
                if not new_queue and end_chain:
                    new_queue = list(end_chain)
                thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
                thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
                thread_state_manager.clear_skill_priority_tiers(channel_id, thread_ts)
                logger.info(
                    f"[CONVERGENCE_FF] Verdict A reached by {arbitrator_name} ({arbitrator_key}). Fast-forwarding to end chain: {new_queue}"
                )
                return new_queue, consecutive_convergence_count
            else:
                # Verdict B — Arbitrator Agrees That Consensus Failed:
                # Revoke converged flags and reset count = 0 so normal dialectic / multi-round flow continues.
                thread_state_manager.set_consensus_reached(channel_id, thread_ts, False)
                thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
                logger.info(
                    f"[CONVERGENCE_FF] Verdict B reached by {arbitrator_name} ({arbitrator_key}). Fast-forward cancelled, normal dialectic continues."
                )
                return remaining, 0

        # If last speaker was the Challenger, ensure arbitrator_key is queued next if not already spoken
        if challenger_key and last_speaker == challenger_key:
            if arbitrator_key and arbitrator_key not in spoken_agents:
                if not remaining or remaining[0] != arbitrator_key:
                    preserved_tail = [a for a in remaining if a != arbitrator_key]
                    new_queue = [arbitrator_key] + preserved_tail
                    thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
                    return new_queue, consecutive_convergence_count
            return remaining, consecutive_convergence_count

    # Fixed-Chain & Small Remaining Pool Guard (Suggestion 2):
    # Only trigger fast-forward or stress testing in SANDWICH mode or when more than 2 remaining agents exist.
    # In fixed review chains with <= 2 remaining agents, let the sequence complete naturally.
    if not is_sandwich and len(remaining) <= 2:
        return remaining, consecutive_convergence_count

    # Skill-priority guard: while persisted skill-priority tiers still have speakers left in the
    # queue, convergence fast-forward / stress-test injection must not abort the early
    # skill-gathering pass before the workflow start_chain has run.
    skill_priority_tiers = thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts)
    if skill_priority_tiers:
        tier_agents = {a for tier in skill_priority_tiers for a in tier}
        if tier_agents & set(remaining):
            return remaining, 0

    # If stress test is disabled, bypass dialectical challenge injection entirely
    if not is_dialectical_stress_test_enabled():
        if consecutive_convergence_count >= threshold:
            new_queue = [e for e in end_chain if e in remaining or e not in spoken_agents]
            if not new_queue and end_chain:
                new_queue = list(end_chain)
            thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
            thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
            thread_state_manager.clear_skill_priority_tiers(channel_id, thread_ts)
            logger.info(
                f"[CONVERGENCE_FF] Consecutive threshold ({threshold}) met (stress testing disabled). Fast-forwarding directly to end chain: {new_queue}"
            )
            return new_queue, consecutive_convergence_count
        return remaining, consecutive_convergence_count

    # Step 2: When consecutive_convergence_count >= threshold
    if consecutive_convergence_count >= threshold:
        converged_speakers = set(thread_state_manager.get_convergence_speakers(channel_id, thread_ts))

        # Case A — Challenger is eligible (was not part of the current convergence streak and hasn't spoken yet in this streak)
        if challenger_key and challenger_key not in converged_speakers and challenger_key not in spoken_agents:
            preserved_tail = [
                a for a in remaining if a not in (challenger_key, arbitrator_key)
            ]
            new_queue = (
                [challenger_key]
                + ([arbitrator_key] if arbitrator_key and arbitrator_key not in spoken_agents else [])
                + preserved_tail
            )
            thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
            thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
            logger.info(
                f"[CONVERGENCE_FF] Consecutive threshold ({threshold}) met. Stress testing with {challenger_key} -> {arbitrator_key}"
            )
            return new_queue, 0

        # Case B — Challenger has already spoken or participated, but arbitrator_key has NOT spoken yet
        if arbitrator_key and arbitrator_key not in spoken_agents:
            preserved_tail = [a for a in remaining if a != arbitrator_key]
            new_queue = [arbitrator_key] + preserved_tail
            thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
            thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
            logger.info(
                f"[CONVERGENCE_FF] Consecutive threshold ({threshold}) met. Injecting arbitrator {arbitrator_key}"
            )
            return new_queue, 0

        # Case C — Both Challenger and arbitrator_key have already spoken / participated
        new_queue = [e for e in end_chain if e in remaining or e not in spoken_agents]
        if not new_queue and end_chain:
            new_queue = list(end_chain)
        thread_state_manager.set_remaining_agents(channel_id, thread_ts, new_queue)
        thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
        thread_state_manager.clear_skill_priority_tiers(channel_id, thread_ts)
        logger.info(
            f"[CONVERGENCE_FF] Consecutive threshold ({threshold}) met after stress test cycle. Fast-forwarding directly to end chain: {new_queue}"
        )
        return new_queue, consecutive_convergence_count

    return remaining, consecutive_convergence_count



async def process_and_respond(
    channel_id: str,
    thread_ts: str,
    raw_text: str,
    bot_user_id: str | None = None,
    icon_url: str | None = None,
    is_bot_trigger: bool = False,
    run_internal_loop: bool = False,
    in_memory_history: list[dict[str, Any]] | None = None,
    user_id: str | None = None,
    target_agent_override: str | None = None,
    isolated_branch: bool = False,
    branch_remaining: list[str] | None = None,
    deps: PipelineDeps | None = None,
    guardrail_checked: bool = False,
    defer_round_decrement: bool = False,
    force_termination_override: bool = False,
) -> dict[str, Any]:
    """
    Main background handler: parses prompt, builds conversation history,
    calls LiteLLM with agent parameters & tools, and posts response back to Slack thread.
    If run_internal_loop is True, executes the entire multi-agent discussion loop internally.
    """
    target_deps = deps if deps is not None else _router_deps_override
    active_deps = resolve_pipeline_deps(
        target_deps,
        llm_executor=(target_deps.llm_executor if target_deps and target_deps.llm_executor is not None else execute_llm_with_retry),
        slack_poster=(target_deps.slack_poster if target_deps and target_deps.slack_poster is not None else post_agent_response),
        post_system_message_fn=(target_deps.post_system_message_fn if target_deps and target_deps.post_system_message_fn is not None else post_system_message),
        history_fetcher=(target_deps.history_fetcher if target_deps and target_deps.history_fetcher is not None else fetch_thread_history),
        files_fetcher=(target_deps.files_fetcher if target_deps and target_deps.files_fetcher is not None else fetch_thread_files),
        token_recorder=(target_deps.token_recorder if target_deps and target_deps.token_recorder is not None else record_thread_tokens),
        notes_updater=(target_deps.notes_updater if target_deps and target_deps.notes_updater is not None else trigger_thread_notes_update),
        usage_updater=(target_deps.usage_updater if target_deps and target_deps.usage_updater is not None else trigger_usage_update),
        calc_costs_fn=(target_deps.calc_costs_fn if target_deps and target_deps.calc_costs_fn is not None else calculate_thread_costs),
        sleep_fn=_router_sleep_fn_override or (target_deps.sleep_fn if target_deps else None) or asyncio.sleep,
    )

    with active_thread_scope(channel_id, thread_ts):
        # Guardrail Check for user inputs
        if not is_bot_trigger and not guardrail_checked:
            try:
                skipped_semantic_for_control = False
                if _guardrail_checker_override is not None:
                    is_injection = await _guardrail_checker_override(raw_text)
                else:
                    from pipeline.directive_parser import is_standalone_control_command
                    from services.security.guardrail import guardrail_service

                    if is_standalone_control_command(raw_text):
                        if guardrail_service.check_heuristic_injection(raw_text) is not None:
                            # Short-circuits on heuristic pre-filter (emits PROMPT_INJECTION_BLOCKED audit, zero embeddings).
                            is_injection = await guardrail_service.is_prompt_injection(raw_text)
                        else:
                            logger.debug(
                                f"[GUARDRAIL] Skipping semantic embedding check for standalone control directive in {channel_id}:{thread_ts}"
                            )
                            is_injection = False
                            skipped_semantic_for_control = True
                    else:
                        is_injection = await guardrail_service.is_prompt_injection(raw_text)
                if is_injection:
                    logger.warning(f"[GUARDRAIL] Blocked malicious request in {channel_id}")
                    post_sys_fn = getattr(active_deps, "post_system_message_fn", None) or post_system_message
                    await post_sys_fn(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        text="⚠️ *Security Guardrail Triggered*\nThis request violates safety policies and has been blocked.",
                    )
                    # Plan 293: guardrail blocks must never leave resumable state behind
                    # (stop_snapshot cleared, RoundEvidenceStore wiped).
                    thread_state_manager.request_stop(channel_id, thread_ts, preserve_resumable_state=False)
                    return {"status": "blocked_by_guardrail"}

                # DA-302: fail-open is preserved, but a semantic-layer failure during this
                # evaluation must be loud — Slack notice + CRITICAL audit — so "guardrail
                # errored" is distinguishable from "guardrail clean".
                if _guardrail_checker_override is None and not skipped_semantic_for_control:
                    from services.security.guardrail import guardrail_service

                    failure_reason = guardrail_service.consume_last_evaluation_failure()
                else:
                    failure_reason = None
                if failure_reason:
                    logger.error(
                        f"[GUARDRAIL] Semantic screening degraded for {channel_id}:{thread_ts}: {failure_reason}"
                    )
                    post_sys_fn = getattr(active_deps, "post_system_message_fn", None) or post_system_message
                    await post_sys_fn(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        text=(
                            "⚠️ *Guardrail degraded* — semantic injection screening is unavailable right now; "
                            "heuristic-only screening is active for this message."
                        ),
                    )
            except Exception as e:  # noqa: BLE001
                from config_store.system_settings import get_guardrail_fail_mode
                fail_mode = get_guardrail_fail_mode()
                if fail_mode == "closed":
                    logger.critical(
                        f"[GUARDRAIL] Check threw exception in fail-closed mode, halting turn: {e}"
                    )
                    try:
                        from services.audit_logger import log_audit_event_async
                        await log_audit_event_async(
                            event_type="GUARDRAIL_FAIL_CLOSED_BLOCKED",
                            actor={"type": "user", "id": user_id or "unknown"},
                            action="evaluate_prompt_injection",
                            target=channel_id,
                            severity="CRITICAL",
                            status="BLOCKED",
                            details={
                                "channel_id": channel_id,
                                "thread_ts": thread_ts,
                                "error": str(e),
                                "fail_mode": "closed",
                            },
                        )
                    except Exception as ae:  # noqa: BLE001
                        logger.error(f"[GUARDRAIL] Failed to emit fail-closed audit event: {ae}")

                    post_sys_fn = getattr(active_deps, "post_system_message_fn", None) or post_system_message
                    await post_sys_fn(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        text="⚠️ *Security Guardrail Error*\nGuardrail verification failed in fail-closed mode. This request has been blocked.",
                    )
                    # Plan 293: fail-closed guardrail blocks wipe resumable state too.
                    thread_state_manager.request_stop(channel_id, thread_ts, preserve_resumable_state=False)
                    return {"status": "blocked_by_guardrail"}
                logger.error(f"[GUARDRAIL] Check failed, allowing request: {e}")
                # DA-302: the open-mode outer-exception path is also loud — Slack notice +
                # CRITICAL audit — before allowing the turn through.
                try:
                    from services.audit_logger import log_audit_event_async

                    await log_audit_event_async(
                        event_type="GUARDRAIL_DEGRADED_OPEN",
                        actor={"type": "user", "id": user_id or "unknown"},
                        action="evaluate_prompt_injection",
                        target=f"{channel_id}:{thread_ts}",
                        severity="CRITICAL",
                        status="DEGRADED",
                        details={
                            "channel_id": channel_id,
                            "thread_ts": thread_ts,
                            "error": str(e)[:200],
                            "fail_mode": "open",
                        },
                    )
                    post_sys_fn = getattr(active_deps, "post_system_message_fn", None) or post_system_message
                    await post_sys_fn(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        text=(
                            "⚠️ *Guardrail degraded* — the guardrail check errored; "
                            "heuristic-only screening is active for this message."
                        ),
                    )
                except Exception as ne:  # noqa: BLE001
                    logger.error(f"[GUARDRAIL] Failed to emit degraded notice in open mode: {ne}")

        if run_internal_loop:
            kwargs_to_pass: dict[str, Any] = {
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "raw_text": raw_text,
                "bot_user_id": bot_user_id,
                "icon_url": icon_url,
                "user_id": user_id,
                "guardrail_checked": (not is_bot_trigger) or guardrail_checked,
            }
            if target_deps is not None:
                kwargs_to_pass["deps"] = target_deps
            return await orchestrate_discussion(**kwargs_to_pass)

        ctx = TurnContext(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text=raw_text,
            user_id=user_id,
            bot_user_id=bot_user_id,
            icon_url=icon_url,
            is_bot_trigger=is_bot_trigger,
            in_memory_history=in_memory_history,
            target_agent_override=target_agent_override,
            isolated_branch=isolated_branch,
            defer_round_decrement=defer_round_decrement,
            force_termination_override=force_termination_override,
            branch_remaining=branch_remaining,
        )
        pipeline = TurnPipeline(deps=active_deps)
        return await pipeline.run(ctx)


def _build_discussion_loop(sleep_fn: Any = None, deps: PipelineDeps | None = None) -> "DiscussionLoop":
    from orchestration.discussion_loop import DiscussionLoop

    active_deps = deps
    effective_sleep = (
        sleep_fn
        or _router_sleep_fn_override
        or (getattr(active_deps, "sleep_fn", None) if active_deps else None)
        or asyncio.sleep
    )

    async def _turn_exec(*args: Any, **kwargs: Any) -> dict[str, Any]:
        if "deps" not in kwargs and active_deps is not None:
            kwargs["deps"] = active_deps
        return await process_and_respond(*args, **kwargs)

    return DiscussionLoop(
        turn_executor=_turn_exec,
        sleep_fn=effective_sleep,
        convergence_helper=_apply_convergence_stress_test_or_fast_forward,
    )


async def orchestrate_discussion(
    channel_id: str,
    thread_ts: str,
    raw_text: str,
    bot_user_id: str | None = None,
    icon_url: str | None = None,
    max_turns: int | None = None,
    user_id: str | None = None,
    target_agent_override: str | None = None,
    is_bot_trigger: bool = False,
    deps: PipelineDeps | None = None,
    guardrail_checked: bool = False,
    accumulated_history: list[dict[str, Any]] | None = None,
    isolated_branch: bool = False,
) -> dict[str, Any]:
    """
    Internal multi-agent discussion loop:
    Orchestrates the entire multi-agent discussion chain in-memory without relying on
    Slack Events API webhook bounce-backs.

    Plan 299 (T-2.3): ``isolated_branch=True`` re-enters Turn 1 as an isolated scatter
    branch (used when Continue Sequence resumes a reserve_budget-denied Stage-2 checkpoint)
    so the resumed agent never appends [NextAgent] nominations, runs the InternalRevisor,
    or decrements rounds.
    """
    return await _build_discussion_loop(deps=deps).run(
        channel_id=channel_id,
        thread_ts=thread_ts,
        initial_raw_text=raw_text,
        bot_user_id=bot_user_id,
        icon_url=icon_url,
        max_turns=max_turns,
        user_id=user_id,
        target_agent_override=target_agent_override,
        is_bot_trigger=is_bot_trigger,
        guardrail_checked=guardrail_checked,
        accumulated_history=accumulated_history,
        isolated_branch=isolated_branch,
    )


async def continue_discussion_from_turn_result(
    channel_id: str,
    thread_ts: str,
    turn_res: dict[str, Any],
    bot_user_id: str | None = None,
    icon_url: str | None = None,
    max_turns: int | None = None,
    user_id: str | None = None,
    accumulated_history: list[dict[str, Any]] | None = None,
    deps: PipelineDeps | None = None,
) -> dict[str, Any]:
    """
    Continues multi-agent discussion loop after a turn finishes (e.g. following HITL approval resumption).
    Drives remaining agents until round completion or termination.
    """
    return await _build_discussion_loop(deps=deps).run(
        channel_id=channel_id,
        thread_ts=thread_ts,
        initial_turn_res=turn_res,
        bot_user_id=bot_user_id,
        icon_url=icon_url,
        max_turns=max_turns,
        user_id=user_id,
        accumulated_history=accumulated_history,
    )

