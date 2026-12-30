"""
DiscussionLoop: Unified multi-agent dialectical discussion orchestration loop.
Consolidates the main loop and continuation loop (e.g. following HITL approval resumption)
into a single robust, re-entrant executor with task registration, scatter-gather topology,
convergence stress-testing, and flat-history synchronization.
"""

from __future__ import annotations

import asyncio
import copy
from dataclasses import dataclass
import inspect
import logging
from typing import Any, Awaitable, Callable

from core.config import get_max_discussion_turns
from core.models import OrchestrationMode
from config_store import agent_settings
from orchestration.thread_state import thread_state_manager
from pipeline.spend_governance.circuit_breaker import spend_governance
from prompts.builder import render_prompt_template
from services.slack import fetch_thread_history

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScatterBranchResult:
    agent_key: str
    response: dict[str, Any] | None
    error: Exception | None = None


def get_orchestration_mode() -> str:
    return agent_settings.get_orchestration_mode()


def get_sandwich_config() -> dict[str, Any]:
    return agent_settings.get_sandwich_config()


class DiscussionLoop:
    """
    Executes an internal multi-agent discussion loop in-memory without relying on
    Slack Events API webhook bounce-backs.
    """

    def __init__(
        self,
        *,
        turn_executor: Callable[..., Awaitable[dict[str, Any]]],
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        convergence_helper: Callable[..., tuple[list[str], int]] | None = None,
    ) -> None:
        self.turn_executor = turn_executor
        self.sleep_fn = sleep_fn or asyncio.sleep
        if convergence_helper is None:
            from orchestration.agent_router import (
                _apply_convergence_stress_test_or_fast_forward,
            )

            self.convergence_helper = _apply_convergence_stress_test_or_fast_forward
        else:
            self.convergence_helper = convergence_helper

    async def _drive_scatter_gather_phase(
        self,
        *,
        channel_id: str,
        thread_ts: str,
        initial_raw_text: str = "",
        bot_user_id: str | None = None,
        icon_url: str | None = None,
        user_id: str | None = None,
        accumulated_history: list[dict[str, Any]] | None = None,
        spoken_agents: set[str] | None = None,
        last_res: dict[str, Any] | None = None,
        max_turns: int | None = None,
    ) -> dict[str, Any] | None:
        """DEEP-224 (T-2.3): unified SCATTER_GATHER driver shared by the fresh and resume
        paths of run(). Runs the parallel scatter waves, then the Gather end_chain with the
        synthesis prompt, flat-history sync, and multi-round recursion — even when
        scatter_agents is empty (Gather-phase /continue). Returns the terminal turn result
        when the active mode is scatter_gather, or None when it is not (caller continues
        the standard main loop)."""
        thread_key = (channel_id, thread_ts)
        if accumulated_history is None:
            accumulated_history = []
        if spoken_agents is None:
            spoken_agents = set()
        if not isinstance(last_res, dict):
            last_res = {}
        wf_snap = thread_state_manager.get_workflow_snapshot(channel_id, thread_ts)
        active_mode = wf_snap.get("mode") if wf_snap else get_orchestration_mode()
        if active_mode not in (OrchestrationMode.SCATTER_GATHER, "scatter_gather"):
            return None
        sandwich_cfg = (wf_snap.get("sandwich_config") if wf_snap else get_sandwich_config()) or {}
        end_chain = sandwich_cfg.get("end_chain", [])
        remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)
        if not remaining:
            # R-1 (DEEP-224 follow-up): a Gather-phase /continue resume can legitimately have
            # an empty queue — the interrupted Gather speaker was already popped. When rounds
            # remain and the last turn was a Gather (end_chain) turn, fall through to the
            # flat-history sync + single-authority decrement_rounds + next-round recursion
            # below instead of bailing into the sequential main loop.
            gather_phase_resume = thread_state_manager.get_rounds(channel_id, thread_ts) > 0 and (
                last_res.get("agent_key") in end_chain
            )
            if not gather_phase_resume:
                # Nothing queued at all (neither scatter nor Gather speakers): preserve the
                # legacy fall-through to the standard main loop instead of terminating here.
                return None
        scatter_agents = [a for a in remaining if a not in end_chain]
        # On the /continue resume path initial_raw_text is empty; fall back to the persisted
        # active/initial prompt for branch prompts and flat-history sync.
        effective_prompt = (
            initial_raw_text
            or thread_state_manager.get_active_prompt(channel_id, thread_ts)
            or thread_state_manager.get_initial_prompt(channel_id, thread_ts)
            or ""
        )

        if scatter_agents:
            logger.info(
                f"[ORCHESTRATOR] Entering Parallel Scatter Phase for {thread_key}: running {scatter_agents} concurrently."
            )

            async def _run_scatter_branch(agent_k: str, pre_wave_remaining: list[str]) -> ScatterBranchResult:
                from config_store.app_settings import (
                    get_circuit_breaker_threshold,
                    get_daily_budget_usd,
                    is_circuit_breaker_enabled,
                )

                reservation_key = f"{channel_id}:{thread_ts}:{agent_k}"
                reserved = spend_governance.reserve_budget(
                    session_id=f"{channel_id}:{thread_ts}",
                    reservation_id=reservation_key,
                    estimated_usd=0.05,
                    threshold_usd=get_circuit_breaker_threshold(),
                    daily_budget_usd=get_daily_budget_usd(),
                    enabled=is_circuit_breaker_enabled(),
                )
                if not reserved:
                    logger.warning(
                        f"[ORCHESTRATOR] Budget reservation denied for scatter branch {agent_k} in {thread_key}."
                    )
                    return ScatterBranchResult(
                        agent_key=agent_k,
                        response={
                            "ok": True,
                            "circuit_breaker_triggered": True,
                            "halted": True,
                            "is_completed": True,
                            "agent_key": agent_k,
                            "reservation_denied": True,
                        },
                        error=None,
                    )
                try:
                    branch_history = copy.deepcopy(accumulated_history)
                    branch_kwargs: dict[str, Any] = {
                        "channel_id": channel_id,
                        "thread_ts": thread_ts,
                        "raw_text": effective_prompt,
                        "bot_user_id": bot_user_id,
                        "icon_url": icon_url,
                        "is_bot_trigger": True,
                        "run_internal_loop": False,
                        "in_memory_history": branch_history,
                        "user_id": user_id,
                        "target_agent_override": agent_k,
                    }
                    executor_sig = inspect.signature(self.turn_executor)
                    sig_params = executor_sig.parameters
                    has_var_keyword = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    )
                    if "isolated_branch" in sig_params or has_var_keyword:
                        branch_kwargs["isolated_branch"] = True
                    if "branch_remaining" in sig_params or has_var_keyword:
                        # DA-204: branch-local remaining view from the pre-wave snapshot;
                        # only the post-wave authoritative write mutates the shared row.
                        branch_kwargs["branch_remaining"] = list(pre_wave_remaining)

                    res = await self.turn_executor(**branch_kwargs)
                    return ScatterBranchResult(agent_key=agent_k, response=res, error=None)
                except Exception as exc:
                    logger.warning(
                        f"[ORCHESTRATOR] Scatter branch {agent_k} failed: {exc}",
                        exc_info=True,
                    )
                    return ScatterBranchResult(agent_key=agent_k, response=None, error=exc)
                finally:
                    spend_governance.release_reservation(
                        session_id=f"{channel_id}:{thread_ts}",
                        reservation_id=reservation_key,
                    )

            async def _run_scatter_wave(
                wave_agents: list[str],
                pre_wave_remaining: list[str],
            ) -> tuple[dict[str, Any] | None, set[str], list[tuple[dict[str, Any], str]]]:
                """Runs one parallel scatter wave and reduces completed (non-halted) branches
                into accumulated_history BEFORE reporting any halted branch (CB-03).
                Returns (halted_response_or_None, completed_agents, halted_branches)."""
                nonlocal last_res
                wave_tasks: list[asyncio.Task[ScatterBranchResult]] = []
                async with asyncio.TaskGroup() as tg:
                    for a in wave_agents:
                        wave_tasks.append(tg.create_task(_run_scatter_branch(a, pre_wave_remaining)))
                wave_results: list[ScatterBranchResult] = [t.result() for t in wave_tasks]

                halted_branches: list[tuple[dict[str, Any], str]] = []
                completed_wave_agents: set[str] = set()
                halted_res: dict[str, Any] | None = None
                for s_res in wave_results:
                    resp = s_res.response
                    if isinstance(resp, dict) and (
                        resp.get("waiting_hitl")
                        or resp.get("clarification_question")
                        or resp.get("halted")
                        or resp.get("circuit_breaker_triggered")
                        or resp.get("cancelled")
                    ):
                        halted_branches.append((resp, s_res.agent_key))
                        if halted_res is None:
                            halted_res = resp
                        continue

                    if (
                        isinstance(resp, dict)
                        and resp.get("ok", True) is not False
                        and "final_text" in resp
                    ):
                        s_name = resp.get("displayname", resp.get("username", "Unknown Agent"))
                        accumulated_history.append(
                            {
                                "role": "assistant",
                                "content": f"[{s_name}]: {resp['final_text']}",
                            }
                        )
                        spoken_agents.add(s_res.agent_key)
                        completed_wave_agents.add(s_res.agent_key)
                        last_res = resp
                    elif s_res.error:
                        logger.warning(
                            f"[ORCHESTRATOR] Scatter branch {s_res.agent_key} error noted: {s_res.error}"
                        )

                if halted_branches:
                    if completed_wave_agents:
                        try:
                            from services.flat_history_recorder import async_record_flat_history

                            init_p = (
                                thread_state_manager.get_initial_prompt(channel_id, thread_ts)
                                or effective_prompt
                            )
                            await async_record_flat_history(
                                channel_id=channel_id,
                                thread_ts=thread_ts,
                                initial_prompt=init_p,
                                messages=accumulated_history,
                            )
                        except Exception as e:  # noqa: BLE001
                            logger.debug(f"[ORCHESTRATOR] Partial flat history sync exception: {e}")

                    from services.turn_checkpoint_store import turn_checkpoint_store

                    for h_resp, _ in halted_branches:
                        h_chk_id = h_resp.get("checkpoint_id")
                        if h_chk_id:
                            turn_checkpoint_store.update_accumulated_history(h_chk_id, accumulated_history)

                return halted_res, completed_wave_agents, halted_branches

            # Partition scatter agents into ordered parallel waves: one wave per persisted
            # skill-priority tier that still has members (so their evidence lands in
            # accumulated_history and the round evidence store before unauthorized
            # specialists run), then one final wave for the remaining non-priority agents.
            # With empty tiers this degrades to a single wave — exact parity with the
            # previous single-wave scatter behavior.
            skill_priority_tiers = thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts)
            scatter_waves: list[list[str]] = []
            consumed: set[str] = set()
            for tier in skill_priority_tiers:
                wave = [a for a in scatter_agents if a in set(tier) and a not in consumed]
                if wave:
                    scatter_waves.append(wave)
                    consumed.update(wave)
            rest_wave = [a for a in scatter_agents if a not in consumed]
            if rest_wave:
                scatter_waves.append(rest_wave)
            if not scatter_waves:
                scatter_waves = [list(scatter_agents)]

            for wave in scatter_waves:
                wave_halted_res, completed_wave_agents, halted_branches = await _run_scatter_wave(
                    wave, list(remaining)
                )
                if wave_halted_res is not None:
                    # DEEP-226 (T-2.5): a reserve_budget-denied branch returns a synthetic
                    # halted dict without checkpoint_id. When no sibling already saved a CB
                    # checkpoint in this wave, persist a Stage-2 circuit_breaker checkpoint
                    # (isolated_branch=True), audit, and post one deduplicated Continue
                    # Sequence card so the wave pauses like a real circuit-breaker trip.
                    reservation_denied_agents = [
                        h_agent
                        for h_res, h_agent in halted_branches
                        if h_res.get("reservation_denied")
                    ]
                    if reservation_denied_agents and not any(
                        h_res.get("checkpoint_id") for h_res, _ in halted_branches
                    ):
                        import uuid as _uuid

                        from core.domain import TurnCheckpoint as _TurnCheckpoint
                        from services.turn_checkpoint_store import (
                            turn_checkpoint_store as _tcs,
                        )

                        denied_agent = reservation_denied_agents[0]
                        # Plan 299 (T-2.3): persist the ORIGINAL user prompt (effective_prompt),
                        # never a completed sibling's final_text — that output is already in
                        # accumulated_history and must not be re-fed as the resumed raw_text.
                        current_prompt = effective_prompt
                        chk = _TurnCheckpoint(
                            checkpoint_id=str(_uuid.uuid4()),
                            session_id=f"{channel_id}:{thread_ts}",
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            agent_key=denied_agent,
                            pause_reason="circuit_breaker",
                            prompt=current_prompt,
                            my_generation=thread_state_manager.get_generation(channel_id, thread_ts),
                            initiator_user_id=thread_state_manager.get_initiator_user_id(
                                channel_id, thread_ts
                            ),
                            messages=[],
                            accumulated_history=list(accumulated_history),
                            isolated_branch=True,
                        )
                        _tcs.save_checkpoint(chk)
                        # R-3 (DEEP-226 follow-up): stamp the persisted checkpoint_id ONLY onto
                        # the denied_agent branch — stamping every reservation_denied sibling
                        # would prune them all out of remaining_agents below, permanently
                        # dropping them even though Continue Sequence resumes only denied_agent.
                        for h_res, _h_agent in halted_branches:
                            if h_res.get("reservation_denied") and _h_agent == denied_agent:
                                h_res["checkpoint_id"] = chk.checkpoint_id
                        from services.audit_logger import log_audit_event_async

                        await log_audit_event_async(
                            event_type="CIRCUIT_BREAKER_TRIGGERED",
                            actor={"type": "system", "id": "spend_governance"},
                            action="scatter_reserve_budget_denied",
                            target=f"{channel_id}:{thread_ts}",
                            details={
                                "agent_key": denied_agent,
                                "checkpoint_id": chk.checkpoint_id,
                            },
                            severity="CRITICAL",
                            status="SUCCESS",
                        )
                        await self._post_scatter_budget_halt_card(
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            agent_key=denied_agent,
                            checkpoint_id=chk.checkpoint_id,
                        )
                    # DA1-08 (DEEP-212): prune ALL completed + checkpointed halted branches
                    # of THIS wave so no paused sibling is left in remaining_agents to be
                    # re-run; subsequent waves and the end_chain stay queued.
                    pruned_agents = set(completed_wave_agents)
                    checkpointed_halted = False
                    for h_res, h_agent in halted_branches:
                        if h_res.get("checkpoint_id"):
                            pruned_agents.add(h_agent)
                            checkpointed_halted = True
                            # R-3: the returned halted result must be the checkpointed branch
                            # so callers receive checkpoint_id = chk.checkpoint_id.
                            wave_halted_res = h_res
                    remaining_on_pause = [a for a in remaining if a not in pruned_agents]
                    thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining_on_pause)
                    if checkpointed_halted:
                        thread_state_manager.discussion.set_paused(channel_id, thread_ts, True)
                    halted_agent = halted_branches[0][1]
                    logger.info(
                        f"[ORCHESTRATOR] Scatter branch {halted_agent} triggered halt/HITL "
                        f"(pruned completed wave siblings: {sorted(completed_wave_agents)}, "
                        f"checkpointed halted: {sorted(a for h, a in halted_branches if h.get('checkpoint_id'))}). "
                        f"Halting scatter-gather sequence."
                    )
                    return wave_halted_res
                # Wave finished cleanly: persist the reduced queue so the next wave's
                # branches see this wave's responses in accumulated_history + evidence.
                remaining = [a for a in remaining if a not in wave]
                thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining)
                # Plan 293: the committed wave drained the completed-scatter markers, so
                # a later /stop snapshot never re-queues agents from this wave.
                thread_state_manager.clear_completed_scatter_agents(channel_id, thread_ts)

            remaining_after = list(remaining)
        else:
            # DEEP-224 (T-2.3): a Gather-phase /continue resume leaves only end_chain agents
            # queued — the Gather synthesis loop below must still run.
            remaining_after = list(remaining)

        # Gather & Synthesis Phase: execute the complete end_chain
        exec_sig_gather = inspect.signature(self.turn_executor)
        supports_defer = "defer_round_decrement" in exec_sig_gather.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in exec_sig_gather.parameters.values()
        )
        while remaining_after and not thread_state_manager.is_stopped(channel_id, thread_ts):
            gather_agent = remaining_after.pop(0)
            thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining_after)
            logger.info(
                f"[ORCHESTRATOR] Entering Parallel Gather Phase with synthesis agent {gather_agent}."
            )
            gather_kwargs: dict[str, Any] = {
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "raw_text": render_prompt_template(
                    "turn_directives", "scatter_gather_synthesis_prompt"
                ),
                "bot_user_id": bot_user_id,
                "icon_url": icon_url,
                "is_bot_trigger": True,
                "run_internal_loop": False,
                "in_memory_history": accumulated_history,
                "user_id": user_id,
                "target_agent_override": gather_agent,
            }
            if supports_defer:
                gather_kwargs["defer_round_decrement"] = True
            gather_res = await self.turn_executor(**gather_kwargs)
            last_res = gather_res
            if isinstance(gather_res, dict):
                if (
                    gather_res.get("waiting_hitl")
                    or gather_res.get("clarification_question")
                    or gather_res.get("halted")
                    or gather_res.get("circuit_breaker_triggered")
                    or gather_res.get("cancelled")
                ):
                    return gather_res
                if gather_res.get("ok", True) is not False and "final_text" in gather_res:
                    g_name = gather_res.get("displayname", gather_res.get("username", "Unknown Agent"))
                    accumulated_history.append(
                        {
                            "role": "assistant",
                            "content": f"[{g_name}]: {gather_res['final_text']}",
                        }
                    )
                    spoken_agents.add(gather_agent)

        try:
            from services.flat_history_recorder import async_record_flat_history

            init_p = thread_state_manager.get_initial_prompt(channel_id, thread_ts) or effective_prompt
            await async_record_flat_history(
                channel_id=channel_id,
                thread_ts=thread_ts,
                initial_prompt=init_p,
                messages=accumulated_history,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[ORCHESTRATOR] Flat history sync exception: {e}")

        # Multi-round continuation support for scatter-gather (single-authority decrement_rounds, CB-04)
        active_rounds = thread_state_manager.get_rounds(channel_id, thread_ts)
        if active_rounds > 0 and not thread_state_manager.is_stopped(channel_id, thread_ts):
            remaining_rounds = thread_state_manager.decrement_rounds(channel_id, thread_ts)
            if remaining_rounds > 0:
                round_seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
                if not round_seq:
                    round_seq = list(scatter_agents) + list(end_chain)
                thread_state_manager.set_remaining_agents(channel_id, thread_ts, round_seq)
                thread_state_manager.set_consensus_reached(channel_id, thread_ts, False)
                thread_state_manager.clear_convergence_speakers(channel_id, thread_ts)
                # Round N+1 follows the clean workflow sequence; Round 1
                # skill-priority tiers no longer apply once evidence is persisted.
                thread_state_manager.clear_skill_priority_tiers(channel_id, thread_ts)
                # Verified round evidence is preserved across scatter-gather rounds so
                # later rounds and the InternalRevisor retain earlier ground truth.
                next_prompt = (
                    last_res.get("final_text", "")
                    if isinstance(last_res, dict)
                    else effective_prompt
                )
                return await self.run(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    initial_raw_text=next_prompt,
                    bot_user_id=bot_user_id,
                    icon_url=icon_url,
                    max_turns=max_turns,
                    user_id=user_id,
                    accumulated_history=accumulated_history,
                    is_bot_trigger=True,
                )

        if not thread_state_manager.is_stopped(channel_id, thread_ts):
            thread_state_manager.clear_round_execution_state(channel_id, thread_ts)
            try:
                from agents import trigger_thread_notes_update, trigger_usage_update

                trigger_thread_notes_update(channel_id, thread_ts, is_completed=True)
                trigger_usage_update(channel_id, thread_ts, is_completed=True)
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[ORCHESTRATOR] Final scatter-gather completion hook error: {e}")

        return last_res

    async def _post_scatter_budget_halt_card(
        self,
        *,
        channel_id: str,
        thread_ts: str,
        agent_key: str,
        checkpoint_id: str,
    ) -> None:
        """DEEP-226 (T-2.5): posts one deduplicated budget-halt Continue Sequence card for a
        scatter branch denied by reserve_budget. Best-effort: when no workspace adapter
        factory is registered (pure unit harnesses) or posting fails, the error is logged
        and swallowed — the persisted checkpoint/pause/audit remain authoritative."""
        session_id = f"{channel_id}:{thread_ts}"
        message_text = "EXPENSE LIMIT REACHED FOR THE THREAD. ENDING CALLS"
        try:
            from core.registry import get_default_workspace_adapter_factory

            factory = get_default_workspace_adapter_factory()
            if factory is None:
                logger.debug(
                    f"[ORCHESTRATOR] No workspace adapter factory registered; skipping "
                    f"budget-halt card for {session_id}."
                )
                return
            adapter = factory()
            blocks = adapter.build_budget_halt_blocks(message_text, session_id)
            await adapter.post_agent_turn(
                channel_id=channel_id,
                thread_ts=thread_ts,
                text=message_text,
                username="Panel System",
                icon_url=None,
                blocks=blocks,
            )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[ORCHESTRATOR] Budget-halt card post for {session_id} skipped: {e}")

    async def run(
        self,
        *,
        channel_id: str,
        thread_ts: str,
        user_id: str | None = None,
        bot_user_id: str | None = None,
        icon_url: str | None = None,
        max_turns: int | None = None,
        initial_raw_text: str = "",
        initial_turn_res: dict[str, Any] | None = None,
        accumulated_history: list[dict[str, Any]] | None = None,
        target_agent_override: str | None = None,
        is_bot_trigger: bool = False,
        guardrail_checked: bool = False,
        isolated_branch: bool = False,
    ) -> dict[str, Any]:
        """
        Runs or continues a multi-agent discussion.
        If initial_turn_res is None, executes Turn 1 using initial_raw_text and checks scatter-gather topology.
        If initial_turn_res is provided, resumes discussion from that completed turn result.

        Plan 299 (T-2.3): ``isolated_branch=True`` runs Turn 1 as an isolated scatter branch
        (Continue Sequence resume of a reserve_budget-denied Stage-2 checkpoint); normal
        non-isolated turns and Gather turns keep isolated_branch=False.
        """
        turn_ceiling = get_max_discussion_turns()
        if max_turns is None:
            max_turns = turn_ceiling
        else:
            max_turns = min(max_turns, turn_ceiling)

        thread_key = (channel_id, thread_ts)
        logger.info(f"\n[ORCHESTRATOR] Starting/resuming internal discussion loop for thread {thread_key}")

        current_task = asyncio.current_task()
        if current_task:
            thread_state_manager.set_active_task(channel_id, thread_ts, current_task)

        try:
            spoken_agents: set[str] = set()
            consecutive_convergence_count = 0
            next_target_override: str | None = None

            if initial_turn_res is None:
                # --- FRESH START ---
                # 1. Fetch initial thread history from Slack once (preserve accumulated_history on multi-round recursion)
                if accumulated_history is None:
                    history_list = await fetch_thread_history(channel_id, thread_ts, bot_user_id=bot_user_id)
                    accumulated_history = list(history_list)
                else:
                    accumulated_history = list(accumulated_history)

                # Ensure user prompt is in accumulated_history so subsequent agents see it
                if (
                    not is_bot_trigger
                    and initial_raw_text
                    and (
                        not accumulated_history
                        or accumulated_history[-1].get("role") != "user"
                        or accumulated_history[-1].get("content") != initial_raw_text
                    )
                ):
                    accumulated_history.append({"role": "user", "content": initial_raw_text})

                # Snapshot active workflow at Turn 1 for mid-thread concurrency isolation.
                # Capture locally first; only persist after the turn if it did not halt,
                # so read-only commands (/list_workflows, /list_agents, /list_skills, /usage)
                # on Turn 1 never lock a workspace-default snapshot prematurely.
                pre_turn_snapshot: dict[str, Any] | None = None
                if not thread_state_manager.get_workflow_snapshot(channel_id, thread_ts):
                    from config_store.agent_settings import get_workflow_snapshot

                    pre_turn_snapshot = get_workflow_snapshot()

                # 2. Run first turn with user prompt
                turn_kwargs: dict[str, Any] = {
                    "channel_id": channel_id,
                    "thread_ts": thread_ts,
                    "raw_text": initial_raw_text,
                    "bot_user_id": bot_user_id,
                    "icon_url": icon_url,
                    "is_bot_trigger": is_bot_trigger,
                    "run_internal_loop": False,
                    "in_memory_history": accumulated_history,
                    "user_id": user_id,
                    "target_agent_override": target_agent_override,
                }
                if guardrail_checked:
                    try:
                        sig = inspect.signature(self.turn_executor)
                        if "guardrail_checked" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        ):
                            turn_kwargs["guardrail_checked"] = True
                    except (TypeError, ValueError):
                        pass

                if isolated_branch:
                    # Plan 299 (T-2.3): mirror the scatter-branch injection so a Stage-2
                    # circuit-breaker resume re-enters Turn 1 as an isolated branch.
                    try:
                        sig = inspect.signature(self.turn_executor)
                        if "isolated_branch" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        ):
                            turn_kwargs["isolated_branch"] = True
                    except (TypeError, ValueError):
                        pass

                turn_res = await self.turn_executor(**turn_kwargs)

                last_res = turn_res
                if "agent_key" in turn_res and turn_res["agent_key"]:
                    spoken_agents.add(turn_res["agent_key"])
                if turn_res.get("resumed_from_stop"):
                    # Plan 293: seed prior-round speakers so convergence stress-testing does not
                    # re-inject a Challenger/Arbitrator who already spoke before the /stop.
                    current_remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)
                    round_seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
                    spoken_agents.update(
                        a
                        for a in round_seq
                        if a not in current_remaining and a != turn_res.get("agent_key")
                    )

                if isinstance(turn_res, dict) and turn_res.get("ok", True) is not False and "final_text" in turn_res:
                    agent_name = turn_res.get("displayname", turn_res.get("username", "Unknown Agent"))
                    accumulated_history.append(
                        {
                            "role": "assistant",
                            "content": f"[{agent_name}]: {turn_res['final_text']}",
                        }
                    )
                if turn_res.get("revisor_warning"):
                    accumulated_history.append(
                        {
                            "role": "user",
                            "content": f"[System Notification — Internal Revisor Warning]: {turn_res['revisor_warning']}",
                        }
                    )
                    try:
                        from services.flat_history_recorder import async_record_flat_history

                        init_p = thread_state_manager.get_initial_prompt(channel_id, thread_ts) or initial_raw_text
                        await async_record_flat_history(
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            initial_prompt=init_p,
                            messages=accumulated_history,
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"[ORCHESTRATOR] Flat history sync exception: {e}")

                if turn_res.get("clarification_question"):
                    logger.info(
                        f"[ORCHESTRATOR] Clarification requested by {turn_res.get('agent_key')} in thread {thread_key}. Suspending thread."
                    )
                    thread_state_manager.suspend_thread(channel_id, thread_ts)
                    return turn_res

                if (
                    turn_res.get("halted")
                    or turn_res.get("cancelled")
                    or turn_res.get("is_completed")
                    or (not turn_res.get("ok", True) and not turn_res.get("final_text"))
                ):
                    logger.info(f"[ORCHESTRATOR] Turn 1 completed or ended discussion for thread {thread_key}.")
                    return turn_res

                # Persist the Turn-1 workflow snapshot only now (after halt checks passed)
                # so read-only Turn-1 commands do not prematurely lock the workspace default.
                if pre_turn_snapshot is not None and not thread_state_manager.get_workflow_snapshot(
                    channel_id, thread_ts
                ):
                    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, pre_turn_snapshot)

                if isolated_branch and target_agent_override:
                    # Plan 299 (T-2.3): a standalone isolated Turn 1 (Continue Sequence resume of
                    # a reserve_budget-denied scatter branch) has no scatter-wave commit to drain
                    # it from the shared queue — ValidationStage deliberately skips the pop for
                    # isolated turns — so pop the resumed speaker here; otherwise the driver
                    # below would re-run the denied agent as a scatter branch (duplicate turn).
                    from pipeline.entity_resolver import entity_resolver

                    canon_target = (
                        entity_resolver.resolve_internal_key(target_agent_override)
                        or target_agent_override
                    )
                    for rem_item in list(
                        thread_state_manager.get_remaining_agents(channel_id, thread_ts)
                    ):
                        if rem_item == target_agent_override or (
                            entity_resolver.resolve_internal_key(rem_item) or rem_item
                        ) == canon_target:
                            thread_state_manager.remove_remaining_agent(
                                channel_id, thread_ts, rem_item
                            )

                # Scatter-Gather Topology Check — unified driver shared by the fresh and the
                # resume paths below (DEEP-224 / T-2.3).
                sg_res = await self._drive_scatter_gather_phase(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    initial_raw_text=initial_raw_text,
                    bot_user_id=bot_user_id,
                    icon_url=icon_url,
                    user_id=user_id,
                    accumulated_history=accumulated_history,
                    spoken_agents=spoken_agents,
                    last_res=last_res,
                    max_turns=max_turns,
                )
                if sg_res is not None:
                    return sg_res
            else:
                # --- RESUMPTION FROM PRIOR TURN ---
                turn_res = initial_turn_res
                last_res = turn_res

                if accumulated_history is None:
                    history_list = await fetch_thread_history(channel_id, thread_ts, bot_user_id=bot_user_id)
                    accumulated_history = list(history_list)

                if "agent_key" in turn_res and turn_res["agent_key"]:
                    spoken_agents.add(turn_res["agent_key"])
                if turn_res.get("resumed_from_stop"):
                    # Plan 293: seed prior-round speakers so convergence stress-testing does not
                    # re-inject a Challenger/Arbitrator who already spoke before the /stop.
                    current_remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)
                    round_seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
                    spoken_agents.update(
                        a
                        for a in round_seq
                        if a not in current_remaining and a != turn_res.get("agent_key")
                    )

                if isinstance(turn_res, dict) and turn_res.get("ok", True) is not False and "final_text" in turn_res:
                    agent_name = turn_res.get("displayname", turn_res.get("username", "Unknown Agent"))
                    accumulated_history.append(
                        {
                            "role": "assistant",
                            "content": f"[{agent_name}]: {turn_res['final_text']}",
                        }
                    )
                if turn_res.get("revisor_warning"):
                    accumulated_history.append(
                        {
                            "role": "user",
                            "content": f"[System Notification — Internal Revisor Warning]: {turn_res['revisor_warning']}",
                        }
                    )

                if turn_res.get("clarification_question"):
                    logger.info(f"[ORCHESTRATOR] Clarification requested in thread {thread_key}. Suspending thread.")
                    thread_state_manager.suspend_thread(channel_id, thread_ts)
                    return turn_res

                if turn_res.get("halted") or turn_res.get("cancelled") or turn_res.get("is_completed"):
                    try:
                        from services.flat_history_recorder import async_record_flat_history

                        init_p = thread_state_manager.get_initial_prompt(channel_id, thread_ts) or initial_raw_text
                        await async_record_flat_history(
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            initial_prompt=init_p,
                            messages=accumulated_history,
                        )
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"[ORCHESTRATOR] Flat history sync exception: {e}")
                    return turn_res

                # DEEP-224 (T-2.3): the resume path drives the same unified SCATTER_GATHER
                # phase so remaining scatter waves run in parallel and end_chain Gather
                # agents run with the synthesis prompt (Gather-phase /continue fix).
                sg_res = await self._drive_scatter_gather_phase(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    initial_raw_text=initial_raw_text,
                    bot_user_id=bot_user_id,
                    icon_url=icon_url,
                    user_id=user_id,
                    accumulated_history=accumulated_history,
                    spoken_agents=spoken_agents,
                    last_res=last_res,
                    max_turns=max_turns,
                )
                if sg_res is not None:
                    return sg_res

            # Determine max_turns based on rounds configuration
            active_rounds = thread_state_manager.get_rounds(channel_id, thread_ts)
            round_seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
            if active_rounds > 0:
                expected_turns = (active_rounds + 1) * max(1, len(round_seq) or 6)
                max_turns = min(get_max_discussion_turns(), expected_turns)
            else:
                max_turns = min(max_turns or get_max_discussion_turns(), get_max_discussion_turns())

            # Convergence and stress test evaluation before starting subsequent turns
            prev_queue = list(thread_state_manager.get_remaining_agents(channel_id, thread_ts))
            updated_queue, consecutive_convergence_count = self.convergence_helper(
                channel_id=channel_id,
                thread_ts=thread_ts,
                spoken_agents=spoken_agents,
                consecutive_convergence_count=consecutive_convergence_count,
                last_speaker=turn_res.get("agent_key", ""),
                last_turn_converged=bool(turn_res.get("convergence_signaled", False)),
            )
            if updated_queue != prev_queue and updated_queue:
                next_target_override = updated_queue[0]
            else:
                next_target_override = None

            # Main turn progression loop
            exec_sig_loop = inspect.signature(self.turn_executor)
            supports_force_term = "force_termination_override" in exec_sig_loop.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in exec_sig_loop.parameters.values()
            )
            start_turn = 2
            turn_num = start_turn
            while turn_num <= max_turns:
                if thread_state_manager.is_stopped(channel_id, thread_ts):
                    logger.info(
                        f"[ORCHESTRATOR] Thread {thread_key} stop detected before turn {turn_num}. Terminating loop."
                    )
                    # DA1-09 (DEEP-213): preserve stop_requested and thread_generations/context
                    # snapshots on loop-stop exit instead of wiping the whole thread state.
                    thread_state_manager.clear_round_execution_state(channel_id, thread_ts, preserve_stop=True)
                    break

                if last_res.get("is_completed"):
                    logger.info(
                        f"[ORCHESTRATOR] Thread {thread_key} marked completed after turn {turn_num - 1}. Terminating loop."
                    )
                    break

                current_prompt = last_res.get("final_text", "")
                if not current_prompt:
                    logger.warning(
                        f"[ORCHESTRATOR] No prompt available from previous turn {turn_num - 1}. Terminating loop."
                    )
                    break

                logger.info(f"[ORCHESTRATOR] Executing internal turn {turn_num} for thread {thread_key}")
                loop_turn_kwargs: dict[str, Any] = {
                    "channel_id": channel_id,
                    "thread_ts": thread_ts,
                    "raw_text": current_prompt,
                    "bot_user_id": bot_user_id,
                    "icon_url": icon_url,
                    "is_bot_trigger": True,
                    "run_internal_loop": False,
                    "in_memory_history": accumulated_history,
                    "user_id": user_id,
                    "target_agent_override": next_target_override,
                }
                if supports_force_term and turn_num >= max_turns:
                    loop_turn_kwargs["force_termination_override"] = True
                turn_res = await self.turn_executor(**loop_turn_kwargs)
                next_target_override = None
                last_res = turn_res

                if "agent_key" in turn_res and turn_res["agent_key"]:
                    spoken_agents.add(turn_res["agent_key"])
                if turn_res.get("resumed_from_stop"):
                    # Plan 293: seed prior-round speakers so convergence stress-testing does not
                    # re-inject a Challenger/Arbitrator who already spoke before the /stop.
                    current_remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)
                    round_seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
                    spoken_agents.update(
                        a
                        for a in round_seq
                        if a not in current_remaining and a != turn_res.get("agent_key")
                    )

                if isinstance(turn_res, dict) and turn_res.get("ok", True) is not False and "final_text" in turn_res:
                    agent_name = turn_res.get("displayname", turn_res.get("username", "Unknown Agent"))
                    accumulated_history.append(
                        {
                            "role": "assistant",
                            "content": f"[{agent_name}]: {turn_res['final_text']}",
                        }
                    )
                if turn_res.get("revisor_warning"):
                    accumulated_history.append(
                        {
                            "role": "user",
                            "content": f"[System Notification — Internal Revisor Warning]: {turn_res['revisor_warning']}",
                        }
                    )

                if turn_res.get("clarification_question"):
                    logger.info(f"[ORCHESTRATOR] Clarification requested in thread {thread_key}. Suspending thread.")
                    thread_state_manager.suspend_thread(channel_id, thread_ts)
                    break

                if (
                    turn_res.get("halted")
                    or turn_res.get("cancelled")
                    or turn_res.get("is_completed")
                    or (not turn_res.get("ok", True) and not turn_res.get("final_text"))
                ):
                    logger.info(
                        f"[ORCHESTRATOR] Turn {turn_num} completed or ended discussion for thread {thread_key}."
                    )
                    break

                prev_queue = list(thread_state_manager.get_remaining_agents(channel_id, thread_ts))
                updated_queue, consecutive_convergence_count = self.convergence_helper(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    spoken_agents=spoken_agents,
                    consecutive_convergence_count=consecutive_convergence_count,
                    last_speaker=turn_res.get("agent_key", ""),
                    last_turn_converged=bool(turn_res.get("convergence_signaled", False)),
                )
                if updated_queue != prev_queue and updated_queue:
                    next_target_override = updated_queue[0]
                else:
                    next_target_override = None

                turn_num += 1

            try:
                from services.flat_history_recorder import async_record_flat_history

                init_p = thread_state_manager.get_initial_prompt(channel_id, thread_ts) or initial_raw_text
                await async_record_flat_history(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    initial_prompt=init_p,
                    messages=accumulated_history,
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[ORCHESTRATOR] Final flat history sync exception: {e}")

            hit_max_turns = turn_num > max_turns
            if (
                not last_res.get("halted")
                and not last_res.get("waiting_hitl")
                and not last_res.get("clarification_question")
                and (hit_max_turns or not thread_state_manager.get_remaining_agents(channel_id, thread_ts))
            ):
                # DA1-09 (DEEP-213): a /stop that landed during the loop must survive exit cleanup.
                thread_state_manager.clear_round_execution_state(
                    channel_id, thread_ts, preserve_stop=thread_state_manager.is_stopped(channel_id, thread_ts)
                )
                if hit_max_turns and not last_res.get("is_completed"):
                    try:
                        from agents import trigger_thread_notes_update, trigger_usage_update

                        trigger_thread_notes_update(channel_id, thread_ts, is_completed=True)
                        trigger_usage_update(channel_id, thread_ts, is_completed=True)
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"[ORCHESTRATOR] max_turns completion hook error: {e}")

            return last_res
        except asyncio.CancelledError:
            logger.info(f"[ORCHESTRATOR] Discussion loop cancelled for thread {thread_key}")
            raise
        except Exception as e:
            logger.exception(f"[ORCHESTRATOR] Unhandled exception in discussion loop for thread {thread_key}")
            return {"ok": False, "error": str(e)}
        finally:
            if current_task and thread_state_manager.get_active_task(channel_id, thread_ts) == current_task:
                thread_state_manager.clear_active_task(channel_id, thread_ts, current_task)
