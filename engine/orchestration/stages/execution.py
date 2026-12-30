"""Stage 4: LLM execution, intermediate status updates, and coordination of Stage 4 collaborators."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from typing import TYPE_CHECKING, Any

import litellm
from slack_sdk.errors import SlackApiError

from config_store.agent_settings import settings_manager
from config_store.app_settings import app_settings_manager
from core.config import TOOL_INTERMEDIATE_UPDATE_DELAY_SECONDS, is_slack_admin
from core.llm_utils import execute_llm_with_retry
from orchestration.protocols import PipelineDeps, create_default_workspace_adapter
from orchestration.stages.control_plane_handler import ControlPlaneHandler
from orchestration.stages.tool_loop_runner import ToolLoopRunner
from orchestration.stages.tool_status import _build_tool_status_text
from orchestration.stages.turn_finalizer import TurnFinalizer, build_completion_kwargs
from orchestration.thread_state import thread_state_manager
from services.slack import post_agent_response
from services.thread_skills_store import thread_skills_manager
from skills.parser import LOAD_SKILL_SCHEMA

if TYPE_CHECKING:
    from orchestration.turn_pipeline import TurnContext

logger = logging.getLogger(__name__)

# Maximum time stage_execute_llm waits for an already-dispatched intermediate status
# post to return its Slack ts before cancelling it (Plan 304: in-flight post settle).
INTERMEDIATE_POST_SETTLE_TIMEOUT_SECONDS: float = 5.0


def should_allow_immediate_503_retry(ctx: TurnContext, *, already_503_errored: bool) -> bool:
    """True when a 502/503 should retry immediately instead of rotating to another speaker.

    Returns True when the agent already 503-errored in this thread, or when no other
    eligible speaker exists to rotate to (terminal turn, isolated branch, or empty
    remaining list excluding challenger/arbitrator standby roles).
    """
    if already_503_errored:
        return True
    if ctx.force_termination:
        return True
    if getattr(ctx.input, "isolated_branch", False):
        return True
    challenger = settings_manager.get_challenger_agent()
    arbitrator = settings_manager.get_arbitrator_agent()
    other_candidates = [
        a for a in (ctx.remaining or ())
        if a != ctx.agent_key and a != challenger and a != arbitrator
    ]
    return len(other_candidates) == 0


class ExecutionStage:
    """Thin coordinator for Stage 4 LLM execution, status updates, and tool loops."""

    def __init__(self, deps: PipelineDeps) -> None:
        self._deps = deps
        self.control_plane_handler = ControlPlaneHandler(deps)
        self.turn_finalizer = TurnFinalizer(deps)
        self.tool_loop_runner = ToolLoopRunner(
            deps,
            control_plane_handler=self.control_plane_handler,
            turn_finalizer=self.turn_finalizer,
        )

    @property
    def deps(self) -> PipelineDeps:
        return self._deps

    @deps.setter
    def deps(self, value: PipelineDeps) -> None:
        self._deps = value
        self.control_plane_handler.deps = value
        self.turn_finalizer.deps = value
        self.tool_loop_runner.deps = value

    @property
    def skill_registry(self) -> Any:
        return self.tool_loop_runner.skill_registry

    @property
    def spend_governance(self) -> Any:
        return self.tool_loop_runner.spend_governance

    def _is_mid_turn_budget_exceeded(self, ctx: TurnContext) -> bool:
        return self.tool_loop_runner.is_mid_turn_budget_exceeded(ctx)

    def _save_execution_checkpoint(
        self,
        ctx: TurnContext,
        pause_reason: str,
        active_tools: list[dict[str, Any]] | None = None,
        pending_tool_call: dict[str, Any] | None = None,
        hitl_request_id: str | None = None,
    ) -> str:
        return self.tool_loop_runner.save_execution_checkpoint(
            ctx=ctx,
            pause_reason=pause_reason,
            active_tools=active_tools,
            pending_tool_call=pending_tool_call,
            hitl_request_id=hitl_request_id,
        )

    async def stage_execute_llm(self, ctx: TurnContext) -> dict[str, Any] | None:
        """Stage 4: Execute model completion and delegate tool-calling turns to ToolLoopRunner."""
        if ctx.is_superseded():
            logger.info(f"[ROUTER] Thread {ctx.thread_key} turn was superseded before LLM call. Aborting.")
            return {"ok": False, "cancelled": True, "reason": "superseded"}

        already_503_errored = thread_state_manager.has_agent_503_errored(
            ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
        )
        allow_503_immediate = should_allow_immediate_503_retry(ctx, already_503_errored=already_503_errored)

        logger.info(
            f"[LLM] Dispatching litellm.completion for {ctx.agent_key} "
            f"(already_503_errored={already_503_errored}, allow_503_immediate={allow_503_immediate})..."
        )
        llm_start = time.time()
        skill_registry = self.skill_registry

        agent_skills = ctx.agent_cfg.get("skills")
        if agent_skills is None:
            agent_skills = settings_manager.get_agent_skills(ctx.agent_key)

        global_skills = skill_registry.get_global_skills()
        active_thread_skills = thread_skills_manager.get_active_skills(ctx.input.channel_id, ctx.input.thread_ts)
        active_agent_skills = thread_skills_manager.get_active_agent_skills(
            ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
        )
        combined_extra = list(dict.fromkeys(global_skills + active_thread_skills + active_agent_skills))
        if combined_extra:
            merged = list(agent_skills or [])
            for s in combined_extra:
                if s not in merged:
                    merged.append(s)
            agent_skills = merged

        if agent_skills:
            is_caller_admin = is_slack_admin(getattr(ctx.input, "user_id", None))
            thread_granted = set(active_thread_skills) | set(active_agent_skills)
            filtered = skill_registry.filter_skills_for_caller(
                agent_skills,
                is_admin=is_caller_admin,
                thread_granted_skills=thread_granted,
            )
            if isinstance(filtered, list):
                agent_skills = filtered
        ctx.authorized_skills = list(agent_skills or [])

        if getattr(ctx, "is_pure_skill_task", False):
            from nlp.message_builder import (
                build_deterministic_missing_skill_notice,
                has_prior_verified_skill_output,
            )

            file_ctx = getattr(ctx, "file_context", None)
            file_content = str(file_ctx.get("content", "") or "") if isinstance(file_ctx, dict) else ""
            file_failed = file_content.startswith(("[Error reading file:", "[No attached file found"))
            failed_file_skills: set[str] = set()
            if file_failed:
                file_name = None
                unauthorized_file = False
                file_req_skill = None
                raw_req_skill = file_ctx.get("required_skill") if isinstance(file_ctx, dict) else None
                if raw_req_skill:
                    failed_file_skills.add(str(raw_req_skill))
                if skill_registry is not None and hasattr(skill_registry, "get_file_handler_skill"):
                    f_skill = skill_registry.get_file_handler_skill()
                    if f_skill and getattr(f_skill, "name", None):
                        failed_file_skills.add(str(f_skill.name))
            else:
                file_name = file_ctx.get("file_name") if isinstance(file_ctx, dict) else None
                auth_agents = file_ctx.get("authorized_agents") if isinstance(file_ctx, dict) else None
                unauthorized_file = bool(auth_agents is not None and ctx.agent_key not in auth_agents)
                file_req_skill = file_ctx.get("required_skill") if isinstance(file_ctx, dict) else None

            missing_skills = [
                s
                for s in (getattr(ctx, "missing_required_skills", None) or [])
                if s not in ctx.authorized_skills and s not in failed_file_skills
            ]
            if file_req_skill and file_req_skill not in ctx.authorized_skills and file_req_skill not in missing_skills:
                missing_skills.append(file_req_skill)

            if missing_skills or unauthorized_file:
                prior_verified = has_prior_verified_skill_output(
                    getattr(ctx, "shared_round_evidence", None),
                    getattr(ctx, "effective_history", None),
                )

                if not prior_verified or unauthorized_file:
                    logger.info(
                        f"[LLM] Short-circuiting pure-skill missing-skill turn for {ctx.agent_key} "
                        f"(missing={missing_skills}, unauthorized_file={unauthorized_file}, "
                        f"prior_verified={prior_verified})."
                    )
                    ctx.output.final_text = build_deterministic_missing_skill_notice(
                        missing_skills=missing_skills,
                        file_name=file_name,
                        authorized_agents=auth_agents if unauthorized_file else None,
                        channel_id=ctx.input.channel_id,
                        thread_ts=ctx.input.thread_ts,
                        agent_key=ctx.agent_key,
                    )
                    ctx.output.is_deterministic_missing_skill = True
                    return None

        expired_thread_skills = list(
            dict.fromkeys(
                thread_skills_manager.get_expired_skills(ctx.input.channel_id, ctx.input.thread_ts)
                + thread_skills_manager.get_expired_agent_skills(
                    ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
                )
            )
        )
        thread_ttl_hours = app_settings_manager.get_thread_skill_expiration_time()

        active_tools: list[dict[str, Any]] = [LOAD_SKILL_SCHEMA] if agent_skills else []
        completion_kwargs = build_completion_kwargs(
            model=ctx.agent_cfg["model"],
            messages=ctx.messages,
            tools=active_tools if agent_skills else None,
            tool_choice="auto" if agent_skills else None,
        )

        exec_retry_fn = getattr(self._deps, "llm_executor", None) or execute_llm_with_retry
        intermediate_delay_secs = getattr(self._deps, "intermediate_delay_secs", None)
        if intermediate_delay_secs is None:
            intermediate_delay_secs = TOOL_INTERMEDIATE_UPDATE_DELAY_SECONDS
        settle_timeout_secs = getattr(self._deps, "intermediate_post_settle_timeout_secs", None)
        if settle_timeout_secs is None:
            settle_timeout_secs = INTERMEDIATE_POST_SETTLE_TIMEOUT_SECONDS

        username = ctx.agent_cfg.get("username", ctx.agent_key) if ctx.agent_cfg else ctx.agent_key
        resolved_icon = ctx.icon_url or (ctx.agent_cfg.get("icon_url") if ctx.agent_cfg else None)
        current_status_tool_calls: list[Any] | None = None
        last_status_text: str | None = None
        # Plan 304 race-state flags for the in-flight intermediate status post:
        post_started = False  # flipped synchronously immediately before entering post_agent_turn
        stage_exiting = False  # set when settling begins; blocks late timer wakeups / mid-exit updates
        delay_settled = False  # makes _settle_delay_task() idempotent across checkpoint hook and finally
        superseded_exit = False  # defers superseded cleanup until after the post has settled

        async def _update_intermediate_status_if_active(tool_calls_for_status: list[Any] | None) -> None:
            nonlocal last_status_text
            if ctx.is_superseded() or not ctx.intermediate_msg_ts:
                return
            new_text = _build_tool_status_text(username, tool_calls_for_status or [])
            if new_text == last_status_text:
                return
            last_status_text = new_text
            try:
                ws_adapter = getattr(self._deps, "workspace_adapter", None)
                if ws_adapter is not None:
                    await ws_adapter.update_agent_turn(
                        channel_id=ctx.input.channel_id,
                        message_ts=ctx.intermediate_msg_ts,
                        text=new_text,
                    )
                else:
                    update_fn = getattr(self._deps, "update_message_fn", None)
                    if update_fn is not None:
                        await update_fn(
                            channel_id=ctx.input.channel_id,
                            ts=ctx.intermediate_msg_ts,
                            text=new_text,
                        )
            except (SlackApiError, OSError, RuntimeError, ValueError, TypeError) as e:
                logger.debug(f"[ROUTER] Failed to update intermediate status in-place: {e}")

        async def _delayed_intermediate_post() -> None:
            nonlocal last_status_text, post_started
            try:
                await asyncio.sleep(intermediate_delay_secs)
                if not stage_exiting and not ctx.is_superseded() and not ctx.intermediate_msg_ts:
                    status_text = _build_tool_status_text(username, current_status_tool_calls or [])
                    last_status_text = status_text
                    ws_adapter = getattr(self._deps, "workspace_adapter", None)
                    if ws_adapter is None:
                        post_resp_fn = getattr(self._deps, "slack_poster", None) or post_agent_response
                        ws_adapter = create_default_workspace_adapter(post_agent_fn=post_resp_fn)
                    logger.info(
                        f"[ROUTER] Turn delay reached ({intermediate_delay_secs}s). Posting intermediate status for {username}."
                    )
                    # Zero awaits between this flag and entering post_agent_turn: once the
                    # HTTP dispatch begins, the stage must settle the task instead of cancelling
                    # it, otherwise the Slack ts is dropped and the placeholder is stranded.
                    post_started = True
                    res = await ws_adapter.post_agent_turn(
                        channel_id=ctx.input.channel_id,
                        thread_ts=ctx.input.thread_ts,
                        text=status_text,
                        username=username,
                        icon_url=resolved_icon,
                    )
                    if isinstance(res, dict) and res.get("ts"):
                        ctx.intermediate_msg_ts = res["ts"]
                        # A tool-status update that arrived while the post was in flight is
                        # applied immediately now that the ts is known.
                        if current_status_tool_calls and not stage_exiting and not ctx.is_superseded():
                            await _update_intermediate_status_if_active(current_status_tool_calls)
            except asyncio.CancelledError:
                # DA-307: never swallow cancellation inside the delay task — re-raise so the
                # task ends in a true cancelled state (structured concurrency). The single
                # await of delay_task in the finally below still suppresses CancelledError.
                raise
            except (SlackApiError, OSError, RuntimeError, ValueError, TypeError) as e:
                logger.warning(f"[ROUTER] Failed to post intermediate tool status: {e}")

        async def _cleanup_intermediate_on_superseded() -> None:
            if not ctx.intermediate_msg_ts:
                return
            try:
                ws_adapter = getattr(self._deps, "workspace_adapter", None)
                if ws_adapter is not None:
                    await ws_adapter.update_agent_turn(
                        channel_id=ctx.input.channel_id,
                        message_ts=ctx.intermediate_msg_ts,
                        text="_⏹️ Superseded by a newer message._",
                    )
                else:
                    update_fn = getattr(self._deps, "update_message_fn", None)
                    if update_fn is not None:
                        await update_fn(
                            channel_id=ctx.input.channel_id,
                            ts=ctx.intermediate_msg_ts,
                            text="_⏹️ Superseded by a newer message._",
                        )
            except Exception as upd_err:  # noqa: BLE001
                logger.debug(f"[ROUTER] Failed cleaning intermediate message on supersession: {upd_err}")

        async def _settle_delay_task() -> None:
            """Settles the delayed intermediate-post task before the stage exits or a checkpoint saves.

            Plan 304: if the Slack post is already in flight (post_started), wait for it to
            return its ts (bounded by settle_timeout_secs) instead of cancelling it, so
            ctx.intermediate_msg_ts is never dropped mid-dispatch. If the post has not started,
            cancel exactly like the legacy fast-turn path (DA-307 structured concurrency).
            """
            nonlocal stage_exiting, delay_settled
            stage_exiting = True
            if delay_settled:
                return
            delay_settled = True
            if delay_task.done():
                with contextlib.suppress(asyncio.CancelledError):
                    await delay_task
                return
            if not post_started:
                delay_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await delay_task
                return
            try:
                await asyncio.wait_for(asyncio.shield(delay_task), timeout=settle_timeout_secs)
            except TimeoutError:
                logger.warning(
                    f"[ROUTER] Intermediate status post for {username} did not settle within "
                    f"{settle_timeout_secs}s; cancelling the in-flight post."
                )
                if not delay_task.done():
                    delay_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await delay_task
            except asyncio.CancelledError:
                # Secondary external cancellation while settling: cancel the post, then re-raise.
                if not delay_task.done():
                    delay_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await delay_task
                raise

        delay_task = asyncio.create_task(_delayed_intermediate_post())

        try:
            response = await exec_retry_fn(
                litellm.acompletion,
                completion_kwargs,
                agent_key=ctx.agent_key,
                thread_key=ctx.thread_key,
                is_superseded_fn=ctx.is_superseded,
                allow_503_immediate_retry=allow_503_immediate,
                turn_token_mapping=ctx.turn_token_mapping,
                masked_text_cache=ctx.turn_masked_text_cache,
            )

            if response is None and ctx.is_superseded():
                superseded_exit = True
                return {"ok": False, "cancelled": True, "reason": "superseded"}

            ctx.add_usage(response)
            llm_duration = time.time() - llm_start
            logger.info(f"[LLM] Received response for {ctx.agent_key} in {llm_duration:.2f} seconds.")

            if ctx.is_superseded():
                logger.info(f"[ROUTER] Thread {ctx.thread_key} turn was superseded after LLM call. Aborting.")
                superseded_exit = True
                return {"ok": False, "cancelled": True, "reason": "superseded"}

            if not (hasattr(response, "choices") and response.choices):
                return None

            response_message = response.choices[0].message
            tool_calls = getattr(response_message, "tool_calls", None)

            if not tool_calls or not isinstance(tool_calls, (list, tuple)):
                self.turn_finalizer.finalize_message(ctx, response_message)
                return None

            current_status_tool_calls = list(tool_calls)
            await _update_intermediate_status_if_active(current_status_tool_calls)

            tool_loop_res = await self.execute_tool_loop(
                ctx,
                active_tools=active_tools,
                agent_skills=list(agent_skills or []),
                expired_thread_skills=expired_thread_skills,
                thread_ttl_hours=thread_ttl_hours,
                initial_response_message=response_message,
                allow_503_immediate=allow_503_immediate,
                on_status_update=_update_intermediate_status_if_active,
                on_before_checkpoint=_settle_delay_task,
            )
            if (
                isinstance(tool_loop_res, dict)
                and tool_loop_res.get("cancelled")
                and tool_loop_res.get("reason") == "superseded"
            ):
                superseded_exit = True
            return tool_loop_res
        finally:
            # Plan 304: settle the in-flight intermediate post BEFORE any superseded cleanup
            # so the Slack ts is captured and the placeholder is updated, never stranded.
            await _settle_delay_task()
            if superseded_exit:
                await _cleanup_intermediate_on_superseded()

    async def execute_tool_loop(
        self,
        ctx: TurnContext,
        *,
        active_tools: list[dict[str, Any]],
        agent_skills: list[str],
        expired_thread_skills: list[str],
        thread_ttl_hours: float,
        initial_response_message: Any | None = None,
        allow_503_immediate: bool = False,
        on_status_update: Any = None,
        on_before_checkpoint: Any = None,
    ) -> dict[str, Any] | None:
        """Delegates Stage-4 and checkpoint-resumed tool execution loops to ToolLoopRunner."""
        return await self.tool_loop_runner.run(
            ctx,
            active_tools=active_tools,
            agent_skills=agent_skills,
            expired_thread_skills=expired_thread_skills,
            thread_ttl_hours=thread_ttl_hours,
            initial_response_message=initial_response_message,
            allow_503_immediate=allow_503_immediate,
            on_status_update=on_status_update,
            on_before_checkpoint=on_before_checkpoint,
        )
