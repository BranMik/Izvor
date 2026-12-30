"""
Turn Execution Pipeline for Izvor.

Coordinates turn processing across modular stages with an explicit TurnContext container:
  1. ValidationStageMixin: Directives, file inspection, tag validation
  2. ResolutionStageMixin: Agent config lookup, spend governance / circuit breaker
  3. ContextPrepStageMixin: History slicing, prompt formatting, word limits
  4. ExecutionStageMixin: LLM invocation with retries and tool loop
  5. PostRecordStageMixin: Dispatch, token accounting, and centralized error handling
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field, replace
from typing import Any

from agents import record_thread_tokens

__all__ = [
    "TurnContext",
    "TurnControlPlane",
    "TurnInput",
    "TurnOutput",
    "TurnPipeline",
    "apply_agent_model_fallback",
]
from core.models import ActionDirective, MediaAttachment, OrchestrationMode
from core.registry import active_thread_scope
from orchestration.protocols import (
    PipelineDeps,
)
from orchestration.stages import (
    ContextPrepStage,
    ExecutionStage,
    PostRecordStage,
    ResolutionStage,
    ValidationStage,
)
from orchestration.stages.execution import should_allow_immediate_503_retry
from orchestration.stages.turn_finalizer import strip_tool_bound_thinking_blocks
from orchestration.thread_state import thread_state_manager

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TurnInput:
    """Immutable input parameters capturing the trigger of a single agent turn."""

    channel_id: str
    thread_ts: str
    raw_text: str
    user_id: str | None = None
    bot_user_id: str | None = None
    icon_url: str | None = None
    is_bot_trigger: bool = False
    in_memory_history: tuple[dict[str, Any], ...] | None = None
    target_agent_override: str | None = None
    isolated_branch: bool = False
    defer_round_decrement: bool = False
    force_termination_override: bool = False
    my_generation: int = 0
    start_time: float = field(default_factory=time.time)


@dataclass
class TurnControlPlane:
    """Control plane consensus, nomination, and clarification state."""

    consensus_signaled: bool = False
    consensus_summary: str | None = None
    nomination: str | None = None
    nomination_rationale: str | None = None
    clarification_requested: bool = False
    clarification_question: str | None = None
    convergence_summary: str | None = None


@dataclass
class TurnOutput:
    """Execution output, token accounting, and dispatch artifacts for a turn."""

    final_text: str = ""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    persisted_prompt_tokens: int = 0
    persisted_completion_tokens: int = 0
    skills_used: list[str] = field(default_factory=list)
    generated_tags: list[str] = field(default_factory=list)
    slack_res: dict[str, Any] | None = None
    is_completed: bool = False
    halted: bool = False
    waiting_hitl: bool = False
    circuit_breaker_triggered: bool = False
    checkpoint_id: str | None = None
    revisor_warning: str | None = None
    is_deterministic_missing_skill: bool = False
    fallback_from_model: str | None = None


def apply_agent_model_fallback(ctx: TurnContext) -> None:
    """
    Resolves the agent's configured model against active .env API keys.
    If the required key is missing, overrides ctx.agent_cfg['model'] in-memory
    without mutating shared agent settings and records fallback_from_model on ctx.output.
    """
    from core.model_catalog import resolve_model_with_fallback

    if not isinstance(ctx.agent_cfg, dict):
        return
    configured = str(ctx.agent_cfg.get("model") or "").strip()
    if not configured:
        return

    resolution = resolve_model_with_fallback(configured)
    if resolution.fallback_used:
        logger.warning(
            f"[ROUTER] API key missing for '{configured}' (keys={list(resolution.missing_env_keys)}) "
            f"on agent '{ctx.agent_key}'. Falling back to '{resolution.model}' ({resolution.reason})."
        )
        ctx.agent_cfg = dict(ctx.agent_cfg)
        ctx.agent_cfg["model"] = resolution.model
        ctx.output.fallback_from_model = resolution.configured_model


class TurnContext:
    """Encapsulates all runtime state, directives, and metadata for a single agent turn execution."""

    input: TurnInput
    control: TurnControlPlane
    output: TurnOutput

    # Lifecycle state
    thread_key: tuple[str, str]
    start_time: float
    my_generation: int
    current_task: asyncio.Task[Any] | None

    # Directives & Skills
    actions: list[ActionDirective]
    modifiers: dict[str, Any]
    attachments: list[MediaAttachment]
    raw_text_cleaned: str
    history_limit: int | None
    excluded_agents: list[str]
    included_agents: list[str]
    thread_files: list[dict[str, Any]]
    is_file_req: bool
    is_pure_skill_task: bool
    target_filename: str | None
    required_skills: list[str]
    missing_required_skills: list[str]

    # Resolved routing
    agent_key: str
    prompt: str
    was_explicit_target: bool
    agent_cfg: dict[str, Any]
    remaining: list[str]
    branch_remaining: list[str] | None  # pre-scatter snapshot for isolated scatter branches (DA-204)
    is_custom_flow: bool
    is_open_debate: bool
    force_termination: bool
    eligible_remaining_agents: list[str]
    next_designated_agent: str | None
    target_agent_override: str | None
    has_sibling_pauses: bool  # DA1-08: another scatter-gather branch is still paused on a checkpoint
    resumed_from_stop: bool  # Plan 293: turn resumed from a persisted /stop snapshot via /continue or /resume

    # LLM & Conversation Context
    effective_history: list[dict[str, Any]]
    full_history: list[dict[str, Any]]
    system_prompt: str
    file_context: dict[str, Any] | None
    thread_language: str
    messages: list[dict[str, Any]]
    turn_token_mapping: dict[str, str]
    turn_masked_text_cache: dict[str, tuple[str, dict[str, str]]]
    intermediate_msg_ts: str | None

    # Observability & Evidence
    episodic_summary: str | None
    shared_round_evidence: str | None
    shared_evidence_source_agents: list[str]
    authorized_skills: list[str]
    token_recorder: Any
    session_id: str
    session: Any

    def __init__(
        self,
        channel_id: str | None = None,
        thread_ts: str | None = None,
        raw_text: str = "",
        user_id: str | None = None,
        bot_user_id: str | None = None,
        icon_url: str | None = None,
        is_bot_trigger: bool = False,
        in_memory_history: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
        target_agent_override: str | None = None,
        isolated_branch: bool = False,
        defer_round_decrement: bool = False,
        force_termination_override: bool = False,
        my_generation: int = 0,
        start_time: float | None = None,
        input: TurnInput | None = None,
        control: TurnControlPlane | None = None,
        output: TurnOutput | None = None,
        **kwargs: Any,
    ):
        if input is not None:
            self.input = input
        else:
            if channel_id is None or thread_ts is None:
                raise ValueError("TurnContext requires channel_id and thread_ts or TurnInput.")
            hist_tuple = tuple(in_memory_history) if in_memory_history is not None else None
            self.input = TurnInput(
                channel_id=channel_id,
                thread_ts=thread_ts,
                raw_text=raw_text,
                user_id=user_id,
                bot_user_id=bot_user_id,
                icon_url=icon_url,
                is_bot_trigger=is_bot_trigger,
                in_memory_history=hist_tuple,
                target_agent_override=target_agent_override,
                isolated_branch=isolated_branch,
                defer_round_decrement=defer_round_decrement,
                force_termination_override=force_termination_override,
                my_generation=my_generation,
                start_time=start_time or time.time(),
            )

        self.control = control or TurnControlPlane(
            consensus_signaled=kwargs.get("consensus_signaled", False) or kwargs.get("control_plane_consensus_signaled", False),
            consensus_summary=kwargs.get("consensus_summary") or kwargs.get("control_plane_consensus_summary"),
            nomination=kwargs.get("nomination") or kwargs.get("control_plane_nomination"),
            nomination_rationale=kwargs.get("nomination_rationale") or kwargs.get("control_plane_rationale"),
            clarification_requested=kwargs.get("clarification_requested", False) or kwargs.get("control_plane_clarification_requested", False),
            clarification_question=kwargs.get("clarification_question") or kwargs.get("control_plane_clarification_question"),
            convergence_summary=kwargs.get("convergence_summary"),
        )
        self.output = output or TurnOutput(
            final_text=kwargs.get("final_text", ""),
            total_prompt_tokens=kwargs.get("total_prompt_tokens", 0),
            total_completion_tokens=kwargs.get("total_completion_tokens", 0),
            skills_used=list(kwargs.get("skills_used", [])),
            generated_tags=list(kwargs.get("generated_tags", [])),
            slack_res=kwargs.get("slack_res"),
            is_completed=kwargs.get("is_completed", False),
            halted=kwargs.get("halted", False),
            waiting_hitl=kwargs.get("waiting_hitl", False),
            checkpoint_id=kwargs.get("checkpoint_id"),
            revisor_warning=kwargs.get("revisor_warning"),
            fallback_from_model=kwargs.get("fallback_from_model"),
        )

        # Lifecycle state
        self.thread_key = (self.input.channel_id, self.input.thread_ts)
        self.start_time = self.input.start_time
        self.my_generation = self.input.my_generation
        self.current_task: asyncio.Task[Any] | None = kwargs.get("current_task")

        # Directives & Skills
        self.actions: list[ActionDirective] = list(kwargs.get("actions", []))
        self.modifiers: dict[str, Any] = dict(kwargs.get("modifiers", {}))
        self.attachments: list[MediaAttachment] = list(kwargs.get("attachments", []))
        self.raw_text_cleaned: str = kwargs.get("raw_text_cleaned", self.input.raw_text)
        self.history_limit: int | None = kwargs.get("history_limit")
        self.excluded_agents: list[str] = list(kwargs.get("excluded_agents", []))
        self.included_agents: list[str] = list(kwargs.get("included_agents", []))
        self.thread_files: list[dict[str, Any]] = list(kwargs.get("thread_files", []))
        self.is_file_req: bool = bool(kwargs.get("is_file_req", False))
        self.is_pure_skill_task: bool = bool(kwargs.get("is_pure_skill_task", False))
        self.target_filename: str | None = kwargs.get("target_filename")
        self.required_skills: list[str] = list(kwargs.get("required_skills", []))
        self.missing_required_skills: list[str] = list(kwargs.get("missing_required_skills", []))

        # Resolved routing
        self.agent_key: str = kwargs.get("agent_key", "")
        self.prompt: str = kwargs.get("prompt", "")
        self.was_explicit_target: bool = kwargs.get("was_explicit_target", False)
        self.agent_cfg: dict[str, Any] = dict(kwargs.get("agent_cfg") or {})
        self.remaining: list[str] = list(kwargs.get("remaining", []))
        self.branch_remaining: list[str] | None = (
            list(kwargs["branch_remaining"]) if kwargs.get("branch_remaining") is not None else None
        )
        self.is_custom_flow: bool = kwargs.get("is_custom_flow", False)
        self.is_open_debate: bool = kwargs.get("is_open_debate", False)
        self.force_termination: bool = bool(
            kwargs.get("force_termination", False) or self.input.force_termination_override
        )
        self.eligible_remaining_agents: list[str] = list(kwargs.get("eligible_remaining_agents", []))
        self.next_designated_agent: str | None = kwargs.get("next_designated_agent")
        self.target_agent_override: str | None = kwargs.get("target_agent_override", self.input.target_agent_override)
        self.has_sibling_pauses: bool = bool(kwargs.get("has_sibling_pauses", False))
        self.resumed_from_stop: bool = bool(kwargs.get("resumed_from_stop", False))

        # LLM & Conversation Context
        self.effective_history: list[dict[str, Any]] = list(kwargs.get("effective_history", []))
        self.full_history: list[dict[str, Any]] = list(kwargs.get("full_history", []))
        self.system_prompt: str = kwargs.get("system_prompt", "")
        self.file_context: dict[str, Any] | None = kwargs.get("file_context")
        self.thread_language: str = kwargs.get("thread_language", "English")
        self.messages: list[dict[str, Any]] = list(kwargs.get("messages", []))
        self.turn_token_mapping: dict[str, str] = dict(kwargs.get("turn_token_mapping", {}))
        self.turn_masked_text_cache: dict[str, tuple[str, dict[str, str]]] = dict(
            kwargs.get("turn_masked_text_cache", {})
        )
        self.intermediate_msg_ts: str | None = kwargs.get("intermediate_msg_ts")

        # Explicitly declared typed fields previously monkeypatched (C13)
        self.icon_url: str | None = kwargs.get("icon_url", self.input.icon_url)
        self.episodic_summary: str | None = kwargs.get("episodic_summary")
        self.shared_round_evidence: str | None = kwargs.get("shared_round_evidence", "")
        self.shared_evidence_source_agents: list[str] = list(kwargs.get("shared_evidence_source_agents", []))
        self.authorized_skills: list[str] = list(kwargs.get("authorized_skills", []))
        self.token_recorder: Any = kwargs.get("token_recorder")

        # Session
        self.session_id: str = kwargs.get("session_id", f"{self.input.channel_id}:{self.input.thread_ts}")
        self.session: Any = kwargs.get("session")
        if self.session is None:
            from core.domain import SessionContext

            in_mem = list(self.input.in_memory_history) if self.input.in_memory_history else None
            self.session = SessionContext.from_thread(self.input.channel_id, self.input.thread_ts, in_mem)

    def is_superseded(self) -> bool:
        """Determines if this turn was superseded by a newer query or task cancellation."""
        return thread_state_manager.get_generation(self.input.channel_id, self.input.thread_ts) != self.my_generation or bool(
            self.current_task and self.current_task.cancelled()
        )

    def add_usage(self, resp: Any) -> None:
        """Accumulates prompt and completion token counts and records per-call usage delta."""
        if not resp:
            return
        usage = getattr(resp, "usage", None)
        if not usage:
            return
        if isinstance(usage, dict):
            prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
            completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        else:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)

        self.output.total_prompt_tokens += prompt_tokens
        self.output.total_completion_tokens += completion_tokens

        if prompt_tokens > 0 or completion_tokens > 0:
            resp_model = getattr(resp, "model", None)
            configured_model = self.agent_cfg.get("model", "") if self.agent_cfg else ""
            model_name = configured_model or resp_model or "unknown"
            recorder = getattr(self, "token_recorder", None) or record_thread_tokens
            if recorder:
                try:
                    recorder(
                        channel_id=self.input.channel_id,
                        thread_ts=self.input.thread_ts,
                        model_name=model_name,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                    )
                    self.output.persisted_prompt_tokens += prompt_tokens
                    self.output.persisted_completion_tokens += completion_tokens
                except Exception as ex:  # noqa: BLE001
                    # DA-301: escalate and count the real cost in the fail-closed in-memory
                    # fallback so budget enforcement still sees this billed usage.
                    logger.warning(f"[TURN CONTEXT] Failed to record usage delta; counting in fallback: {ex}")
                    try:
                        from pipeline.spend_governance import spend_governance
                        from services.audit_logger import log_audit_event

                        spend_governance.record_fallback_usage(
                            self.session_id,
                            cost_usd=spend_governance.estimate_cost_usd(model_name, prompt_tokens, completion_tokens),
                        )
                        log_audit_event(
                            event_type="SPEND_LEDGER_WRITE_FAILED",
                            actor={"type": "system", "id": "turn_context"},
                            action="record_usage_delta",
                            target=self.session_id,
                            details={
                                "model": model_name,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": completion_tokens,
                                "error": str(ex)[:200],
                            },
                            severity="WARNING",
                            status="DEGRADED",
                        )
                    except Exception as fb_err:  # noqa: BLE001
                        logger.debug(f"[TURN CONTEXT] Fallback usage accounting failed: {fb_err}")


class TurnPipeline:
    """
    Orchestrates turn processing across modular stages:
      1. Validation & Directive Parsing
      2. Agent Resolution & Spend Governance
      3. History Slicing & Prompt Construction
      4. LLM Completion & Tool Invocation Loop
      5. Nomination Enforcement, Slack Dispatch & Error Handling
    """

    def __init__(
        self,
        deps: PipelineDeps | None = None,
        **overrides: Any,
    ):
        from orchestration.protocols import resolve_pipeline_deps

        self.deps = resolve_pipeline_deps(deps, **overrides)

        # Initialize the composed stage instances
        self.validation_stage = ValidationStage(self.deps)
        self.resolution_stage = ResolutionStage(self.deps)
        self.context_prep_stage = ContextPrepStage(self.deps)
        self.execution_stage = ExecutionStage(self.deps)
        self.post_record_stage = PostRecordStage(self.deps)

    def _propagate_deps(self) -> None:
        for stage_attr in (
            "validation_stage",
            "resolution_stage",
            "context_prep_stage",
            "execution_stage",
            "post_record_stage",
        ):
            stage = getattr(self, stage_attr, None)
            if stage is not None:
                stage.deps = self.deps

    @property
    def post_system_message_fn(self) -> Any:
        return getattr(self.deps, "post_system_message_fn", None)

    @post_system_message_fn.setter
    def post_system_message_fn(self, value: Any) -> None:
        import dataclasses

        self.deps = dataclasses.replace(self.deps, post_system_message_fn=value)
        self._propagate_deps()

    @property
    def slack_poster(self) -> Any:
        return getattr(self.deps, "slack_poster", None)

    @slack_poster.setter
    def slack_poster(self, value: Any) -> None:
        import dataclasses
        from orchestration.protocols import create_default_workspace_adapter

        ws = create_default_workspace_adapter(
            post_agent_fn=value,
            update_msg_fn=getattr(self.deps, "update_message_fn", None),
            post_system_fn=getattr(self.deps, "post_system_message_fn", None),
        )
        self.deps = dataclasses.replace(self.deps, slack_poster=value, workspace_adapter=ws)
        self._propagate_deps()

    @property
    def workspace_adapter(self) -> Any:
        return getattr(self.deps, "workspace_adapter", None)

    @workspace_adapter.setter
    def workspace_adapter(self, value: Any) -> None:
        import dataclasses

        self.deps = dataclasses.replace(self.deps, workspace_adapter=value)
        self._propagate_deps()

    async def _sleep(self, seconds: float) -> None:
        """Asynchronous sleep respecting injected sleep_fn."""
        if seconds > 0:
            sleep_func = self.deps.sleep_fn or asyncio.sleep
            await sleep_func(seconds)

    async def run(self, ctx: TurnContext) -> dict[str, Any]:
        """Runs the entire turn execution lifecycle."""
        with active_thread_scope(ctx.input.channel_id, ctx.input.thread_ts):
            return await self._run_in_scope(ctx)

    async def _run_in_scope(self, ctx: TurnContext) -> dict[str, Any]:
        from services.web_tools import reset_turn_web_budget

        reset_turn_web_budget()

        ctx.token_recorder = getattr(self.deps, "token_recorder", None) or record_thread_tokens

        logger.info(f"\n[{ctx.start_time}] >>> START process_and_respond for thread_ts: {ctx.input.thread_ts} <<<")

        if not ctx.input.is_bot_trigger:
            thread_state_manager.increment_generation(ctx.input.channel_id, ctx.input.thread_ts)

        ctx.my_generation = thread_state_manager.get_generation(ctx.input.channel_id, ctx.input.thread_ts)
        ctx.current_task = asyncio.current_task()
        if ctx.current_task and not ctx.input.isolated_branch:
            thread_state_manager.set_active_task(ctx.input.channel_id, ctx.input.thread_ts, ctx.current_task)

        try:
            from services.telemetry import record_turn_trace

            # Stage 1: Validate input, parse directives & resolve candidate agents
            t0 = time.time()
            halt = await self.validation_stage.stage_validate_and_parse(ctx)
            if not (isinstance(halt, dict) and halt.get("action") == "forget_thread"):
                record_turn_trace(
                    session_id=getattr(ctx, "session_id", f"{ctx.input.channel_id}:{ctx.input.thread_ts}"),
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    agent_key=ctx.agent_key or "unknown",
                    stage_name="validation",
                    duration_ms=(time.time() - t0) * 1000.0,
                    status="HALTED" if halt else "SUCCESS",
                )
            if halt:
                return halt

            # Plan 293: track the in-flight speaker so a user /stop captures it first in the
            # resumable stop_snapshot (pop_in_flight_agents runs before cancel_active_task).
            if ctx.agent_key:
                thread_state_manager.mark_agent_in_flight(ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key)

            # DA1-10 (DEEP-214): a bot-triggered retry of an agent that still has an unexpired
            # ACTIVE checkpoint (e.g. after a 429/503 released claim) resumes directly from the
            # post-tool checkpoint instead of re-running the turn from scratch or re-triggering HITL.
            if ctx.input.is_bot_trigger and not ctx.input.isolated_branch and ctx.agent_key:
                from services.turn_checkpoint_store import turn_checkpoint_store

                retry_chk = turn_checkpoint_store.get_latest_checkpoint_for_thread(
                    ctx.input.channel_id,
                    ctx.input.thread_ts,
                    agent_key=ctx.agent_key,
                    status="ACTIVE",
                )
                if (
                    retry_chk is not None
                    and retry_chk.my_generation == ctx.my_generation
                    and retry_chk.messages
                ):
                    logger.info(
                        f"[ROUTER] Bot-triggered retry for {ctx.agent_key} on {ctx.thread_key} routes through "
                        f"ACTIVE checkpoint {retry_chk.checkpoint_id} instead of a fresh turn."
                    )
                    return await self.resume_from_checkpoint(
                        checkpoint=retry_chk,
                        tool_result=None,
                        user_id=retry_chk.initiator_user_id or ctx.input.user_id,
                    )

            # Stage 2: Resolve agent config & spend governance (circuit breaker)
            t0 = time.time()
            halt = await self.resolution_stage.stage_resolve_agent_and_governance(ctx)
            record_turn_trace(
                session_id=getattr(ctx, "session_id", f"{ctx.input.channel_id}:{ctx.input.thread_ts}"),
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
                agent_key=ctx.agent_key or "unknown",
                stage_name="resolution",
                duration_ms=(time.time() - t0) * 1000.0,
                status="HALTED" if halt else "SUCCESS",
            )
            if halt:
                return halt

            # Stage 3: Prepare conversation context, history slicing & prompt assembly
            t0 = time.time()
            halt = await self.context_prep_stage.stage_prepare_context(ctx)
            record_turn_trace(
                session_id=getattr(ctx, "session_id", f"{ctx.input.channel_id}:{ctx.input.thread_ts}"),
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
                agent_key=ctx.agent_key or "unknown",
                stage_name="context_prep",
                duration_ms=(time.time() - t0) * 1000.0,
                status="HALTED" if halt else "SUCCESS",
            )
            if halt:
                return halt

            # Stage 4: Execute LLM turn and handle any tool calls
            t0 = time.time()
            halt = await self.execution_stage.stage_execute_llm(ctx)
            record_turn_trace(
                session_id=getattr(ctx, "session_id", f"{ctx.input.channel_id}:{ctx.input.thread_ts}"),
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
                agent_key=ctx.agent_key or "unknown",
                stage_name="execution",
                duration_ms=(time.time() - t0) * 1000.0,
                prompt_tokens=ctx.output.total_prompt_tokens,
                completion_tokens=ctx.output.total_completion_tokens,
                tools_called=ctx.output.skills_used,
                status="HALTED" if halt else "SUCCESS",
            )
            if halt:
                return halt

            # Stage 5: Format response, enforce nominations, post to Slack, and audit
            t0 = time.time()
            slack_res = await self.post_record_stage.stage_post_and_record(ctx)
            # Plan 293: a turn that posted cleanly is no longer in flight; an isolated scatter
            # branch that completed is excluded from any later /stop snapshot re-queue.
            if (
                isinstance(slack_res, dict)
                and not slack_res.get("cancelled")
                and not slack_res.get("halted")
                and not slack_res.get("waiting_hitl")
            ):
                thread_state_manager.clear_agent_in_flight(ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key)
                if ctx.input.isolated_branch:
                    thread_state_manager.mark_scatter_agent_completed(
                        ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
                    )
            record_turn_trace(
                session_id=getattr(ctx, "session_id", f"{ctx.input.channel_id}:{ctx.input.thread_ts}"),
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
                agent_key=ctx.agent_key or "unknown",
                stage_name="post_record",
                duration_ms=(time.time() - t0) * 1000.0,
                prompt_tokens=ctx.output.total_prompt_tokens,
                completion_tokens=ctx.output.total_completion_tokens,
                tools_called=ctx.output.skills_used,
                status="SUCCESS" if isinstance(slack_res, dict) and slack_res.get("ok", True) else "FAILED",
            )

            # --- Phase 2: CASCADING HALLUCINATION PREVENTION (TKT-820) ---
            # Run the InternalRevisor barrier BEFORE clearing ephemeral round state so the
            # revisor still sees file_context and the thread evidence store on terminating turns.
            try:
                await self._execute_revisor_barrier(ctx, slack_res)
            finally:
                self.post_record_stage.finalize_completed_round(ctx)

            return slack_res

        except asyncio.CancelledError:
            logger.info(
                f"[ROUTER] Task cancelled for thread {ctx.thread_key} (agent {ctx.agent_key}, gen {ctx.my_generation}). Aborting cleanly."
            )
            if ctx.intermediate_msg_ts:
                from core.task_utils import safe_create_task

                stopped = thread_state_manager.is_stopped(ctx.input.channel_id, ctx.input.thread_ts)
                cancel_text = "_⏹️ Stopped._" if stopped else "_⏹️ Superseded by a newer message._"

                async def _cleanup_intermediate(ch_id: str, msg_ts: str, txt: str) -> None:
                    try:
                        await self.post_record_stage.workspace_adapter.update_agent_turn(
                            channel_id=ch_id,
                            message_ts=msg_ts,
                            text=txt,
                        )
                    except Exception as cleanup_err:  # noqa: BLE001
                        logger.debug(f"[ROUTER] Failed cleaning intermediate message on cancellation: {cleanup_err}")

                safe_create_task(
                    _cleanup_intermediate(ctx.input.channel_id, ctx.intermediate_msg_ts, cancel_text),
                    name=f"cleanup_intermediate:{ctx.input.channel_id}:{ctx.input.thread_ts}",
                )
            raise
        except Exception as e:  # noqa: BLE001 - Pipeline error boundary catches unexpected stage errors and delegates to handle_error
            return await self.post_record_stage.handle_error(ctx, e)
        finally:
            # Plan 293: defensive in-flight cleanup on every exit path (on /stop the agent was
            # already captured by pop_in_flight_agents before cancel_active_task, so this is a no-op).
            thread_state_manager.clear_agent_in_flight(ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key)
            if (
                ctx.current_task
                and thread_state_manager.get_active_task(ctx.input.channel_id, ctx.input.thread_ts) == ctx.current_task
                and (ctx.input.in_memory_history is None or ctx.output.is_completed)
            ):
                thread_state_manager.clear_active_task(ctx.input.channel_id, ctx.input.thread_ts, ctx.current_task)

    async def resume_from_checkpoint(
        self,
        checkpoint: Any,
        tool_result: Any | None = None,
        user_id: str | None = None,
        claim_held: bool = False,
        tool_result_already_screened: bool = False,
    ) -> dict[str, Any]:
        """
        Resumes an in-flight agent turn from a durable TurnCheckpoint (TKT-810 / TKT-1201).
        Atomically claims the checkpoint, resets per-turn web budget, restores TurnContext
        (language, prompt, nomination state), injects the tool result, and delegates
        execution to ExecutionStage.execute_tool_loop() before Stage 5 post & record.

        When `claim_held` is True the caller (HITL approval flow, DA-201) already claimed the
        checkpoint via claim_for_resume; the stop/generation re-checks below still run so a
        concurrent interrupt after tool execution is detected and can be compensated.

        When `tool_result_already_screened` is True, the caller (HITL approval flow, DA1-04)
        has already run guardrail screening on the tool result; skip duplicate semantic
        embedding calls and duplicate INDIRECT_INJECTION_DETECTED audits.
        """
        from services.turn_checkpoint_store import turn_checkpoint_store
        from services.web_tools import reset_turn_web_budget

        if isinstance(checkpoint, str):
            chk = turn_checkpoint_store.get_checkpoint(checkpoint)
            if not chk:
                raise ValueError(f"TurnCheckpoint '{checkpoint}' not found.")
        else:
            chk = checkpoint

        if not claim_held and not turn_checkpoint_store.claim_for_resume(chk.checkpoint_id):
            logger.warning(
                f"[CHECKPOINT] Checkpoint '{chk.checkpoint_id}' already claimed or expired; skipping duplicate resume."
            )
            return {"ok": False, "halted": True, "reason": "checkpoint_already_claimed"}

        if thread_state_manager.is_stopped(chk.channel_id, chk.thread_ts):
            logger.info(
                f"[CHECKPOINT] Thread {chk.channel_id}:{chk.thread_ts} was stopped; abandoning checkpoint '{chk.checkpoint_id}'."
            )
            turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
            await self._mark_intermediate_msg_cancelled(chk, "_⏹️ Request cancelled (thread stopped)._")
            return {"ok": False, "cancelled": True, "reason": "stopped"}

        current_gen = thread_state_manager.get_generation(chk.channel_id, chk.thread_ts)
        chk_gen = getattr(chk, "my_generation", None)
        if chk_gen is not None and chk_gen != current_gen:
            logger.info(
                f"[CHECKPOINT] Checkpoint '{chk.checkpoint_id}' generation ({chk_gen}) "
                f"is superseded by thread generation ({current_gen}). Aborting resume."
            )
            turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
            await self._mark_intermediate_msg_cancelled(chk, "_⏹️ Superseded by a newer message._")
            return {"ok": False, "cancelled": True, "reason": "superseded"}

        # DA-209: re-run the same budget gate as resolution stage before resuming; if still
        # tripped, release the claim (checkpoint stays ACTIVE = paused) and halt without posting.
        from agents.usage_agent import calculate_thread_costs
        from config_store.app_settings import (
            get_circuit_breaker_threshold,
            get_daily_budget_usd,
            is_circuit_breaker_enabled,
        )
        from pipeline.spend_governance import spend_governance
        from services.audit_logger import log_audit_event_async

        _session_id = chk.session_id or f"{chk.channel_id}:{chk.thread_ts}"
        _cost_info = calculate_thread_costs(chk.channel_id, chk.thread_ts)
        _tripped, _cur_cost, _thr = spend_governance.is_budget_exceeded(
            session_id=_session_id,
            threshold_usd=get_circuit_breaker_threshold(),
            enabled=is_circuit_breaker_enabled(),
            current_cost_usd=_cost_info.get("grand_total_cost_usd", 0.0),
            daily_budget_usd=get_daily_budget_usd(),
        )
        if _tripped:
            logger.warning(
                f"[CHECKPOINT] Resume of '{chk.checkpoint_id}' re-paused: budget still exceeded "
                f"(${_cur_cost:.5f} >= ${_thr:.5f}). Releasing claim; nothing posted."
            )
            turn_checkpoint_store.release_claim(chk.checkpoint_id)
            await log_audit_event_async(
                event_type="CIRCUIT_BREAKER_TRIGGERED",
                actor={"type": "system", "id": "spend_governance"},
                action="resume_repaused_budget_exceeded",
                target=f"{chk.channel_id}:{chk.thread_ts}",
                details={
                    "checkpoint_id": chk.checkpoint_id,
                    "current_cost_usd": _cur_cost,
                    "threshold_usd": _thr,
                },
                severity="CRITICAL",
                status="SUCCESS",
            )
            return {"ok": False, "halted": True, "reason": "budget_exceeded", "circuit_breaker_triggered": True}

        reset_turn_web_budget()

        with active_thread_scope(chk.channel_id, chk.thread_ts):
            # DA1-11 (DEEP-217): mark the claim live and heartbeat claimed_at for the whole
            # resume so periodic recover_stale_resuming never reclaims an in-flight resume.
            with turn_checkpoint_store.live_claim_scope(chk.checkpoint_id):
                heartbeat_task = asyncio.create_task(
                    self._run_claim_heartbeat(chk.checkpoint_id), name=f"claim-heartbeat:{chk.checkpoint_id}"
                )
                try:
                    return await self._resume_in_scope(
                        chk,
                        tool_result=tool_result,
                        user_id=user_id,
                        tool_result_already_screened=tool_result_already_screened,
                    )
                finally:
                    heartbeat_task.cancel()
                    try:
                        await heartbeat_task
                    except asyncio.CancelledError:
                        pass
                    except Exception as hb_err:  # noqa: BLE001
                        logger.debug(f"[CHECKPOINT] Claim heartbeat ended with error: {hb_err}")

    async def _resume_in_scope(
        self,
        chk: Any,
        *,
        tool_result: Any | None = None,
        tool_result_already_screened: bool = False,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        from core.config import AGENTS_CONFIG, is_slack_admin
        from config_store.agent_settings import get_arbitrator_agent, get_challenger_agent, settings_manager
        from config_store.app_settings import app_settings_manager
        from orchestration.nomination import get_initial_agents
        from pipeline.orchestrator.sandwich import SandwichOrchestrator
        from services.thread_skills_store import thread_skills_manager
        from services.turn_checkpoint_store import turn_checkpoint_store

        ctx: Any = None
        try:
            # DA1-07 (DEEP-311): the checkpoint's initiator principal wins over the clicker's
            # user_id so resumed turns never escalate to the admin who approved/resumed.
            effective_user_id = getattr(chk, "initiator_user_id", None) or user_id
            ctx = TurnContext(
                channel_id=chk.channel_id,
                thread_ts=chk.thread_ts,
                raw_text="",
                user_id=effective_user_id,
                is_bot_trigger=True,
                in_memory_history=list(chk.accumulated_history or []),
                # DEEP-224 (T-2.3, schema v18): scatter branches resume as isolated branches
                # so PostRecordStage never appends nomination tags to scatter specialists.
                isolated_branch=bool(getattr(chk, "isolated_branch", False)),
            )
            # R-1 (DEEP-224 follow-up): a resumed final Gather (end_chain) turn of a
            # SCATTER_GATHER workflow must defer the round decrement — the scatter-gather
            # driver owns the single-authority decrement — otherwise PostRecordStage resets
            # remaining_agents = round_seq prematurely and Round N+1's opener is scattered
            # concurrently with the specialists. Plan 299 (T-2.1): the defer is applied BELOW,
            # after ctx.remaining/active_rounds are read, and only when further turns remain.
            _resume_wf_snap = thread_state_manager.get_workflow_snapshot(chk.channel_id, chk.thread_ts)
            _resume_mode = _resume_wf_snap.get("mode") if _resume_wf_snap else settings_manager.get_orchestration_mode()
            _resume_sandwich = (
                _resume_wf_snap.get("sandwich_config") if _resume_wf_snap else settings_manager.get_sandwich_config()
            )
            _resume_end_chain = (_resume_sandwich or {}).get("end_chain", [])
            ctx.my_generation = thread_state_manager.get_generation(ctx.input.channel_id, ctx.input.thread_ts)
            ctx.current_task = asyncio.current_task()
            ctx.session_id = chk.session_id
            ctx.agent_key = chk.agent_key
            # Plan 293: mirror in-flight tracking for checkpoint resumes so a /stop during a
            # resumed HITL/circuit-breaker turn still captures the speaker first.
            thread_state_manager.mark_agent_in_flight(chk.channel_id, chk.thread_ts, chk.agent_key)
            ctx.messages = list(chk.messages or [])
            ctx.turn_token_mapping = dict(chk.token_mapping or {})
            ctx.output.skills_used = list(chk.skills_used or [])
            # DEEP-316 (DA1-07): restore BOTH total and persisted token counters from the
            # checkpoint so mid-turn budget checks never double-count pre-pause spend.
            ctx.output.total_prompt_tokens = chk.prompt_tokens
            ctx.output.total_completion_tokens = chk.completion_tokens
            ctx.output.persisted_prompt_tokens = chk.prompt_tokens
            ctx.output.persisted_completion_tokens = chk.completion_tokens
            # DA1-13 (DEEP-221): restore the intermediate status message ts only for HITL pauses —
            # a circuit_breaker pause must never overwrite the mid-turn "Continue Sequence" card.
            ctx.intermediate_msg_ts = (
                getattr(chk, "intermediate_msg_ts", None) if chk.pause_reason == "hitl" else None
            )
            ctx.output.checkpoint_id = chk.checkpoint_id
            ctx.token_recorder = getattr(self.deps, "token_recorder", None) or record_thread_tokens
            ctx.thread_language = thread_state_manager.get_language(chk.channel_id, chk.thread_ts) or "English"
            ctx.prompt = (
                getattr(chk, "prompt", "")
                or thread_state_manager.get_active_prompt(chk.channel_id, chk.thread_ts)
                or thread_state_manager.get_initial_prompt(chk.channel_id, chk.thread_ts)
                or ""
            )

            ctx.remaining = thread_state_manager.get_remaining_agents(
                ctx.input.channel_id,
                ctx.input.thread_ts,
                default=get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts),
            )
            ctx.is_custom_flow = thread_state_manager.is_custom_flow(ctx.input.channel_id, ctx.input.thread_ts)
            ctx.is_open_debate = thread_state_manager.is_open_debate(ctx.input.channel_id, ctx.input.thread_ts)
            ctx.full_history = list(chk.accumulated_history or [])

            active_rounds = thread_state_manager.get_rounds(ctx.input.channel_id, ctx.input.thread_ts)
            # Plan 299 (T-2.1): defer the round decrement ONLY when the resumed Gather turn
            # is not the final turn of the final round — otherwise PostRecordStage skips
            # clear_rounds()/clear_round_execution_state() forever, leaving status='active'
            # with rounds=1 and ephemeral round state permanently uncleaned.
            if (
                _resume_mode in (OrchestrationMode.SCATTER_GATHER, "scatter_gather")
                and chk.agent_key in _resume_end_chain
                and (bool(ctx.remaining) or active_rounds > 1)
            ):
                ctx.input = replace(ctx.input, defer_round_decrement=True)
            pending_retries = thread_state_manager.get_retry_queue(ctx.input.channel_id, ctx.input.thread_ts)
            ctx.force_termination = bool(
                (
                    (ctx.is_custom_flow and not ctx.remaining)
                    or (not ctx.remaining and not pending_retries)
                )
                and active_rounds <= 1
                or thread_state_manager.is_stopped(ctx.input.channel_id, ctx.input.thread_ts)
            )
            wf_snap = thread_state_manager.get_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
            mode = (wf_snap.get("mode") if wf_snap else None) or settings_manager.get_orchestration_mode()
            ctx.next_designated_agent = None
            ctx.eligible_remaining_agents = list(ctx.remaining)
            if not ctx.force_termination and ctx.remaining:
                standby_set = {k for k in (get_challenger_agent(), get_arbitrator_agent()) if k}
                sandwich_cfg = (wf_snap.get("sandwich_config") if wf_snap else settings_manager.get_sandwich_config()) or {}
                fixed_cfg = (wf_snap.get("fixed_config") if wf_snap else settings_manager.get_fixed_config()) or {}
                orchestrator = SandwichOrchestrator(
                    mode=mode,
                    start_chain=sandwich_cfg.get("start_chain", []),
                    end_chain=sandwich_cfg.get("end_chain", []),
                    fixed_chain=fixed_cfg.get("chain", []),
                    agents_map=settings_manager.agents_config or AGENTS_CONFIG,
                    standby_agents=standby_set,
                )
                skill_priority_tiers = thread_state_manager.get_skill_priority_tiers(
                    ctx.input.channel_id, ctx.input.thread_ts
                )
                ctx.next_designated_agent, ctx.eligible_remaining_agents = orchestrator.get_phase_info(
                    ctx.remaining,
                    is_custom_flow=ctx.is_custom_flow,
                    is_open_debate=ctx.is_open_debate,
                    current_speaker=ctx.agent_key,
                    skill_priority_tiers=skill_priority_tiers,
                )
            elif not ctx.force_termination and not ctx.remaining and active_rounds > 1:
                round_seq = thread_state_manager.get_round_sequence(
                    ctx.input.channel_id, ctx.input.thread_ts
                ) or get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)
                if round_seq:
                    ctx.next_designated_agent = round_seq[0]
                    ctx.eligible_remaining_agents = [round_seq[0]]

            from core.config import SYSTEM_AGENTS_CONFIG

            settings_manager.sync_output_constraints_if_changed()
            agents_map = settings_manager.agents_config or AGENTS_CONFIG
            sys_agents_map = settings_manager.system_agents_config or SYSTEM_AGENTS_CONFIG
            raw_agent_cfg = agents_map.get(ctx.agent_key) or sys_agents_map.get(ctx.agent_key) or {}
            ctx.agent_cfg = dict(raw_agent_cfg)
            apply_agent_model_fallback(ctx)

            skill_registry = self.execution_stage.skill_registry
            base_skills = list(ctx.agent_cfg.get("skills") or settings_manager.get_agent_skills(ctx.agent_key) or [])
            global_skills = list(skill_registry.get_global_skills() or [])
            active_thread_skills = thread_skills_manager.get_active_skills(ctx.input.channel_id, ctx.input.thread_ts)
            active_agent_skills = thread_skills_manager.get_active_agent_skills(
                ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
            )
            all_candidate_skills = list(
                dict.fromkeys(base_skills + global_skills + active_thread_skills + active_agent_skills)
            )
            is_caller_admin = is_slack_admin(getattr(ctx.input, "user_id", None))
            thread_granted = set(active_thread_skills) | set(active_agent_skills)
            filtered = skill_registry.filter_skills_for_caller(
                all_candidate_skills,
                is_admin=is_caller_admin,
                thread_granted_skills=thread_granted,
            )
            ctx.authorized_skills = filtered if isinstance(filtered, list) else all_candidate_skills

            # DEEP-325 (T-3.6): filter the checkpoint's persisted active_tools against the live
            # authorized skill set so revoked/expired thread-skill tools are not re-advertised
            # to the LLM on resume. get_permitted_tools_for_principal already includes global
            # control-plane tools; load_skill stays available whenever the agent has skills.
            from core.domain import ToolPrincipal
            from skills.policy import get_permitted_tools_for_principal

            permitted_names = get_permitted_tools_for_principal(
                ToolPrincipal(kind="agent", id=ctx.agent_key),
                ctx.authorized_skills,
                skill_registry=skill_registry,
            )
            if ctx.authorized_skills:
                permitted_names = set(permitted_names) | {"load_skill"}
            # Plan 299 (T-3.3): get_permitted_tools_for_principal only collects CACHED MCP
            # tool names, so a cold discovery cache (post-restart / skill_registry.reload)
            # would strip legitimately authorized mcp__<server>__<tool> schemas on resume.
            # Retain any tool whose server is still authorized via ctx.authorized_skills;
            # revoked/expired MCP skills are still stripped (server not in the set).
            authorized_mcp_servers = {
                s_def.mcp_server
                for s_name in (ctx.authorized_skills or [])
                if (s_def := skill_registry.get(s_name)) and getattr(s_def, "mcp_server", "")
            }
            from services.mcp.schema_translator import parse_mcp_tool_name

            def _is_retained_checkpoint_tool(t: Any) -> bool:
                # R3-5 / T-3.6: a malformed entry with {"function": None} must not raise
                # AttributeError on .get("name"); require both t and t["function"] to be dicts.
                if not (isinstance(t, dict) and isinstance(t.get("function"), dict)):
                    return False
                fn_name = t["function"].get("name")
                if fn_name in permitted_names:
                    return True
                parsed = parse_mcp_tool_name(fn_name) if isinstance(fn_name, str) else None
                return bool(parsed and parsed[0] in authorized_mcp_servers)

            active_tools = [t for t in (chk.active_tools or []) if _is_retained_checkpoint_tool(t)]
            if len(active_tools) != len(chk.active_tools or []):
                # Revoked/expired tools were stripped from the resumed tools list; providers
                # that bind signed thinking blocks to the tools list would reject the resumed
                # request, so strip them from the restored messages. When the tool list is
                # unchanged (standard HITL resume), thinking blocks stay byte-for-byte intact.
                stripped = strip_tool_bound_thinking_blocks(ctx.messages)
                if stripped > 0:
                    logger.debug(
                        f"[CHECKPOINT] Stripped tool-bound thinking blocks from {stripped} assistant "
                        f"message(s) on resume of '{chk.checkpoint_id}' after filtering "
                        f"{len(chk.active_tools or []) - len(active_tools)} revoked/expired tool schema(s)."
                    )

            pending_tool = chk.pending_tool_call
            if tool_result is not None and pending_tool:
                tool_call_id = pending_tool.get("id") or "call_resumed"
                fn_name = pending_tool.get("name") or "tool"
                from core.security_utils import wrap_untrusted_content
                from services.security.guardrail import guardrail_service

                raw_tool_str = str(tool_result)
                meta_or_control_tools = (
                    "load_skill",
                    "nominate_next_speaker",
                    "request_user_clarification",
                    "signal_consensus_convergence",
                )
                if tool_result_already_screened:
                    screened_str = raw_tool_str
                elif fn_name not in meta_or_control_tools and raw_tool_str.strip():
                    screening = await guardrail_service.screen_untrusted_tool_output(fn_name, raw_tool_str)
                    screened_str = screening.sanitized_content
                else:
                    screened_str = raw_tool_str

                tool_result_str = wrap_untrusted_content(screened_str)

                replaced = False
                for m in reversed(ctx.messages):
                    if isinstance(m, dict) and m.get("role") == "tool" and m.get("tool_call_id") == tool_call_id:
                        m["content"] = tool_result_str
                        replaced = True
                        break
                if not replaced:
                    ctx.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call_id,
                            "name": fn_name,
                            "content": tool_result_str,
                        }
                    )
                turn_checkpoint_store.update_messages(
                    chk.checkpoint_id,
                    ctx.messages,
                    token_mapping=ctx.turn_token_mapping,
                )

            expired_thread_skills = list(
                dict.fromkeys(
                    thread_skills_manager.get_expired_skills(ctx.input.channel_id, ctx.input.thread_ts)
                    + thread_skills_manager.get_expired_agent_skills(
                        ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
                    )
                )
            )
            thread_ttl_hours = app_settings_manager.get_thread_skill_expiration_time()

            already_503_errored_resume = thread_state_manager.has_agent_503_errored(
                ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
            )
            halt = await self.execution_stage.execute_tool_loop(
                ctx,
                active_tools=active_tools,
                agent_skills=list(ctx.authorized_skills),
                expired_thread_skills=expired_thread_skills,
                thread_ttl_hours=thread_ttl_hours,
                initial_response_message=None,
                allow_503_immediate=should_allow_immediate_503_retry(
                    ctx, already_503_errored=already_503_errored_resume
                ),
            )
            if halt is not None:
                if isinstance(halt, dict) and (halt.get("waiting_hitl") or halt.get("circuit_breaker_triggered")):
                    turn_checkpoint_store.mark_resolved(chk.checkpoint_id)
                else:
                    turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
                return halt

            # DA1-08 (DEEP-212): before posting/finalizing, check whether sibling scatter-gather
            # branches are still paused on their own checkpoints — completion and round cleanup
            # must wait for the last sibling so sibling cards/history are never wiped mid-pause.
            sibling_checkpoints = turn_checkpoint_store.list_active_checkpoints_for_thread(
                chk.channel_id,
                chk.thread_ts,
                exclude_checkpoint_id=chk.checkpoint_id,
                my_generation=chk.my_generation,
            )
            ctx.has_sibling_pauses = bool(sibling_checkpoints)

            slack_res = await self.post_record_stage.stage_post_and_record(ctx)
            # Plan 293: mirror the in-flight clear / scatter-completed marking from _run_in_scope.
            if (
                isinstance(slack_res, dict)
                and not slack_res.get("cancelled")
                and not slack_res.get("halted")
                and not slack_res.get("waiting_hitl")
            ):
                thread_state_manager.clear_agent_in_flight(ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key)
                if ctx.input.isolated_branch:
                    thread_state_manager.mark_scatter_agent_completed(
                        ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key
                    )
            # Revisor barrier first, ephemeral-state cleanup afterwards (same ordering as run()).
            try:
                await self._execute_revisor_barrier(ctx, slack_res)
            finally:
                self.post_record_stage.finalize_completed_round(ctx)
            turn_checkpoint_store.mark_resumed(chk.checkpoint_id)
            if ctx.has_sibling_pauses and isinstance(slack_res, dict):
                # Fold this branch's final assistant message (and any revisor warning) into every
                # remaining sibling checkpoint so the last sibling sees the full branch history.
                agent_label = ctx.agent_cfg.get("username", ctx.agent_key) if ctx.agent_cfg else ctx.agent_key
                updated_entry: dict[str, Any] = {
                    "role": "assistant",
                    "content": f"[{agent_label}]: {ctx.output.final_text}",
                }
                for sib in sibling_checkpoints:
                    sib_history = list(sib.accumulated_history or [])
                    sib_history.append(updated_entry)
                    if ctx.output.revisor_warning:
                        sib_history.append(
                            {
                                "role": "user",
                                "content": f"[System Notification — Internal Revisor Warning]: {ctx.output.revisor_warning}",
                            }
                        )
                    turn_checkpoint_store.update_accumulated_history(sib.checkpoint_id, sib_history)
                slack_res["waiting_sibling_checkpoints"] = True
            return slack_res
        except asyncio.CancelledError:
            if ctx is not None and (
                ctx.is_superseded() or thread_state_manager.is_stopped(chk.channel_id, chk.thread_ts)
            ):
                turn_checkpoint_store.mark_abandoned(chk.checkpoint_id)
            else:
                turn_checkpoint_store.release_claim(chk.checkpoint_id)
            raise
        except Exception as exc:  # noqa: BLE001
            if ctx is not None:
                result = await self.post_record_stage.handle_error(ctx, exc)
                # DA1-10 (DEEP-214) / DA-209: trust handle_error's explicit retry_scheduled flag —
                # release the claim (checkpoint stays ACTIVE with persisted messages) so the retry
                # can resume it; otherwise the resume is unrecoverable and gets abandoned.
                retry_scheduled = bool(result.get("retry_scheduled", False)) if isinstance(result, dict) else False
                if retry_scheduled:
                    turn_checkpoint_store.release_claim(chk.checkpoint_id)
                else:
                    turn_checkpoint_store.mark_failed_resume(chk.checkpoint_id)
                return result
            turn_checkpoint_store.mark_failed_resume(chk.checkpoint_id)
            raise
        finally:
            # Plan 293: defensive in-flight cleanup on every checkpoint-resume exit path.
            if ctx is not None:
                thread_state_manager.clear_agent_in_flight(chk.channel_id, chk.thread_ts, chk.agent_key)

    async def _run_claim_heartbeat(self, checkpoint_id: str, interval_secs: float = 60.0) -> None:
        """DA1-11 (DEEP-217): periodically refreshes claimed_at on a RESUMING checkpoint."""
        from services.turn_checkpoint_store import turn_checkpoint_store

        while True:
            await asyncio.sleep(interval_secs)
            turn_checkpoint_store.touch_claim(checkpoint_id)

    async def _mark_intermediate_msg_cancelled(self, chk: Any, text: str) -> None:
        """DA1-13 (DEEP-221): best-effort update of an orphaned HITL status message."""
        mid_ts = getattr(chk, "intermediate_msg_ts", None)
        if chk.pause_reason != "hitl" or not mid_ts:
            return
        try:
            await self.post_record_stage.workspace_adapter.update_agent_turn(
                channel_id=chk.channel_id,
                message_ts=mid_ts,
                text=text,
            )
        except Exception as upd_err:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed updating orphaned intermediate message {mid_ts}: {upd_err}")

    async def _execute_revisor_barrier(self, ctx: TurnContext, slack_res: Any) -> None:
        """Executes InternalRevisor within the configured system-agent timeout barrier."""
        if (
            getattr(ctx.input, "isolated_branch", False)
            or getattr(ctx.output, "waiting_hitl", False)
            or getattr(ctx.output, "halted", False)
            or getattr(ctx.output, "circuit_breaker_triggered", False)
            or getattr(ctx.control, "clarification_requested", False)
        ):
            return
        timeout_secs = 20.0
        try:
            from core.config import is_internal_revisor_enabled

            if not is_internal_revisor_enabled():
                return

            from orchestration.revisor_service import run_internal_revisor
            from config_store.system_settings import get_system_agent_inference_timeout_seconds

            timeout_secs = float(get_system_agent_inference_timeout_seconds())
            warning = await asyncio.wait_for(run_internal_revisor(ctx), timeout=timeout_secs)
            if warning and isinstance(slack_res, dict):
                slack_res["revisor_warning"] = warning
                ctx.output.revisor_warning = warning
        except asyncio.TimeoutError:
            logger.warning(
                f"[REVISOR] InternalRevisor barrier timed out after {timeout_secs:.1f}s on {ctx.thread_key}"
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"[REVISOR] Failed to execute internal revisor: {e}")
