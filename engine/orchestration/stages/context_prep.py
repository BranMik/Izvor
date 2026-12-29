"""
Stage 3: Context preparation, history slicing, word limit injection, and prompt construction.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

from core.config import AGENTS_CONFIG
from nlp.message_builder import build_llm_messages
from config_store.agent_settings import (
    get_orchestration_mode,
    get_sandwich_config,
    settings_manager,
)
from orchestration.nomination import get_initial_agents
from orchestration.thread_state import thread_state_manager
from orchestration.protocols import PipelineDeps
from pipeline.orchestrator import SandwichOrchestrator
from prompts import build_agent_prompt
from services.slack import fetch_thread_history

if TYPE_CHECKING:
    from orchestration.turn_pipeline import TurnContext

logger = logging.getLogger(__name__)


class ContextPrepStage:
    """Provides stage 3 context preparation and prompt construction for TurnPipeline."""

    def __init__(self, deps: PipelineDeps):
        self.deps = deps

    async def stage_prepare_context(
        self, ctx: TurnContext
    ) -> dict[str, Any] | None:
        """Stage 3: Fetch thread history, apply history/word limits, and construct LLM prompts."""
        if ctx.input.in_memory_history is not None:
            history = list(ctx.input.in_memory_history)
            logger.info(
                f"[ROUTER] Using in-memory history with {len(history)} messages."
            )
        else:
            fetch_hist_fn = getattr(self.deps, "history_fetcher", None) or fetch_thread_history
            history = await fetch_hist_fn(
                ctx.input.channel_id, ctx.input.thread_ts, bot_user_id=ctx.input.bot_user_id
            )
            logger.info(
                f"[ROUTER] Fetched {len(history)} messages from thread history."
            )

        if ctx.is_superseded():
            logger.info(
                f"[ROUTER] Thread {ctx.thread_key} turn was superseded. Aborting."
            )
            return {"ok": False, "cancelled": True, "reason": "superseded"}

        if not ctx.input.is_bot_trigger and (not history or history[-1].get("role") != "user"):
            history = list(history) + [{"role": "user", "content": ctx.input.raw_text}]

        ctx.full_history = list(history)
        from core.domain import Turn
        ctx.session.history = [
            Turn.from_dict(m) if isinstance(m, dict) else m
            for m in ctx.full_history
        ]
        ctx.session.active_exclusions = list(ctx.excluded_agents)
        ctx.session.history_limit = ctx.history_limit
        ctx.session.language = ctx.thread_language


        if not ctx.input.is_bot_trigger:
            if history and history[-1]["role"] == "user":
                prior_messages = history[:-1]
            else:
                prior_messages = history

            if ctx.history_limit is not None:
                thread_state_manager.set_history_limit(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    limit=ctx.history_limit,
                    prior_cutoff_index=len(prior_messages),
                )
                effective_prior = (
                    prior_messages[-ctx.history_limit :]
                    if ctx.history_limit > 0
                    else []
                )
                logger.info(
                    f"[ROUTER] Applying /history {ctx.history_limit}: kept {len(effective_prior)} of {len(prior_messages)} prior messages for user prompt."
                )
            elif getattr(ctx, "resumed_from_stop", False):
                # Plan 293: on a /continue or /resume turn the trailing slash trigger message is
                # already stripped above (prior_messages = history[:-1]); an explicit /history N
                # in the resume message took the branch above, otherwise the restored
                # history_limit_config from the stop_snapshot is preserved (never cleared here).
                hist_limit_info = thread_state_manager.get_history_limit(
                    ctx.input.channel_id, ctx.input.thread_ts
                )
                if hist_limit_info is not None:
                    limit = hist_limit_info["limit"]
                    cutoff = hist_limit_info["prior_cutoff_index"]
                    prior_part = prior_messages[:cutoff]
                    discussion_part = prior_messages[cutoff:]
                    kept_prior = prior_part[-limit:] if limit > 0 else []
                    effective_prior = kept_prior + discussion_part
                    logger.info(
                        f"[ROUTER] Resumed from /stop: applying restored history limit ({limit}): kept "
                        f"{len(kept_prior)}/{len(prior_part)} prior messages + {len(discussion_part)} discussion messages."
                    )
                else:
                    effective_prior = prior_messages
            else:
                thread_state_manager.clear_history_limit(ctx.input.channel_id, ctx.input.thread_ts)
                effective_prior = prior_messages

            ctx.effective_history = effective_prior
        else:
            hist_limit_info = thread_state_manager.get_history_limit(
                ctx.input.channel_id, ctx.input.thread_ts
            )
            if hist_limit_info is not None:
                limit = hist_limit_info["limit"]
                cutoff = hist_limit_info["prior_cutoff_index"]
                prior_part = history[:cutoff]
                discussion_part = history[cutoff:]
                effective_prior = prior_part[-limit:] if limit > 0 else []
                ctx.effective_history = effective_prior + discussion_part
                logger.info(
                    f"[ROUTER] Applying active history limit ({limit}): kept {len(effective_prior)}/{len(prior_part)} prior messages + {len(discussion_part)} discussion messages."
                )
            else:
                ctx.effective_history = history

        # System prompt generation & Thread-Global & Agent Skills
        from services.thread_skills_store import thread_skills_manager
        from core.registry import get_skill_registry
        from core.config import is_slack_admin

        skill_registry = get_skill_registry()
        global_skills = skill_registry.get_global_skills()
        active_thread_skills = thread_skills_manager.get_active_skills(ctx.input.channel_id, ctx.input.thread_ts)
        active_agent_skills = thread_skills_manager.get_active_agent_skills(ctx.input.channel_id, ctx.input.thread_ts, ctx.agent_key)
        extra_skills = list(dict.fromkeys(global_skills + active_thread_skills + active_agent_skills))

        agent_skills_cfg = ctx.agent_cfg.get("skills")
        base_skills = list(
            agent_skills_cfg
            if agent_skills_cfg is not None
            else (settings_manager.get_agent_skills(ctx.agent_key) or [])
        )
        thread_granted = set(active_thread_skills) | set(active_agent_skills)
        all_candidate_skills = list(dict.fromkeys(base_skills + extra_skills))
        is_caller_admin = is_slack_admin(getattr(ctx.input, "user_id", None))

        filtered = skill_registry.filter_skills_for_caller(
            all_candidate_skills,
            is_admin=is_caller_admin,
            thread_granted_skills=thread_granted,
        )
        effective_skills = filtered if isinstance(filtered, list) else all_candidate_skills
        ctx.agent_cfg = dict(ctx.agent_cfg, skills=effective_skills)

        active_max_words = thread_state_manager.get_max_words(ctx.input.channel_id, ctx.input.thread_ts)
        active_min_words = thread_state_manager.get_min_words(ctx.input.channel_id, ctx.input.thread_ts)
        persisted_mods = thread_state_manager.get_format_modifiers(ctx.input.channel_id, ctx.input.thread_ts)
        effective_modifiers: dict[str, Any] = {}
        if isinstance(persisted_mods, dict):
            effective_modifiers.update(persisted_mods)
        elif isinstance(persisted_mods, (list, set, tuple)):
            for m in persisted_mods:
                effective_modifiers[str(m)] = True
        if isinstance(ctx.modifiers, dict):
            effective_modifiers.update(ctx.modifiers)
        elif isinstance(ctx.modifiers, (list, set, tuple)):
            for m in ctx.modifiers:
                effective_modifiers[str(m)] = True
        ctx.modifiers = effective_modifiers

        needs_prompt_rebuild = bool(
            active_max_words is not None
            or active_min_words is not None
            or ctx.modifiers
            or extra_skills
            or effective_skills != base_skills
        )
        if needs_prompt_rebuild:
            logger.info(
                f"[ROUTER] Applying active prompt modifiers (min_words={active_min_words}, max_words={active_max_words}, modifiers={ctx.modifiers}, effective_skills={effective_skills}) for agent {ctx.agent_key}."
            )
            ctx.system_prompt = build_agent_prompt(
                ctx.agent_key,
                max_words=active_max_words,
                min_words=active_min_words,
                skills=effective_skills,
                modifiers=ctx.modifiers,
                is_short_output=bool(ctx.agent_cfg.get("is_short_output", False)),
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
            )
        else:
            ctx.system_prompt = ctx.agent_cfg.get("system_prompt") or build_agent_prompt(
                ctx.agent_key,
                channel_id=ctx.input.channel_id,
                thread_ts=ctx.input.thread_ts,
            )

        branch_remaining = getattr(ctx, "branch_remaining", None)
        if ctx.input.isolated_branch and branch_remaining is not None:
            # Scatter branch: use the branch-local pre-scatter snapshot instead of the shared row (DA-204)
            ctx.remaining = list(branch_remaining)
        else:
            ctx.remaining = thread_state_manager.get_remaining_agents(
                ctx.input.channel_id, ctx.input.thread_ts, default=get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)
            )
        ctx.is_custom_flow = thread_state_manager.is_custom_flow(
            ctx.input.channel_id, ctx.input.thread_ts
        )
        ctx.is_open_debate = thread_state_manager.is_open_debate(
            ctx.input.channel_id, ctx.input.thread_ts
        )

        active_rounds = thread_state_manager.get_rounds(ctx.input.channel_id, ctx.input.thread_ts)
        pending_retries = thread_state_manager.get_retry_queue(ctx.input.channel_id, ctx.input.thread_ts)
        ctx.force_termination = bool(
            (
                (ctx.was_explicit_target and not ctx.input.is_bot_trigger and not ctx.remaining)
                or (ctx.is_custom_flow and not ctx.remaining)
                or (ctx.input.is_bot_trigger and not ctx.remaining and not pending_retries)
                # DEEP-222 (T-2.1): resuming the final speaker from a /stop snapshot enforces
                # clean turn termination (strips hallucinated nominations) in any workflow.
                or (getattr(ctx, "resumed_from_stop", False) and not ctx.remaining and not pending_retries)
            )
            and active_rounds <= 1
            or thread_state_manager.is_stopped(ctx.input.channel_id, ctx.input.thread_ts)
            or getattr(ctx.input, "force_termination_override", False)
        )

        if ctx.force_termination:
            logger.info(
                f"[ROUTER] Agent {ctx.agent_key} forcing termination (no remaining agents in sequence or stop requested)."
            )
        else:
            logger.info(
                f"[ROUTER] Agent {ctx.agent_key} remaining available agents: {ctx.remaining} (active rounds: {active_rounds})"
            )

        wf_snap = thread_state_manager.get_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
        mode = (wf_snap.get("mode") if wf_snap else None) or get_orchestration_mode()
        ctx.next_designated_agent = None
        ctx.eligible_remaining_agents = list(ctx.remaining)
        if ctx.input.isolated_branch:
            ctx.eligible_remaining_agents = []
        elif not ctx.force_termination and ctx.remaining:
            from config_store.agent_settings import get_challenger_agent, get_arbitrator_agent

            challenger_agent_key = get_challenger_agent()
            arbitrator_agent_key = get_arbitrator_agent()
            standby_set = {k for k in (challenger_agent_key, arbitrator_agent_key) if k}

            sandwich_cfg = (wf_snap.get("sandwich_config") if wf_snap else get_sandwich_config()) or {}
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
            (
                ctx.next_designated_agent,
                ctx.eligible_remaining_agents,
            ) = orchestrator.get_phase_info(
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

        ctx.file_context = getattr(ctx, "file_context", None) or thread_state_manager.get_file_context(
            ctx.input.channel_id, ctx.input.thread_ts
        )
        if not getattr(ctx, "thread_language", None):
            ctx.thread_language = (
                thread_state_manager.get_language(ctx.input.channel_id, ctx.input.thread_ts)
                or "English"
            )
        if hasattr(ctx, "session") and ctx.session is not None:
            ctx.session.language = ctx.thread_language

        # Determine any required or inferred skills for this turn
        file_content = str(ctx.file_context.get("content", "") or "") if isinstance(ctx.file_context, dict) else ""
        file_failed = file_content.startswith(("[Error reading file:", "[No attached file found"))
        file_skill = skill_registry.get_file_handler_skill()
        failed_file_skills: set[str] = set()
        if file_failed:
            if file_skill and getattr(file_skill, "name", None):
                failed_file_skills.add(str(file_skill.name))
            if isinstance(ctx.file_context, dict) and ctx.file_context.get("required_skill"):
                failed_file_skills.add(str(ctx.file_context["required_skill"]))

        required_skills: list[str] = []
        if getattr(ctx, "actions", None):
            known_agent_skills = {s.name for s in skill_registry.get_agent_skills()}
            for act in ctx.actions:
                if (
                    act.name in known_agent_skills
                    and act.name not in failed_file_skills
                    and act.name not in required_skills
                ):
                    required_skills.append(act.name)

        if getattr(ctx, "is_file_req", False) and not file_failed:
            if file_skill and file_skill.name not in required_skills:
                required_skills.append(file_skill.name)

        if ctx.file_context and not file_failed:
            req_s = ctx.file_context.get("required_skill")
            if req_s and req_s not in required_skills:
                required_skills.append(req_s)

        ctx.required_skills = list(required_skills)
        agent_skills = (ctx.agent_cfg.get("skills") if ctx.agent_cfg else None) or []
        ctx.missing_required_skills = [s for s in required_skills if s not in agent_skills]

        mapped_remaining_agents = []
        for k in ctx.eligible_remaining_agents:
            agent_data = settings_manager.get_agent(k)
            if agent_data:
                mapped_remaining_agents.append(agent_data.get("username", k))
            else:
                mapped_remaining_agents.append(k)

        mapped_next_designated = None
        if ctx.next_designated_agent:
            agent_data = settings_manager.get_agent(ctx.next_designated_agent)
            if agent_data:
                mapped_next_designated = agent_data.get("username", ctx.next_designated_agent)
            else:
                mapped_next_designated = ctx.next_designated_agent

        # Record passively injected file skill and verified evidence if agent is authorized and has the skill
        exclude_evidence_files: set[str] | None = None
        is_agent_auth = True
        has_file_skill = False
        is_valid_content = False
        file_req_skill: str | None = None
        file_name_for_ctx: str | None = None
        if ctx.file_context:
            auth_agents = ctx.file_context.get("authorized_agents")
            # Plan 299 (T-1.3): compare canonical internal keys on both sides so
            # display-name aliases cannot bypass or wrongly trigger the file ACL.
            from pipeline.entity_resolver import entity_resolver

            canon_agent_key = entity_resolver.resolve_internal_key(str(ctx.agent_key)) or str(ctx.agent_key)
            canon_auth_agents = (
                {entity_resolver.resolve_internal_key(str(a)) or str(a) for a in auth_agents}
                if auth_agents is not None
                else None
            )
            is_agent_auth = (
                auth_agents is None
                or ctx.agent_key in auth_agents
                or (canon_auth_agents is not None and canon_agent_key in canon_auth_agents)
            )
            file_name_for_ctx = ctx.file_context.get("file_name", "unknown")
            file_req_skill = ctx.file_context.get("required_skill")
            if not file_req_skill:
                file_skill_def = skill_registry.get_file_handler_skill()
                file_req_skill = file_skill_def.name if file_skill_def else "document_reader"
            has_file_skill = bool(file_req_skill and file_req_skill in agent_skills)
            file_content = str(ctx.file_context.get("content", ""))
            is_valid_content = bool(file_content) and not file_content.startswith(("[Error", "[No attached file"))

            if not is_agent_auth and file_name_for_ctx:
                # Enforce explicit tag-based ACL: never leak tag-restricted file content via shared evidence
                exclude_evidence_files = {file_name_for_ctx}
            elif is_agent_auth and has_file_skill and is_valid_content:
                if file_req_skill not in ctx.output.skills_used:
                    ctx.output.skills_used.append(file_req_skill)
                file_name = file_name_for_ctx or "unknown"
                screening_method = ctx.file_context.get("screening_method")
                if screening_method != "fail_closed":
                    file_size = ctx.file_context.get("size", len(file_content))
                    # Persist the FULL document payload (not just a metadata stub) so the InternalRevisor
                    # and later turns/rounds retain ground truth after file_context is cleared.
                    evidence_payload = json.dumps(
                        {
                            "status": "success",
                            "document": file_name,
                            "size": file_size,
                            "content": file_content,
                        }
                    )
                    thread_state_manager.add_round_evidence(
                        channel_id=ctx.input.channel_id,
                        thread_ts=ctx.input.thread_ts,
                        tool_name=file_req_skill,
                        arguments={"file": file_name},
                        result=evidence_payload,
                        agent_key=ctx.agent_key,
                        allowed_agents=frozenset(auth_agents) if auth_agents is not None else None,
                    )
                # The same file is injected directly into file_block this turn; exclude it from the
                # shared evidence block to avoid paying duplicate prompt tokens (or leaking stale data).
                exclude_evidence_files = {file_name}

        # Check if history is truncated (episodic summary tier 2)
        episodic_summary = None
        if len(ctx.full_history) > len(ctx.effective_history):
            try:
                from agents.thread_notes_agent import (
                    get_thread_conclusion_content,
                    get_thread_note_content,
                )
                episodic_summary = (
                    get_thread_note_content(ctx.input.channel_id, ctx.input.thread_ts)
                    or get_thread_conclusion_content(ctx.input.channel_id, ctx.input.thread_ts)
                )
            except Exception as e:  # noqa: BLE001
                logger.debug(f"[CONTEXT] Failed to fetch episodic summary: {e}")
        ctx.episodic_summary = episodic_summary

        # Fetch round evidence block (round evidence scratchpad tier 3)
        ctx.shared_round_evidence = thread_state_manager.format_round_evidence(
            ctx.input.channel_id,
            ctx.input.thread_ts,
            exclude_file_names=exclude_evidence_files,
            agent_key=ctx.agent_key,
        )

        # Resolve source agent usernames when shared round evidence covers a missing skill
        shared_evidence_sources: list[str] = []
        if ctx.shared_round_evidence and str(ctx.shared_round_evidence).strip():
            target_file_for_match = (
                file_name_for_ctx
                if (ctx.file_context and is_agent_auth and not has_file_skill and is_valid_content)
                else None
            )
            missing_tool_names: set[str] = set()
            for m_skill in ctx.missing_required_skills:
                if ctx.file_context and not is_agent_auth and m_skill == file_req_skill:
                    continue
                missing_tool_names.add(m_skill)
                s_def = skill_registry.get(m_skill)
                if s_def and getattr(s_def, "tools", None):
                    missing_tool_names.update(s_def.tools)

            if target_file_for_match or missing_tool_names:
                raw_source_keys = thread_state_manager.get_shared_evidence_source_agents(
                    ctx.input.channel_id,
                    ctx.input.thread_ts,
                    file_name=target_file_for_match,
                    tool_names=missing_tool_names,
                    exclude_file_names=exclude_evidence_files,
                    agent_key=ctx.agent_key,
                )
                seen_sources: set[str] = set()
                for src_key in raw_source_keys:
                    if not src_key or src_key == ctx.agent_key:
                        continue
                    ag_cfg = settings_manager.get_agent(src_key) or AGENTS_CONFIG.get(src_key) or {}
                    src_name = str(ag_cfg.get("username") or src_key).strip()
                    if src_name and src_name not in seen_sources:
                        seen_sources.add(src_name)
                        shared_evidence_sources.append(src_name)
        ctx.shared_evidence_source_agents = shared_evidence_sources

        active_prompt = ctx.prompt
        if ctx.input.is_bot_trigger:
            stored_prompt = thread_state_manager.get_active_prompt(
                ctx.input.channel_id, ctx.input.thread_ts
            ) or thread_state_manager.get_initial_prompt(ctx.input.channel_id, ctx.input.thread_ts)
            if stored_prompt and stored_prompt.strip():
                raw_prompt = (ctx.prompt or "").strip()
                stored_clean = stored_prompt.strip()
                is_gather_directive = raw_prompt.startswith("Synthesize the parallel specialist perspectives")
                if not is_gather_directive and raw_prompt and raw_prompt != stored_clean:
                    from core.models import OrchestrationMode

                    target_override = getattr(ctx.input, "target_agent_override", None) or getattr(
                        ctx, "target_agent_override", None
                    )
                    if target_override:
                        wf_snap = thread_state_manager.get_workflow_snapshot(
                            ctx.input.channel_id, ctx.input.thread_ts
                        )
                        active_mode = wf_snap.get("mode") if wf_snap else get_orchestration_mode()
                        sandwich_cfg = wf_snap.get("sandwich_config") if wf_snap else get_sandwich_config()
                        end_chain = sandwich_cfg.get("end_chain", []) if isinstance(sandwich_cfg, dict) else []
                        if active_mode in (OrchestrationMode.SCATTER_GATHER, "scatter_gather") and (
                            ctx.agent_key in end_chain or target_override in end_chain
                        ):
                            is_gather_directive = True

                if is_gather_directive and raw_prompt and raw_prompt != stored_clean:
                    active_prompt = f"{stored_clean}\n\n[Synthesis Instruction]: {raw_prompt}"
                else:
                    active_prompt = stored_prompt
            elif ctx.effective_history:
                for h_msg in reversed(ctx.effective_history):
                    h_content = h_msg.get("content")
                    if h_msg.get("role") == "user" and h_content:
                        active_prompt = h_content
                        break

        ctx.messages = build_llm_messages(
            system_prompt=ctx.system_prompt,
            effective_history=ctx.effective_history,
            prompt=active_prompt,
            is_bot_trigger=ctx.input.is_bot_trigger,
            agent_key=ctx.agent_key,
            agent_cfg=ctx.agent_cfg,
            file_context=ctx.file_context,
            remaining_agents=mapped_remaining_agents,
            force_termination=ctx.force_termination,
            next_designated_agent=mapped_next_designated,
            thread_language=ctx.thread_language,
            required_skills=required_skills,
            episodic_summary=ctx.episodic_summary,
            shared_round_evidence=ctx.shared_round_evidence,
            shared_evidence_sources=ctx.shared_evidence_source_agents,
            channel_id=ctx.input.channel_id,
            thread_ts=ctx.input.thread_ts,
            max_words=active_max_words,
            isolated_branch=ctx.input.isolated_branch,
        )
        return None
