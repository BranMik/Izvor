"""
Stage 1: Input validation, directive parsing, tag checking, and candidate resolution.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from core.config import AGENTS_CONFIG
from core.models import OrchestrationMode
from nlp.language_detector import (
    clean_system_and_tags,
    detect_language_llm,
    is_empty_or_pure_code,
    is_system_message,
    normalize_language_name,
)
from config_store.agent_settings import settings_manager
from pipeline.orchestrator import SandwichOrchestrator
from orchestration.nomination import (
    get_initial_agents,
    parse_agent_and_prompt,
    resolve_target_file,
)
from orchestration.thread_state import thread_state_manager
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import has_substantive_prompt
from pipeline.entity_resolver import entity_resolver
from services.slack import (
    download_slack_file,
    fetch_thread_files,
    post_system_message,
)

from orchestration.protocols import PipelineDeps

if TYPE_CHECKING:
    from orchestration.turn_pipeline import TurnContext

from orchestration.stages.directive_handlers import (
    get_example_agent_usernames as _get_example_agent_usernames,
    handle_slash_directives,
)

logger = logging.getLogger(__name__)


def _build_skill_priority_tiers(
    *,
    full_chain: list[str],
    agent_matched_skills: dict[str, set[str]],
    required_agent_skills: set[str],
    file_skill_name: str | None,
    anchor_end_chain: set[str],
) -> list[list[str]]:
    """
    Builds read-only skill-authorized priority tiers over a chain in pristine workflow order.

    end_chain members stay anchored at the end unless they are the only holders of an
    otherwise-uncovered required skill. Tier 0 holds fully authorized agents (matched skills
    cover all required), tier 1 holds partial matches holding the file skill (when required),
    and remaining partial matches are grouped by descending matched-skill count.
    """
    non_end_covered: set[str] = set()
    for agent in full_chain:
        if agent in anchor_end_chain:
            continue
        non_end_covered |= agent_matched_skills.get(agent, set())
    uncovered_skills = required_agent_skills - non_end_covered

    eligible: list[tuple[str, set[str]]] = []
    for agent in full_chain:
        matched = agent_matched_skills.get(agent, set())
        if not matched:
            continue
        if agent in anchor_end_chain and not (matched & uncovered_skills):
            continue
        eligible.append((agent, matched))

    tiers: list[list[str]] = []
    fully_authorized = [a for a, matched in eligible if matched >= required_agent_skills]
    if fully_authorized:
        tiers.append(fully_authorized)

    file_partial: list[str] = []
    if file_skill_name is not None and file_skill_name in required_agent_skills:
        file_partial = [a for a, matched in eligible if a not in fully_authorized and file_skill_name in matched]
        if file_partial:
            tiers.append(file_partial)

    remaining_partial = [
        (a, matched) for a, matched in eligible if a not in fully_authorized and a not in file_partial
    ]
    by_count: dict[int, list[str]] = {}
    for agent, matched in remaining_partial:
        by_count.setdefault(len(matched), []).append(agent)
    for count in sorted(by_count, reverse=True):
        tiers.append(by_count[count])

    return [tier for tier in tiers if tier]


class ValidationStage:
    """Provides stage 1 validation and parsing for TurnPipeline."""

    def __init__(self, deps: PipelineDeps):
        self.deps = deps

    def _get_dep(self, attr_name: str, default: Any = None) -> Any:
        val = getattr(self.deps, attr_name, None)
        if val is not None:
            return val
        return default

    async def stage_validate_and_parse(self, ctx: TurnContext) -> dict[str, Any] | None:
        """Stage 1: Directives, file inspection, tag validation, and candidate exclusions."""
        post_sys_msg = self._get_dep("post_system_message_fn", post_system_message)

        # DEEP-228 (T-3.2): track the active speaker in-flight as soon as agent_key is known —
        # before slow Stage-1 file downloads — so a mid-download /stop captures it first in
        # pop_in_flight_agents. mark_agent_in_flight is idempotent, so the later
        # TurnPipeline._run_in_scope marking never duplicates the entry.
        tracked_in_flight: str | None = None

        def _track_in_flight(new_key: str | None) -> None:
            nonlocal tracked_in_flight
            new_key = str(new_key) if new_key else None
            if tracked_in_flight and tracked_in_flight != new_key:
                thread_state_manager.clear_agent_in_flight(
                    ctx.input.channel_id, ctx.input.thread_ts, tracked_in_flight
                )
            if new_key and new_key != tracked_in_flight:
                thread_state_manager.mark_agent_in_flight(ctx.input.channel_id, ctx.input.thread_ts, new_key)
            tracked_in_flight = new_key

        if not ctx.input.is_bot_trigger:
            fetch_files_fn = self._get_dep("files_fetcher", fetch_thread_files)
            ctx.thread_files = await fetch_files_fn(ctx.input.channel_id, ctx.input.thread_ts)
            directives = await directive_parser.parse(
                ctx.input.raw_text, available_files=ctx.thread_files, thread_key=ctx.thread_key
            )
            ctx.actions = directives.actions
            ctx.modifiers = directives.modifiers
            ctx.attachments = directives.attachments
            ctx.history_limit = directives.history_limit
            ctx.excluded_agents = directives.excluded_agents
            ctx.included_agents = directives.included_agents
            ctx.raw_text_cleaned = directives.cleaned_prompt
            ctx.is_file_req = directives.is_file_req
            ctx.target_filename = directives.target_filename
            ctx.is_pure_skill_task = bool(getattr(directives, "is_pure_skill_task", False))

            # Process administrative slash directives and persistent constraints
            directive_res = await handle_slash_directives(ctx, directives, post_sys_msg)
            if directive_res is not None:
                return directive_res

            # Plan 293: a turn resumed via /continue or /resume bypasses every new-prompt state
            # reset below (active_prompt overwrite, clear_skill_priority_tiers,
            # parse_agent_and_prompt, clear_file_context) — handle_slash_directives already
            # restored queue/prompt/context/flags from the persisted stop_snapshot.
            if getattr(ctx, "resumed_from_stop", False):
                ctx.thread_language = (
                    thread_state_manager.get_language(ctx.input.channel_id, ctx.input.thread_ts) or "English"
                )
                # DEEP-228 (T-3.2): the resumed speaker is already assigned by the /continue
                # directive handler — mark it in-flight immediately on this bypass path.
                _track_in_flight(ctx.agent_key)
                return None
            # Plan 293 pivot guard (R3-1 / DEEP-227): any normal non-resume human turn that
            # reaches this point — handle_slash_directives returned None (no halt) and the
            # resumed_from_stop bypass above already returned — unconditionally discards a stale
            # stop_snapshot so old queues/rounds/file contexts never leak into the new turn.
            # Promptless new-turn directives (/first, /open_debate, /exclude, ...) also clear it.
            # A standalone /rounds N on a stopped thread halts inside the directive handler, so it
            # never reaches here and the snapshot is preserved for a later /continue.
            thread_state_manager.clear_stop_snapshot(ctx.input.channel_id, ctx.input.thread_ts)

            # Snapshot active workflow at Turn 1 for mid-thread concurrency isolation
            # (after slash directives so read-only commands like /list_workflows, /list_agents, /list_skills, /usage do not lock the snapshot)
            if not thread_state_manager.get_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts):
                from config_store.agent_settings import get_workflow_snapshot

                thread_state_manager.set_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts, get_workflow_snapshot())

            # Record initial prompt once for thread flat history/notes naming, and always update active prompt/pure-skill flag for the current round
            if has_substantive_prompt(ctx.raw_text_cleaned):
                # DA1-07 (DEEP-311): persist the human initiator principal so HITL/CB resumptions
                # never escalate to the admin who clicked Approve/Continue Sequence.
                if ctx.input.user_id:
                    thread_state_manager.set_initiator_user_id(ctx.input.channel_id, ctx.input.thread_ts, ctx.input.user_id)
                if not thread_state_manager.get_initial_prompt(ctx.input.channel_id, ctx.input.thread_ts):
                    thread_state_manager.set_initial_prompt(ctx.input.channel_id, ctx.input.thread_ts, ctx.input.raw_text)
                thread_state_manager.set_active_prompt(
                    ctx.input.channel_id,
                    ctx.input.thread_ts,
                    (ctx.raw_text_cleaned or "").strip() or ctx.input.raw_text,
                )
                thread_state_manager.set_is_pure_skill_task(
                    ctx.input.channel_id, ctx.input.thread_ts, ctx.is_pure_skill_task
                )

            # Plan 305: dynamic per-turn language evaluation on every substantive human prompt.
            # The thread's active language follows the newest substantive input while all other
            # constraints (max_words, exclusions, ...) stay intact. Bare slash commands, pure
            # code/numeric inputs, and system messages never trigger re-detection.
            current_lang = thread_state_manager.get_language(ctx.input.channel_id, ctx.input.thread_ts)
            cleaned_candidate = (ctx.raw_text_cleaned or "").strip()
            pure_user_text = clean_system_and_tags(cleaned_candidate)
            should_evaluate_language = (
                has_substantive_prompt(cleaned_candidate)
                and bool(pure_user_text)
                and not is_system_message(cleaned_candidate)
                and not is_empty_or_pure_code(pure_user_text)
                and not (cleaned_candidate.startswith("/") and not cleaned_candidate.startswith("/["))
            )
            if should_evaluate_language:
                # Prefer the unified IntentExtractor pass (zero extra LLM calls in normal
                # operation); fall back to the dedicated detector only when it omitted language.
                detected_lang = getattr(directives, "detected_language", None)
                resolved_lang = (
                    normalize_language_name(detected_lang) if isinstance(detected_lang, str) else ""
                )
                lang_source = "unified intent extractor"
                if not resolved_lang:
                    detect_lang_fn = self._get_dep("language_detector_fn", detect_language_llm)
                    resolved_lang = normalize_language_name(
                        await detect_lang_fn(pure_user_text, thread_key=ctx.thread_key)
                    )
                    lang_source = "fallback language detector"
                if resolved_lang:
                    if current_lang is None:
                        thread_state_manager.set_language(ctx.input.channel_id, ctx.input.thread_ts, resolved_lang)
                        logger.info(
                            f"[ROUTER] Set thread language for {ctx.thread_key}: {resolved_lang} (via {lang_source})"
                        )
                    elif resolved_lang != current_lang:
                        thread_state_manager.set_language(ctx.input.channel_id, ctx.input.thread_ts, resolved_lang)
                        logger.info(
                            f"[ROUTER] Updated thread language for {ctx.thread_key}: {current_lang} -> {resolved_lang} (via {lang_source})"
                        )
                    current_lang = resolved_lang
            ctx.thread_language = current_lang or "English"

            ambiguous_tags = entity_resolver.detect_ambiguous_tags(ctx.raw_text_cleaned)
            if ambiguous_tags:
                logger.warning(
                    f"[ROUTER] Ambiguous agent tag(s) detected in user prompt for thread {ctx.thread_key}: {ambiguous_tags}. Halting turn."
                )
                lines = ["⚠️ *Ambiguous Agent Reference*:"]
                for tag_str, candidates in ambiguous_tags:
                    clean_tag = tag_str.strip("/[](){}:,; \t*~_")
                    lines.append(f"Tag '{clean_tag}' matches multiple candidates:")
                    first_suggestion = clean_tag
                    for idx, cand in enumerate(candidates):
                        cfg = (settings_manager.agents_config or AGENTS_CONFIG).get(cand, {})
                        cand_username = entity_resolver.get_username(cand)
                        cand_displayname = cfg.get("displayname", "") if isinstance(cfg, dict) else ""
                        if idx == 0:
                            first_suggestion = cand_username
                        if cand_displayname and cand_displayname != cand_username:
                            lines.append(f"• {cand_username} ({cand_displayname})")
                        else:
                            lines.append(f"• {cand_username}")
                    lines.append(f"\nPlease specify the exact agent name (e.g. '{first_suggestion}') to proceed.")
                warning_msg = "\n".join(lines)

                _track_in_flight(None)
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text=warning_msg,
                )
                return {
                    "ok": False,
                    "halted": True,
                    "reason": "ambiguous_agent",
                    "ambiguous_tags": ambiguous_tags,
                }

            unrecognized_tags = entity_resolver.detect_unrecognized_tags(ctx.raw_text_cleaned)
            if unrecognized_tags:
                logger.warning(
                    f"[ROUTER] Unrecognized agent tag(s) detected in user prompt for thread {ctx.thread_key}: {unrecognized_tags}. Halting turn."
                )
                lines = ["⚠️ *Unrecognized Agent Tag*:"]
                for tag_str in unrecognized_tags:
                    clean_tag = tag_str.strip("/[](){}:,; \t*~_")
                    lines.append(f"Tag '{clean_tag}' could not be matched to any active agent.")
                example_usernames = _get_example_agent_usernames(3)
                lines.append(f"\nPlease check the agent name or tag a valid agent (e.g. {example_usernames}) to proceed.")
                warning_msg = "\n".join(lines)

                _track_in_flight(None)
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text=warning_msg,
                )
                return {
                    "ok": False,
                    "halted": True,
                    "reason": "unrecognized_agent",
                    "unrecognized_tags": unrecognized_tags,
                }

            # Clear stale exhausted queue ([]) on new human turns so parse_agent_and_prompt re-initializes cleanly
            if thread_state_manager.has_remaining_agents_key(
                ctx.input.channel_id, ctx.input.thread_ts
            ) and not thread_state_manager.get_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts):
                logger.info(
                    f"[ROUTER] Clearing exhausted remaining_agents queue for new human prompt in thread {ctx.thread_key}."
                )
                thread_state_manager.clear_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts)

            # New human prompts reset any stale skill-priority tiers before routing
            # (/first, /open_debate, tagged, and normal workflow turns); the skill routing
            # block below re-populates them when the prompt requires agent skills.
            if not ctx.input.isolated_branch:
                thread_state_manager.clear_skill_priority_tiers(ctx.input.channel_id, ctx.input.thread_ts)

            # Captured by the skill routing block below so round_sequence keeps the pristine
            # workflow order instead of [first_speaker] + remaining_agents.
            workflow_round_seq: list[str] | None = None

            if getattr(ctx, "target_agent_override", None):
                agent_key = entity_resolver.resolve_internal_key(ctx.target_agent_override) or ctx.target_agent_override
                prompt = ctx.raw_text_cleaned
                was_explicit_target = True
            else:
                agent_key, prompt, was_explicit_target = parse_agent_and_prompt(
                    ctx.raw_text_cleaned, ctx.input.channel_id, ctx.input.thread_ts
                )
            ctx.agent_key = agent_key or ""
            ctx.prompt = prompt
            ctx.was_explicit_target = was_explicit_target
            _track_in_flight(ctx.agent_key)

            effective_excluded = {
                entity_resolver.resolve_internal_key(str(a)) or str(a)
                for a in thread_state_manager.get_excluded_agents(ctx.input.channel_id, ctx.input.thread_ts)
            }
            effective_included = list(
                dict.fromkeys(
                    entity_resolver.resolve_internal_key(str(a)) or str(a)
                    for a in thread_state_manager.get_included_agents(ctx.input.channel_id, ctx.input.thread_ts)
                )
            )

            first_act = next((a for a in ctx.actions if a.name == "first"), None)
            open_debate_act = next((a for a in ctx.actions if a.name == "open_debate"), None)
            tagged = entity_resolver.extract_tagged_agents(ctx.raw_text_cleaned)

            if first_act:
                target_name = directives.first_agent or first_act.params.get("first_agent")
                if not target_name:
                    msg = "⚠️ *Missing Agent*: Please specify an agent to start the debate.\n_Example: `/first [AgentName]` or `/first AgentName`_"
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": True, "halted": True, "action": "first"}

                resolved_first = (
                    None
                    if first_act.params.get("unresolved")
                    else entity_resolver.resolve_internal_key(target_name)
                )
                if not resolved_first:
                    msg = f"⚠️ *Unrecognized Agent*: Agent '{target_name}' could not be matched to any active agent.\n_Please check the agent name or use a valid agent._"
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": False, "halted": True, "reason": "unrecognized_agent", "action": "first"}

                if resolved_first in effective_excluded:
                    excluded_display = entity_resolver.get_username(resolved_first)
                    msg = f"⚠️ *Agent Excluded*: Agent '{excluded_display}' is excluded from this thread and cannot start the debate."
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": True, "halted": True, "reason": "agent_excluded", "action": "first"}

                ctx.agent_key = resolved_first
                ctx.prompt = ctx.raw_text_cleaned
                ctx.was_explicit_target = True
                _track_in_flight(ctx.agent_key)
                thread_state_manager.clear_custom_flow(ctx.input.channel_id, ctx.input.thread_ts)
                thread_state_manager.set_open_debate(ctx.input.channel_id, ctx.input.thread_ts, False)
                ctx.is_open_debate = False

                initial_pool = get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)
                remaining_pool = [a for a in initial_pool if a != ctx.agent_key and a not in effective_excluded]
                for inc in effective_included:
                    if inc not in remaining_pool and inc != ctx.agent_key:
                        remaining_pool.append(inc)
                thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, remaining_pool)

            elif open_debate_act:
                target_name = directives.open_debate_agent or open_debate_act.params.get("first_agent")
                if not target_name:
                    msg = "⚠️ *Missing Agent*: Please specify an agent to start the open debate.\n_Example: `/open_debate [AgentName]` or `/open_debate AgentName`_"
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": True, "halted": True, "action": "open_debate"}

                resolved_open = (
                    None
                    if open_debate_act.params.get("unresolved")
                    else entity_resolver.resolve_internal_key(target_name)
                )
                if not resolved_open:
                    msg = f"⚠️ *Unrecognized Agent*: Agent '{target_name}' could not be matched to any active agent.\n_Please check the agent name or use a valid agent._"
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": False, "halted": True, "reason": "unrecognized_agent", "action": "open_debate"}

                if resolved_open in effective_excluded:
                    excluded_display = entity_resolver.get_username(resolved_open)
                    msg = f"⚠️ *Agent Excluded*: Agent '{excluded_display}' is excluded from this thread and cannot start the debate."
                    _track_in_flight(None)
                    await post_sys_msg(channel_id=ctx.input.channel_id, thread_ts=ctx.input.thread_ts, text=msg)
                    return {"ok": True, "halted": True, "reason": "agent_excluded", "action": "open_debate"}

                ctx.agent_key = resolved_open
                ctx.prompt = ctx.raw_text_cleaned
                ctx.was_explicit_target = True
                _track_in_flight(ctx.agent_key)
                thread_state_manager.clear_custom_flow(ctx.input.channel_id, ctx.input.thread_ts)
                thread_state_manager.set_open_debate(ctx.input.channel_id, ctx.input.thread_ts, True)
                ctx.is_open_debate = True

                all_agents = get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)
                remaining_pool = [a for a in all_agents if a != ctx.agent_key and a not in effective_excluded]
                for inc in effective_included:
                    if inc not in remaining_pool and inc != ctx.agent_key:
                        remaining_pool.append(inc)
                thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, remaining_pool)

            elif tagged and not getattr(ctx, "target_agent_override", None):
                if effective_excluded:
                    tagged = [a for a in tagged if a not in effective_excluded]
                for inc in effective_included:
                    if inc not in tagged:
                        tagged.append(inc)

                if tagged:
                    ctx.agent_key = tagged[0]
                    _track_in_flight(ctx.agent_key)
                    remaining_tagged = [a for a in tagged if a != ctx.agent_key]
                    thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, remaining_tagged)
                    thread_state_manager.set_custom_flow(ctx.input.channel_id, ctx.input.thread_ts, True)
                    thread_state_manager.set_open_debate(ctx.input.channel_id, ctx.input.thread_ts, False)
                    ctx.is_open_debate = False
                    ctx.was_explicit_target = True
                else:
                    logger.warning(
                        f"[ROUTER] All tagged agents in thread {ctx.thread_key} were excluded. Halting turn."
                    )
                    warning_msg = (
                        "⚠️ *All tagged agents were excluded*: None of the specified agents can respond to this request."
                    )
                    _track_in_flight(None)
                    await post_sys_msg(
                        channel_id=ctx.input.channel_id,
                        thread_ts=ctx.input.thread_ts,
                        text=warning_msg,
                    )
                    return {
                        "ok": True,
                        "halted": True,
                        "reason": "all_tagged_agents_excluded",
                    }
            else:
                if not ctx.input.isolated_branch:
                    thread_state_manager.clear_custom_flow(ctx.input.channel_id, ctx.input.thread_ts)
                    thread_state_manager.set_open_debate(ctx.input.channel_id, ctx.input.thread_ts, False)
                ctx.is_open_debate = False
                branch_remaining = getattr(ctx, "branch_remaining", None)
                if ctx.input.isolated_branch and branch_remaining is not None:
                    # Scatter branch: compute from the branch-local pre-scatter snapshot, never write back (DA-204)
                    curr_remaining = list(branch_remaining)
                else:
                    curr_remaining = thread_state_manager.get_remaining_agents(
                        ctx.input.channel_id, ctx.input.thread_ts, default=get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)
                    )
                if getattr(ctx, "target_agent_override", None) and curr_remaining:
                    if ctx.agent_key in curr_remaining:
                        curr_remaining.remove(ctx.agent_key)
                if effective_excluded:
                    curr_remaining = [a for a in curr_remaining if a not in effective_excluded]
                for inc in effective_included:
                    if inc not in curr_remaining and inc != ctx.agent_key:
                        curr_remaining.append(inc)

                if ctx.input.isolated_branch:
                    ctx.remaining = curr_remaining
                else:
                    thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, curr_remaining)
                if ctx.agent_key in effective_excluded:
                    if curr_remaining:
                        ctx.agent_key = curr_remaining.pop(0)
                        _track_in_flight(ctx.agent_key)
                        if ctx.input.isolated_branch:
                            ctx.remaining = curr_remaining
                        else:
                            thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, curr_remaining)
                    else:
                        logger.warning(
                            f"[ROUTER] Agent '{ctx.agent_key}' and all remaining agents in thread {ctx.thread_key} are excluded. Halting turn."
                        )
                        excluded_display = entity_resolver.get_username(ctx.agent_key)
                        warning_msg = f"⚠️ *Agent Excluded*: Agent '{excluded_display}' was excluded and no other agents are available to continue."
                        _track_in_flight(None)
                        await post_sys_msg(
                            channel_id=ctx.input.channel_id,
                            thread_ts=ctx.input.thread_ts,
                            text=warning_msg,
                        )
                        return {
                            "ok": True,
                            "halted": True,
                            "reason": "all_agents_excluded",
                        }

                # --- Pure Skill Task Chain Filtering & Prioritization ---
                skill_reg = getattr(self.deps, "skill_registry", None)
                if skill_reg is None:
                    from core.registry import get_skill_registry

                    skill_reg = get_skill_registry()

                required_agent_skills: set[str] = set()
                file_skill_name: str | None = None
                if ctx.is_file_req:
                    file_skill = skill_reg.get_file_handler_skill()
                    file_skill_name = file_skill.name if file_skill else "document_reader"
                    required_agent_skills.add(file_skill_name)

                if hasattr(ctx, "actions") and ctx.actions:
                    known_skills = {s.name for s in skill_reg.get_agent_skills()}
                    for act in ctx.actions:
                        if act.name in known_skills:
                            required_agent_skills.add(act.name)

                global_skill_names = set(skill_reg.get_global_skills())
                required_agent_skills = required_agent_skills - global_skill_names

                if required_agent_skills:
                    from core.config import is_slack_admin
                    from config_store.app_settings import is_filter_unauthorized_skill_agents_enabled
                    from services.thread_skills_store import thread_skills_manager

                    is_caller_admin = is_slack_admin(getattr(ctx.input, "user_id", None))
                    agents_map = getattr(settings_manager, "agents_config", None) or AGENTS_CONFIG
                    active_thread_skills = thread_skills_manager.get_active_skills(
                        ctx.input.channel_id, ctx.input.thread_ts
                    )

                    chain_candidates = [ctx.agent_key] + [a for a in curr_remaining if a != ctx.agent_key]
                    full_chain = []
                    for c in chain_candidates:
                        if c and c not in full_chain:
                            full_chain.append(c)

                    fully_authorized: list[str] = []
                    partially_authorized: list[tuple[int, int, int, str]] = []
                    unauthorized_chain: list[str] = []
                    agent_matched_skills: dict[str, set[str]] = {}

                    for idx, ag in enumerate(full_chain):
                        base_skills = list(
                            agents_map.get(ag, {}).get("skills")
                            or settings_manager.get_agent_skills(ag)
                            or []
                        )
                        active_agent_skills = thread_skills_manager.get_active_agent_skills(
                            ctx.input.channel_id, ctx.input.thread_ts, ag
                        )
                        all_candidate_skills = list(
                            dict.fromkeys(base_skills + list(global_skill_names) + active_thread_skills + active_agent_skills)
                        )
                        thread_granted = set(active_thread_skills) | set(active_agent_skills)
                        filtered = skill_reg.filter_skills_for_caller(
                            all_candidate_skills,
                            is_admin=is_caller_admin,
                            thread_granted_skills=thread_granted,
                        )
                        ag_auth_skills = set(filtered if isinstance(filtered, list) else all_candidate_skills)
                        matched_skills = ag_auth_skills & required_agent_skills
                        agent_matched_skills[ag] = set(matched_skills)
                        if ag_auth_skills >= required_agent_skills:
                            fully_authorized.append(ag)
                        elif matched_skills:
                            has_file_skill = 0 if (file_skill_name and file_skill_name in ag_auth_skills) else 1
                            partially_authorized.append((has_file_skill, -len(matched_skills), idx, ag))
                        else:
                            unauthorized_chain.append(ag)

                    partially_authorized.sort(key=lambda item: (item[0], item[1], item[2]))
                    authorized_chain: list[str] = fully_authorized + [item[3] for item in partially_authorized]

                    # Workflow topology snapshot for phase partitioning; end_chain closers are
                    # anchored at the tail in SANDWICH / SCATTER_GATHER unless they hold an
                    # otherwise-uncovered required skill.
                    from config_store.agent_settings import get_arbitrator_agent, get_challenger_agent

                    wf_snap = thread_state_manager.get_workflow_snapshot(ctx.input.channel_id, ctx.input.thread_ts)
                    mode = (wf_snap.get("mode") if wf_snap else None) or settings_manager.get_orchestration_mode()
                    mode_val = mode.value if isinstance(mode, OrchestrationMode) else str(mode)
                    sandwich_cfg = (wf_snap.get("sandwich_config") if wf_snap else None) or settings_manager.get_sandwich_config() or {}
                    fixed_cfg = (wf_snap.get("fixed_config") if wf_snap else None) or settings_manager.get_fixed_config() or {}
                    anchor_end_chain = (
                        set(sandwich_cfg.get("end_chain", []) or [])
                        if mode_val.lower() in (OrchestrationMode.SANDWICH.value, OrchestrationMode.SCATTER_GATHER.value)
                        else set()
                    )
                    standby_set = {k for k in (get_challenger_agent(), get_arbitrator_agent()) if k}
                    orchestrator = SandwichOrchestrator(
                        mode=mode,
                        start_chain=sandwich_cfg.get("start_chain", []) or [],
                        end_chain=sandwich_cfg.get("end_chain", []) or [],
                        fixed_chain=fixed_cfg.get("chain", []) or [],
                        agents_map=agents_map,
                        standby_agents=standby_set,
                    )

                    filter_on = is_filter_unauthorized_skill_agents_enabled()
                    skills_fmt = ", ".join(f"'{s}'" for s in sorted(required_agent_skills))
                    unauth_names = ", ".join(agents_map.get(a, {}).get("username", a) for a in unauthorized_chain)
                    auth_names = ", ".join(agents_map.get(a, {}).get("username", a) for a in authorized_chain)

                    if filter_on and getattr(ctx, "is_pure_skill_task", False):
                        if not authorized_chain:
                            hint = skill_reg.get_skill_resolution_hint(
                                list(required_agent_skills),
                                channel_id=ctx.input.channel_id,
                                thread_ts=ctx.input.thread_ts,
                            )
                            logger.warning(
                                f"[ROUTER] 0 agents in active chain {full_chain} authorized for skill(s) {required_agent_skills}. Halting turn."
                            )
                            notice_msg = (
                                f"ℹ️ *Skill Routing Filter*: Filtered out unauthorized agent(s) (*{unauth_names}*) lacking required skill(s): {skills_fmt}. "
                                f"No agents in the active workflow are authorized for this skill.\n{hint}"
                            )
                            _track_in_flight(None)
                            await post_sys_msg(
                                channel_id=ctx.input.channel_id,
                                thread_ts=ctx.input.thread_ts,
                                text=notice_msg,
                            )
                            thread_state_manager.clear_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts)
                            thread_state_manager.clear_skill_priority_tiers(ctx.input.channel_id, ctx.input.thread_ts)
                            return {
                                "ok": True,
                                "halted": True,
                                "reason": "no_skill_authorized_agents_in_chain",
                            }
                        else:
                            if unauthorized_chain:
                                logger.info(
                                    f"[ROUTER] Pure skill task: filtering out unauthorized agents {unauthorized_chain}. Routing to authorized {authorized_chain}."
                                )
                                notice_msg = (
                                    f"ℹ️ *Skill Routing Filter*: Filtering out unauthorized agent(s) (*{unauth_names}*) lacking required skill(s): {skills_fmt}. "
                                    f"Routing to authorized agent(s): *{auth_names}*."
                                )
                                await post_sys_msg(
                                    channel_id=ctx.input.channel_id,
                                    thread_ts=ctx.input.thread_ts,
                                    text=notice_msg,
                                )
                            # Preserve workflow order within the authorized-only pool instead of
                            # flattening authorized_chain; tiers only steer who speaks first.
                            authorized_set = set(authorized_chain)
                            filtered_pool = [a for a in full_chain if a in authorized_set]
                            pure_tiers = _build_skill_priority_tiers(
                                full_chain=filtered_pool,
                                agent_matched_skills=agent_matched_skills,
                                required_agent_skills=required_agent_skills,
                                file_skill_name=file_skill_name,
                                anchor_end_chain=anchor_end_chain,
                            )
                            partitions_pool = bool(pure_tiers) and (
                                len(pure_tiers) > 1 or set(pure_tiers[0]) != set(filtered_pool)
                            )
                            persisted_pure_tiers = pure_tiers if partitions_pool else []
                            thread_state_manager.set_skill_priority_tiers(
                                ctx.input.channel_id, ctx.input.thread_ts, persisted_pure_tiers
                            )
                            first_speaker = orchestrator.select_first_speaker(
                                filtered_pool,
                                is_open_debate=ctx.is_open_debate,
                                skill_priority_tiers=persisted_pure_tiers,
                            )
                            ctx.agent_key = first_speaker or filtered_pool[0]
                            _track_in_flight(ctx.agent_key)
                            curr_remaining = [a for a in filtered_pool if a != ctx.agent_key]
                            thread_state_manager.set_remaining_agents(
                                ctx.input.channel_id, ctx.input.thread_ts, curr_remaining
                            )
                            workflow_round_seq = list(filtered_pool)
                    else:
                        # Toggle is OFF or mixed skill+debate task: skill-authorized agents speak
                        # first via persisted priority tiers, while remaining_agents keeps the
                        # pristine workflow order (start_chain -> middle -> end_chain).
                        priority_tiers = _build_skill_priority_tiers(
                            full_chain=full_chain,
                            agent_matched_skills=agent_matched_skills,
                            required_agent_skills=required_agent_skills,
                            file_skill_name=file_skill_name,
                            anchor_end_chain=anchor_end_chain,
                        )
                        thread_state_manager.set_skill_priority_tiers(
                            ctx.input.channel_id, ctx.input.thread_ts, priority_tiers
                        )
                        first_speaker = orchestrator.select_first_speaker(
                            full_chain,
                            is_open_debate=ctx.is_open_debate,
                            skill_priority_tiers=priority_tiers,
                        )
                        if first_speaker:
                            ctx.agent_key = first_speaker
                            _track_in_flight(ctx.agent_key)
                            curr_remaining = [a for a in full_chain if a != first_speaker]
                            if first_speaker not in (full_chain[0],):
                                logger.info(
                                    f"[ROUTER] Skill priority tiers {priority_tiers} designate {first_speaker} first; "
                                    f"remaining_agents stays in workflow order {curr_remaining}."
                                )
                            thread_state_manager.set_remaining_agents(
                                ctx.input.channel_id, ctx.input.thread_ts, curr_remaining
                            )
                        workflow_round_seq = list(full_chain)

            # Save and maintain round sequence for multi-round debate topologies
            if tagged and not (first_act or open_debate_act):
                current_seq = [ctx.agent_key] + [a for a in tagged if a != ctx.agent_key]
            elif workflow_round_seq is not None:
                # Skill routing captured the pristine workflow order; keep round_sequence
                # un-mangled so Round 2+ and follow-up prompts restart from start_chain.
                current_seq = list(workflow_round_seq)
            elif ctx.agent_key:
                current_seq = [ctx.agent_key] + thread_state_manager.get_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts)
            else:
                stored_seq = thread_state_manager.get_round_sequence(ctx.input.channel_id, ctx.input.thread_ts)
                current_seq = stored_seq or get_initial_agents(ctx.input.channel_id, ctx.input.thread_ts)

            if effective_excluded:
                current_seq = [a for a in current_seq if a not in effective_excluded]
            for inc in effective_included:
                if inc not in current_seq:
                    current_seq.append(inc)

            rounds_act = next((a for a in ctx.actions if a.name == "rounds"), None)
            if rounds_act:
                if not ctx.prompt or not ctx.raw_text_cleaned:
                    ctx.prompt = "Please continue the discussion for the next round based on the arguments so far."
                    ctx.raw_text_cleaned = ctx.prompt

                if not ctx.agent_key and current_seq:
                    ctx.agent_key = current_seq[0]
                    ctx.was_explicit_target = False
                    _track_in_flight(ctx.agent_key)
                    thread_state_manager.set_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts, current_seq[1:])

            if current_seq:
                thread_state_manager.set_round_sequence(ctx.input.channel_id, ctx.input.thread_ts, current_seq)

            if ctx.is_file_req:
                skill_registry = getattr(self.deps, "skill_registry", None)
                if skill_registry is None:
                    from core.registry import get_skill_registry

                    skill_registry = get_skill_registry()

                from pipeline.directive_parser.parser import _is_file_read_action

                file_skill = skill_registry.get_file_handler_skill()
                file_skill_name = file_skill.name if file_skill else None
                # Select file_action exclusively from file-read actions — never document_authoring.
                # This closes the RBAC leak where an agent holding document_authoring without
                # document_reader could receive pre-loaded contents of an existing file.
                file_action = next(
                    (
                        a.name
                        for a in getattr(ctx, "actions", [])
                        if _is_file_read_action(a, skill_registry)
                    ),
                    file_skill_name,
                )
                required_skill = file_action

                # Plan 299 (T-1.3): canonicalize authorized_agents to internal keys so
                # display-name aliases (e.g. Slack tags) compare equal to agent_key
                # everywhere downstream; set_file_context re-canonicalizes as a safety net.
                if tagged:
                    authorized_agents = {
                        entity_resolver.resolve_internal_key(str(a)) or str(a) for a in tagged
                    }
                elif ctx.was_explicit_target:
                    authorized_agents = {
                        entity_resolver.resolve_internal_key(str(ctx.agent_key)) or str(ctx.agent_key)
                    }
                else:
                    authorized_agents = None

                chosen_file = resolve_target_file(ctx.thread_files, ctx.target_filename)
                if chosen_file:
                    if chosen_file.get("is_resource_file"):
                        source_tool = "read_document"
                        logger.info(
                            f"[ROUTER] Target file '{chosen_file.get('name')}' resolved from default resources directory."
                        )
                        import json

                        from core.domain import SYSTEM_PRINCIPAL
                        from services.local_tools import read_document

                        resource_rel_path = chosen_file.get("rel_path", chosen_file.get("name", ""))
                        doc_res_json = await asyncio.to_thread(
                            read_document,
                            resource_rel_path,
                            principal=SYSTEM_PRINCIPAL,
                        )
                        try:
                            doc_data = json.loads(doc_res_json)
                        except (json.JSONDecodeError, TypeError, ValueError) as e:
                            doc_data = {"error": f"Failed to parse read_document output: {e}"}

                        if "error" not in doc_data:
                            dl_res = {
                                "ok": True,
                                "file_name": chosen_file.get("name"),
                                "content": doc_data.get("content", ""),
                                "size": chosen_file.get("size", 0),
                                "truncated": False,
                                "rel_path": resource_rel_path,
                            }
                        else:
                            dl_res = {
                                "ok": False,
                                "file_name": chosen_file.get("name"),
                                "size": chosen_file.get("size", 0),
                                "error": doc_data.get("error"),
                                "rel_path": resource_rel_path,
                            }
                    else:
                        source_tool = "download_slack_file"
                        logger.info(
                            f"[ROUTER] User requested file reading for thread {ctx.thread_key}. Downloading file: {chosen_file.get('name')}"
                        )
                        download_file_fn = getattr(self.deps, "download_file_fn", None) or download_slack_file
                        dl_res = await download_file_fn(chosen_file)

                    if dl_res.get("ok"):
                        raw_content = str(dl_res.get("content", "") or "")
                        screening_method: str | None = None
                        # Plan 299 (T-1.1): screen unconditionally — an attacker-controlled file
                        # starting with "[Error"/"[No attached file" must NOT bypass guardrail
                        # screening. Genuine download/read errors take the else: branch below.
                        if raw_content and raw_content.strip():
                            from services.security.guardrail import guardrail_service

                            screening = await guardrail_service.screen_untrusted_tool_output(source_tool, raw_content)
                            raw_content = screening.sanitized_content
                            screening_method = screening.method

                        thread_state_manager.set_file_context(
                            ctx.input.channel_id,
                            ctx.input.thread_ts,
                            {
                                "file_name": dl_res.get("file_name", chosen_file.get("name")),
                                "content": raw_content,
                                "size": dl_res.get("size", 0),
                                "truncated": dl_res.get("truncated", False),
                                "authorized_agents": authorized_agents,
                                "required_skill": required_skill,
                                "rel_path": dl_res.get("rel_path"),
                                "screening_method": screening_method,
                            },
                        )
                    else:
                        thread_state_manager.set_file_context(
                            ctx.input.channel_id,
                            ctx.input.thread_ts,
                            {
                                "file_name": chosen_file.get("name", "unknown"),
                                "content": f"[Error reading file: {dl_res.get('error')}]",
                                "size": chosen_file.get("size", 0),
                                "truncated": False,
                                "authorized_agents": authorized_agents,
                                "required_skill": required_skill,
                                "rel_path": dl_res.get("rel_path"),
                            },
                        )
                else:
                    if ctx.target_filename:
                        logger.warning(
                            f"[ROUTER] Requested file '{ctx.target_filename}' was not found in thread {ctx.thread_key} or agents_resources directory"
                        )
                    else:
                        logger.warning(
                            f"[ROUTER] User requested file reading but no files were found in thread {ctx.thread_key}"
                        )
                    # If this was a knowledge base / RAG request or a document-authoring
                    # request with no file-read action, do NOT set a phantom Slack file context!
                    _ctx_actions = getattr(ctx, "actions", [])
                    _has_kb_rag = any(a.name == "knowledge_base_rag" for a in _ctx_actions)
                    _has_doc_authoring = any(a.name == "document_authoring" for a in _ctx_actions)
                    _has_file_read = any(_is_file_read_action(a, skill_registry) for a in _ctx_actions)
                    if _has_kb_rag or (_has_doc_authoring and not _has_file_read):
                        logger.info(
                            f"[ROUTER] Non-file-read action(s) active (knowledge_base_rag={_has_kb_rag}, "
                            f"document_authoring={_has_doc_authoring}); skipping phantom Slack file context for '{ctx.target_filename}'."
                        )
                        ctx.is_file_req = False
                        thread_state_manager.clear_file_context(ctx.input.channel_id, ctx.input.thread_ts)
                    else:
                        thread_state_manager.set_file_context(
                            ctx.input.channel_id,
                            ctx.input.thread_ts,
                            {
                                "file_name": ctx.target_filename or "unknown",
                                "content": "[No attached file found in this Slack thread to read.]",
                                "size": 0,
                                "truncated": False,
                                "authorized_agents": authorized_agents,
                                "required_skill": required_skill,
                                "rel_path": None,
                            },
                        )
            else:
                thread_state_manager.clear_file_context(ctx.input.channel_id, ctx.input.thread_ts)
        else:
            ctx.raw_text_cleaned = ctx.input.raw_text
            target_override = getattr(ctx, "target_agent_override", None)
            excluded = thread_state_manager.get_excluded_agents(ctx.input.channel_id, ctx.input.thread_ts)
            # Plan 299 (T-3.1): canonicalize the excluded set ONCE so the override and
            # fallback comparisons below are like-for-like internal keys (display-name
            # aliases of an excluded agent are still detected).
            excluded_canon = {
                entity_resolver.resolve_internal_key(str(a)) or str(a) for a in excluded
            }
            resolved_override = entity_resolver.resolve_internal_key(target_override) if target_override else None

            if resolved_override and resolved_override not in excluded_canon:
                ctx.agent_key = resolved_override
                ctx.prompt = ctx.input.raw_text
                ctx.was_explicit_target = True
                _track_in_flight(ctx.agent_key)
                if not getattr(ctx.input, "isolated_branch", False):
                    for rem_item in list(thread_state_manager.get_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts)):
                        if rem_item == ctx.agent_key or (entity_resolver.resolve_internal_key(rem_item) or rem_item) == ctx.agent_key:
                            thread_state_manager.remove_remaining_agent(ctx.input.channel_id, ctx.input.thread_ts, rem_item)
            elif getattr(ctx.input, "isolated_branch", False):
                # Plan 299 (T-3.1): an excluded override must NOT run on an isolated
                # branch either — halt cleanly with no agent instead of executing it.
                if resolved_override and resolved_override in excluded_canon:
                    ctx.agent_key = ""
                    ctx.prompt = ctx.input.raw_text
                    ctx.was_explicit_target = False
                    _track_in_flight(None)
                else:
                    resolved_fallback = (
                        resolved_override or target_override
                        if target_override
                        else None
                    )
                    ctx.agent_key = resolved_fallback or ""
                    ctx.prompt = ctx.input.raw_text
                    ctx.was_explicit_target = bool(resolved_fallback)
                    _track_in_flight(ctx.agent_key)
            else:
                agent_key, prompt, was_explicit_target = parse_agent_and_prompt(
                    ctx.raw_text_cleaned, ctx.input.channel_id, ctx.input.thread_ts
                )
                # DEEP-229 (T-3.3): compare against the canonical form of excluded agents so
                # alias spellings of an excluded nomination are still detected.
                if agent_key and (entity_resolver.resolve_internal_key(str(agent_key)) or str(agent_key)) in excluded_canon:
                    remaining = thread_state_manager.get_remaining_agents(ctx.input.channel_id, ctx.input.thread_ts)
                    # R3-2 / DEEP-229: filter the fallback pool against the canonical excluded set,
                    # not the raw alias spellings, so an excluded agent referenced by a display
                    # name (e.g. "Sceptic" vs "agent-10003") is never selected as eligible[0].
                    eligible = [
                        a
                        for a in remaining
                        if (entity_resolver.resolve_internal_key(str(a)) or str(a)) not in excluded_canon
                    ]
                    agent_key = eligible[0] if eligible else None
                    # DEEP-229 (T-3.3): remove the fallback speaker (plus canonical aliases)
                    # from remaining_agents so it is never executed twice consecutively.
                    if agent_key:
                        canon_selected = entity_resolver.resolve_internal_key(str(agent_key)) or str(agent_key)
                        for rem_item in list(remaining):
                            if rem_item == agent_key or (
                                entity_resolver.resolve_internal_key(str(rem_item)) or str(rem_item)
                            ) == canon_selected:
                                thread_state_manager.remove_remaining_agent(
                                    ctx.input.channel_id, ctx.input.thread_ts, rem_item
                                )
                        # Plan 299 (T-3.1): assign the CANONICAL key (not the raw alias)
                        # so downstream consumers — in-flight tracking, HITL, audits —
                        # never observe a display-name spelling as the active speaker.
                        agent_key = canon_selected
                ctx.agent_key = agent_key or ""
                ctx.prompt = prompt
                ctx.was_explicit_target = was_explicit_target
                _track_in_flight(ctx.agent_key)

            ctx.thread_language = thread_state_manager.get_language(ctx.input.channel_id, ctx.input.thread_ts) or "English"
            ctx.is_open_debate = thread_state_manager.is_open_debate(ctx.input.channel_id, ctx.input.thread_ts)
            ctx.is_pure_skill_task = thread_state_manager.get_is_pure_skill_task(
                ctx.input.channel_id, ctx.input.thread_ts
            )

        if not ctx.agent_key:
            logger.info(f"[ROUTER] No agent available to speak in thread {ctx.thread_key}. Halting turn.")
            _track_in_flight(None)
            enabled = settings_manager.get_enabled_agents()
            if not enabled:
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text="⚠️ *No Agents Enabled*: There are currently no enabled agents in the panel to respond.",
                )
            elif not ctx.input.is_bot_trigger:
                await post_sys_msg(
                    channel_id=ctx.input.channel_id,
                    thread_ts=ctx.input.thread_ts,
                    text="⚠️ *No Agent Available*: No eligible agent is currently available to respond in this thread.",
                )
            return {
                "ok": True,
                "halted": True,
                "reason": "no_agents_available",
            }

        return None
