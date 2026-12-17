"""
Plan 274 tests: skill-authorized priority tiers decoupled from workflow queue order.

Covers the Bug_Analysis_1.md Sandwich + web_research scenario, set-based phase
partitioning in SandwichOrchestrator, end_chain anchoring, tier computation,
persistence (thread_sessions.skill_priority_tiers), wiring through context_prep /
resume_from_checkpoint / post_record 503 handling / convergence guard.
"""

from __future__ import annotations

import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.config import AGENTS_CONFIG
from core.models import ActionDirective
from pipeline.directive_parser.parser import ParsedDirectives
from pipeline.orchestrator import SandwichOrchestrator
from orchestration.stages.validation import _build_skill_priority_tiers
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline

# Bug_Analysis_1.md topology: default_sandwich with these chains over the 17-agent panel.
START_CHAIN = ["agent-10005", "agent-10001", "agent-10007"]
END_CHAIN = ["agent-10008", "agent-10003", "agent-10015"]
MIDDLE_POOL = [
    "agent-10002", "agent-10004", "agent-10006", "agent-10009", "agent-10010",
    "agent-10011", "agent-10012", "agent-10013", "agent-10014", "agent-10016", "agent-10017",
]
FULL_CHAIN = START_CHAIN + MIDDLE_POOL + END_CHAIN
# web_research holders per config/settings/agent_settings.json (10015 is an end_chain closer).
WEB_RESEARCH_HOLDERS = {"agent-10009", "agent-10010", "agent-10011", "agent-10015", "agent-10016", "agent-10017"}
PRIORITY_MIDDLE = ["agent-10009", "agent-10010", "agent-10011", "agent-10016", "agent-10017"]


def _sandwich_snapshot() -> dict:
    return {
        "workflow_id": "default_sandwich",
        "mode": "sandwich",
        "sandwich_config": {"start_chain": list(START_CHAIN), "end_chain": list(END_CHAIN)},
        "fixed_config": {"chain": []},
        "source": "thread_snapshot",
    }


def _bug_orchestrator() -> SandwichOrchestrator:
    return SandwichOrchestrator(
        mode="sandwich",
        start_chain=list(START_CHAIN),
        end_chain=list(END_CHAIN),
        agents_map=AGENTS_CONFIG,
        standby_agents={"Challenger", "Arbitrator"},
    )


# ==============================================================================
# 1. Tier computation (_build_skill_priority_tiers)
# ==============================================================================

def test_build_tiers_end_chain_anchored_when_start_middle_cover_skill():
    matched = {a: {"web_research"} for a in WEB_RESEARCH_HOLDERS}
    tiers = _build_skill_priority_tiers(
        full_chain=list(FULL_CHAIN),
        agent_matched_skills=matched,
        required_agent_skills={"web_research"},
        file_skill_name=None,
        anchor_end_chain=set(END_CHAIN),
    )
    assert tiers == [PRIORITY_MIDDLE]
    assert "agent-10015" not in [a for tier in tiers for a in tier]


def test_build_tiers_end_chain_fallback_when_only_closer_holds_skill():
    tiers = _build_skill_priority_tiers(
        full_chain=list(FULL_CHAIN),
        agent_matched_skills={"agent-10015": {"web_research"}},
        required_agent_skills={"web_research"},
        file_skill_name=None,
        anchor_end_chain=set(END_CHAIN),
    )
    assert tiers == [["agent-10015"]]


def test_build_tiers_multi_skill_ordering_fully_then_file_then_count():
    chain = ["agent-10009", "agent-10010", "agent-10011"]
    matched = {
        "agent-10009": {"s1", "s2"},
        "agent-10010": {"s1"},
        "agent-10011": {"s2"},
    }
    tiers = _build_skill_priority_tiers(
        full_chain=chain,
        agent_matched_skills=matched,
        required_agent_skills={"s1", "s2"},
        file_skill_name="s1",
        anchor_end_chain=set(),
    )
    assert tiers == [["agent-10009"], ["agent-10010"], ["agent-10011"]]

    tiers_s2_file = _build_skill_priority_tiers(
        full_chain=chain,
        agent_matched_skills=matched,
        required_agent_skills={"s1", "s2"},
        file_skill_name="s2",
        anchor_end_chain=set(),
    )
    assert tiers_s2_file == [["agent-10009"], ["agent-10011"], ["agent-10010"]]


def test_build_tiers_drops_agents_without_matched_skills():
    tiers = _build_skill_priority_tiers(
        full_chain=list(FULL_CHAIN),
        agent_matched_skills={"agent-10009": {"web_research"}},
        required_agent_skills={"web_research"},
        file_skill_name=None,
        anchor_end_chain=set(END_CHAIN),
    )
    assert tiers == [["agent-10009"]]


# ==============================================================================
# 2. SandwichOrchestrator: set-based partitioning + skill-priority pass
# ==============================================================================

def test_bug_scenario_phase_walk_with_skill_priority_tiers():
    orch = _bug_orchestrator()
    tiers = [list(PRIORITY_MIDDLE)]

    # Turn 1 selects the first skill-authorized middle agent
    assert orch.select_first_speaker(FULL_CHAIN, skill_priority_tiers=tiers) == "agent-10009"

    remaining = [a for a in FULL_CHAIN if a != "agent-10009"]

    # While 2+ priority middle agents remain: free nomination among ONLY them
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    assert designated is None
    assert set(eligible) == {"agent-10010", "agent-10011", "agent-10016", "agent-10017"}
    assert "agent-10002" not in eligible
    assert "agent-10005" not in eligible
    assert "agent-10015" not in eligible

    # Pop priority agents until the last one is designated deterministically
    for agent in ["agent-10010", "agent-10011", "agent-10016"]:
        remaining.remove(agent)
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    assert designated == "agent-10017"
    assert eligible == ["agent-10017"]
    remaining.remove("agent-10017")

    # Tiers drained -> start_chain forced in workflow order
    for expected in ["agent-10005", "agent-10001", "agent-10007"]:
        designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
        assert designated == expected
        assert eligible == [expected]
        remaining.remove(expected)

    # Start drained -> free nomination among only the remaining unauthorized middle agents
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    assert designated is None
    assert set(eligible) == {"agent-10002", "agent-10004", "agent-10006", "agent-10012", "agent-10013", "agent-10014"}
    assert "agent-10008" not in eligible
    assert "agent-10015" not in eligible

    for agent in ["agent-10002", "agent-10004", "agent-10006", "agent-10012", "agent-10013"]:
        remaining.remove(agent)
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    assert designated == "agent-10014"
    assert eligible == ["agent-10014"]
    remaining.remove("agent-10014")

    # Middle emptied -> end_chain forced in order
    for expected in ["agent-10008", "agent-10003", "agent-10015"]:
        designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
        assert designated == expected
        assert eligible == [expected]
        remaining.remove(expected)
    assert remaining == []


def test_start_chain_tier_overlap_forces_start_member_then_free_middle_then_rest():
    orch = _bug_orchestrator()
    # Tier overlaps start_chain: S2 (agent-10001) plus middle agents
    tiers = [["agent-10001", "agent-10002", "agent-10004"]]

    assert orch.select_first_speaker(FULL_CHAIN, skill_priority_tiers=tiers) == "agent-10001"

    remaining = [a for a in FULL_CHAIN if a != "agent-10001"]
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    assert designated is None
    assert eligible == ["agent-10002", "agent-10004"]

    remaining.remove("agent-10002")
    remaining.remove("agent-10004")
    # Tier drained -> normal sandwich resumes: S1 -> S3 (no duplicate S2) -> middle -> end
    for expected in ["agent-10005", "agent-10007"]:
        designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
        assert designated == expected
        assert eligible == [expected]
        remaining.remove(expected)


def test_end_chain_fallback_speaks_first_and_is_not_repeated():
    orch = _bug_orchestrator()
    tiers = [["agent-10015"]]  # only the Revisor (end_chain) holds the required skill
    assert orch.select_first_speaker(FULL_CHAIN, skill_priority_tiers=tiers) == "agent-10015"

    remaining = [a for a in FULL_CHAIN if a != "agent-10015"]
    designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
    # Tier drained after 10015 spoke -> start chain first, 10015 not repeated
    assert designated == "agent-10005"
    assert eligible == ["agent-10005"]
    while remaining:
        designated, eligible = orch.get_phase_info(remaining, skill_priority_tiers=tiers)
        assert "agent-10015" not in eligible
        remaining.remove(designated or eligible[0])


def test_fixed_mode_skill_priority_deterministic_order():
    fixed_chain = ["agent-10001", "agent-10002", "agent-10003", "agent-10004", "agent-10005"]
    orch = SandwichOrchestrator(
        mode="fixed",
        fixed_chain=fixed_chain,
        agents_map=AGENTS_CONFIG,
    )
    tiers = [["agent-10002", "agent-10004"]]

    order = []
    remaining = list(fixed_chain)
    while remaining:
        speaker = orch.select_first_speaker(remaining, skill_priority_tiers=tiers)
        order.append(speaker)
        remaining.remove(speaker)
    assert order == ["agent-10002", "agent-10004", "agent-10001", "agent-10003", "agent-10005"]


def test_standby_handoff_precedence_over_skill_priority_tiers():
    from config_store.agent_settings import get_arbitrator_agent

    arbitrator_key = get_arbitrator_agent()
    orch = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10005"],
        end_chain=["agent-10015"],
        agents_map=AGENTS_CONFIG,
    )
    pool = [arbitrator_key, "agent-10009", "agent-10005"]
    designated, eligible = orch.get_phase_info(pool, skill_priority_tiers=[["agent-10009"]])
    assert designated == arbitrator_key
    assert eligible == [arbitrator_key]


def test_reentrant_start_and_end_chain_opens_and_closes_properly():
    """An agent in BOTH start_chain and end_chain opens the debate from its start-chain
    copy; the surviving copy closes it only after start+middle are drained."""
    orch = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10008", "agent-10005"],
        end_chain=["agent-10008"],
    )
    initial_seq = ["agent-10008", "agent-10005", "agent-10011", "agent-10001", "agent-10008"]
    assert orch.select_first_speaker(initial_seq) == "agent-10008"
    assert orch.get_phase_info(initial_seq) == ("agent-10008", ["agent-10008"])

    # Opening agent-10008 popped -> start_chain[1] is forced; the closing 10008 is NOT selected
    rem = initial_seq[1:]
    assert orch.get_phase_info(rem) == ("agent-10005", ["agent-10005"])

    # Start drained -> free middle nomination; the closing 10008 is NOT eligible
    rem = ["agent-10011", "agent-10001", "agent-10008"]
    assert orch.get_phase_info(rem) == (None, ["agent-10011", "agent-10001"])

    # Only the closing copy remains -> forced as end_chain
    rem = ["agent-10008"]
    assert orch.get_phase_info(rem) == ("agent-10008", ["agent-10008"])

    # Single-agent re-entrant chain: opening copy runs before middle, closing copy after
    orch_single = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10008"],
        end_chain=["agent-10008"],
    )
    remaining = ["agent-10008", "agent-10011", "agent-10008"]
    order = []
    while remaining:
        speaker = orch_single.select_first_speaker(remaining)
        order.append(speaker)
        remaining.remove(speaker)
    assert order == ["agent-10008", "agent-10011", "agent-10008"]


def test_mangled_start_and_end_chain_respects_configured_chain_order():
    """A mangled pool must still walk start_chain -> middle -> end_chain in configured order."""
    orch = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10005", "agent-10001"],
        end_chain=["agent-10008", "agent-10015"],
    )
    remaining = ["agent-10015", "agent-10001", "agent-10005", "agent-10011", "agent-10008"]
    order = []
    while remaining:
        speaker = orch.select_first_speaker(remaining)
        order.append(speaker)
        remaining.remove(speaker)
    assert order == ["agent-10005", "agent-10001", "agent-10011", "agent-10008", "agent-10015"]


# ==============================================================================
# 3. ValidationStage integration: workflow-preserving remaining_agents + tiers
# ==============================================================================

@pytest.mark.anyio
async def test_mixed_skill_prompt_preserves_workflow_order_and_persists_tiers():
    channel_id = "C_BUG274_MIXED"
    thread_ts = "274000.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    # Simulate parse_agent_and_prompt having popped start_chain[0] (agent-10005)
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, FULL_CHAIN[1:])

    pipeline = TurnPipeline(
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
        files_fetcher=AsyncMock(return_value=[]),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Research the market and then debate the findings",
        is_bot_trigger=False,
    )
    directives = ParsedDirectives(
        cleaned_prompt="Research the market and then debate the findings",
        actions=[ActionDirective(name="web_research", params={})],
        detected_language="English",
        is_pure_skill_task=False,
    )

    try:
        with (
            patch("orchestration.stages.validation.directive_parser.parse", AsyncMock(return_value=directives)),
            patch("orchestration.stages.validation.get_initial_agents", return_value=list(FULL_CHAIN)),
            patch(
                "orchestration.stages.validation.parse_agent_and_prompt",
                return_value=("agent-10005", directives.cleaned_prompt, False),
            ),
        ):
            halt = await pipeline.validation_stage.stage_validate_and_parse(ctx)

        assert halt is None
        # Turn 1 is the first skill-authorized agent, not start_chain[0]
        assert ctx.agent_key == "agent-10009"
        # remaining_agents stays in pristine workflow order (start_chain first), minus the speaker
        remaining = thread_state_manager.get_remaining_agents(channel_id, thread_ts)
        assert remaining == [a for a in FULL_CHAIN if a != "agent-10009"]
        assert remaining[0] == "agent-10005"
        # round_sequence records the un-mangled workflow topology
        seq = thread_state_manager.get_round_sequence(channel_id, thread_ts)
        assert seq == FULL_CHAIN
        assert seq[0] == "agent-10005"
        # persisted tiers contain the skill-authorized middle agents but NOT end_chain Revisor
        tiers = thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts)
        flat = [a for tier in tiers for a in tier]
        assert set(flat) == set(PRIORITY_MIDDLE)
        assert "agent-10015" not in flat
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_followup_non_skill_human_prompt_clears_stale_tiers():
    channel_id = "C_BUG274_FOLLOWUP"
    thread_ts = "274000.0002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, FULL_CHAIN[1:])
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])

    pipeline = TurnPipeline(
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
        files_fetcher=AsyncMock(return_value=[]),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Now just debate the topic generally",
        is_bot_trigger=False,
    )
    directives = ParsedDirectives(
        cleaned_prompt="Now just debate the topic generally",
        actions=[],
        detected_language="English",
        is_pure_skill_task=False,
    )

    try:
        with (
            patch("orchestration.stages.validation.directive_parser.parse", AsyncMock(return_value=directives)),
            patch("orchestration.stages.validation.get_initial_agents", return_value=list(FULL_CHAIN)),
            patch(
                "orchestration.stages.validation.parse_agent_and_prompt",
                return_value=("agent-10005", directives.cleaned_prompt, False),
            ),
        ):
            halt = await pipeline.validation_stage.stage_validate_and_parse(ctx)

        assert halt is None
        assert ctx.agent_key == "agent-10005"
        # stale tiers from the previous skill prompt are cleared on the new human prompt
        assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == []
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_pure_skill_filter_preserves_workflow_order_within_authorized_pool():
    from config_store.app_settings import (
        is_filter_unauthorized_skill_agents_enabled,
        set_filter_unauthorized_skill_agents_enabled,
    )

    channel_id = "C_BUG274_PURE"
    thread_ts = "274000.0003"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, FULL_CHAIN[1:])

    original_filter = is_filter_unauthorized_skill_agents_enabled()
    set_filter_unauthorized_skill_agents_enabled(True)
    pipeline = TurnPipeline(
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
        files_fetcher=AsyncMock(return_value=[]),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Summarize the attached document",
        is_bot_trigger=False,
    )
    directives = ParsedDirectives(
        cleaned_prompt="Summarize the attached document",
        actions=[ActionDirective(name="document_reader", params={})],
        detected_language="English",
        is_pure_skill_task=True,
    )

    try:
        with (
            patch("orchestration.stages.validation.directive_parser.parse", AsyncMock(return_value=directives)),
            patch("orchestration.stages.validation.get_initial_agents", return_value=list(FULL_CHAIN)),
            patch(
                "orchestration.stages.validation.parse_agent_and_prompt",
                return_value=("agent-10005", directives.cleaned_prompt, False),
            ),
        ):
            halt = await pipeline.validation_stage.stage_validate_and_parse(ctx)

        assert halt is None
        # document_reader holders: 10002, 10006, 10008(end), 10016, 10017 — workflow order preserved
        expected_pool = ["agent-10002", "agent-10006", "agent-10016", "agent-10017", "agent-10008"]
        assert ctx.agent_key == "agent-10002"
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == expected_pool[1:]
        assert thread_state_manager.get_round_sequence(channel_id, thread_ts) == expected_pool
        # end_chain member 10008 stays anchored out of the priority tiers
        tiers = thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts)
        flat = [a for tier in tiers for a in tier]
        assert set(flat) == {"agent-10002", "agent-10006", "agent-10016", "agent-10017"}
        assert "agent-10008" not in flat
    finally:
        set_filter_unauthorized_skill_agents_enabled(original_filter)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ==============================================================================
# 4. Wiring: context_prep + resume_from_checkpoint honor persisted tiers
# ==============================================================================

@pytest.mark.anyio
async def test_context_prep_honors_persisted_skill_priority_tiers():
    from orchestration.stages.context_prep import ContextPrepStage

    channel_id = "C_CTX_TIERS"
    thread_ts = "274000.0101"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    remaining = [a for a in FULL_CHAIN if a != "agent-10009"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining)
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])

    try:
        pipeline = TurnPipeline(history_fetcher=AsyncMock(return_value=[]))
        stage = ContextPrepStage(pipeline.deps)
        ctx = TurnContext(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text="follow up",
            is_bot_trigger=True,
            in_memory_history=[{"role": "user", "content": "follow up"}],
            agent_key="agent-10009",
            agent_cfg={"model": "test-model", "username": "MarketExpert", "system_prompt": "sys", "skills": []},
        )
        ctx.prompt = "follow up"
        with patch("orchestration.stages.context_prep.build_agent_prompt", return_value="sys"):
            await stage.stage_prepare_context(ctx)

        # Priority pass restricts eligibility to the remaining tier members only
        assert ctx.next_designated_agent is None
        assert set(ctx.eligible_remaining_agents) == {"agent-10010", "agent-10011", "agent-10016", "agent-10017"}
        assert "agent-10005" not in ctx.eligible_remaining_agents
        assert "agent-10015" not in ctx.eligible_remaining_agents
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_resume_from_checkpoint_passes_persisted_tiers_to_phase_info():
    from core.config import set_internal_revisor_enabled_override
    from core.domain import TurnCheckpoint
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response
    from services.turn_checkpoint_store import turn_checkpoint_store

    set_internal_revisor_enabled_override(False)
    channel_id = "C_RESUME_TIERS"
    thread_ts = "274000.0201"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_remaining_agents(
        channel_id, thread_ts, [a for a in FULL_CHAIN if a != "agent-10009"]
    )
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])
    gen = thread_state_manager.get_generation(channel_id, thread_ts)
    chk = TurnCheckpoint(
        checkpoint_id="chk_tiers",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10009",
        pause_reason="hitl",
        messages=[{"role": "user", "content": "need approval"}],
        accumulated_history=[{"role": "user", "content": "research the market"}],
        my_generation=gen,
        initiator_user_id="U_USER",
        expires_at=time.time() + 3600.0,
    )
    turn_checkpoint_store.save_checkpoint(chk)

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "274.1"}

    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Resumed contribution.", tool_calls=None))],
            usage=MagicMock(prompt_tokens=5, completion_tokens=2),
        )

    configure_llm_completion_fn(_mock_llm)
    configure_post_agent_response(_capture_post)
    pipeline = TurnPipeline(
        llm_executor=AsyncMock(side_effect=_mock_llm),
        slack_poster=_capture_post,
        sleep_fn=_noop_sleep,
    )

    try:
        res = await pipeline.resume_from_checkpoint(
            checkpoint=chk, tool_result="approved", user_id="U_ADMIN"
        )
        assert isinstance(res, dict) and res.get("ok") is not False
        # The resumed turn honors the persisted tiers from SQLite: nomination eligibility is
        # restricted to the remaining tier members, so the appended tag is the next
        # skill-authorized agent (agent-10010 SalesAdvisor), not start_chain[0] (agent-10005).
        final_text = str(res.get("final_text", ""))
        assert "/[SalesAdvisor]" in final_text
        assert "/[ScopeOptimizer]" not in final_text
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ==============================================================================
# 5. PostRecordStage: 503 skip rotates within tiers; multi-round rollover clears
# ==============================================================================

@pytest.mark.anyio
async def test_503_skip_rotates_to_next_skill_authorized_agent():
    channel_id = "C_503_TIERS"
    thread_ts = "274000.0301"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])
    remaining = ["agent-10005"] + PRIORITY_MIDDLE + ["agent-10002", "agent-10015"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining)

    pipeline = TurnPipeline(
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "274.2"}),
        sleep_fn=AsyncMock(),
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="turn",
        is_bot_trigger=True,
        agent_key="agent-10009",
        agent_cfg={"username": "MarketExpert", "displayname": "MarketExpert", "model": "m", "icon_url": None},
    )
    ctx.remaining = list(remaining)
    ctx.force_termination = False
    ctx.output.final_text = "partial"

    try:
        with (
            patch("orchestration.stages.post_record.trigger_thread_notes_update"),
            patch("orchestration.stages.post_record.trigger_usage_update"),
            patch("orchestration.stages.post_record.async_record_flat_history", AsyncMock()),
        ):
            res = await pipeline.post_record_stage.handle_error(
                ctx, Exception("Error code: 503 - server overloaded")
            )
        assert res["classified_error"] == "service_unavailable"
        # Rotates to the next skill-authorized agent (agent-10010), not start_chain[0] (agent-10005)
        assert "/[SalesAdvisor]" in res["final_text"]
        assert "/[ScopeOptimizer]" not in res["final_text"]
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_rate_limit_429_error_handoff_honors_skill_priority_tiers():
    """Non-503 errors (429 rate limit) must hand off to the next skill-authorized agent
    instead of jumping to ctx.remaining[0] (start_chain[0])."""
    channel_id = "C_429_TIERS"
    thread_ts = "275000.0101"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])
    remaining = ["agent-10005", "agent-10010", "agent-10011", "agent-10002", "agent-10015"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining)

    pipeline = TurnPipeline(
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "275.1"}),
        sleep_fn=AsyncMock(),
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="turn",
        is_bot_trigger=True,
        agent_key="agent-10009",
        agent_cfg={"username": "MarketExpert", "displayname": "MarketExpert", "model": "m", "icon_url": None},
    )
    ctx.remaining = list(remaining)
    ctx.force_termination = False
    ctx.output.final_text = "partial"

    try:
        with (
            patch("orchestration.stages.post_record.trigger_thread_notes_update"),
            patch("orchestration.stages.post_record.trigger_usage_update"),
            patch("orchestration.stages.post_record.async_record_flat_history", AsyncMock()),
        ):
            res = await pipeline.post_record_stage.handle_error(
                ctx, Exception("Error 429: Rate limit exceeded")
            )
        assert res["classified_error"] == "rate_limit"
        # Rotates to the next skill-authorized agent (agent-10010), not start_chain[0] (agent-10005)
        assert "/[SalesAdvisor]" in res["final_text"]
        assert "/[ScopeOptimizer]" not in res["final_text"]
        # The failed agent was scheduled for a retry at the end of the discussion
        assert "agent-10009" in thread_state_manager.get_retry_queue(channel_id, thread_ts)
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_multi_round_rollover_clears_tiers_and_restarts_from_start_chain():
    channel_id = "C_ROLLOVER_TIERS"
    thread_ts = "274000.0302"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    thread_state_manager.set_rounds(channel_id, thread_ts, 2)
    thread_state_manager.set_round_sequence(channel_id, thread_ts, list(FULL_CHAIN))
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, [])
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [list(PRIORITY_MIDDLE)])

    pipeline = TurnPipeline(
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "274.3"}),
        sleep_fn=AsyncMock(),
    )
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="round done",
        is_bot_trigger=True,
        agent_key="agent-10009",
        agent_cfg={"username": "MarketExpert", "displayname": "MarketExpert", "model": "m", "icon_url": None},
    )
    ctx.remaining = []
    ctx.force_termination = False
    ctx.output.final_text = "round contribution"

    try:
        with (
            patch("orchestration.stages.post_record.trigger_thread_notes_update"),
            patch("orchestration.stages.post_record.trigger_usage_update"),
            patch("orchestration.stages.post_record.async_record_flat_history", AsyncMock()),
        ):
            await pipeline.post_record_stage.stage_post_and_record(ctx)

        # Round 2 restarts from the pristine round_sequence (start_chain[0]) and tiers are cleared
        assert thread_state_manager.get_rounds(channel_id, thread_ts) == 1
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == FULL_CHAIN
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts)[0] == "agent-10005"
        assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == []
        assert ctx.force_termination is False
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ==============================================================================
# 6. Convergence fast-forward guard
# ==============================================================================

def test_convergence_fast_forward_guarded_while_skill_tiers_active():
    from config_store.app_settings import (
        is_convergence_fast_forward_enabled,
        set_convergence_fast_forward_enabled,
    )
    from orchestration.agent_router import _apply_convergence_stress_test_or_fast_forward

    channel_id = "C_CONV_TIERS"
    thread_ts = "274000.0401"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_workflow_snapshot(channel_id, thread_ts, _sandwich_snapshot())
    remaining = ["agent-10005", "agent-10009", "agent-10002", "agent-10008", "agent-10015"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, remaining)
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [["agent-10009"]])

    original_ff = is_convergence_fast_forward_enabled()
    set_convergence_fast_forward_enabled(True, save=False)
    try:
        # Even at/above the convergence threshold, active tier agents in the queue block fast-forward
        new_queue, new_count = _apply_convergence_stress_test_or_fast_forward(
            channel_id,
            thread_ts,
            spoken_agents={"Challenger", "Arbitrator", "agent-10009"},
            consecutive_convergence_count=99,
            last_speaker="agent-10009",
            last_turn_converged=True,
        )
        assert new_queue == remaining
        assert new_count == 0
        assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == [["agent-10009"]]

        # Once the priority pass drains, fast-forward truncates to end_chain and clears tiers
        thread_state_manager.set_remaining_agents(channel_id, thread_ts, ["agent-10005", "agent-10002", "agent-10008", "agent-10015"])
        thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [["agent-10009"]])  # 10009 no longer in queue
        new_queue, _ = _apply_convergence_stress_test_or_fast_forward(
            channel_id,
            thread_ts,
            spoken_agents={"Challenger", "Arbitrator", "agent-10009"},
            consecutive_convergence_count=99,
            last_speaker="agent-10009",
            last_turn_converged=True,
        )
        assert new_queue == ["agent-10008", "agent-10003", "agent-10015"]
        assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == []
    finally:
        set_convergence_fast_forward_enabled(original_ff, save=False)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
