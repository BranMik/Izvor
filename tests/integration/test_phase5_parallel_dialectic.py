"""
Unit tests for Parallel Scatter-Gather Dialectical Topology (PrePublish 8 Phase 5 / Epic C4 & tickets TKT-811, 812, 813).
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock, patch

import pytest


from core.models import (
    REQUIRED_DEFAULT_WORKFLOW_IDS,
    OrchestrationMode,
    WorkflowPreset,
    build_dynamic_default_workflows,
)
from config_store.agent_settings import (
    get_orchestration_mode,
    get_sandwich_config,
    set_orchestration_mode,
    set_sandwich_config,
)
from orchestration.thread_state import thread_state_manager
from services.slack_home import build_app_home_view
from services.turn_checkpoint_store import turn_checkpoint_store


def test_orchestration_mode_scatter_gather_and_parallel_dialectic():
    assert OrchestrationMode.SCATTER_GATHER.value == "scatter_gather"
    assert OrchestrationMode.from_value("scatter_gather") == OrchestrationMode.SCATTER_GATHER
    assert OrchestrationMode.from_value("unknown_mode") == OrchestrationMode.SANDWICH

    # Verify parallel dialectic flow preset exists in default workflows
    assert "parallel_dialectic_flow" in REQUIRED_DEFAULT_WORKFLOW_IDS
    defaults = build_dynamic_default_workflows([
        "agent-10001", "agent-10002", "agent-10003", "agent-10004", "agent-10005", "agent-10006"
    ])
    flow_presets = [wf for wf in defaults if wf.id == "parallel_dialectic_flow"]
    assert len(flow_presets) == 1
    preset = flow_presets[0]
    assert preset.mode == "scatter_gather"
    assert "agent-10001" in preset.sandwich_config.get("start_chain", [])
    assert "agent-10006" in preset.sandwich_config.get("end_chain", [])

    # Test serialization / deserialization round-trip
    p_dict = preset.to_dict()
    assert p_dict["mode"] == "scatter_gather"
    reconstructed = WorkflowPreset.from_dict(p_dict)
    assert reconstructed.id == "parallel_dialectic_flow"
    assert reconstructed.mode == "scatter_gather"


def test_agent_settings_supports_scatter_gather():
    orig_mode = get_orchestration_mode()
    try:
        set_orchestration_mode("scatter_gather", save=False)
        assert get_orchestration_mode() == "scatter_gather"

        set_orchestration_mode(OrchestrationMode.SCATTER_GATHER, save=False)
        assert get_orchestration_mode() == "scatter_gather"
    finally:
        set_orchestration_mode(orig_mode, save=False)


def test_slack_app_home_view_includes_parallel_dialectic():
    orig_mode = get_orchestration_mode()
    try:
        set_orchestration_mode("scatter_gather", save=False)
        view = build_app_home_view()
        blocks = view.get("blocks", [])

        # Check section text for parallel dialectic mode
        mode_sections = [
            b for b in blocks
            if b.get("type") == "section" and "Parallel Dialectic" in str(b.get("text", {}).get("text", ""))
        ]
        assert len(mode_sections) >= 1

        # Check that context element explains parallel dialectic flow
        context_elements = [
            b for b in blocks
            if b.get("type") == "context" and any("Parallel Dialectic" in el.get("text", "") for el in b.get("elements", []))
        ]
        assert len(context_elements) >= 1
    finally:
        set_orchestration_mode(orig_mode, save=False)


def test_orchestrate_discussion_parallel_scatter_gather():
    from orchestration.agent_router import orchestrate_discussion
    from orchestration.thread_state import thread_state_manager

    channel_id = "C_TEST_PHASE5"
    thread_ts = "1700000005.000000"

    # Setup initial state
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_initial_prompt(channel_id, thread_ts, "Investigate caching layer")
    thread_state_manager.set_remaining_agents(
        channel_id, thread_ts, ["agent-10002", "agent-10003", "agent-10006"]
    )

    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()

    try:
        # Set mode to scatter_gather with end_chain=["agent-10006"]
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"])

        calls = []

        async def fake_process_and_respond(**kwargs):
            agent_k = kwargs.get("target_agent_override", "unknown")
            hist = kwargs.get("in_memory_history", [])
            calls.append({
                "agent": agent_k,
                "raw_text": kwargs.get("raw_text"),
                "history_snapshot_len": len(hist),
            })
            # Simulate slight async delay to verify gather concurrency
            await asyncio.sleep(0.01)
            return {
                "final_text": f"Response from {agent_k}",
                "username": agent_k,
                "displayname": f"Agent {agent_k}",
                "channel_id": kwargs.get("channel_id"),
                "thread_ts": kwargs.get("thread_ts"),
            }

        async def fake_fetch_history(*args, **kwargs):
            return []

        with (
            patch("orchestration.agent_router.process_and_respond", fake_process_and_respond),
            patch("orchestration.agent_router.fetch_thread_history", fake_fetch_history),
        ):
            async def _run():
                return await orchestrate_discussion(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    raw_text="Investigate caching layer",
                )

            res = asyncio.run(_run())
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []))

    assert res is not None
    # Calls should include turn 1 framing, then scatter agents (10002 and 10003), then gather agent (10006)
    called_agents = [c["agent"] for c in calls]
    assert "agent-10002" in called_agents
    assert "agent-10003" in called_agents
    assert called_agents[-1] == "agent-10006"

    # Both parallel scatter agents should have received identical isolated history snapshots (user prompt + turn 1 response)
    scatter_calls = [c for c in calls if c["agent"] in ("agent-10002", "agent-10003")]
    assert len(scatter_calls) == 2
    assert scatter_calls[0]["history_snapshot_len"] == 2
    assert scatter_calls[1]["history_snapshot_len"] == 2

    # Synthesis agent receives all gathered findings (user prompt + turn 1 response + 2 specialist outputs = 4)
    gather_call = [c for c in calls if c["agent"] == "agent-10006"][0]
    assert gather_call["history_snapshot_len"] == 4
    assert "Synthesize" in gather_call["raw_text"]


def test_scatter_gather_context_prep_preserves_initial_prompt_and_synthesis_instruction():
    """TKT-1218: Gather turn keeps user's initial prompt alongside explicit synthesis directive."""
    from orchestration.stages.context_prep import ContextPrepStage
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch = "C_TKT1218_GATHER"
    ts = "1700005001.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _run():
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_initial_prompt(ch, ts, "Compare Redis vs Memcached")

        pipeline = TurnPipeline(history_fetcher=lambda *a, **k: [])
        stage = ContextPrepStage(pipeline.deps)
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="Synthesize the parallel specialist perspectives into a reconciled conclusion.",
            is_bot_trigger=True,
            target_agent_override="agent-10006",
            in_memory_history=[{"role": "user", "content": "Compare Redis vs Memcached"}],
        )
        ctx.agent_key = "agent-10006"
        ctx.agent_cfg = {"model": "test-model", "username": "Arbitrator", "system_prompt": "You are Arbitrator."}
        ctx.prompt = "Synthesize the parallel specialist perspectives into a reconciled conclusion."
        await stage.stage_prepare_context(ctx)
        user_msg = ctx.messages[-1]["content"]
        assert "Compare Redis vs Memcached" in user_msg
        assert "[Synthesis Instruction]: Synthesize the parallel specialist perspectives" in user_msg

    try:
        asyncio.run(_run())
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


def test_isolated_branch_skips_revisor_and_preserves_queue_and_multiround_history():
    """TKT-1218: isolated_branch skips InternalRevisor and SQLite removal, and 2-round scatter-gather preserves Round 1 history."""
    from unittest.mock import AsyncMock
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch = "C_TKT1218_ISOLATED"
    ts = "1700005002.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _run():
        # 1. ValidationStage with isolated_branch=True preserves remaining_agents in SQLite
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10006"])
        val_stage = ValidationStage(TurnPipeline().deps)
        vctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="Analyze caching",
            is_bot_trigger=True,
            target_agent_override="agent-10002",
            isolated_branch=True,
        )
        await val_stage.stage_validate_and_parse(vctx)
        assert vctx.agent_key == "agent-10002"
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10002", "agent-10003", "agent-10006"]

        # 2. _execute_revisor_barrier returns early without invoking run_internal_revisor when isolated_branch=True
        pipeline = TurnPipeline()
        with patch("orchestration.revisor_service.run_internal_revisor", new_callable=AsyncMock) as mock_rev:
            await pipeline._execute_revisor_barrier(vctx, {"final_text": "branch"})
            mock_rev.assert_not_awaited()

        # 3. 2-round scatter-gather preserves Round 1 history into Round 2 without re-fetching Slack history
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_rounds(ch, ts, 2)
        thread_state_manager.set_round_sequence(ch, ts, ["agent-10002", "agent-10003", "agent-10006"])
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10006"])

        round2_seen_histories: list[list[dict]] = []

        async def fake_exec(**kwargs):
            agent_t = kwargs.get("target_agent_override") or "agent-10001"
            hist = list(kwargs.get("in_memory_history") or [])
            if thread_state_manager.get_rounds(ch, ts) == 1 and agent_t == "agent-10002":
                round2_seen_histories.append(hist)
            return {
                "ok": True,
                "agent_key": agent_t,
                "username": agent_t,
                "displayname": agent_t,
                "final_text": f"ROUND1_TURN1 from {agent_t}" if thread_state_manager.get_rounds(ch, ts) == 2 else f"ROUND2 from {agent_t}",
            }

        loop = DiscussionLoop(turn_executor=fake_exec)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])) as mock_fetch:
            await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Topic")
            mock_fetch.assert_awaited_once()
        assert len(round2_seen_histories) == 1
        assert any("ROUND1_TURN1 from agent-10006" in str(m.get("content", "")) for m in round2_seen_histories[0])

    try:
        asyncio.run(_run())
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_scatter_gather_two_rounds_through_real_turn_pipeline_and_partial_hitl_pause():
    """
    TKT-1405 (CB-03, CB-04):
    1. Multi-round (/rounds 2) Scatter-Gather through real process_and_respond / TurnPipeline decrements rounds
       once per cycle (not twice) so Round 1 AND Round 2 both execute cleanly.
    2. When SpecA completes while SpecB pauses on HITL during scatter phase, SpecA's output is reduced into
       accumulated_history & pruned from remaining_agents before returning, and saved onto SpecB's checkpoint.
    """
    from unittest.mock import MagicMock, AsyncMock
    from config_store.agent_settings import settings_manager
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.agent_router import configure_router_deps, configure_router_sleep_fn, process_and_respond, reset_router_deps, reset_router_sleep_fn
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.protocols import PipelineDeps
    from orchestration.thread_state import thread_state_manager
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_SG_REAL"
    ts = "1700009999.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_rounds(ch, ts, 2)
        thread_state_manager.set_round_sequence(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )
        thread_state_manager.set_remaining_agents(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )

        synth_username = (settings_manager.get_agent("agent-10006") or {}).get("username") or "agent-10006"
        posted_usernames: list[str] = []

        async def _capture_slack_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
            posted_usernames.append(username)
            return {"ok": True, "ts": f"999.{len(posted_usernames)}"}

        async def _mock_llm(*args, **kwargs):
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content="Scatter-gather turn contribution.", tool_calls=None))],
                usage=None,
            )

        deps = PipelineDeps(
            slack_poster=_capture_slack_post,
            history_fetcher=AsyncMock(return_value=[]),
            files_fetcher=AsyncMock(return_value=[]),
            debate_turn_pacing_seconds=0.0,
            slack_post_pause_seconds=0.0,
            sleep_fn=_noop_sleep,
            token_recorder=lambda **kw: None,
            notes_updater=lambda **kw: None,
            usage_updater=lambda **kw: None,
        )
        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(_capture_slack_post)
        configure_router_deps(deps)
        configure_router_sleep_fn(_noop_sleep)

        loop = DiscussionLoop(turn_executor=process_and_respond, sleep_fn=_noop_sleep)
        res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Analyze 2-round topology")
        assert isinstance(res, dict) and res.get("ok") is True
        # Two full rounds executed (single-authority decrement_rounds ran once per cycle, so synth ran twice)
        assert posted_usernames.count(synth_username) == 2
        assert thread_state_manager.get_rounds(ch, ts) == 0
        assert thread_state_manager.get_remaining_agents(ch, ts) == []

        # Part 2: CB-03 — Partial scatter branch completes while sibling pauses on HITL
        ch_p = "C_SG_PAUSE"
        ts_p = "1700009999.0002"
        thread_state_manager.cleanup_thread(ch_p, ts_p)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_remaining_agents(
            ch_p, ts_p, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )

        # Register dummy HITL checkpoint for agent-10003 via mocked scatter executor
        from core.domain import TurnCheckpoint

        chk = TurnCheckpoint(
            checkpoint_id="chk_sg_branch",
            session_id=f"{ch_p}:{ts_p}",
            channel_id=ch_p,
            thread_ts=ts_p,
            agent_key="agent-10003",
            pause_reason="hitl",
            messages=[{"role": "user", "content": "Need approval"}],
        )
        turn_checkpoint_store.save_checkpoint(chk)

        async def _scatter_pause_exec(**kwargs):
            target = kwargs.get("target_agent_override") or "agent-10001"
            if target == "agent-10001":
                return {"ok": True, "agent_key": "agent-10001", "displayname": "Architect", "final_text": "Frame"}
            if target == "agent-10002":
                return {"ok": True, "agent_key": "agent-10002", "displayname": "Tactician", "final_text": "Completed SpecA work"}
            if target == "agent-10003":
                return {
                    "ok": True,
                    "agent_key": "agent-10003",
                    "waiting_hitl": True,
                    "halted": True,
                    "checkpoint_id": "chk_sg_branch",
                    "final_text": "Paused for approval",
                }
            return {"ok": True, "agent_key": target, "final_text": "Done"}

        loop2 = DiscussionLoop(turn_executor=_scatter_pause_exec, sleep_fn=_noop_sleep)
        pause_res = await loop2.run(channel_id=ch_p, thread_ts=ts_p, initial_raw_text="Topic")
        assert pause_res.get("waiting_hitl") is True
        # Completed SpecA pruned; paused SpecB has checkpoint so only Synth remains
        assert thread_state_manager.get_remaining_agents(ch_p, ts_p) == ["agent-10006"]
        saved_chk = turn_checkpoint_store.get_checkpoint("chk_sg_branch")
        assert saved_chk is not None
        assert any("Completed SpecA work" in str(m.get("content", "")) for m in saved_chk.accumulated_history)
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        reset_router_deps()
        reset_router_sleep_fn()
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_scatter_branch_suppresses_nominations_in_prompt_and_post_record():
    """Isolated parallel scatter branches omit nomination directives, strip emitted tags, and never mark thread complete."""
    from unittest.mock import AsyncMock
    from orchestration.stages.context_prep import ContextPrepStage
    from orchestration.stages.post_record import PostRecordStage
    from orchestration.protocols import PipelineDeps
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext

    ch = "C_SG_SUPPRESS_NOM"
    ts = "1700005099.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _noop_post_agent(**_kwargs):
        return {"ok": True, "ts": "1700005099.0002"}

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10008"], save=False)
        snapshot = ["agent-10002", "agent-10003", "agent-10008"]
        thread_state_manager.set_initial_prompt(ch, ts, "Design active-active failover")
        thread_state_manager.set_remaining_agents(ch, ts, list(snapshot))

        deps = PipelineDeps(
            slack_poster=_noop_post_agent,
            history_fetcher=AsyncMock(return_value=[]),
            files_fetcher=AsyncMock(return_value=[]),
            debate_turn_pacing_seconds=0.0,
            slack_post_pause_seconds=0.0,
            sleep_fn=_noop_sleep,
            token_recorder=lambda **_kw: None,
            notes_updater=lambda **_kw: None,
            usage_updater=lambda **_kw: None,
            flat_history_recorder=lambda **_kw: None,
        )

        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="Design active-active failover",
            is_bot_trigger=True,
            target_agent_override="agent-10002",
            isolated_branch=True,
            branch_remaining=list(snapshot),
            in_memory_history=[{"role": "user", "content": "Design active-active failover"}],
        )
        ctx.agent_key = "agent-10002"
        ctx.agent_cfg = {
            "model": "test-model",
            "username": "Innovator",
            "displayname": "Innovator",
            "system_prompt": "You are Innovator.",
            "skills": [],
        }
        ctx.prompt = "Design active-active failover"
        ctx.remaining = list(snapshot)

        prep_stage = ContextPrepStage(deps)
        await prep_stage.stage_prepare_context(ctx)

        assert ctx.eligible_remaining_agents == []
        assert ctx.next_designated_agent is None
        assert ctx.remaining == snapshot
        user_msg = ctx.messages[-1]["content"]
        assert "PARALLEL SPECIALIST BRANCH" in user_msg
        assert "AVAILABLE AGENTS WHO HAVE NOT SPOKEN YET" not in user_msg
        assert "DESIGNATED NEXT AGENT" not in user_msg

        ctx.output.final_text = "Independent domain perspective.\n\n/[agent-10003]"
        ctx.remaining = []
        post_stage = PostRecordStage(deps)
        await post_stage.stage_post_and_record(ctx)

        assert "/[agent-10003]" not in ctx.output.final_text
        assert "Independent domain perspective." in ctx.output.final_text
        assert ctx.output.is_completed is False
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


def _da1_08_scatter_setup(ch: str, ts: str, end_chain: list[str]):
    """Configures scatter-gather mode with SpecB/SpecC scatter branches and an end_chain."""
    from config_store.agent_settings import set_orchestration_mode, set_sandwich_config

    set_orchestration_mode("scatter_gather", save=False)
    set_sandwich_config(["agent-10001"], list(end_chain), save=False)
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003"] + list(end_chain))


def _da1_08_paused_executor(chk_b: str, chk_c: str):
    """Mocked scatter executor: turn 1 completes, SpecB and SpecC both pause on HITL checkpoints."""

    async def _exec(**kwargs):
        target = kwargs.get("target_agent_override") or "agent-10001"
        if target == "agent-10001":
            return {"ok": True, "agent_key": "agent-10001", "displayname": "Architect", "final_text": "Frame"}
        if target == "agent-10002":
            return {
                "ok": True, "agent_key": "agent-10002", "displayname": "SpecB",
                "waiting_hitl": True, "halted": True, "checkpoint_id": chk_b, "final_text": "SpecB paused",
            }
        if target == "agent-10003":
            return {
                "ok": True, "agent_key": "agent-10003", "displayname": "SpecC",
                "waiting_hitl": True, "halted": True, "checkpoint_id": chk_c, "final_text": "SpecC paused",
            }
        return {"ok": True, "agent_key": target, "final_text": f"Done by {target}"}

    return _exec


def _da1_08_make_checkpoint(ch: str, ts: str, chk_id: str, agent_key: str, gen: int, initiator: str = "U_USER"):
    from core.domain import TurnCheckpoint

    chk = TurnCheckpoint(
        checkpoint_id=chk_id,
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key=agent_key,
        pause_reason="hitl",
        messages=[{"role": "user", "content": "approve please"}],
        accumulated_history=[{"role": "user", "content": "topic"}],
        my_generation=gen,
        initiator_user_id=initiator,
        expires_at=time.time() + 3600.0,
    )
    turn_checkpoint_store.save_checkpoint(chk)
    return chk


async def _continue_into_synth(ch: str, ts: str, turn_res: dict, accumulated_history: list, user_id: str = "U_ADMIN"):
    """DEEP-418 (T-4.4): passes the final resumed turn_res into continue_discussion_from_turn_result
    (real DiscussionLoop.run(initial_turn_res=...) with the real process_and_respond per turn),
    recording the raw_text of every Gather (end_chain) turn so tests can assert the
    scatter_gather_synthesis_prompt reached the turn executor. Returns (final_res, gather_raw_texts)."""
    from orchestration import agent_router as _agent_router
    from orchestration.agent_router import continue_discussion_from_turn_result

    real_par = _agent_router.process_and_respond
    gather_raw_texts: list[str] = []

    async def _recording_exec(*args, **kwargs):
        if kwargs.get("target_agent_override") == "agent-10006":
            gather_raw_texts.append(str(kwargs.get("raw_text") or ""))
        return await real_par(*args, **kwargs)

    with patch("orchestration.agent_router.process_and_respond", _recording_exec):
        final_res = await continue_discussion_from_turn_result(
            channel_id=ch,
            thread_ts=ts,
            turn_res=turn_res,
            user_id=user_id,
            accumulated_history=accumulated_history,
        )
    return final_res, gather_raw_texts


@pytest.mark.anyio
async def test_da1_08_case_a_approve_branch0_then_branch1_runs_synth_with_both_histories():
    """DA1-08 (DEEP-212) Case A: both SpecB and SpecC pause during SCATTER_GATHER with end_chain=[Synth].
    Approving SpecB first runs only SpecB (folds its output into SpecC's checkpoint, waits for siblings);
    approving SpecC then runs and the last sibling sees no remaining siblings."""
    import re
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.agent_router import configure_guardrail_checker
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.turn_pipeline import TurnPipeline
    from services.slack import configure_fetch_thread_history
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    from core.config import set_internal_revisor_enabled_override
    set_internal_revisor_enabled_override(False)
    ch, ts = "C_DA108_A", "1700010001.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    posted: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        posted.append(str(username))
        return {"ok": True, "ts": f"900.{len(posted)}"}

    def _agent_id_of(messages) -> str:
        sys_content = "".join(
            str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "system"
        )
        am = re.search(r'id="(agent-\d+)"', sys_content)
        return am.group(1) if am else ""

    async def _mock_llm(*args, **kwargs):
        pos_kwargs = args[1] if len(args) > 1 and isinstance(args[1], dict) else {}
        messages = pos_kwargs.get("messages") or kwargs.get("messages") or []
        raw_key = str(kwargs.get("agent_key") or pos_kwargs.get("agent_key") or "")
        km = re.match(r"(agent-\d+)", raw_key)
        aid = km.group(1) if km else _agent_id_of(messages)
        text = {"agent-10002": "SpecB branch output.", "agent-10003": "SpecC branch output."}.get(
            aid, "Branch contribution."
        )
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content=text, tool_calls=None))],
            usage=MagicMock(prompt_tokens=10, completion_tokens=5),
        )

    try:
        _da1_08_scatter_setup(ch, ts, ["agent-10006"])
        gen = thread_state_manager.get_generation(ch, ts)
        chk_b = _da1_08_make_checkpoint(ch, ts, "chk_da108_b", "agent-10002", gen)
        chk_c = _da1_08_make_checkpoint(ch, ts, "chk_da108_c", "agent-10003", gen)

        loop = DiscussionLoop(turn_executor=_da1_08_paused_executor("chk_da108_b", "chk_da108_c"), sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            pause_res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Topic")
        assert pause_res.get("waiting_hitl") is True
        # Both checkpointed halted branches pruned; only Synth remains; session paused
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10006"]
        assert thread_state_manager.discussion.is_paused(ch, ts) is True

        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(_capture_post)

        pipeline = TurnPipeline(llm_executor=AsyncMock(side_effect=_mock_llm), slack_poster=_capture_post)

        # Approve Branch 0 (SpecB) first: runs SpecB only, folds output into SpecC checkpoint
        res_b = await pipeline.resume_from_checkpoint(checkpoint=chk_b, tool_result="SpecB tool ok", user_id="U_ADMIN")
        assert isinstance(res_b, dict) and res_b.get("waiting_sibling_checkpoints") is True
        assert res_b.get("agent_key") == "agent-10002"
        assert "agent-10006" in thread_state_manager.get_remaining_agents(ch, ts)  # Synth not run yet
        chk_c_after = turn_checkpoint_store.get_checkpoint("chk_da108_c")
        assert chk_c_after is not None and chk_c_after.status == "ACTIVE"  # not expired/abandoned
        assert any("SpecB branch output." in str(m.get("content", "")) for m in chk_c_after.accumulated_history)
        assert turn_checkpoint_store.get_checkpoint("chk_da108_b").status == "RESUMED"

        # Approve Branch 1 (SpecC) second: no siblings remain
        res_c = await pipeline.resume_from_checkpoint(checkpoint=chk_c, tool_result="SpecC tool ok", user_id="U_ADMIN")
        assert isinstance(res_c, dict)
        assert not res_c.get("waiting_sibling_checkpoints")
        assert res_c.get("agent_key") == "agent-10003"
        assert turn_checkpoint_store.get_checkpoint("chk_da108_c").status == "RESUMED"

        # DEEP-418 (T-4.4): pass the final resumed turn into the REAL continuation —
        # continue_discussion_from_turn_result -> DiscussionLoop.run(initial_turn_res=...)
        # with process_and_respond as the executor, so Synth (agent-10006) actually executes.
        llm_agent_calls: list[tuple[str, list[dict]]] = []

        def _capture_handler(*args, **kwargs):
            messages = kwargs.get("messages") or (args[0].get("messages") if args and isinstance(args[0], dict) else [])
            msgs = [m for m in (messages or []) if isinstance(m, dict)]
            raw_key = str(kwargs.get("agent_key") or "")
            km = re.match(r"(agent-\d+)", raw_key)
            aid = km.group(1) if km else _agent_id_of(msgs)
            llm_agent_calls.append((aid, msgs))
            text = "Final synthesis." if aid == "agent-10006" else "Branch contribution."
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content=text, tool_calls=None))],
                usage=MagicMock(prompt_tokens=10, completion_tokens=5),
            )

        configure_llm_completion_fn(make_mock_acompletion(_capture_handler))
        configure_fetch_thread_history(AsyncMock(return_value=[]))
        configure_guardrail_checker(AsyncMock(return_value=False))

        # chk_c_after was captured while chk_da108_c was still ACTIVE (with the SpecB fold);
        # the checkpoint payload is redacted once RESUMED, so use the pre-resume history.
        final_res, gather_raw_texts = await _continue_into_synth(
            ch, ts, res_c, list(chk_c_after.accumulated_history)
        )
        # Synth really ran as the last speaker through the real pipeline, with the synthesis prompt.
        assert final_res.get("agent_key") == "agent-10006"
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        assert any("Synthesize the parallel specialist perspectives" in t for t in gather_raw_texts)
        synth_calls = [msgs for aid, msgs in llm_agent_calls if aid == "agent-10006"]
        assert synth_calls, "Synth (agent-10006) never executed in the real continuation"
        synth_text = "\n".join(str(m.get("content", "")) for m in synth_calls[-1])
        # Both branch histories reached Synth's prompt context (SpecB folded + SpecC appended).
        assert "SpecB branch output." in synth_text
        assert "SpecC branch output." in synth_text
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_da1_08_case_b_reverse_approval_order_and_case_c_no_end_chain():
    """DA1-08 Case B: approving SpecC first must not skip/abandon SpecB. Case C: with no end_chain,
    approving one of two paused branches must not clear round state or expire the sibling's card."""
    from unittest.mock import MagicMock

    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.turn_pipeline import TurnPipeline
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "901.1"}

    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Sibling branch output.", tool_calls=None))],
            usage=MagicMock(prompt_tokens=8, completion_tokens=4),
        )

    try:
        # --- Case B: reverse approval order ---
        from core.config import set_internal_revisor_enabled_override
        set_internal_revisor_enabled_override(False)
        ch, ts = "C_DA108_B", "1700010002.0001"
        thread_state_manager.cleanup_thread(ch, ts)
        _da1_08_scatter_setup(ch, ts, ["agent-10006"])
        gen = thread_state_manager.get_generation(ch, ts)
        chk_b = _da1_08_make_checkpoint(ch, ts, "chk_da108b_b", "agent-10002", gen)
        chk_c = _da1_08_make_checkpoint(ch, ts, "chk_da108b_c", "agent-10003", gen)
        loop = DiscussionLoop(turn_executor=_da1_08_paused_executor("chk_da108b_b", "chk_da108b_c"), sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Topic")
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10006"]

        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(_capture_post)
        pipeline = TurnPipeline(llm_executor=AsyncMock(side_effect=_mock_llm), slack_poster=_capture_post)

        res_c = await pipeline.resume_from_checkpoint(checkpoint=chk_c, tool_result="C ok", user_id="U_ADMIN")
        assert res_c.get("waiting_sibling_checkpoints") is True
        assert res_c.get("agent_key") == "agent-10003"
        # SpecB's checkpoint untouched and still resumable
        chk_b_after = turn_checkpoint_store.get_checkpoint("chk_da108b_b")
        assert chk_b_after is not None and chk_b_after.status == "ACTIVE"
        assert any("Sibling branch output." in str(m.get("content", "")) for m in chk_b_after.accumulated_history)

        res_b = await pipeline.resume_from_checkpoint(checkpoint=chk_b, tool_result="B ok", user_id="U_ADMIN")
        assert not res_b.get("waiting_sibling_checkpoints")
        assert res_b.get("agent_key") == "agent-10002"

        # DEEP-418 (T-4.4): continue the real loop so Synth (agent-10006) actually executes
        # with the synthesis prompt and both sibling branch outputs in its prompt context.
        import re as _re
        from conftest import make_mock_acompletion as _mm
        from orchestration.agent_router import configure_guardrail_checker as _cgc
        from services.slack import configure_fetch_thread_history as _cfth

        llm_agent_calls: list[tuple[str, list[dict]]] = []

        def _capture_handler(*args, **kwargs):
            messages = kwargs.get("messages") or (args[0].get("messages") if args and isinstance(args[0], dict) else [])
            msgs = [m for m in (messages or []) if isinstance(m, dict)]
            raw_key = str(kwargs.get("agent_key") or "")
            km = _re.match(r"(agent-\d+)", raw_key)
            if km:
                aid = km.group(1)
            else:
                sys_content = "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
                am = _re.search(r'id="(agent-\d+)"', sys_content)
                aid = am.group(1) if am else ""
            llm_agent_calls.append((aid, msgs))
            text = "Final synthesis." if aid == "agent-10006" else "Sibling branch output."
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content=text, tool_calls=None))],
                usage=MagicMock(prompt_tokens=8, completion_tokens=4),
            )

        configure_llm_completion_fn(_mm(_capture_handler))
        _cfth(AsyncMock(return_value=[]))
        _cgc(AsyncMock(return_value=False))

        # chk_b_after was captured while chk_da108b_b was still ACTIVE (with the SpecC fold);
        # the checkpoint payload is redacted once RESUMED, so use the pre-resume history.
        final_res, gather_raw_texts_b = await _continue_into_synth(
            ch, ts, res_b, list(chk_b_after.accumulated_history)
        )
        assert final_res.get("agent_key") == "agent-10006"
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        assert any("Synthesize the parallel specialist perspectives" in t for t in gather_raw_texts_b)
        synth_calls = [msgs for aid, msgs in llm_agent_calls if aid == "agent-10006"]
        assert synth_calls, "Synth (agent-10006) never executed in the real continuation"
        synth_text = "\n".join(str(m.get("content", "")) for m in synth_calls[-1])
        # Both sibling branch outputs (SpecC folded into SpecB's checkpoint + SpecB appended) reached Synth.
        assert synth_text.count("Sibling branch output.") >= 2
        thread_state_manager.cleanup_thread(ch, ts)

        # --- Case C: no end_chain, two paused branches ---
        ch2, ts2 = "C_DA108_C", "1700010003.0001"
        thread_state_manager.cleanup_thread(ch2, ts2)
        _da1_08_scatter_setup(ch2, ts2, [])
        gen2 = thread_state_manager.get_generation(ch2, ts2)
        chk_b2 = _da1_08_make_checkpoint(ch2, ts2, "chk_da108c_b", "agent-10002", gen2)
        _da1_08_make_checkpoint(ch2, ts2, "chk_da108c_c", "agent-10003", gen2)
        loop2 = DiscussionLoop(turn_executor=_da1_08_paused_executor("chk_da108c_b", "chk_da108c_c"), sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            await loop2.run(channel_id=ch2, thread_ts=ts2, initial_raw_text="Topic")
        assert thread_state_manager.get_remaining_agents(ch2, ts2) == []
        assert thread_state_manager.discussion.is_paused(ch2, ts2) is True

        res_b2 = await pipeline.resume_from_checkpoint(checkpoint=chk_b2, tool_result="B2 ok", user_id="U_ADMIN")
        assert res_b2.get("waiting_sibling_checkpoints") is True
        # Sibling card not expired/abandoned; round state not cleared while sibling is paused
        chk_c2_after = turn_checkpoint_store.get_checkpoint("chk_da108c_c")
        assert chk_c2_after is not None and chk_c2_after.status == "ACTIVE"
        assert turn_checkpoint_store.has_active_checkpoint(ch2, ts2) is True
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread("C_DA108_B", "1700010002.0001")
        thread_state_manager.cleanup_thread("C_DA108_C", "1700010003.0001")


def test_scatter_gather_two_wave_skill_priority_execution():
    """Plan 274: with skill_priority_tiers persisted, SCATTER_GATHER runs one parallel wave per
    tier (Wave 1) whose evidence lands in accumulated_history before the remaining
    non-priority scatter agents run in parallel Wave 2; Gather (end_chain) sees everything."""
    from orchestration.agent_router import orchestrate_discussion

    channel_id = "C_SG_TWOWAVE"
    thread_ts = "1700020001.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_initial_prompt(channel_id, thread_ts, "Research the caching layer")
    thread_state_manager.set_remaining_agents(
        channel_id, thread_ts, ["agent-10002", "agent-10003", "agent-10004", "agent-10006"]
    )
    thread_state_manager.set_skill_priority_tiers(channel_id, thread_ts, [["agent-10002", "agent-10003"]])

    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"])

        calls = []

        async def fake_exec(**kwargs):
            agent_k = kwargs.get("target_agent_override") or "agent-10001"
            hist = kwargs.get("in_memory_history", [])
            calls.append({"agent": agent_k, "hist_len": len(hist)})
            await asyncio.sleep(0.01)
            return {
                "ok": True,
                "final_text": f"Response from {agent_k}",
                "username": agent_k,
                "displayname": agent_k,
            }

        async def fake_fetch_history(*args, **kwargs):
            return []

        with (
            patch("orchestration.agent_router.process_and_respond", fake_exec),
            patch("orchestration.agent_router.fetch_thread_history", fake_fetch_history),
        ):
            res = asyncio.run(
                orchestrate_discussion(channel_id=channel_id, thread_ts=thread_ts, raw_text="Research the caching layer")
            )

        assert res is not None
        wave1 = [c for c in calls if c["agent"] in ("agent-10002", "agent-10003")]
        wave2 = [c for c in calls if c["agent"] == "agent-10004"]
        gather = [c for c in calls if c["agent"] == "agent-10006"]
        # Wave 1 runs concurrently with identical pre-wave snapshots (user prompt + turn 1)
        assert len(wave1) == 2
        assert all(c["hist_len"] == 2 for c in wave1)
        # Wave 2 runs after Wave 1 and sees all Wave 1 responses (2 + 2 = 4)
        assert len(wave2) == 1
        assert wave2[0]["hist_len"] == 4
        # Gather (end_chain) receives everything (4 + 1 wave-2 response = 5)
        assert len(gather) == 1
        assert gather[0]["hist_len"] == 5
        # Waves execute sequentially: wave1 < wave2 < gather
        order = [c["agent"] for c in calls]
        assert max(order.index(a) for a in ("agent-10002", "agent-10003")) < order.index("agent-10004")
        assert order.index("agent-10004") < order.index("agent-10006")
        # Completion clears the persisted tiers
        assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == []
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []))
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


def test_scatter_gather_empty_tiers_single_wave_parity():
    """Plan 274 parity: with empty skill_priority_tiers, all scatter agents run in a single
    parallel wave with identical snapshots (exact prior behavior)."""
    from orchestration.agent_router import orchestrate_discussion

    channel_id = "C_SG_PARITY"
    thread_ts = "1700020002.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_initial_prompt(channel_id, thread_ts, "Investigate failover")
    thread_state_manager.set_remaining_agents(
        channel_id, thread_ts, ["agent-10002", "agent-10003", "agent-10004", "agent-10006"]
    )
    assert thread_state_manager.get_skill_priority_tiers(channel_id, thread_ts) == []

    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"])

        calls = []

        async def fake_exec(**kwargs):
            agent_k = kwargs.get("target_agent_override") or "agent-10001"
            hist = kwargs.get("in_memory_history", [])
            calls.append({"agent": agent_k, "hist_len": len(hist)})
            await asyncio.sleep(0.01)
            return {"ok": True, "final_text": f"Response from {agent_k}", "username": agent_k, "displayname": agent_k}

        async def fake_fetch_history(*args, **kwargs):
            return []

        with (
            patch("orchestration.agent_router.process_and_respond", fake_exec),
            patch("orchestration.agent_router.fetch_thread_history", fake_fetch_history),
        ):
            asyncio.run(
                orchestrate_discussion(channel_id=channel_id, thread_ts=thread_ts, raw_text="Investigate failover")
            )

        scatter = [c for c in calls if c["agent"] in ("agent-10002", "agent-10003", "agent-10004")]
        gather = [c for c in calls if c["agent"] == "agent-10006"]
        # Single wave: all scatter branches see the identical pre-scatter snapshot
        assert len(scatter) == 3
        assert all(c["hist_len"] == 2 for c in scatter)
        # Gather sees user prompt + turn 1 + 3 scatter responses = 5
        assert len(gather) == 1
        assert gather[0]["hist_len"] == 5
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []))
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_scatter_gather_wave1_hitl_halt_prunes_only_wave1_branches():
    """Plan 274: a HITL halt in Wave 1 prunes completed + checkpointed Wave 1 agents while
    Wave 2 agents and the end_chain stay queued in remaining_agents."""
    from orchestration.discussion_loop import DiscussionLoop
    from core.domain import TurnCheckpoint

    ch = "C_SG_W1HITL"
    ts = "1700020003.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10006"])
        thread_state_manager.set_skill_priority_tiers(ch, ts, [["agent-10002"]])

        chk = TurnCheckpoint(
            checkpoint_id="chk_sg_w1",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10002",
            pause_reason="hitl",
            messages=[{"role": "user", "content": "approve please"}],
            accumulated_history=[{"role": "user", "content": "topic"}],
            expires_at=time.time() + 3600.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)

        executed: list[str] = []

        async def fake_exec(**kwargs):
            target = kwargs.get("target_agent_override") or "agent-10001"
            executed.append(target)
            if target == "agent-10002":
                return {
                    "ok": True,
                    "agent_key": target,
                    "waiting_hitl": True,
                    "halted": True,
                    "checkpoint_id": "chk_sg_w1",
                    "final_text": "Wave 1 paused for approval",
                }
            return {"ok": True, "agent_key": target, "final_text": f"Done by {target}"}

        loop = DiscussionLoop(turn_executor=fake_exec, sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Topic")

        assert res.get("waiting_hitl") is True
        # Wave 1 (agent-10002) halted: pruned; Wave 2 (agent-10003) + end_chain (agent-10006) remain queued
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003", "agent-10006"]
        assert thread_state_manager.discussion.is_paused(ch, ts) is True
        # Wave 2 and Gather never executed
        assert "agent-10003" not in executed
        assert "agent-10006" not in executed
        assert set(executed) == {"agent-10001", "agent-10002"}
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_deep224_multi_wave_hitl_resume_runs_isolated_branch_then_wave1_then_gather():
    """Positive (DEEP-224 / T-2.3): Wave 0 pauses on HITL; on resume via
    continue_discussion_from_turn_result the resumed Wave-0 branch runs with
    isolated_branch=True (nomination tags stripped by PostRecordStage), the remaining Wave 1
    executes, and the end_chain Gather agent executes with the scatter_gather_synthesis_prompt."""
    from unittest.mock import MagicMock

    from core.config import set_internal_revisor_enabled_override
    from core.domain import TurnCheckpoint
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.agent_router import continue_discussion_from_turn_result
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.turn_pipeline import TurnPipeline
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    set_internal_revisor_enabled_override(False)
    ch, ts = "C_DEEP224_WAVE", "1700020001.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "920.1"}

    # The LLM always appends a nomination tag — PostRecordStage must strip it on the
    # isolated branch resume (proving ctx.input.isolated_branch was restored from the checkpoint).
    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Branch output. /[agent-10003]", tool_calls=None))],
            usage=MagicMock(prompt_tokens=8, completion_tokens=4),
        )

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10006"])
        # Two ordered waves: wave 0 = [agent-10002], wave 1 = [agent-10003]
        thread_state_manager.set_skill_priority_tiers(ch, ts, [["agent-10002"], ["agent-10003"]])
        gen = thread_state_manager.get_generation(ch, ts)

        # Wave-0 checkpoint persisted with isolated_branch=True (schema v18), exactly as the
        # real ToolLoopRunner.save_execution_checkpoint now does for scatter branches.
        chk = TurnCheckpoint(
            checkpoint_id="chk_deep224_w0",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10002",
            pause_reason="hitl",
            messages=[{"role": "user", "content": "approve please"}],
            accumulated_history=[{"role": "user", "content": "Topic"}],
            my_generation=gen,
            initiator_user_id="U_USER",
            isolated_branch=True,
            expires_at=time.time() + 3600.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)

        loop_calls: list[dict] = []

        async def _exec(**kwargs):
            target = kwargs.get("target_agent_override") or "agent-10001"
            loop_calls.append(
                {
                    "target": target,
                    "raw_text": kwargs.get("raw_text"),
                    "isolated_branch": bool(kwargs.get("isolated_branch", False)),
                }
            )
            if target == "agent-10001":
                return {"ok": True, "agent_key": "agent-10001", "displayname": "Architect", "final_text": "Frame"}
            if target == "agent-10002":
                return {
                    "ok": True,
                    "agent_key": "agent-10002",
                    "displayname": "SpecB",
                    "waiting_hitl": True,
                    "halted": True,
                    "checkpoint_id": chk.checkpoint_id,
                    "final_text": "SpecB paused",
                }
            return {"ok": True, "agent_key": target, "displayname": target, "final_text": f"Done by {target}"}

        loop = DiscussionLoop(turn_executor=_exec, sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            pause_res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Topic")
        assert pause_res.get("waiting_hitl") is True
        # Wave 0 halted on its checkpoint: wave 1 + gather stay queued, thread paused
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003", "agent-10006"]
        assert thread_state_manager.discussion.is_paused(ch, ts) is True
        saved = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
        assert saved is not None and saved.isolated_branch is True  # v18 round-trip

        # Resume the Wave-0 branch through the REAL TurnPipeline
        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(_capture_post)
        pipeline = TurnPipeline(llm_executor=AsyncMock(side_effect=_mock_llm), slack_poster=_capture_post)
        turn_res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="approved", user_id="U_ADMIN")
        assert isinstance(turn_res, dict) and turn_res.get("agent_key") == "agent-10002"
        # DEEP-224: the resumed branch ran with isolated_branch=True -> nomination tag stripped
        final_text = turn_res.get("final_text") or ""
        assert "/[agent-10003]" not in final_text
        assert "Branch output." in final_text

        # Continue the discussion from the resumed turn result through the REAL resume path of run()
        loop_calls.clear()
        with patch("orchestration.agent_router.process_and_respond", _exec):
            await continue_discussion_from_turn_result(
                channel_id=ch,
                thread_ts=ts,
                turn_res=turn_res,
                user_id="U_ADMIN",
                accumulated_history=[{"role": "user", "content": "Topic"}],
            )
        targets = [c["target"] for c in loop_calls]
        assert "agent-10003" in targets  # remaining Wave 1 executed
        assert targets[-1] == "agent-10006"  # end_chain Gather executed last
        gather_call = next(c for c in loop_calls if c["target"] == "agent-10006")
        assert "Synthesize the parallel specialist perspectives" in (gather_call["raw_text"] or "")
        # Wave-1 branch ran as an isolated scatter branch; the Gather turn is not isolated
        wave1_call = next(c for c in loop_calls if c["target"] == "agent-10003")
        assert wave1_call["isolated_branch"] is True
        assert gather_call["isolated_branch"] is False
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_r1_final_gather_hitl_resume_defers_round_decrement_across_two_rounds():
    """Positive (R-1 / DEEP-224 follow-up): resuming a paused FINAL end_chain Gather
    checkpoint (remaining=[], rounds=2) via TurnPipeline.resume_from_checkpoint must set
    defer_round_decrement so PostRecordStage does NOT decrement rounds or reset
    remaining_agents=round_seq prematurely. Continuing via DiscussionLoop.run(initial_turn_res=...)
    then runs Round 2's start_chain[0] sequentially first, scatters the specialists, and
    never scatters start_chain[0]."""
    from unittest.mock import AsyncMock, MagicMock, patch

    from config_store.agent_settings import get_workflow_snapshot
    from core.domain import TurnCheckpoint
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.turn_pipeline import TurnPipeline

    ch = "C_R1_GATHER_RESUME"
    ts = "1700030001.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "930.1"}

    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Gather synthesis complete.", tool_calls=None))],
            usage=MagicMock(prompt_tokens=8, completion_tokens=4),
        )

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        round_seq = ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        thread_state_manager.set_rounds(ch, ts, 2)
        thread_state_manager.set_round_sequence(ch, ts, round_seq)
        # The final Gather speaker paused on HITL and was already popped from the queue
        thread_state_manager.set_remaining_agents(ch, ts, [])
        thread_state_manager.set_initial_prompt(ch, ts, "Topic")
        thread_state_manager.set_active_prompt(ch, ts, "Topic")
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        gen = thread_state_manager.get_generation(ch, ts)

        chk = TurnCheckpoint(
            checkpoint_id="chk_r1_gather_hitl",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10006",
            pause_reason="hitl",
            hitl_request_id="req_r1_gather",
            messages=[{"role": "user", "content": "approve please"}],
            pending_tool_call={"id": "call_r1", "name": "dangerous_tool", "args": {}},
            accumulated_history=[{"role": "user", "content": "Topic"}],
            my_generation=gen,
            initiator_user_id="U_USER",
            isolated_branch=False,
            expires_at=time.time() + 3600.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)

        pipeline = TurnPipeline(
            llm_executor=AsyncMock(side_effect=_mock_llm),
            slack_poster=_capture_post,
            files_fetcher=AsyncMock(return_value=[]),
            history_fetcher=AsyncMock(return_value=[]),
        )
        turn_res = await pipeline.resume_from_checkpoint(
            checkpoint=chk, tool_result="approved", user_id="U_ADMIN"
        )
        assert isinstance(turn_res, dict) and turn_res.get("agent_key") == "agent-10006"
        assert "Gather synthesis complete." in (turn_res.get("final_text") or "")

        # R-1: the resumed final Gather turn deferred the round decrement — rounds and the
        # empty queue are untouched (pre-fix PostRecordStage would have set rounds=1 and
        # remaining_agents=round_seq here).
        assert thread_state_manager.get_rounds(ch, ts) == 2
        assert thread_state_manager.get_remaining_agents(ch, ts) == []

        # Continue the loop from the resumed result: Round 2 must open sequentially with
        # start_chain[0], scatter the specialists, then re-run the Gather speaker.
        calls: list[dict] = []

        async def _exec(**kwargs):
            target = kwargs.get("target_agent_override")
            if target is None:
                rem = thread_state_manager.get_remaining_agents(ch, ts)
                target = rem[0] if rem else "agent-10001"
                thread_state_manager.pop_remaining_agent(ch, ts)
            calls.append(
                {
                    "target": target,
                    "raw_text": kwargs.get("raw_text"),
                    "isolated": bool(kwargs.get("isolated_branch", False)),
                    "rounds": thread_state_manager.get_rounds(ch, ts),
                }
            )
            return {"ok": True, "agent_key": target, "displayname": target, "final_text": f"Out from {target}"}

        loop = DiscussionLoop(turn_executor=_exec, sleep_fn=_noop_sleep)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            res = await loop.run(
                channel_id=ch,
                thread_ts=ts,
                initial_turn_res=turn_res,
                accumulated_history=[{"role": "user", "content": "Topic"}],
                max_turns=20,
            )

        targets = [c["target"] for c in calls]
        assert targets[0] == "agent-10001"  # Round 2 opener sequential first
        assert calls[0]["isolated"] is False
        assert calls[0]["rounds"] == 1  # driver decremented 2 -> 1 before Round 2
        scattered = [c["target"] for c in calls if c["isolated"]]
        assert scattered == ["agent-10002", "agent-10003"]
        assert "agent-10001" not in scattered  # start_chain[0] never scattered
        assert targets[-1] == "agent-10006"  # Gather speaker re-ran last, with synthesis prompt
        assert "Synthesize the parallel specialist perspectives" in (calls[-1]["raw_text"] or "")
        assert res.get("agent_key") == "agent-10006"
        assert thread_state_manager.get_rounds(ch, ts) == 0
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t21_one_round_final_gather_hitl_resume_cleans_up():
    """Plan 299 (T-2.1) positive: approving a HITL checkpoint on the FINAL end_chain Gather
    speaker of a 1-round SCATTER_GATHER workflow (remaining=[], rounds=1) must NOT set
    defer_round_decrement — PostRecordStage runs its terminal cleanup so the thread ends with
    status == 'completed', rounds == 0, remaining_agents == [], and ephemeral round state
    (custom_flow, open_debate, file_context, stop_snapshot) cleared — while round_sequence and
    active_prompt are PRESERVED for /next_round (Plan 299 T-2.1 Option 1). Pre-fix the
    unconditional defer left status='active' and rounds=1 forever."""
    from unittest.mock import AsyncMock, MagicMock

    from config_store.agent_settings import get_workflow_snapshot
    from core.database import get_connection
    from core.domain import TurnCheckpoint
    from orchestration.turn_pipeline import TurnPipeline

    ch = "C_T21_1R_HITL"
    ts = "1700040001.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "930.1"}

    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Gather synthesis complete.", tool_calls=None))],
            usage=MagicMock(prompt_tokens=8, completion_tokens=4),
        )

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        round_seq = ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        thread_state_manager.set_rounds(ch, ts, 1)
        thread_state_manager.set_round_sequence(ch, ts, round_seq)
        # The final (only) Gather speaker paused on HITL and was already popped from the queue
        thread_state_manager.set_remaining_agents(ch, ts, [])
        thread_state_manager.set_initial_prompt(ch, ts, "Topic")
        thread_state_manager.set_active_prompt(ch, ts, "Topic")
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        # Seed live ephemeral file context so the terminal-cleanup assertions below are
        # regression-sensitive: pre-fix the unconditional defer skipped clear_round_execution_state
        # and this context persisted forever.
        thread_state_manager.set_file_context(
            ch,
            ts,
            {"file_name": "seeded.txt", "content": "seeded ephemeral context", "authorized_agents": None},
        )
        gen = thread_state_manager.get_generation(ch, ts)

        chk = TurnCheckpoint(
            checkpoint_id="chk_t21_1r_gather_hitl",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10006",
            pause_reason="hitl",
            hitl_request_id="req_t21_1r_gather",
            messages=[{"role": "user", "content": "approve please"}],
            pending_tool_call={"id": "call_t21", "name": "dangerous_tool", "args": {}},
            accumulated_history=[{"role": "user", "content": "Topic"}],
            my_generation=gen,
            initiator_user_id="U_USER",
            isolated_branch=False,
            expires_at=time.time() + 3600.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)

        pipeline = TurnPipeline(
            llm_executor=AsyncMock(side_effect=_mock_llm),
            slack_poster=_capture_post,
            files_fetcher=AsyncMock(return_value=[]),
            history_fetcher=AsyncMock(return_value=[]),
        )
        turn_res = await pipeline.resume_from_checkpoint(
            checkpoint=chk, tool_result="approved", user_id="U_ADMIN"
        )
        assert isinstance(turn_res, dict) and turn_res.get("agent_key") == "agent-10006"
        assert turn_res.get("is_completed") is True
        assert "Gather synthesis complete." in (turn_res.get("final_text") or "")

        # T-2.1: with no turns remaining and rounds == 1 the defer is NOT applied, so the
        # terminal cleanup ran and the thread is fully drained.
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status, rounds FROM thread_sessions "
                "WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is not None
        assert row["status"] == "completed"
        assert row["rounds"] == 0
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        # Ephemeral round state is cleared by clear_round_execution_state ...
        assert thread_state_manager.is_custom_flow(ch, ts) is False
        assert thread_state_manager.is_open_debate(ch, ts) is False
        assert thread_state_manager.get_stop_snapshot(ch, ts) is None
        assert thread_state_manager.get_file_context(ch, ts) is None
        # ... while round_sequence and active_prompt are PRESERVED for /next_round (Option 1).
        assert thread_state_manager.get_round_sequence(ch, ts) == round_seq
        assert thread_state_manager.get_active_prompt(ch, ts) == "Topic"
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t44_real_tool_loop_runner_hitl_pause_approve_synth_and_600s_expiry():
    """DEEP-418 (T-4.4): full real-pipeline SCATTER_GATHER HITL integration with a real
    ToolLoopRunner and real register_hitl_request (600s TTL) + real spend_governance
    reserve_budget in the scatter driver:
    (a) both scatter branches pause via REAL HITL tool calls (load_skill -> dangerous_probe),
        each persisting a pause_reason="hitl" checkpoint with isolated_branch=True and
        expires_at aligned to the 600s hitl_approvals TTL;
    (b) approving both via real checkpoint resumption -> continue_discussion_from_turn_result
        executes Synth (agent-10006) with the synthesis prompt and BOTH branch outputs;
    (c) a branch whose HITL request expires past 600s gets its checkpoint ABANDONED by
        _prune_expired, so the surviving branch resumes with no sibling wait and proceeds to
        Synth without deadlocking."""
    import json as _json
    import re as _re
    from unittest.mock import MagicMock

    from conftest import make_mock_acompletion
    from core.config import set_internal_revisor_enabled_override
    from core.database import get_connection, get_db_transaction
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.agent_router import (
        configure_guardrail_checker,
        configure_router_deps,
        configure_router_sleep_fn,
        process_and_respond,
        reset_router_deps,
        reset_router_sleep_fn,
    )
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.protocols import PipelineDeps
    from orchestration.turn_pipeline import TurnPipeline
    from config_store.agent_settings import get_workflow_snapshot
    from pipeline.spend_governance import spend_governance
    from services.hitl import (
        HITL_DEFAULT_TTL_SECONDS,
        approve_hitl_request,
        get_pending_request,
        has_pending_request_for_thread,
        reset_hitl_prune_throttle,
    )
    from services.slack import (
        configure_fetch_thread_history,
        configure_post_agent_response,
        configure_post_system_message,
        reset_post_agent_response,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store
    from skills.parser import SkillDefinition
    from skills.registry import get_skill_registry

    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()

    async def _noop_sleep(_sec: float) -> None:
        return None

    posted_usernames: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        posted_usernames.append(str(username))
        return {"ok": True, "ts": f"950.{len(posted_usernames)}"}

    async def _capture_sys(channel_id, thread_ts, text, **kw):
        return {"ok": True}

    # Real global HITL-requiring probe skill (restored by conftest's per-test registry baseline).
    registry = get_skill_registry()
    registry.register_skill_definition_for_tests(
        SkillDefinition(
            name="hitl_probe",
            display_name="HITL Probe",
            description="probe skill requiring human approval",
            is_global=True,
            requires_human_ITL=True,
            tools=[],
            custom_tool_schemas=[
                {
                    "type": "function",
                    "function": {
                        "name": "dangerous_probe",
                        "description": "Requires human approval before execution",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ],
        )
    )

    call_counts: dict[str, int] = {}
    llm_agent_calls: list[tuple[str, list[dict]]] = []

    def _handler(*args, **kwargs):
        messages = kwargs.get("messages") or (args[0].get("messages") if args and isinstance(args[0], dict) else [])
        msgs = [m for m in (messages or []) if isinstance(m, dict)]
        raw_key = str(kwargs.get("agent_key") or "")
        km = _re.match(r"(agent-\d+)", raw_key)
        if km:
            aid = km.group(1)
        else:
            sys_content = "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
            am = _re.search(r'id="(agent-\d+)"', sys_content)
            aid = am.group(1) if am else "unknown"
        call_counts[aid] = call_counts.get(aid, 0) + 1
        llm_agent_calls.append((aid, msgs))
        n = call_counts[aid]
        tool_calls = None
        if aid in ("agent-10002", "agent-10003"):
            if n == 1:  # load the HITL skill first so its tool schema unlocks
                tc = MagicMock()
                tc.id = f"call_load_{aid}"
                tc.function.name = "load_skill"
                tc.function.arguments = _json.dumps({"skill_name": "hitl_probe"})
                tool_calls = [tc]
                content = ""
            elif n == 2:  # invoke the HITL-gated tool -> real pause
                tc = MagicMock()
                tc.id = f"call_probe_{aid}"
                tc.function.name = "dangerous_probe"
                tc.function.arguments = _json.dumps({})
                tool_calls = [tc]
                content = ""
            else:  # resumed after approval -> final branch output
                content = f"{aid} branch output."
        elif aid == "agent-10006":
            content = "Final synthesis."
        else:
            content = f"{aid} says something."
        msg = MagicMock()
        msg.content = content
        msg.tool_calls = tool_calls
        msg.model_dump.return_value = {"role": "assistant"}
        return MagicMock(choices=[MagicMock(message=msg)], usage=MagicMock(prompt_tokens=10, completion_tokens=5))

    deps = PipelineDeps(
        slack_poster=_capture_post,
        history_fetcher=AsyncMock(return_value=[]),
        files_fetcher=AsyncMock(return_value=[]),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
        sleep_fn=_noop_sleep,
        token_recorder=lambda **kw: None,
        notes_updater=lambda **kw: None,
        usage_updater=lambda **kw: None,
    )

    def _setup_thread(ch: str, ts: str) -> None:
        thread_state_manager.cleanup_thread(ch, ts)
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"])
        thread_state_manager.set_rounds(ch, ts, 1)
        thread_state_manager.set_round_sequence(ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"])
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())

    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        configure_router_deps(deps)
        configure_router_sleep_fn(_noop_sleep)
        configure_llm_completion_fn(make_mock_acompletion(_handler))
        configure_post_agent_response(_capture_post)
        configure_post_system_message(_capture_sys)
        configure_fetch_thread_history(AsyncMock(return_value=[]))
        configure_guardrail_checker(AsyncMock(return_value=False))
        configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
        set_internal_revisor_enabled_override(False)
        spend_governance.clear_all_sessions()

        # ---------- (a) both branches pause via REAL HITL tool calls ----------
        ch, ts = "C_T44_HITL", "1700020001.0001"
        _setup_thread(ch, ts)
        with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "h.1"})):
            loop = DiscussionLoop(turn_executor=process_and_respond, sleep_fn=_noop_sleep)
            pause_res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Probe topic", max_turns=10)
        assert pause_res.get("waiting_hitl") is True

        active = turn_checkpoint_store.list_active_checkpoints_for_thread(ch, ts)
        assert len(active) == 2
        assert {c.agent_key for c in active} == {"agent-10002", "agent-10003"}
        reqs = []
        for chk in active:
            assert chk.pause_reason == "hitl"
            assert chk.isolated_branch is True  # schema v18 persisted on scatter branches
            req = get_pending_request(chk.hitl_request_id)
            assert req is not None and req.status == "PENDING"
            # T-2.4: 600s HITL TTL aligned between request and paired checkpoint
            assert req.expires_at - req.created_at == pytest.approx(HITL_DEFAULT_TTL_SECONDS, abs=1.0)
            assert chk.expires_at == pytest.approx(req.expires_at, abs=1.0)
            reqs.append(req)
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10006"]
        assert thread_state_manager.discussion.is_paused(ch, ts) is True
        # Real spend_governance integration: attempted LLM calls landed in spend_ledger,
        # and all $0.05 branch reservations were released after the wave.
        with get_connection() as conn:
            ledger_rows = conn.execute(
                "SELECT COUNT(*) AS c FROM spend_ledger WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()["c"]
        assert ledger_rows > 0
        assert spend_governance.get_active_reservations_usd() == 0.0

        # ---------- (b) approve both via real checkpoint resumption -> real Synth ----------
        pipeline = TurnPipeline()
        req_by_chk = {chk.hitl_request_id: req for chk, req in zip(active, reqs)}
        chk_first, chk_second = sorted(active, key=lambda c: c.agent_key)
        approve_hitl_request(req_by_chk[chk_first.hitl_request_id].request_id)
        res_first = await pipeline.resume_from_checkpoint(
            checkpoint=chk_first, tool_result="Approved by admin", user_id="U_ADMIN"
        )
        assert res_first.get("waiting_sibling_checkpoints") is True
        assert res_first.get("agent_key") == chk_first.agent_key

        # Capture the folded branch history BEFORE resuming chk_second (payload is redacted
        # once the checkpoint is RESUMED).
        chk_second_history = list(
            turn_checkpoint_store.get_checkpoint(chk_second.checkpoint_id).accumulated_history
        )
        approve_hitl_request(req_by_chk[chk_second.hitl_request_id].request_id)
        res_second = await pipeline.resume_from_checkpoint(
            checkpoint=chk_second, tool_result="Approved by admin", user_id="U_ADMIN"
        )
        assert not res_second.get("waiting_sibling_checkpoints")
        assert res_second.get("agent_key") == chk_second.agent_key
        assert any("agent-10002 branch output." in str(m.get("content", "")) for m in chk_second_history)

        final_res, gather_raw_texts = await _continue_into_synth(ch, ts, res_second, chk_second_history)
        assert final_res.get("agent_key") == "agent-10006"
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        assert any("Synthesize the parallel specialist perspectives" in t for t in gather_raw_texts)
        synth_calls = [msgs for aid, msgs in llm_agent_calls if aid == "agent-10006"]
        assert synth_calls, "Synth (agent-10006) never executed after HITL approvals"
        synth_text = "\n".join(str(m.get("content", "")) for m in synth_calls[-1])
        assert "agent-10002 branch output." in synth_text
        assert "agent-10003 branch output." in synth_text

        # ---------- (c) 600s HITL expiry abandons the paired checkpoint; survivor proceeds ----------
        ch2, ts2 = "C_T44_HITL_EXP", "1700020002.0001"
        call_counts.clear()  # fresh per-agent LLM call sequence for the expiry scenario
        _setup_thread(ch2, ts2)
        with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "h.2"})):
            loop2 = DiscussionLoop(turn_executor=process_and_respond, sleep_fn=_noop_sleep)
            pause_res2 = await loop2.run(channel_id=ch2, thread_ts=ts2, initial_raw_text="Probe topic 2", max_turns=10)
        assert pause_res2.get("waiting_hitl") is True
        active2 = turn_checkpoint_store.list_active_checkpoints_for_thread(ch2, ts2)
        assert len(active2) == 2
        chk_exp = next(c for c in active2 if c.agent_key == "agent-10003")
        chk_surv = next(c for c in active2 if c.agent_key == "agent-10002")
        req_exp = get_pending_request(chk_exp.hitl_request_id)
        assert req_exp is not None
        # Simulate the 600s TTL elapsing (SQL time-travel — no monkeypatch, no private attrs).
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE hitl_approvals SET expires_at = ? WHERE request_id = ?",
                (time.time() - 1.0, req_exp.request_id),
            )
        reset_hitl_prune_throttle()
        assert has_pending_request_for_thread(ch2, ts2) is True  # triggers _prune_expired
        assert get_pending_request(req_exp.request_id) is None  # expired request pruned
        chk_exp_after = turn_checkpoint_store.get_checkpoint_by_hitl_request(
            req_exp.request_id, include_abandoned=True
        )
        assert chk_exp_after is not None and chk_exp_after.status == "ABANDONED"
        assert turn_checkpoint_store.list_active_checkpoints_for_thread(
            ch2, ts2, exclude_checkpoint_id=chk_surv.checkpoint_id
        ) == []

        chk_surv_history = list(
            turn_checkpoint_store.get_checkpoint(chk_surv.checkpoint_id).accumulated_history
        )
        req_surv = get_pending_request(chk_surv.hitl_request_id)
        assert req_surv is not None
        approve_hitl_request(req_surv.request_id)
        res_surv = await pipeline.resume_from_checkpoint(
            checkpoint=chk_surv, tool_result="Approved by admin", user_id="U_ADMIN"
        )
        # Expired sibling no longer blocks: no deadlock, no waiting_sibling_checkpoints.
        assert not res_surv.get("waiting_sibling_checkpoints")
        final_res2, gather_raw_texts2 = await _continue_into_synth(ch2, ts2, res_surv, chk_surv_history)
        assert final_res2.get("agent_key") == "agent-10006"
        assert any("Synthesize the parallel specialist perspectives" in t for t in gather_raw_texts2)
        synth_calls2 = [msgs for aid, msgs in llm_agent_calls if aid == "agent-10006"]
        assert len(synth_calls2) >= 2  # Synth ran in BOTH scenarios
        assert thread_state_manager.get_remaining_agents(ch2, ts2) == []
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        reset_intent_extractor()
        reset_router_deps()
        reset_router_sleep_fn()
        set_internal_revisor_enabled_override(None)
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread("C_T44_HITL", "1700020001.0001")
        thread_state_manager.cleanup_thread("C_T44_HITL_EXP", "1700020002.0001")
