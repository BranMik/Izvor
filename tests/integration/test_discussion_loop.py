from unittest.mock import AsyncMock, patch
import pytest

from orchestration.discussion_loop import DiscussionLoop
from orchestration.thread_state import thread_state_manager


@pytest.fixture(autouse=True)
def clean_thread_state():
    thread_state_manager.reset_all()
    yield
    thread_state_manager.reset_all()


@pytest.mark.anyio
async def test_discussion_loop_fresh_start_and_task_registration():
    channel_id = "C_TEST_LOOP"
    thread_ts = "1000.0001"
    calls = []
    active_task_observed = []

    async def mock_turn_executor(**kwargs):
        calls.append(kwargs)
        # Check active task inside execution
        active = thread_state_manager.get_active_task(channel_id, thread_ts)
        active_task_observed.append(active)
        if len(calls) == 1:
            return {
                "ok": True,
                "agent_key": "agent-10001",
                "final_text": "Initial specialist response",
                "username": "Agent 1",
            }
        return {
            "ok": True,
            "agent_key": "agent-10002",
            "final_text": "Concluding consensus",
            "username": "Agent 2",
            "is_completed": True,
        }

    loop = DiscussionLoop(turn_executor=mock_turn_executor)
    with patch(
        "orchestration.discussion_loop.fetch_thread_history",
        AsyncMock(return_value=[]),
    ), patch("orchestration.discussion_loop.get_orchestration_mode", return_value="sandwich"):
        res = await loop.run(
            channel_id=channel_id,
            thread_ts=thread_ts,
            initial_raw_text="Solve this challenge",
            max_turns=3,
        )

    assert res.get("is_completed") is True
    assert len(calls) == 2
    assert len(active_task_observed) == 2
    assert active_task_observed[0] is not None
    # Verify task was cleaned up in finally block
    assert thread_state_manager.get_active_task(channel_id, thread_ts) is None


@pytest.mark.anyio
async def test_discussion_loop_hitl_resumption():
    channel_id = "C_TEST_RESUME"
    thread_ts = "1000.0002"
    calls = []

    async def mock_turn_executor(**kwargs):
        calls.append(kwargs)
        return {
            "ok": True,
            "agent_key": "agent-10002",
            "final_text": "Follow-up response after approval",
            "username": "Agent 2",
            "is_completed": True,
        }

    initial_turn_res = {
        "ok": True,
        "agent_key": "agent-10001",
        "final_text": "Approved sensitive action result",
        "username": "Agent 1",
    }

    loop = DiscussionLoop(turn_executor=mock_turn_executor)
    with patch(
        "orchestration.discussion_loop.fetch_thread_history",
        AsyncMock(return_value=[]),
    ):
        res = await loop.run(
            channel_id=channel_id,
            thread_ts=thread_ts,
            initial_turn_res=initial_turn_res,
            max_turns=3,
        )

    assert res.get("is_completed") is True
    assert len(calls) == 1
    # Turn 2 received raw_text from initial_turn_res
    assert calls[0]["raw_text"] == "Approved sensitive action result"
    assert thread_state_manager.get_active_task(channel_id, thread_ts) is None


@pytest.mark.anyio
async def test_discussion_loop_handles_exception_and_cleans_up_task():
    channel_id = "C_TEST_ERR"
    thread_ts = "1000.0003"

    async def mock_turn_executor(**kwargs):
        raise RuntimeError("Fatal turn pipeline crash")

    loop = DiscussionLoop(turn_executor=mock_turn_executor)
    with patch(
        "orchestration.discussion_loop.fetch_thread_history",
        AsyncMock(return_value=[]),
    ):
        res = await loop.run(
            channel_id=channel_id,
            thread_ts=thread_ts,
            initial_raw_text="Crashing turn",
        )

    assert res.get("ok") is False
    assert "Fatal turn pipeline crash" in res.get("error", "")
    assert thread_state_manager.get_active_task(channel_id, thread_ts) is None


@pytest.mark.anyio
async def test_discussion_loop_appends_final_turn_and_revisor_warning_before_break(tmp_path):
    """Verifies that when a turn completes discussion (is_completed: True), its final_text and revisor_warning are appended to accumulated_history and written to flat history."""
    from services.flat_history_recorder import configure_paths, reset_paths

    channel_id = "C_TEST_COMPLETED"
    thread_ts = "1000.0004"

    custom_flat_dir = tmp_path / "flat-histories"
    custom_flat_dir.mkdir(parents=True, exist_ok=True)
    configure_paths(custom_flat_dir)

    try:
        async def mock_turn_executor(**kwargs):
            return {
                "ok": True,
                "agent_key": "agent-10002",
                "final_text": "Final concluding statement by Tactician",
                "username": "Tactician",
                "is_completed": True,
                "revisor_warning": "ATTENTION: Agent [Tactician] hallucinated the following fact: ...",
            }

        loop = DiscussionLoop(turn_executor=mock_turn_executor)
        with patch(
            "orchestration.discussion_loop.fetch_thread_history",
            AsyncMock(return_value=[]),
        ), patch("orchestration.discussion_loop.get_orchestration_mode", return_value="sandwich"):
            res = await loop.run(
                channel_id=channel_id,
                thread_ts=thread_ts,
                initial_raw_text="Initial problem query",
                max_turns=3,
            )

        assert res.get("is_completed") is True

        files = list(custom_flat_dir.glob("*.md"))
        assert len(files) == 1
        content = files[0].read_text(encoding="utf-8")
        assert "Final concluding statement by Tactician" in content
        assert "Internal Revisor Warning" in content
        assert "ATTENTION: Agent [Tactician] hallucinated" in content
    finally:
        reset_paths()


@pytest.mark.anyio
async def test_discussion_loop_max_turns_cleanup_and_excludes_error_banners():
    """
    TKT-1409 (CB-10):
    1. When max_turns is reached, force_termination_override is passed on the final turn and SQLite
       remaining_agents / round state is cleared on exit.
    2. Failed turn error banners (ok=False) are never appended to accumulated_history.
    """
    ch = "C_MAX_TURNS"
    ts = "1000.0099"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10001", "agent-10002", "agent-10003"])

    seen_histories: list[list[dict]] = []
    seen_force_flags: list[bool] = []
    call_count = 0

    async def _turn_exec(**kwargs):
        nonlocal call_count
        call_count += 1
        seen_histories.append(list(kwargs.get("in_memory_history") or []))
        seen_force_flags.append(bool(kwargs.get("force_termination_override", False)))
        if call_count == 1:
            return {
                "ok": True,
                "agent_key": "agent-10001",
                "username": "Architect",
                "final_text": "Turn 1 healthy",
                "is_completed": False,
            }
        return {
            "ok": True,
            "agent_key": "agent-10002",
            "username": "Tactician",
            "final_text": "Turn 2 at max_turns",
            "is_completed": False,
        }

    loop = DiscussionLoop(turn_executor=_turn_exec)
    with (
        patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])),
        patch("orchestration.discussion_loop.get_orchestration_mode", return_value="fixed"),
    ):
        await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Start", max_turns=2)

    assert call_count == 2
    assert seen_force_flags == [False, True]
    assert thread_state_manager.get_remaining_agents(ch, ts) == []

    # Part 2: ok=False error banner must not enter accumulated_history
    ch_e = "C_ERR_HIST"
    ts_e = "1000.0100"
    thread_state_manager.cleanup_thread(ch_e, ts_e)
    hist_captured: list[dict] = []

    async def _err_exec(**kwargs):
        return {
            "ok": False,
            "agent_key": "agent-10001",
            "username": "Architect",
            "final_text": "RATE LIMITS CROSSED",
            "is_completed": False,
        }

    loop_err = DiscussionLoop(turn_executor=_err_exec)
    with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
        await loop_err.run(
            channel_id=ch_e,
            thread_ts=ts_e,
            initial_raw_text="Fail",
            accumulated_history=hist_captured,
        )
    assert hist_captured == []



@pytest.mark.anyio
async def test_da1_09_loop_stop_exit_preserves_stop_generation_override_and_modifiers():
    """DA1-09 (DEEP-213): on loop-stop exit the discussion loop must preserve stop_requested=1,
    thread_generations, the source="thread_override" workflow snapshot, and /max_words context
    instead of wiping the whole thread state via clear_state."""
    from unittest.mock import AsyncMock, patch

    ch = "C_DA1_09_STOP"
    ts = "1000.0200"
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        thread_state_manager.set_workflow_snapshot(
            ch, ts, {"source": "thread_override", "workflow_id": "custom_wf", "mode": "fixed"}
        )
        thread_state_manager.set_max_words(ch, ts, 50)
        gen = thread_state_manager.increment_generation(ch, ts)
        assert gen >= 1
        # /stop lands before the next internal turn starts
        thread_state_manager.discussion.request_stop(ch, ts)
        assert thread_state_manager.is_stopped(ch, ts) is True

        async def _turn_exec(**kwargs):
            return {
                "ok": True,
                "agent_key": "agent-10001",
                "username": "Architect",
                "final_text": "Initial response",
                "is_completed": False,
            }

        loop = DiscussionLoop(turn_executor=_turn_exec)
        with (
            patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])),
            patch("orchestration.discussion_loop.get_orchestration_mode", return_value="fixed"),
        ):
            await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Start", max_turns=3)

        # Stop flag, generation, override snapshot, and word-limit context all survive
        assert thread_state_manager.is_stopped(ch, ts) is True
        assert thread_state_manager.get_generation(ch, ts) == gen
        snap = thread_state_manager.get_workflow_snapshot(ch, ts)
        assert snap is not None and snap.get("source") == "thread_override"
        assert snap.get("workflow_id") == "custom_wf"
        assert thread_state_manager.get_max_words(ch, ts) == 50
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_deep224_gather_phase_stop_continue_resumes_synth_then_round2_opener():
    """Positive (DEEP-224 / T-2.3): interrupting Synth1 in a 2-round SCATTER_GATHER workflow and
    running /continue resumes Synth1 with the scatter_gather_synthesis_prompt (plus deferred
    round decrement), runs the remaining Synth2, and starts Round 2 sequentially with
    start_chain[0] before scattering the middle specialists (start_chain[0] is never scattered)."""
    from unittest.mock import AsyncMock, patch

    from config_store.agent_settings import (
        get_orchestration_mode,
        get_sandwich_config,
        get_workflow_snapshot,
        set_orchestration_mode,
        set_sandwich_config,
    )
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch = "C_DEEP224_GATHER"
    ts = "2000.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006", "agent-10007"], save=False)
        # Mid-Gather state: scatter waves done, Synth1 (agent-10006) in flight, Synth2 queued
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10006", "agent-10007"])
        thread_state_manager.set_rounds(ch, ts, 2)
        thread_state_manager.set_round_sequence(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006", "agent-10007"]
        )
        thread_state_manager.set_initial_prompt(ch, ts, "Topic")
        thread_state_manager.set_active_prompt(ch, ts, "Topic")
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        thread_state_manager.mark_agent_in_flight(ch, ts, "agent-10006")

        # /stop captures the resumable snapshot with the Gather speakers queued
        thread_state_manager.request_stop(ch, ts)
        snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snapshot is not None
        assert snapshot["remaining_agents"] == ["agent-10006", "agent-10007"]
        assert snapshot["rounds"] == 2

        # /continue through the real ValidationStage
        pipeline = TurnPipeline(files_fetcher=AsyncMock(return_value=[]), history_fetcher=AsyncMock(return_value=[]))
        pipeline.post_system_message_fn = AsyncMock()
        configure_intent_extractor(lambda text, **kwargs: ExtractedIntent())
        try:
            ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="<@U_BOT> /continue", user_id="U_USER")
            ctx.my_generation = thread_state_manager.get_generation(ch, ts)
            res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        finally:
            reset_intent_extractor()
        assert res is None
        assert ctx.resumed_from_stop is True
        assert ctx.agent_key == "agent-10006"
        # DEEP-224: a Gather-phase /continue resume gets the synthesis prompt + deferred round decrement
        assert ctx.input.defer_round_decrement is True
        assert ctx.prompt.startswith("Synthesize the parallel specialist perspectives")
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10007"]
        assert thread_state_manager.get_rounds(ch, ts) == 2

        # The resumed Synth1 turn completes; continue the loop from its result (resume path of run())
        turn_res = {
            "ok": True,
            "agent_key": "agent-10006",
            "displayname": "Synth1",
            "final_text": "Synth1 conclusion",
            "resumed_from_stop": True,
        }
        calls: list[dict] = []

        async def _exec(**kwargs):
            target = kwargs.get("target_agent_override")
            if target is None:
                # Mimic ValidationStage: the queue head speaks on a fresh turn
                rem = thread_state_manager.get_remaining_agents(ch, ts)
                target = rem[0] if rem else "agent-10001"
                thread_state_manager.pop_remaining_agent(ch, ts)
            calls.append(
                {
                    "target": target,
                    "raw_text": kwargs.get("raw_text"),
                    "isolated": bool(kwargs.get("isolated_branch", False)),
                }
            )
            return {"ok": True, "agent_key": target, "displayname": target, "final_text": f"Out from {target}"}

        loop = DiscussionLoop(turn_executor=_exec)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            await loop.run(
                channel_id=ch,
                thread_ts=ts,
                initial_turn_res=turn_res,
                accumulated_history=[{"role": "user", "content": "Topic"}],
                max_turns=20,
            )
        targets = [c["target"] for c in calls]
        # Remaining Gather speaker Synth2 ran with the synthesis prompt
        assert "agent-10007" in targets
        synth2_call = next(c for c in calls if c["target"] == "agent-10007")
        assert "Synthesize the parallel specialist perspectives" in (synth2_call["raw_text"] or "")
        # Round 2 started sequentially with start_chain[0] (agent-10001) right after the Gather ...
        assert targets[0] == "agent-10007"  # resumed Gather phase first
        assert targets[1] == "agent-10001"  # Round 2 opener is sequential
        # ... and start_chain[0] was never scattered as a parallel branch
        scattered = [c["target"] for c in calls if c["isolated"]]
        assert "agent-10001" not in scattered
        assert set(scattered) == {"agent-10002", "agent-10003"}
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_r1_single_agent_end_chain_stop_continue_crosses_two_rounds():
    """Positive (R-1 / DEEP-224 follow-up): a 2-round SCATTER_GATHER with a 1-agent
    end_chain, /stop-interrupted at the Gather speaker, leaves remaining_agents=[] after
    /continue pops it. The scatter-gather driver must NOT bail to the sequential main loop:
    it runs flat-history sync, decrements rounds (2 -> 1) with single authority, and
    recurses so Round 2 starts sequentially with start_chain[0], scatters the specialists
    in parallel, and re-runs the Gather speaker with the synthesis prompt."""
    from unittest.mock import AsyncMock, patch

    from config_store.agent_settings import (
        get_orchestration_mode,
        get_sandwich_config,
        get_workflow_snapshot,
        set_orchestration_mode,
        set_sandwich_config,
    )

    ch = "C_R1_GATHER_EMPTY"
    ts = "3000.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        round_seq = ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        # Mid-Gather state: scatter waves done, the single Gather speaker in flight
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10006"])
        thread_state_manager.set_rounds(ch, ts, 2)
        thread_state_manager.set_round_sequence(ch, ts, round_seq)
        thread_state_manager.set_initial_prompt(ch, ts, "Topic")
        thread_state_manager.set_active_prompt(ch, ts, "Topic")
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        thread_state_manager.mark_agent_in_flight(ch, ts, "agent-10006")

        # /stop captures the resumable snapshot with the Gather speaker queued
        thread_state_manager.request_stop(ch, ts)
        snapshot = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snapshot is not None
        assert snapshot["remaining_agents"] == ["agent-10006"]
        assert snapshot["rounds"] == 2

        # /continue restores the snapshot and pops the resumed Gather speaker (remaining=[])
        first_agent, remaining_after = thread_state_manager.restore_stop_snapshot(
            ch,
            ts,
            snapshot=snapshot,
            resume_remaining=list(snapshot["remaining_agents"]),
            restored_prompt="Topic",
            restored_rounds=int(snapshot["rounds"]),
        )
        assert first_agent == "agent-10006"
        assert remaining_after == []
        thread_state_manager.clear_stop(ch, ts)
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        assert thread_state_manager.get_rounds(ch, ts) == 2

        # The resumed Gather turn completes; the loop continues from its result (resume path)
        turn_res = {
            "ok": True,
            "agent_key": "agent-10006",
            "displayname": "Synth",
            "final_text": "Round 1 synthesis",
            "resumed_gather_turn": True,
        }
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

        loop = DiscussionLoop(turn_executor=_exec)
        with patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])):
            res = await loop.run(
                channel_id=ch,
                thread_ts=ts,
                initial_turn_res=turn_res,
                accumulated_history=[{"role": "user", "content": "Topic"}],
                max_turns=20,
            )

        targets = [c["target"] for c in calls]
        # Round 2 opener start_chain[0] ran sequentially FIRST (never scattered)...
        assert targets[0] == "agent-10001"
        assert calls[0]["isolated"] is False
        # ...with rounds already decremented 2 -> 1 by the driver (single authority)...
        assert calls[0]["rounds"] == 1
        # ...then the specialists were scattered in parallel as isolated branches...
        scattered = [c["target"] for c in calls if c["isolated"]]
        assert scattered == ["agent-10002", "agent-10003"]
        assert "agent-10001" not in scattered
        # ...and the Gather speaker ran again with the synthesis prompt, last
        assert targets[-1] == "agent-10006"
        gather_call = calls[-1]
        assert "Synthesize the parallel specialist perspectives" in (gather_call["raw_text"] or "")
        assert gather_call["isolated"] is False
        # The driver returned the terminal Gather result and rounds drained to 0
        assert res.get("agent_key") == "agent-10006"
        assert thread_state_manager.get_rounds(ch, ts) == 0
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_r1_save_execution_checkpoint_persists_isolated_branch_flag():
    """Positive (R-1): ToolLoopRunner.save_execution_checkpoint must persist
    isolated_branch=True in SQLite when ctx.input.isolated_branch=True (a real pipeline
    TurnContext, not a manually instantiated TurnCheckpoint)."""
    from core.database import get_db_transaction
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.turn_pipeline import TurnContext
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch, ts = "C_R1_CHK", "4000.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
    try:
        runner = ToolLoopRunner(PipelineDeps())

        ctx = TurnContext(
            channel_id=ch, thread_ts=ts, raw_text="do work", user_id="U1", isolated_branch=True
        )
        ctx.agent_key = "agent-10002"
        ctx.messages = [{"role": "user", "content": "do work"}]
        chk_id = runner.save_execution_checkpoint(ctx, pause_reason="hitl", hitl_request_id="req_r1")

        chk = turn_checkpoint_store.get_checkpoint(chk_id)
        assert chk is not None
        assert chk.isolated_branch is True
        with get_db_transaction() as conn:
            row = conn.execute(
                "SELECT isolated_branch FROM turn_checkpoints WHERE checkpoint_id = ?;",
                (chk_id,),
            ).fetchone()
            assert row is not None
            assert row["isolated_branch"] == 1

        # Negative control: a non-isolated turn persists the flag as 0
        ctx2 = TurnContext(channel_id=ch, thread_ts=ts, raw_text="do work", user_id="U1")
        ctx2.agent_key = "agent-10003"
        chk_id2 = runner.save_execution_checkpoint(ctx2, pause_reason="hitl")
        chk2 = turn_checkpoint_store.get_checkpoint(chk_id2)
        assert chk2 is not None
        assert chk2.isolated_branch is False
        with get_db_transaction() as conn:
            row2 = conn.execute(
                "SELECT isolated_branch FROM turn_checkpoints WHERE checkpoint_id = ?;",
                (chk_id2,),
            ).fetchone()
            assert row2 is not None
            assert row2["isolated_branch"] == 0
    finally:
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
        thread_state_manager.cleanup_thread(ch, ts)
