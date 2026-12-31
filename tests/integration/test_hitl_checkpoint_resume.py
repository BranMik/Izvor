import json
import asyncio
import copy

import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from core.database import get_db_transaction
from core.domain import TurnCheckpoint
from orchestration.stages.execution import ExecutionStage
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from services.turn_checkpoint_store import turn_checkpoint_store


@pytest.fixture(autouse=True)
def setup_teardown():
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM hitl_approvals;")
    yield
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM hitl_approvals;")


@pytest.mark.anyio
async def test_hitl_pause_creates_durable_turn_checkpoint():
    """Verifies TKT-809: when a destructive tool requires human approval, execution pauses and saves a durable checkpoint."""
    channel_id = "C_HITL_TEST"
    thread_ts = "99999.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Please delete all database tables.",
        is_bot_trigger=False,
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": ["db_admin"]}
    ctx.messages = [{"role": "user", "content": ctx.input.raw_text}]

    # Mock tool call that requires human approval
    tool_call = MagicMock()
    tool_call.id = "call_del_123"
    tool_call.function.name = "execute_db_deletion"
    tool_call.function.arguments = json.dumps({"table": "all"})

    mock_llm_response = MagicMock()
    mock_llm_response.choices = [
        MagicMock(
            message=MagicMock(
                content="",
                tool_calls=[tool_call],
            )
        )
    ]
    mock_llm_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

    skill_def = MagicMock()
    skill_def.name = "db_admin"
    skill_def.tools = ["execute_db_deletion"]
    skill_def.requires_human_ITL = True

    mock_skill_registry = MagicMock()
    mock_skill_registry.find_skill_for_tool.return_value = "db_admin"
    mock_skill_registry.get.return_value = skill_def
    mock_skill_registry.get_global_skills.return_value = []

    # Mock execution stage dependencies
    pipeline = TurnPipeline(
        llm_executor=AsyncMock(return_value=mock_llm_response),
        skill_registry=mock_skill_registry,
    )
    exec_stage = ExecutionStage(pipeline.deps)

    with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "11111"})):
        # Run execution stage
        await exec_stage.stage_execute_llm(ctx)

    assert ctx.output.waiting_hitl is True
    assert ctx.output.halted is True
    assert ctx.output.checkpoint_id is not None

    chk = turn_checkpoint_store.get_checkpoint(ctx.output.checkpoint_id)
    assert chk is not None
    assert chk.pause_reason == "hitl"
    assert chk.status == "ACTIVE"
    assert chk.agent_key == "agent-10001"
    assert chk.hitl_request_id is not None

    assert chk.pending_tool_call["name"] == "execute_db_deletion"
    assert chk.pending_tool_call["args"] == {"table": "all"}


@pytest.mark.anyio
async def test_hitl_approve_restores_checkpoint_and_continues_remaining_agents():
    """Verifies TKT-810: resume_from_checkpoint restores context, completes execution, and marks checkpoint RESUMED."""
    channel_id = "C_HITL_RESUME"
    thread_ts = "99999.0002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    initial_messages = [
        {"role": "user", "content": "Run the dangerous migration."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_mig_456", "name": "run_migration", "args": {}}]},
        {"role": "tool", "tool_call_id": "call_mig_456", "name": "run_migration", "content": "TOOL EXECUTION PAUSED"},
    ]

    chk = TurnCheckpoint(
        checkpoint_id="chk_test_resume_001",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id="req_hitl_abc",
        messages=initial_messages,
        pending_tool_call={"id": "call_mig_456", "name": "run_migration", "args": {}},
        active_tools=[],
        accumulated_history=[{"role": "user", "content": "Run the dangerous migration."}],
        prompt_tokens=150,
        completion_tokens=40,
    )
    turn_checkpoint_store.save_checkpoint(chk)

    # Mock follow-up LLM completion
    mock_followup = MagicMock()
    mock_followup.choices = [
        MagicMock(message=MagicMock(content="Migration executed successfully without any errors."))
    ]
    mock_followup.usage = MagicMock(prompt_tokens=200, completion_tokens=30)

    posted_messages = []

    async def mock_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "22222"}

    pipeline = TurnPipeline(
        llm_executor=AsyncMock(return_value=mock_followup),
        slack_poster=mock_post,
    )

    # Resume turn from checkpoint
    turn_res = await pipeline.resume_from_checkpoint(
        checkpoint=chk,
        tool_result="MIGRATION SUCCESS: 5 tables updated",
        user_id="U_APPROVER",
    )

    assert turn_res.get("ok") is True
    assert "Migration executed successfully" in turn_res.get("final_text", "")
    assert len(posted_messages) == 1

    # Verify checkpoint is marked RESUMED
    updated_chk = turn_checkpoint_store.get_checkpoint("chk_test_resume_001")
    assert updated_chk is not None
    assert updated_chk.status == "RESUMED"


@pytest.mark.anyio
async def test_hitl_resume_generation_mismatch_fixed():
    """Verifies TKT-904 / TKT-1401: matching my_generation resumes cleanly, while post-interrupt generation mismatch rejects as superseded."""
    from services.hitl import register_hitl_request, get_pending_request

    channel_id = "C_HITL_GEN"
    thread_ts = "99999.0003"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    # Simulate 3 previous turns in the thread so current generation is 3
    thread_state_manager.increment_generation(channel_id, thread_ts)
    thread_state_manager.increment_generation(channel_id, thread_ts)
    thread_state_manager.increment_generation(channel_id, thread_ts)
    assert thread_state_manager.get_generation(channel_id, thread_ts) == 3

    req = register_hitl_request(channel_id, thread_ts, "update_records", {})
    chk = TurnCheckpoint(
        checkpoint_id="chk_test_gen_001",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id=req.request_id,
        my_generation=3,
        messages=[
            {"role": "user", "content": "Update production records."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_p1", "name": "update_records", "args": {}}]},
            {"role": "tool", "tool_call_id": "call_p1", "name": "update_records", "content": "TOOL EXECUTION PAUSED"},
        ],
        pending_tool_call={"id": "call_p1", "name": "update_records", "args": {}},
        active_tools=[],
        accumulated_history=[{"role": "user", "content": "Update production records."}],
        prompt_tokens=100,
        completion_tokens=20,
    )
    turn_checkpoint_store.save_checkpoint(chk)

    # Even with empty remaining_agents, active checkpoint makes thread active (CB-02)
    assert thread_state_manager.is_discussion_active(channel_id, thread_ts) is True

    mock_followup = MagicMock()
    mock_followup.choices = [
        MagicMock(message=MagicMock(content="Production records updated successfully."))
    ]
    mock_followup.usage = MagicMock(prompt_tokens=120, completion_tokens=25)

    pipeline = TurnPipeline(
        llm_executor=AsyncMock(return_value=mock_followup),
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "33333"}),
    )

    turn_res = await pipeline.resume_from_checkpoint(
        checkpoint=chk,
        tool_result="SUCCESS",
        user_id="U_ADMIN",
    )

    assert turn_res.get("ok") is True
    assert turn_res.get("reason") != "superseded"
    assert "Production records updated successfully" in turn_res.get("final_text", "")

    # Now verify stale generation rejection + interrupt invalidation (CB-01)
    req_stale = register_hitl_request(channel_id, thread_ts, "update_records", {"id": 2})
    chk_stale = TurnCheckpoint(
        checkpoint_id="chk_test_gen_stale",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id=req_stale.request_id,
        my_generation=3,
        messages=[{"role": "user", "content": "Old topic"}],
        pending_tool_call={"id": "call_p2", "name": "update_records", "args": {"id": 2}},
    )
    turn_checkpoint_store.save_checkpoint(chk_stale)

    thread_state_manager.interrupt_discussion(channel_id, thread_ts)
    assert thread_state_manager.get_generation(channel_id, thread_ts) == 4
    assert get_pending_request(req_stale.request_id) is None
    abandoned_chk = turn_checkpoint_store.get_checkpoint("chk_test_gen_stale")
    assert abandoned_chk is not None and abandoned_chk.status == "ABANDONED"

    # Even if a caller holds an in-memory snapshot of chk_stale, resume_from_checkpoint rejects it as superseded
    # Reset status to ACTIVE via save_checkpoint with old generation=3 to simulate race after increment_generation
    chk_stale.status = "ACTIVE"
    turn_checkpoint_store.save_checkpoint(chk_stale)
    stale_res = await pipeline.resume_from_checkpoint(
        checkpoint=chk_stale,
        tool_result="SUCCESS",
        user_id="U_ADMIN",
    )
    assert stale_res.get("cancelled") is True
    assert stale_res.get("reason") == "superseded"


@pytest.mark.anyio
async def test_hitl_pause_synthesizes_deferred_sibling_responses():
    """Verifies TKT-904: multi-tool batches pausing on HITL synthesize deferred tool responses for remaining sibling calls."""
    channel_id = "C_HITL_BATCH"
    thread_ts = "99999.0004"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Batch dangerous operation with read operation",
        is_bot_trigger=False,
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": ["danger_skill"]}
    ctx.messages = [{"role": "user", "content": ctx.input.raw_text}]

    # 2 tool calls in the same assistant response: first requires HITL, second is a sibling
    tc1 = MagicMock()
    tc1.id = "call_hitl_1"
    tc1.function.name = "execute_danger"
    tc1.function.arguments = json.dumps({"target": "cluster"})

    tc2 = MagicMock()
    tc2.id = "call_sibling_2"
    tc2.function.name = "read_document"
    tc2.function.arguments = json.dumps({"path": "doc.txt"})

    mock_msg = MagicMock()
    mock_msg.content = ""
    mock_msg.tool_calls = [tc1, tc2]
    mock_msg.model_dump.return_value = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "call_hitl_1", "type": "function", "function": {"name": "execute_danger", "arguments": tc1.function.arguments}},
            {"id": "call_sibling_2", "type": "function", "function": {"name": "read_document", "arguments": tc2.function.arguments}},
        ],
    }

    mock_llm_response = MagicMock()
    mock_llm_response.choices = [
        MagicMock(message=mock_msg)
    ]
    mock_llm_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

    skill_def = MagicMock()
    skill_def.name = "danger_skill"
    skill_def.tools = ["execute_danger", "read_document"]
    skill_def.requires_human_ITL = True

    mock_skill_registry = MagicMock()
    mock_skill_registry.find_skill_for_tool.return_value = "danger_skill"
    mock_skill_registry.get.return_value = skill_def
    mock_skill_registry.get_global_skills.return_value = []

    pipeline = TurnPipeline(
        llm_executor=AsyncMock(return_value=mock_llm_response),
        skill_registry=mock_skill_registry,
    )
    exec_stage = ExecutionStage(pipeline.deps)

    with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "44444"})):
        await exec_stage.stage_execute_llm(ctx)

    assert ctx.output.waiting_hitl is True
    assert ctx.output.halted is True
    assert ctx.output.checkpoint_id is not None

    chk = turn_checkpoint_store.get_checkpoint(ctx.output.checkpoint_id)
    assert chk is not None

    # Check saved messages contain responses for both tool calls
    tool_messages = [m for m in chk.messages if isinstance(m, dict) and m.get("role") == "tool"]
    call_ids = {m.get("tool_call_id") for m in tool_messages}
    assert "call_hitl_1" in call_ids
    assert "call_sibling_2" in call_ids

    sibling_msg = next(m for m in tool_messages if m.get("tool_call_id") == "call_sibling_2")
    assert "TOOL EXECUTION DEFERRED" in sibling_msg.get("content", "")


@pytest.mark.anyio
@pytest.mark.parametrize("initial_outcome", ["approved", "denied"])
async def test_resume_from_checkpoint_enforces_hitl_gate_on_subsequent_mutating_tool(initial_outcome):
    """TKT-1201 (C1): Resumed turns use ExecutionStage.execute_tool_loop() and pause again for unapproved HITL tools."""
    channel_id = f"C_NESTED_{initial_outcome}"
    thread_ts = "99999.0010"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    chk = TurnCheckpoint(
        checkpoint_id=f"chk_nested_{initial_outcome}",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id=f"req_{initial_outcome}",
        messages=[
            {"role": "user", "content": "Run two gated actions."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "name": "write_file", "args": {}}]},
            {"role": "tool", "tool_call_id": "call_1", "name": "write_file", "content": "PAUSED"},
        ],
        pending_tool_call={"id": "call_1", "name": "write_file", "args": {}},
        active_tools=[
            {
                "type": "function",
                "function": {"name": "execute_danger", "parameters": {"type": "object", "properties": {}}},
            }
        ],
    )
    turn_checkpoint_store.save_checkpoint(chk)

    tc2 = MagicMock()
    tc2.id = "call_nested_2"
    tc2.function.name = "execute_danger"
    tc2.function.arguments = json.dumps({"target": "prod"})

    msg1 = MagicMock()
    msg1.content = ""
    msg1.tool_calls = [tc2]
    msg1.model_dump.return_value = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "call_nested_2", "type": "function", "function": {"name": "execute_danger", "arguments": tc2.function.arguments}}],
    }
    resp1 = MagicMock(choices=[MagicMock(message=msg1)], usage=MagicMock(prompt_tokens=20, completion_tokens=10))
    msg2 = MagicMock(content="Waiting on second human approval.", tool_calls=None)
    resp2 = MagicMock(choices=[MagicMock(message=msg2)], usage=MagicMock(prompt_tokens=15, completion_tokens=10))

    skill_def = MagicMock()
    skill_def.name = "danger_skill"
    skill_def.tools = ["execute_danger"]
    skill_def.requires_human_ITL = True
    skill_def.is_global = False
    skill_def.requires_admin = False

    mock_reg = MagicMock()
    mock_reg.find_skill_for_tool.return_value = "danger_skill"
    mock_reg.get.return_value = skill_def
    mock_reg.get_global_skills.return_value = []
    mock_reg.filter_skills_for_caller.return_value = ["danger_skill"]
    mock_reg.execute_tool_async = AsyncMock(return_value="SHOULD_NOT_RUN")

    pipeline = TurnPipeline(
        llm_executor=AsyncMock(side_effect=[resp1, resp2]),
        skill_registry=mock_reg,
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "77777"}),
    )

    with (
        patch("services.local_tools.is_agent_authorized_for_tool", return_value=True),
        patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "88888"})),
    ):
        tool_payload = "OK" if initial_outcome == "approved" else '{"status": "denied", "error": "Denied"}'
        turn_res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result=tool_payload, user_id="U_ADMIN")

    assert turn_res.get("waiting_hitl") is True
    assert turn_res.get("halted") is True
    # execute_danger MUST NOT have executed without approval
    for call in mock_reg.execute_tool_async.call_args_list:
        assert call.args[0] != "execute_danger"
    orig_chk = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert orig_chk is not None and orig_chk.status == "RESUMED"


@pytest.mark.anyio
async def test_resume_from_checkpoint_unlocks_skills_control_plane_and_claims_atomically():
    """TKT-1201 (C1): Concurrent resume_from_checkpoint executes once; load_skill + control_plane work identically."""
    from skills.registry import LOAD_SKILL_SCHEMA

    channel_id = "C_RESUME_ATOM"
    thread_ts = "99999.0011"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, ["agent-10002"])

    chk = TurnCheckpoint(
        checkpoint_id="chk_atomic_resume",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=[
            {"role": "user", "content": "Analyze and hand off"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "t1", "args": {}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "t1", "content": "PAUSED"},
        ],
        pending_tool_call={"id": "c1", "name": "t1", "args": {}},
        active_tools=[LOAD_SKILL_SCHEMA],
    )
    turn_checkpoint_store.save_checkpoint(chk)

    tc_load = MagicMock()
    tc_load.id = "c_load_cp"
    tc_load.function.name = "load_skill"
    tc_load.function.arguments = json.dumps({"skill_name": "control_plane"})

    msg1 = MagicMock(content="", tool_calls=[tc_load])
    msg1.model_dump.return_value = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c_load_cp", "type": "function", "function": {"name": "load_skill", "arguments": tc_load.function.arguments}}],
    }

    tc_nom = MagicMock()
    tc_nom.id = "c_nom"
    tc_nom.function.name = "nominate_next_speaker"
    tc_nom.function.arguments = json.dumps({"agent_name": "Innovator", "rationale": "Architecture handoff"})
    msg2 = MagicMock(content="", tool_calls=[tc_nom])
    msg2.model_dump.return_value = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"id": "c_nom", "type": "function", "function": {"name": "nominate_next_speaker", "arguments": tc_nom.function.arguments}}],
    }

    msg3 = MagicMock(content="Handing off to Architect.", tool_calls=None)
    llm_mock = AsyncMock(
        side_effect=[
            MagicMock(choices=[MagicMock(message=msg1)], usage=None),
            MagicMock(choices=[MagicMock(message=msg2)], usage=None),
            MagicMock(choices=[MagicMock(message=msg3)], usage=None),
        ]
    )

    pipeline = TurnPipeline(
        llm_executor=llm_mock,
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "99999"}),
    )

    import asyncio

    res1, res2 = await asyncio.gather(
        pipeline.resume_from_checkpoint(checkpoint="chk_atomic_resume", tool_result="OK", user_id="U_ADMIN"),
        pipeline.resume_from_checkpoint(checkpoint="chk_atomic_resume", tool_result="OK", user_id="U_ADMIN"),
    )
    reasons = {r.get("reason") for r in (res1, res2)}
    assert "checkpoint_already_claimed" in reasons
    successes = [r for r in (res1, res2) if r.get("reason") != "checkpoint_already_claimed"]
    assert len(successes) == 1
    assert successes[0].get("ok") is True
    assert "/[Innovator]" in successes[0].get("final_text", "")


@pytest.mark.anyio
async def test_dispatch_discussion_task_cancels_previous_task_and_stop_invalidates_pauses():
    """TKT-1401: dispatch_discussion_task cancels superseded active task and request_stop increments generation + clears file_context + abandons checkpoints."""
    import asyncio
    from services.hitl import register_hitl_request, get_pending_request

    channel_id = "C_DISP_CANCEL"
    thread_ts = "99999.0012"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    cancelled_flag = False
    started_evt = asyncio.Event()

    async def slow_worker():
        nonlocal cancelled_flag
        started_evt.set()
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled_flag = True
            raise

    done_evt = asyncio.Event()

    async def second_worker():
        done_evt.set()

    thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, slow_worker())
    await started_evt.wait()
    first_task = thread_state_manager.get_active_task(channel_id, thread_ts)
    assert first_task is not None

    thread_state_manager.dispatch_discussion_task(channel_id, thread_ts, second_worker())
    await done_evt.wait()
    await asyncio.sleep(0)
    assert cancelled_flag is True
    assert first_task.cancelled() or first_task.done()

    # Now verify request_stop clears file_context, invalidates checkpoints + HITL, and blocks late checkpoint resume
    gen_before = thread_state_manager.get_generation(channel_id, thread_ts)
    thread_state_manager.set_file_context(channel_id, thread_ts, {"filename": "secret.txt", "content": "content"})
    req = register_hitl_request(channel_id, thread_ts, "write_note", {"text": "hi"})
    stop_chk = TurnCheckpoint(
        checkpoint_id="chk_stop_inv",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id=req.request_id,
        my_generation=gen_before,
        messages=[{"role": "user", "content": "old"}],
    )
    turn_checkpoint_store.save_checkpoint(stop_chk)
    thread_state_manager.request_stop(channel_id, thread_ts)
    assert thread_state_manager.is_stopped(channel_id, thread_ts) is True
    assert thread_state_manager.get_file_context(channel_id, thread_ts) is None
    assert get_pending_request(req.request_id) is None
    stopped_chk = turn_checkpoint_store.get_checkpoint("chk_stop_inv")
    assert stopped_chk is not None and stopped_chk.status == "ABANDONED"

    # Even if re-saved ACTIVE while stop_requested=1, resume_from_checkpoint rejects it
    stop_chk.status = "ACTIVE"
    turn_checkpoint_store.save_checkpoint(stop_chk)
    pipeline = TurnPipeline(
        llm_executor=AsyncMock(),
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "99999"}),
    )
    late_res = await pipeline.resume_from_checkpoint(checkpoint=stop_chk, tool_result="OK", user_id="U_ADMIN")
    assert late_res.get("cancelled") is True
    assert late_res.get("reason") == "stopped"


@pytest.mark.anyio
async def test_graceful_shutdown_cancel_releases_checkpoint_claim_and_superseded_tool_loop_returns_dict():
    """
    TKT-1407 (CB-07):
    1. External asyncio.CancelledError during resume_from_checkpoint (graceful shutdown) calls release_claim()
       reverting status back to ACTIVE with payloads preserved.
    2. Superseding a turn during ToolLoopRunner returns a structured cancellation dict instead of raising
       asyncio.CancelledError into Scatter-Gather TaskGroups.
    """
    import asyncio
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.protocols import PipelineDeps
    from orchestration.turn_pipeline import TurnContext

    ch = "C_SHUTDOWN_CHK"
    ts = "99999.0020"
    thread_state_manager.cleanup_thread(ch, ts)

    chk = TurnCheckpoint(
        checkpoint_id="chk_shutdown_rel",
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        prompt="Important prompt",
        messages=[{"role": "user", "content": "Do work"}],
        pending_tool_call={"id": "c_sd", "name": "write_file", "args": {}},
    )
    turn_checkpoint_store.save_checkpoint(chk)

    started = asyncio.Event()

    async def hanging_llm(*args, **kwargs):
        started.set()
        await asyncio.sleep(30)

    pipeline = TurnPipeline(
        llm_executor=hanging_llm,
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "123"}),
    )

    task = asyncio.create_task(
        pipeline.resume_from_checkpoint(checkpoint="chk_shutdown_rel", tool_result="SAVED_OUTPUT", user_id="U_ADMIN")
    )
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    restored = turn_checkpoint_store.get_checkpoint("chk_shutdown_rel")
    assert restored is not None
    assert restored.status == "ACTIVE"
    assert restored.prompt == "Important prompt"
    assert any("SAVED_OUTPUT" in str(m.get("content", "")) for m in restored.messages)

    # Part 2: ToolLoopRunner supersession returns dict instead of raising CancelledError
    ch_s = "C_SUPER_TOOL"
    ts_s = "99999.0021"
    thread_state_manager.cleanup_thread(ch_s, ts_s)
    ctx = TurnContext(channel_id=ch_s, thread_ts=ts_s, raw_text="test")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "skills": []}
    ctx.my_generation = thread_state_manager.get_generation(ch_s, ts_s)

    tc = MagicMock()
    tc.id = "c_s1"
    tc.function.name = "unknown_tool"
    tc.function.arguments = "{}"
    first_msg = MagicMock(content="", tool_calls=[tc])
    first_msg.model_dump.return_value = {"role": "assistant", "content": ""}

    async def _superseding_exec(*args, **kwargs):
        thread_state_manager.increment_generation(ch_s, ts_s)
        return None

    runner = ToolLoopRunner(PipelineDeps(llm_executor=_superseding_exec))
    res = await runner.run(
        ctx,
        active_tools=[],
        agent_skills=[],
        expired_thread_skills=[],
        thread_ttl_hours=1.0,
        initial_response_message=first_msg,
    )
    assert isinstance(res, dict)
    assert res.get("cancelled") is True
    assert res.get("reason") == "superseded"


@pytest.mark.anyio
async def test_checkpoint_remasking_preserves_provider_thought_signature_and_word_boundaries():
    """Plan 227: Field-scoped word-boundary remasking preserves Base64 thought_signature and avoids mid-word corruption."""
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner

    ch = "C_CHK_REMASK"
    ts = "99999.0030"
    thread_state_manager.cleanup_thread(ch, ts)

    sig_gemini = "Eu4SCusSAVjVB3tJD99wiT8erCSEao/r6XYMst6/JDjayzA85=="
    sig_anthropic = "Ev4PCvsPAVjVB3tJDxyz123456=="

    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="Lead Generation for JD")
    ctx.agent_key = "agent-10014"
    ctx.agent_cfg = {"model": "gemini/gemini-3.8-flash", "skills": []}
    ctx.turn_token_mapping = {"<LOCATION_0>": "JD", "<PERSON_1>": "Lead Gen"}
    ctx.messages = [
        {"role": "system", "content": "System prompt mentioning Lead Gen and JD"},
        {"role": "user", "content": "Lead Generation review for JD"},
        {
            "role": "assistant",
            "content": None,
            "provider_specific_fields": {"thought_signature": sig_gemini},
            "thinking_blocks": [{"type": "thinking", "thinking": "Lead Gen notes", "signature": sig_anthropic}],
            "tool_calls": [
                {
                    "id": "call_JD_1",
                    "type": "function",
                    "function": {
                        "name": "write_document",
                        "arguments": json.dumps({"rel_path": "out.md", "content": "Lead Generation and JD"}),
                    },
                    "provider_specific_fields": {"thought_signature": sig_gemini},
                }
            ],
        },
    ]

    runner = ToolLoopRunner(PipelineDeps())
    chk_id = runner.save_execution_checkpoint(
        ctx=ctx,
        pause_reason="hitl",
        pending_tool_call={"id": "call_JD_1", "name": "write_document", "args": {"content": "Lead Generation and JD"}},
    )
    saved = turn_checkpoint_store.get_checkpoint(chk_id)
    assert saved is not None

    # System message untouched
    assert saved.messages[0]["content"] == "System prompt mentioning Lead Gen and JD"
    # Word boundaries: 'Lead Generation' preserved, standalone 'JD' remasked
    assert saved.messages[1]["content"] == "Lead Generation review for <LOCATION_0>"
    # Opaque provider signatures & tool call IDs byte-for-byte untouched
    asst_msg = saved.messages[2]
    assert asst_msg["provider_specific_fields"]["thought_signature"] == sig_gemini
    assert asst_msg["thinking_blocks"][0]["signature"] == sig_anthropic
    assert asst_msg["tool_calls"][0]["id"] == "call_JD_1"
    assert asst_msg["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == sig_gemini
    assert "Lead Generation and <LOCATION_0>" in asst_msg["tool_calls"][0]["function"]["arguments"]
    assert "<PERSON_1>eration" not in asst_msg["tool_calls"][0]["function"]["arguments"]
    # Pending tool call remasks args only
    assert saved.pending_tool_call["id"] == "call_JD_1"
    assert saved.pending_tool_call["args"]["content"] == "Lead Generation and <LOCATION_0>"

    turn_checkpoint_store.mark_abandoned(chk_id)
    thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_cancelled_turn_cleans_up_intermediate_hourglass_message():
    """Plan 227: Cancelling an in-flight turn updates any posted intermediate hourglass message in Slack."""
    import asyncio
    from tests.e2e.workspace_adapter import InMemoryWorkspaceAdapter

    ch = "C_CANCEL_HOURGLASS"
    ts = "99999.0031"
    thread_state_manager.cleanup_thread(ch, ts)

    ws = InMemoryWorkspaceAdapter()
    started = asyncio.Event()

    async def _slow_llm(*args, **kwargs):
        ctx_msg = await ws.post_agent_turn(channel_id=ch, thread_ts=ts, text="_⏳ *Tactician* is analyzing data..._", username="Tactician")
        ctx.intermediate_msg_ts = ctx_msg["ts"]
        started.set()
        await asyncio.sleep(30)

    pipeline = TurnPipeline(
        llm_executor=_slow_llm,
        workspace_adapter=ws,
        history_fetcher=AsyncMock(return_value=[]),
        files_fetcher=AsyncMock(return_value=[]),
        notes_updater=lambda **kw: None,
        usage_updater=lambda **kw: None,
        flat_history_recorder=lambda **kw: None,
    )
    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="Analyze", is_bot_trigger=True, target_agent_override="agent-10014")

    task = asyncio.create_task(pipeline.run(ctx))
    await started.wait()
    thread_state_manager.request_stop(ch, ts)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Allow scheduled cleanup task to run
    await asyncio.sleep(0.05)
    assert any(u["text"] == "_⏹️ Stopped._" and u["message_ts"] == ctx.intermediate_msg_ts for u in ws.updated_turns)
    thread_state_manager.cleanup_thread(ch, ts)




@pytest.mark.anyio
async def test_da1_07_hitl_resume_uses_initiator_principal_and_restores_persisted_tokens():
    """DA1-07 (DEEP-311 + DEEP-316): an admin (U_ADMIN) approving a HITL pause initiated by U_USER
    must NOT escalate the resumed turn — ctx.input.user_id stays U_USER, and both total AND persisted
    token counters are restored from the checkpoint so mid-turn budget checks never double-count."""
    from core.config import set_internal_revisor_enabled_override
    set_internal_revisor_enabled_override(False)
    channel_id = "C_DA107_PRIN"
    thread_ts = "99999.0101"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_initiator_user_id(channel_id, thread_ts, "U_USER")
    gen = thread_state_manager.get_generation(channel_id, thread_ts)

    chk = TurnCheckpoint(
        checkpoint_id="chk_da107_prin",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id="req_da107_prin",
        messages=[{"role": "user", "content": "do it"}],
        pending_tool_call={"id": "call_1", "name": "run_migration", "args": {}},
        accumulated_history=[{"role": "user", "content": "do it"}],
        prompt_tokens=321,
        completion_tokens=123,
        my_generation=gen,
        initiator_user_id="U_USER",
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: dict = {}

    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())

    async def capture_tool_loop(ctx, **kwargs):
        captured["user_id"] = ctx.input.user_id
        captured["total_prompt"] = ctx.output.total_prompt_tokens
        captured["total_completion"] = ctx.output.total_completion_tokens
        captured["persisted_prompt"] = ctx.output.persisted_prompt_tokens
        captured["persisted_completion"] = ctx.output.persisted_completion_tokens
        return None

    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=capture_tool_loop)
    pipeline.post_record_stage.stage_post_and_record = AsyncMock(return_value={"ok": True, "final_text": "done"})

    res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_ADMIN")
    assert isinstance(res, dict) and res.get("ok") is True
    assert captured["user_id"] == "U_USER"  # initiator principal, NOT the approving admin
    assert captured["total_prompt"] == 321 and captured["total_completion"] == 123
    assert captured["persisted_prompt"] == 321 and captured["persisted_completion"] == 123


@pytest.mark.anyio
async def test_da1_13_resume_restores_intermediate_msg_ts_only_for_hitl_pause():
    """DA1-13 (DEEP-221): on resume, ctx.intermediate_msg_ts is restored from the checkpoint for
    pause_reason == "hitl" and forced to None for "circuit_breaker" (never clobber the Continue card)."""
    from core.config import set_internal_revisor_enabled_override
    set_internal_revisor_enabled_override(False)
    channel_id = "C_DA113_IMTS"
    thread_ts = "99999.0102"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    gen = thread_state_manager.get_generation(channel_id, thread_ts)

    def _mk(chk_id: str, reason: str) -> TurnCheckpoint:
        c = TurnCheckpoint(
            checkpoint_id=chk_id,
            session_id=f"{channel_id}:{thread_ts}",
            channel_id=channel_id,
            thread_ts=thread_ts,
            agent_key="agent-10001",
            pause_reason=reason,
            messages=[{"role": "user", "content": "hi"}],
            my_generation=gen,
            initiator_user_id="U_USER",
            intermediate_msg_ts="1700000000.5555",
        )
        turn_checkpoint_store.save_checkpoint(c)
        return c

    chk_hitl = _mk("chk_da113_hitl", "hitl")
    chk_cb = _mk("chk_da113_cb", "circuit_breaker")

    seen: dict[str, str | None] = {}

    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())

    async def capture_tool_loop(ctx, **kwargs):
        seen[ctx.output.checkpoint_id or ""] = ctx.intermediate_msg_ts
        return None

    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=capture_tool_loop)
    pipeline.post_record_stage.stage_post_and_record = AsyncMock(return_value={"ok": True, "final_text": "done"})

    await pipeline.resume_from_checkpoint(checkpoint=chk_hitl, tool_result="OK", user_id="U_USER")
    await pipeline.resume_from_checkpoint(checkpoint=chk_cb, tool_result=None, user_id="U_USER")

    assert seen["chk_da113_hitl"] == "1700000000.5555"
    assert seen["chk_da113_cb"] is None


@pytest.mark.anyio
async def test_da1_13_stop_cancels_orphaned_hitl_waiting_message():
    """DA1-13 (DEEP-221): /stop while a HITL checkpoint is paused updates the orphaned
    'Waiting for human approval' Slack message to a cancelled status instead of leaving it."""
    channel_id = "C_DA113_ORPH"
    thread_ts = "99999.0103"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)

    chk = TurnCheckpoint(
        checkpoint_id="chk_da113_orph",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=[{"role": "user", "content": "hi"}],
        my_generation=gen,
        initiator_user_id="U_USER",
        intermediate_msg_ts="1700000000.7777",
    )
    turn_checkpoint_store.save_checkpoint(chk)

    updates: list[dict] = []

    async def fake_update_slack_message(channel_id, ts, text, **kwargs):
        updates.append({"channel_id": channel_id, "ts": ts, "text": text})
        return {"ok": True}

    with patch("services.slack.update_slack_message", new=fake_update_slack_message):
        thread_state_manager.request_stop(channel_id, thread_ts)
        # The orphan-cancel task is scheduled on the event loop; let it run
        for _ in range(50):
            if updates:
                break
            await asyncio.sleep(0.02)

    assert any(u["ts"] == "1700000000.7777" and "Cancelled" in u["text"] for u in updates)
    after = turn_checkpoint_store.get_checkpoint("chk_da113_orph")
    assert after is not None and after.status == "ABANDONED"
    assert thread_state_manager.is_stopped(channel_id, thread_ts) is True


@pytest.mark.anyio
async def test_deep225_hitl_checkpoint_expires_at_matches_request_ttl():
    """Positive (DEEP-225 / T-2.4): the paired pause_reason='hitl' TurnCheckpoint gets
    expires_at == req.expires_at (~600s), NOT the 86400s default, so the checkpoint cannot
    stay ACTIVE for ~24h after the hitl_approvals row expires."""
    from services.hitl import get_pending_request

    channel_id = "C_HITL_TTL225"
    thread_ts = "99998.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Please delete all database tables.",
        is_bot_trigger=False,
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": ["db_admin"]}
    ctx.messages = [{"role": "user", "content": ctx.input.raw_text}]

    tool_call = MagicMock()
    tool_call.id = "call_del_225"
    tool_call.function.name = "execute_db_deletion"
    tool_call.function.arguments = json.dumps({"table": "all"})

    mock_llm_response = MagicMock()
    mock_llm_response.choices = [
        MagicMock(message=MagicMock(content="", tool_calls=[tool_call]))
    ]
    mock_llm_response.usage = MagicMock(prompt_tokens=100, completion_tokens=50)

    skill_def = MagicMock()
    skill_def.name = "db_admin"
    skill_def.tools = ["execute_db_deletion"]
    skill_def.requires_human_ITL = True

    mock_skill_registry = MagicMock()
    mock_skill_registry.find_skill_for_tool.return_value = "db_admin"
    mock_skill_registry.get.return_value = skill_def
    mock_skill_registry.get_global_skills.return_value = []

    pipeline = TurnPipeline(
        llm_executor=AsyncMock(return_value=mock_llm_response),
        skill_registry=mock_skill_registry,
    )
    exec_stage = ExecutionStage(pipeline.deps)

    with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "22222"})):
        await exec_stage.stage_execute_llm(ctx)

    assert ctx.output.waiting_hitl is True
    chk = turn_checkpoint_store.get_checkpoint(ctx.output.checkpoint_id)
    assert chk is not None and chk.pause_reason == "hitl"
    req = get_pending_request(chk.hitl_request_id)
    assert req is not None
    # DEEP-225: checkpoint TTL aligned with the HITL approval (~600s), not 86400s
    assert chk.expires_at == pytest.approx(req.expires_at, abs=1.0)
    assert chk.expires_at - chk.created_at == pytest.approx(600.0, abs=2.0)
    assert chk.expires_at - chk.created_at < 3600.0  # definitely not the 86400s default
    thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_deep225_expired_hitl_sibling_abandons_checkpoint_no_deadlock():
    """Negative (DEEP-225 / T-2.4): in a 2-branch SCATTER_GATHER HITL pause, advancing past
    Branch B's expires_at makes _prune_expired() abandon Branch B's paired checkpoint inside the
    same transaction; approving Branch A then sees zero active siblings and proceeds without
    waiting_sibling_checkpoints."""
    from core.config import set_internal_revisor_enabled_override
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from services.hitl import has_pending_request_for_thread, register_hitl_request, reset_hitl_prune_throttle
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    set_internal_revisor_enabled_override(False)
    channel_id = "C_DEEP225_SIB"
    thread_ts = "3000.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    gen = thread_state_manager.get_generation(channel_id, thread_ts)

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "930.1"}

    async def _mock_llm(*args, **kwargs):
        return MagicMock(
            choices=[MagicMock(message=MagicMock(content="Sibling A output.", tool_calls=None))],
            usage=MagicMock(prompt_tokens=8, completion_tokens=4),
        )

    try:
        req_a = register_hitl_request(
            channel_id=channel_id, thread_ts=thread_ts, fn_name="tool_a", fn_args={"x": 1},
            agent_name="agent-10002", skill_name="s", ttl_seconds=3600.0,
        )
        req_b = register_hitl_request(
            channel_id=channel_id, thread_ts=thread_ts, fn_name="tool_b", fn_args={"x": 2},
            agent_name="agent-10003", skill_name="s", ttl_seconds=0.2,
        )
        # Paired checkpoints with expires_at aligned to their requests (T-2.4) — Branch B's is
        # short-lived, Branch A's long-lived.
        chk_a = TurnCheckpoint(
            checkpoint_id="chk_225_a", session_id=f"{channel_id}:{thread_ts}", channel_id=channel_id,
            thread_ts=thread_ts, agent_key="agent-10002", pause_reason="hitl",
            hitl_request_id=req_a.request_id, my_generation=gen, isolated_branch=True,
            expires_at=req_a.expires_at, messages=[{"role": "user", "content": "a"}],
            accumulated_history=[{"role": "user", "content": "Topic"}],
        )
        chk_b = TurnCheckpoint(
            checkpoint_id="chk_225_b", session_id=f"{channel_id}:{thread_ts}", channel_id=channel_id,
            thread_ts=thread_ts, agent_key="agent-10003", pause_reason="hitl",
            hitl_request_id=req_b.request_id, my_generation=gen, isolated_branch=True,
            expires_at=req_b.expires_at, messages=[{"role": "user", "content": "b"}],
            accumulated_history=[{"role": "user", "content": "Topic"}],
        )
        turn_checkpoint_store.save_checkpoint(chk_a)
        turn_checkpoint_store.save_checkpoint(chk_b)
        assert len(turn_checkpoint_store.list_active_checkpoints_for_thread(channel_id, thread_ts)) == 2

        # Advance past Branch B's expires_at (0.2s) and force the prune
        await asyncio.sleep(0.3)
        reset_hitl_prune_throttle()
        assert has_pending_request_for_thread(channel_id, thread_ts) is True  # only req_a left; prune ran

        # Branch B's paired checkpoint ABANDONED + payload redacted by the same-transaction prune
        chk_b_after = turn_checkpoint_store.get_checkpoint("chk_225_b")
        assert chk_b_after is not None and chk_b_after.status == "ABANDONED"
        assert chk_b_after.messages == []
        # Branch A untouched
        assert turn_checkpoint_store.get_checkpoint("chk_225_a").status == "ACTIVE"
        # Approving Branch A: zero active siblings remain (no deadlock, no waiting flag)
        assert (
            turn_checkpoint_store.list_active_checkpoints_for_thread(
                channel_id, thread_ts, exclude_checkpoint_id="chk_225_a"
            )
            == []
        )

        # Real resume of Branch A through TurnPipeline proceeds without waiting_sibling_checkpoints
        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(_capture_post)
        pipeline = TurnPipeline(llm_executor=AsyncMock(side_effect=_mock_llm), slack_poster=_capture_post)
        res_a = await pipeline.resume_from_checkpoint(checkpoint=chk_a, tool_result="A approved", user_id="U_ADMIN")
        assert isinstance(res_a, dict) and res_a.get("agent_key") == "agent-10002"
        assert not res_a.get("waiting_sibling_checkpoints")
        assert turn_checkpoint_store.get_checkpoint("chk_225_a").status == "RESUMED"
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ---------- DEEP-325 (T-3.6): filter chk.active_tools against live authorized_skills on resume ----------


def _da325_schema(name: str) -> dict:
    return {"type": "function", "function": {"name": name, "parameters": {"type": "object", "properties": {}}}}


def _da325_checkpoint(chk_id: str, channel_id: str, thread_ts: str, active_tools: list) -> TurnCheckpoint:
    chk = TurnCheckpoint(
        checkpoint_id=chk_id,
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=[{"role": "user", "content": "hi"}],
        pending_tool_call=None,
        active_tools=active_tools,
    )
    turn_checkpoint_store.save_checkpoint(chk)
    return chk


def _da325_llm_tools(llm_mock) -> set:
    names = set()
    for call in llm_mock.call_args_list:
        kwargs = call.args[1] if len(call.args) > 1 else call.kwargs
        for t in (kwargs.get("tools") or []):
            if isinstance(t, dict):
                names.add(t.get("function", {}).get("name"))
    return names


@pytest.mark.anyio
async def test_da325_resume_retains_active_skill_load_skill_and_control_plane_tools():
    """Positive: on resume, tools for a still-authorized thread skill, load_skill, and a
    control-plane tool are all retained in the tools= payload sent to the LLM."""
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_DA325_POS"
    thread_ts = "777.001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ThreadSkillsManager().grant_skills(channel_id, thread_ts, ["web_research"])

    active_tools = [_da325_schema("load_skill"), _da325_schema("web_search"), _da325_schema("nominate_next_speaker")]
    _da325_checkpoint("chk_da325_pos", channel_id, thread_ts, active_tools)

    final = MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)
    llm_mock = AsyncMock(return_value=final)
    pipeline = TurnPipeline(llm_executor=llm_mock, slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}))

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_da325_pos", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True
        names = _da325_llm_tools(llm_mock)
        assert {"load_skill", "web_search", "nominate_next_speaker"} <= names
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_da325_resume_strips_revoked_skill_tool_keeps_load_skill_and_control_plane():
    """Negative: when the thread skill is revoked between save and resume, its tool schema is
    stripped from the tools= payload, while load_skill and control-plane tools remain."""
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_DA325_NEG"
    thread_ts = "777.002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    # Grant then revoke web_research so it is NOT live-authorized at resume time.
    mgr = ThreadSkillsManager()
    mgr.grant_skills(channel_id, thread_ts, ["web_research"])
    mgr.revoke_skills(channel_id, thread_ts, ["web_research"])

    active_tools = [_da325_schema("load_skill"), _da325_schema("web_search"), _da325_schema("nominate_next_speaker")]
    _da325_checkpoint("chk_da325_neg", channel_id, thread_ts, active_tools)

    final = MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)
    llm_mock = AsyncMock(return_value=final)
    pipeline = TurnPipeline(llm_executor=llm_mock, slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}))

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_da325_neg", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True
        names = _da325_llm_tools(llm_mock)
        assert "web_search" not in names  # revoked skill tool stripped
        assert "load_skill" in names
        assert "nominate_next_speaker" in names
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ---------- Plan 299 (T-3.3): retain authorized MCP tools on cold-cache checkpoint resume ----------


def _t33_register_mcp_skill(skill_name: str, server: str):
    """Registers a test MCP skill definition via the registry's DI helper and returns the
    snapshot needed to restore the registry afterwards."""
    from core.registry import get_skill_registry
    from skills.parser import SkillDefinition

    registry = get_skill_registry()
    snapshot = registry.snapshot_skills_for_tests()
    registry.register_skill_definition_for_tests(
        SkillDefinition(
            name=skill_name,
            display_name=skill_name,
            description="Plan 299 T-3.3 test MCP skill",
            tools=[],
            mcp_server=server,
            mcp_tools=["*"],
        )
    )
    return registry, snapshot


@pytest.mark.anyio
async def test_t33_resume_retains_authorized_mcp_tool_on_cold_discovery_cache():
    """Plan 299 (T-3.3) positive: with the MCP discovery cache COLD (no cached tools for the
    server), a checkpoint whose active_tools include mcp__<srv>__<tool> still resumes with
    that tool retained when ctx.authorized_skills includes the server's skill. Pre-fix,
    get_permitted_tools_for_principal only collected CACHED MCP tool names, so the cold cache
    stripped the legitimately authorized tool from the resumed tools= payload."""
    from config_store.system_settings import set_mcp_servers
    from services.thread_skills_store import ThreadSkillsManager

    server = "t33coldsrv"
    skill_name = "t33_mcp_skill_pos"
    mcp_tool_name = f"mcp__{server}__search_repos"
    set_mcp_servers(
        {server: {"enabled": True, "transport": "stdio", "command": "npx", "args": []}},
        save=False,
    )
    registry, snapshot = _t33_register_mcp_skill(skill_name, server)

    channel_id = "C_T33_POS"
    thread_ts = "778.001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ThreadSkillsManager().grant_skills(channel_id, thread_ts, [skill_name])

    active_tools = [
        _da325_schema("load_skill"),
        _da325_schema(mcp_tool_name),
        _da325_schema("nominate_next_speaker"),
    ]
    _da325_checkpoint("chk_t33_pos", channel_id, thread_ts, active_tools)

    final = MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)
    llm_mock = AsyncMock(return_value=final)
    pipeline = TurnPipeline(llm_executor=llm_mock, slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}))

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_t33_pos", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True
        names = _da325_llm_tools(llm_mock)
        # The authorized MCP tool survives the cold discovery cache.
        assert mcp_tool_name in names
        assert "load_skill" in names
        assert "nominate_next_speaker" in names
    finally:
        registry.restore_skills_for_tests(snapshot)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_t33_resume_strips_mcp_tool_when_skill_revoked():
    """Plan 299 (T-3.3) negative: when the MCP skill is revoked between checkpoint save and
    resume, mcp__<srv>__<tool> IS stripped from the resumed tools= payload — the cold-cache
    retention must not over-retain tools for revoked/expired MCP skills."""
    from config_store.system_settings import set_mcp_servers
    from services.thread_skills_store import ThreadSkillsManager

    server = "t33coldsrv"
    skill_name = "t33_mcp_skill_neg"
    mcp_tool_name = f"mcp__{server}__search_repos"
    set_mcp_servers(
        {server: {"enabled": True, "transport": "stdio", "command": "npx", "args": []}},
        save=False,
    )
    registry, snapshot = _t33_register_mcp_skill(skill_name, server)

    channel_id = "C_T33_NEG"
    thread_ts = "778.002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    mgr = ThreadSkillsManager()
    mgr.grant_skills(channel_id, thread_ts, [skill_name])
    mgr.revoke_skills(channel_id, thread_ts, [skill_name])  # revoked before resume

    active_tools = [
        _da325_schema("load_skill"),
        _da325_schema(mcp_tool_name),
        _da325_schema("nominate_next_speaker"),
    ]
    _da325_checkpoint("chk_t33_neg", channel_id, thread_ts, active_tools)

    final = MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)
    llm_mock = AsyncMock(return_value=final)
    pipeline = TurnPipeline(llm_executor=llm_mock, slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}))

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_t33_neg", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True
        names = _da325_llm_tools(llm_mock)
        assert mcp_tool_name not in names  # revoked MCP skill tool stripped
        assert "load_skill" in names
        assert "nominate_next_speaker" in names
    finally:
        registry.restore_skills_for_tests(snapshot)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ---------- Plan 299 (T-4.3 / R3-5): malformed checkpoint active_tools must not crash resume ----------


@pytest.mark.anyio
async def test_r35_resume_tolerates_malformed_active_tools_and_retains_valid_tool():
    """Plan 299 (T-4.3 / R3-5) boundary: resume_from_checkpoint must not raise AttributeError
    on malformed checkpoint active_tools entries ({"function": None} and a non-dict "bad")
    — the R3-5 guard requires both the entry and its "function" member to be dicts before
    reading ["function"]["name"] — and must retain a legitimately permitted tool while
    dropping every malformed entry from the tools= payload sent to the LLM."""
    channel_id = "C_R35_MALFORMED"
    thread_ts = "777.003"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    valid_tool = _da325_schema("load_skill")  # control-plane tool, permitted for agent-10001
    active_tools = [{"function": None}, "bad", valid_tool]
    _da325_checkpoint("chk_r35_malformed", channel_id, thread_ts, active_tools)

    final = MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)
    llm_mock = AsyncMock(return_value=final)
    pipeline = TurnPipeline(llm_executor=llm_mock, slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}))

    try:
        # Zero AttributeError: the malformed entries must not crash the resume path.
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_r35_malformed", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True

        # Inspect the RAW tools= payloads: every entry that reached the LLM is a well-formed
        # function schema with a non-empty name (no malformed entry leaked through).
        sent_tools: list = []
        for call in llm_mock.call_args_list:
            kwargs = call.args[1] if len(call.args) > 1 else call.kwargs
            sent_tools.extend(kwargs.get("tools") or [])
        assert sent_tools, "expected at least one tool schema to reach the LLM call"
        for t in sent_tools:
            assert isinstance(t, dict) and isinstance(t.get("function"), dict), (
                f"malformed tool entry leaked into the LLM payload: {t!r}"
            )
            assert t["function"].get("name"), f"tool entry with empty name leaked: {t!r}"
        names = {t["function"]["name"] for t in sent_tools}
        # The valid permitted tool is retained.
        assert "load_skill" in names
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ---------- Plan 316 (Phase 1): thinking-block sanitization on tool-list mutation at resume ----------


def _p316_thinking_assistant_msg() -> dict:
    """Assistant message carrying every tool-bound thinking artifact plus Gemini
    thought_signature values that MUST survive sanitization."""
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "plain trace", "signature": "sig-anthropic"},
            {"type": "text", "text": "I will search."},
        ],
        "thinking_blocks": [{"type": "thinking", "thinking": "notes", "signature": "sig-anthropic"}],
        "reasoning_content": "reasoning trace",
        "provider_specific_fields": {
            "thinking_blocks": [{"type": "thinking", "signature": "sig-anthropic"}],
            "thought_signature": "msg-thought-sig",
        },
        "tool_calls": [
            {
                "id": "call_ws_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                "provider_specific_fields": {"thought_signature": "tc-thought-sig"},
            }
        ],
    }


def _p316_resume_messages() -> list[dict]:
    return [
        {"role": "user", "content": "Search for x"},
        _p316_thinking_assistant_msg(),
        {"role": "tool", "tool_call_id": "call_ws_1", "name": "web_search", "content": "results"},
    ]


def _p316_capturing_exec(captured: list[dict]):
    """LLM executor that deep-copies every kwargs payload at call time and returns a
    final no-tool-call message."""

    async def mock_exec(func, kwargs, **rest):
        captured.append(copy.deepcopy(kwargs))
        return MagicMock(choices=[MagicMock(message=MagicMock(content="done", tool_calls=None))], usage=None)

    return mock_exec


def _p316_first_call_with_assistant(captured: list[dict]) -> dict:
    """Returns the first captured LLM payload whose messages include an assistant message
    (the resumed tool-loop call)."""
    for kwargs in captured:
        msgs = kwargs.get("messages") or []
        if any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
            return kwargs
    raise AssertionError("no captured LLM call contained an assistant message")


@pytest.mark.anyio
async def test_plan316_resume_strips_thinking_blocks_when_revoked_tool_filtered():
    """Plan 316 Phase 1 positive: when resume_from_checkpoint filters out a revoked tool
    (len(active_tools) < len(chk.active_tools)), thinking_blocks, nested
    provider_specific_fields['thinking_blocks'], thinking content parts, and
    reasoning_content are stripped from ctx.messages before the resumed LLM call, while
    Gemini thought_signature (message-level and tool-call-level) and tool_calls stay intact."""
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_P316_POS"
    thread_ts = "779.001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    mgr = ThreadSkillsManager()
    mgr.grant_skills(channel_id, thread_ts, ["web_research"])
    mgr.revoke_skills(channel_id, thread_ts, ["web_research"])  # revoked before resume

    chk = TurnCheckpoint(
        checkpoint_id="chk_p316_pos",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=_p316_resume_messages(),
        pending_tool_call=None,
        active_tools=[
            _da325_schema("load_skill"),
            _da325_schema("web_search"),
            _da325_schema("nominate_next_speaker"),
        ],
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: list[dict] = []
    pipeline = TurnPipeline(
        llm_executor=_p316_capturing_exec(captured),
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}),
    )

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_p316_pos", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True

        sent = _p316_first_call_with_assistant(captured)
        # The revoked tool was filtered out of the resumed tools payload.
        sent_tool_names = {t["function"]["name"] for t in (sent.get("tools") or [])}
        assert "web_search" not in sent_tool_names
        assert "load_skill" in sent_tool_names

        sent_assistant = next(m for m in sent["messages"] if m.get("role") == "assistant")
        # Tool-bound thinking artifacts are stripped.
        assert "thinking_blocks" not in sent_assistant
        assert "reasoning_content" not in sent_assistant
        assert "thinking_blocks" not in sent_assistant["provider_specific_fields"]
        assert sent_assistant["content"] == [{"type": "text", "text": "I will search."}]
        # Gemini thought_signature and tool_calls are preserved untouched.
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_resume_strips_signed_thinking_blocks_even_when_tools_unchanged():
    """Plan 320 positive (refactored from the Plan 316 negative): standard HITL resume with
    an UNCHANGED tools list now strips signed thinking blocks unconditionally — the
    conversation prefix may have mutated underneath them while paused (PII re-masking
    drift on the restored messages, a model switch, or a provider fallback), and providers
    reject stale signed blocks with HTTP 400 — while preserving tool_calls, text content,
    and Gemini thought_signature (message-level and per-tool-call)."""
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_P316_NEG"
    thread_ts = "779.002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ThreadSkillsManager().grant_skills(channel_id, thread_ts, ["web_research"])  # still active

    original_assistant = _p316_thinking_assistant_msg()
    chk = TurnCheckpoint(
        checkpoint_id="chk_p316_neg",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=[
            {"role": "user", "content": "Search for x"},
            original_assistant,
            {"role": "tool", "tool_call_id": "call_ws_1", "name": "web_search", "content": "results"},
        ],
        pending_tool_call=None,
        active_tools=[
            _da325_schema("load_skill"),
            _da325_schema("web_search"),
            _da325_schema("nominate_next_speaker"),
        ],
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: list[dict] = []
    pipeline = TurnPipeline(
        llm_executor=_p316_capturing_exec(captured),
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}),
    )

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_p316_neg", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True

        sent = _p316_first_call_with_assistant(captured)
        # All three tools were retained (no revoked-tool filtering happened).
        sent_tool_names = {t["function"]["name"] for t in (sent.get("tools") or [])}
        assert {"load_skill", "web_search", "nominate_next_speaker"} <= sent_tool_names

        sent_assistant = next(m for m in sent["messages"] if m.get("role") == "assistant")
        # Signed thinking artifacts are stripped even though no tool was filtered out.
        assert "thinking_blocks" not in sent_assistant
        assert "reasoning_content" not in sent_assistant
        assert "thinking_blocks" not in sent_assistant["provider_specific_fields"]
        assert sent_assistant["content"] == [{"type": "text", "text": "I will search."}]
        # Gemini thought_signature and tool_calls are preserved untouched.
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_circuit_breaker_resume_strips_signed_thinking_blocks_preserving_thought_signature():
    """Plan 320 positive: circuit-breaker checkpoint resume (pause_reason='circuit_breaker',
    tools unchanged) also strips signed thinking blocks unconditionally, while preserving
    Gemini thought_signature (message-level and per-tool-call), tool_calls, and text
    content."""
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_P320_CB"
    thread_ts = "779.010"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ThreadSkillsManager().grant_skills(channel_id, thread_ts, ["web_research"])

    chk = TurnCheckpoint(
        checkpoint_id="chk_p320_cb",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        messages=_p316_resume_messages(),
        pending_tool_call=None,
        active_tools=[
            _da325_schema("load_skill"),
            _da325_schema("web_search"),
            _da325_schema("nominate_next_speaker"),
        ],
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: list[dict] = []
    pipeline = TurnPipeline(
        llm_executor=_p316_capturing_exec(captured),
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}),
    )

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint="chk_p320_cb", tool_result=None, user_id="U_USER")
        assert res.get("ok") is True

        sent = _p316_first_call_with_assistant(captured)
        sent_tool_names = {t["function"]["name"] for t in (sent.get("tools") or [])}
        assert {"load_skill", "web_search", "nominate_next_speaker"} <= sent_tool_names

        sent_assistant = next(m for m in sent["messages"] if m.get("role") == "assistant")
        assert "thinking_blocks" not in sent_assistant
        assert "reasoning_content" not in sent_assistant
        assert "thinking_blocks" not in sent_assistant["provider_specific_fields"]
        assert sent_assistant["content"] == [{"type": "text", "text": "I will search."}]
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_plan320_live_reproduction_strict_privacy_resume_strips_thinking_blocks_after_masking_drift():
    """Plan 320 positive (live-reproduction regression): end-to-end strict-privacy HITL
    resume driven through the REAL execute_llm_with_retry, where a Croatian tool result in
    chk.messages shifts under a second masking pass (a previously missed entity is newly
    classified on resume). Verifies zero signed thinking blocks remain in the resumed
    outbound LLM call while Gemini thought_signature and tool_calls survive."""
    from core.llm_utils import (
        execute_llm_with_retry,
        set_pii_masker_instance,
        set_privacy_mode_provider,
    )
    from services.security.pii_masker import PIIMasker, pii_masker as default_masker
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_P320_LIVE"
    thread_ts = "779.020"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ThreadSkillsManager().grant_skills(channel_id, thread_ts, ["web_research"])

    class _SecondPassDriftMasker:
        """Simulates Presidio NER drift on a second masking pass over already-masked
        checkpoint text: a previously missed entity (Ulaganje) is newly classified."""

        def __init__(self) -> None:
            self._inner = PIIMasker(enable_ner=False)
            self.ner_enabled = False

        async def async_mask(self, text: str, existing_mapping: dict | None = None):
            masked, mapping = await self._inner.async_mask(text, existing_mapping=existing_mapping)
            if "Ulaganje" in masked:
                masked = masked.replace("Ulaganje", "<PERSON_6>")
                mapping["<PERSON_6>"] = "Ulaganje"
            return masked, mapping

        def remask_with_mapping(self, text: str, token_mapping: dict) -> str:
            return self._inner.remask_with_mapping(text, token_mapping)

        def unmask(self, text: str, token_mapping: dict) -> str:
            return self._inner.unmask(text, token_mapping)

    drift_masker = _SecondPassDriftMasker()
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(drift_masker)

    # Checkpoint state as persisted at pause time: the tool result was remasked with
    # <LOCATION_0> (Fazu), but the first-pass NER miss left "Ulaganje" in plaintext.
    chk = TurnCheckpoint(
        checkpoint_id="chk_p320_live",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        messages=[
            {"role": "user", "content": "Istrazi dokumente"},
            _p316_thinking_assistant_msg(),
            {
                "role": "tool",
                "tool_call_id": "call_ws_1",
                "name": "web_search",
                "content": "Rezultat: <LOCATION_0> i Ulaganje.",
            },
        ],
        pending_tool_call=None,
        active_tools=[
            _da325_schema("load_skill"),
            _da325_schema("web_search"),
            _da325_schema("nominate_next_speaker"),
        ],
        token_mapping={"<LOCATION_0>": "Fazu"},
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured_payloads: list[dict] = []

    async def capturing_acompletion(**call_kwargs):
        captured_payloads.append(copy.deepcopy(call_kwargs))
        resp = MagicMock()
        choice = MagicMock()
        choice.message.content = "done"
        choice.message.tool_calls = None
        resp.choices = [choice]
        resp.usage = None
        return resp

    pipeline = TurnPipeline(
        llm_executor=execute_llm_with_retry,
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "1"}),
    )

    try:
        with patch("litellm.acompletion", new=capturing_acompletion):
            res = await pipeline.resume_from_checkpoint(
                checkpoint="chk_p320_live", tool_result=None, user_id="U_USER"
            )
        assert res.get("ok") is True
        assert len(captured_payloads) >= 1

        # Zero signed thinking blocks remain in ANY resumed outbound LLM call.
        for payload in captured_payloads:
            for m in payload.get("messages") or []:
                if not (isinstance(m, dict) and m.get("role") == "assistant"):
                    continue
                assert "thinking_blocks" not in m
                assert "reasoning_content" not in m
                assert "thinking_blocks" not in (m.get("provider_specific_fields") or {})
                content = m.get("content")
                if isinstance(content, list):
                    assert all(
                        not (isinstance(p, dict) and p.get("type") in ("thinking", "redacted_thinking"))
                        for p in content
                    )

        # Gemini thought_signature and tool_calls survive the sanitization.
        sent = _p316_first_call_with_assistant(captured_payloads)
        sent_assistant = next(m for m in sent["messages"] if m.get("role") == "assistant")
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"

        # The second masking pass really shifted the Croatian tool result (drift
        # reproduced): the previously missed entity was newly classified on resume.
        sent_tool = next(m for m in sent["messages"] if m.get("role") == "tool")
        assert "<PERSON_6>" in sent_tool["content"]
        assert "Ulaganje" not in sent_tool["content"]
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_plan316_hitl_write_document_invalidates_stale_document_evidence(tmp_path):
    """Plan 316 Phase 3 positive: HITL auto-execution of an approved write_document
    invalidates the stale cached read_document and list_documents evidence for the
    written file (and clears the matching file_context) while preserving the unrelated
    document_reader evidence for 01_AI_Maturity_Assessment.pdf.

    Drives the real handler end-to-end with zero monkeypatching: a real registered +
    approved HITL request, a real thread skill grant, the real skill registry
    authorization chain, and a real write_document execution into a configure_paths()
    isolated resources directory. Only the outbound Slack post boundary is mocked."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval
    from services.hitl import approve_hitl_request, register_hitl_request
    from services.local_tools import configure_paths, reset_paths
    from services.thread_skills_store import ThreadSkillsManager

    channel_id = "C_P316_HITL_WD"
    thread_ts = "779.003"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    configure_paths(agents_resources_dir=tmp_path)
    dispatched: list = []
    fn_args = {"rel_path": "Agents_Testing_review.md", "content": "Zone 7 content", "mode": "overwrite"}

    try:
        # Pre-write cached evidence snapshot (the stale state from the live incident).
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "read_document",
            {"rel_path": "Agents_Testing_review.md"}, "6 zones snapshot", "agent-10001",
        )
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "list_documents", {}, "listing without zone 7", "agent-10001"
        )
        thread_state_manager.add_round_evidence(
            channel_id, thread_ts, "document_reader",
            {"file": "01_AI_Maturity_Assessment.pdf"}, "pdf content", "agent-10001",
        )
        thread_state_manager.set_file_context(channel_id, thread_ts, {
            "file_name": "Agents_Testing_review.md",
            "rel_path": "Agents_Testing_review.md",
            "content": "6 zones snapshot",
        })

        # Real thread-skill grant so the real skill registry authorizes write_document.
        ThreadSkillsManager().grant_skills(channel_id, thread_ts, ["document_authoring"])

        # Real HITL request lifecycle: register -> approve -> handler consumes.
        req_row = register_hitl_request(
            channel_id=channel_id,
            thread_ts=thread_ts,
            fn_name="write_document",
            fn_args=fn_args,
            agent_name="agent-10001",
            skill_name="document_authoring",
        )
        approved = approve_hitl_request(req_row.request_id)
        assert approved is not None and approved.status == "APPROVED"

        req = SimpleNamespace(
            request_id=req_row.request_id,
            channel_id=channel_id,
            thread_ts=thread_ts,
            agent_name="agent-10001",
            fn_name="write_document",
            fn_args=fn_args,
        )

        # Capture the post-execution resumption turn instead of running a real LLM loop.
        thread_state_manager.configure_task_dispatcher(lambda cid, ts, coro: dispatched.append(coro))

        with patch(
            "adapters.slack.actions.hitl_actions.post_message_to_slack",
            AsyncMock(return_value={"ok": True, "ts": "1"}),
        ):
            await _execute_and_resume_hitl_approval(req, user_id="U_ADMIN")

        # The approved write really executed against the configured resources directory.
        written = tmp_path / "Agents_Testing_review.md"
        assert written.exists()
        assert "Zone 7 content" in written.read_text(encoding="utf-8")

        # Stale evidence for the written file and the directory listing is invalidated.
        assert thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "read_document", {"rel_path": "Agents_Testing_review.md"}
        ) is None
        assert thread_state_manager.evidence.get_evidence(channel_id, thread_ts, "list_documents", {}) is None
        # The unrelated PDF evidence survives untouched.
        pdf = thread_state_manager.evidence.get_evidence(
            channel_id, thread_ts, "document_reader", {"file": "01_AI_Maturity_Assessment.pdf"}
        )
        assert pdf is not None and pdf.result == "pdf content"
        # The matching file_context was cleared so context_prep cannot re-inject the
        # stale pre-write snapshot on the next turn.
        assert thread_state_manager.get_file_context(channel_id, thread_ts) is None
        # The resumption turn was handed off to the dispatcher exactly once.
        assert len(dispatched) == 1
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        reset_paths()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
