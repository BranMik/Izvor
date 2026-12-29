import asyncio
import json
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestration.stages.tool_status import _build_tool_status_text
from orchestration.turn_pipeline import (
    TurnContext,
    TurnPipeline,
)


def test_build_tool_status_text():
    mock_tool = MagicMock()
    mock_tool.function.name = "web_search"
    mock_tool.function.arguments = json.dumps({"query": "AI breakthroughs 2026"})

    text = _build_tool_status_text("agent-10001", [mock_tool])
    assert "agent-10001" in text
    assert "is searching the web" in text
    assert "AI breakthroughs 2026" in text

    mock_tool.function.name = "fetch_web_page"
    mock_tool.function.arguments = json.dumps({"url": "https://example.com/data"})
    text_fetch = _build_tool_status_text("agent-10011", [mock_tool])
    assert "agent-10011" in text_fetch
    assert "is fetching webpage" in text_fetch
    assert "https://example.com/data" in text_fetch

    mock_tool.function.name = "load_skill"
    mock_tool.function.arguments = json.dumps({"skill_name": "market_research"})
    text_skill = _build_tool_status_text("Strategist", [mock_tool])
    assert "Strategist" in text_skill
    assert "is loading skill" in text_skill
    assert "market_research" in text_skill


@pytest.mark.anyio
async def test_tool_call_loop_timeout_fallback():
    """Verifies that stage_execute_llm times out and falls back gracefully when tool loop hangs."""
    # Simulate tool call in first response
    mock_tool_call = MagicMock()
    mock_tool_call.id = "call_1"
    mock_tool_call.function.name = "web_search"
    mock_tool_call.function.arguments = json.dumps({"query": "hang forever"})

    mock_resp = MagicMock()
    mock_choice = MagicMock()
    mock_choice.message.content = "Initial analysis before tool"
    mock_choice.message.tool_calls = [mock_tool_call]
    mock_choice.message.model_dump.return_value = {"role": "assistant", "content": "Initial"}
    mock_resp.choices = [mock_choice]

    async def slow_local_tool(name, args):
        await asyncio.sleep(0.5)
        return "slow result"

    mock_retry_fn = AsyncMock(return_value=mock_resp)

    pipeline = TurnPipeline(
        timeout_secs=0.05,
        intermediate_delay_secs=10.0,
        llm_executor=mock_retry_fn,
        tool_executor=slow_local_tool,
    )
    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="12345.6789",
        raw_text="Test prompt",
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {
        "model": "openrouter/auto",
        "username": "agent-10001",
        "skills": ["web_tools"],
    }

    res = await pipeline.execution_stage.stage_execute_llm(ctx)
    assert res is None  # continues gracefully
    assert ctx.output.final_text == "Initial analysis before tool"


@pytest.mark.anyio
async def test_delayed_intermediate_status_and_inplace_update():
    """Verifies that an intermediate message is sent after delay and updated in-place on completion."""
    mock_post_agent = AsyncMock(return_value={"ok": True, "ts": "11111.0001"})
    mock_update_msg = AsyncMock(return_value={"ok": True, "ts": "11111.0001"})

    mock_tool_call = MagicMock()
    mock_tool_call.id = "call_1"
    mock_tool_call.function.name = "web_search"
    mock_tool_call.function.arguments = json.dumps({"query": "AI 2026"})

    mock_initial_resp = MagicMock()
    mock_initial_resp.model = "gemini/gemini-3.8-flash"
    mock_choice_1 = MagicMock()
    mock_choice_1.message.content = ""
    mock_choice_1.message.tool_calls = [mock_tool_call]
    mock_choice_1.message.model_dump.return_value = {"role": "assistant"}
    mock_initial_resp.choices = [mock_choice_1]

    mock_followup_resp = MagicMock()
    mock_followup_resp.model = "gemini/gemini-3.8-flash"
    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = "Here is the final answer about AI 2026."
    mock_choice_2.message.tool_calls = None
    mock_followup_resp.choices = [mock_choice_2]

    async def delayed_tool(name, args):
        await asyncio.sleep(0.12)  # longer than intermediate delay 0.05s
        return "Tool search result"

    mock_retry_fn = AsyncMock(side_effect=[mock_initial_resp, mock_followup_resp])

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=0.05,
        llm_executor=mock_retry_fn,
        tool_executor=delayed_tool,
        slack_poster=mock_post_agent,
        update_message_fn=mock_update_msg,
        notes_updater=MagicMock(),
        usage_updater=MagicMock(),
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="12345.6789",
        raw_text="Tell me about tech",
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {
        "model": "openrouter/auto",
        "username": "agent-10001",
        "skills": ["web_research"],
    }

    res = await pipeline.execution_stage.stage_execute_llm(ctx)
    assert res is None
    assert ctx.output.final_text == "Here is the final answer about AI 2026."
    assert ctx.intermediate_msg_ts == "11111.0001"
    mock_post_agent.assert_called_once()
    assert "is searching the web" in mock_post_agent.call_args[1]["text"]

    # Now run stage_post_and_record to verify in-place update
    post_res = await pipeline.post_record_stage.stage_post_and_record(ctx)
    assert post_res.get("ok") is True
    mock_update_msg.assert_called_once()
    call_kwargs = mock_update_msg.call_args[1]
    assert call_kwargs["channel_id"] == "C_TEST"
    assert call_kwargs["ts"] == "11111.0001"
    assert "Here is the final answer about AI 2026." in call_kwargs["text"]


@pytest.mark.anyio
async def test_delayed_status_on_long_initial_thinking_without_tools():
    """Verifies that >5s initial LLM thinking posts '_⏳ is analyzing data..._' and updates in-place on completion."""
    mock_post_agent = AsyncMock(return_value={"ok": True, "ts": "22222.0001"})
    mock_update_msg = AsyncMock(return_value={"ok": True, "ts": "22222.0001"})

    mock_resp = MagicMock()
    mock_resp.model = "mistral/mistral-large-latest"
    mock_choice = MagicMock()
    mock_choice.message.content = "Deep reasoning conclusion without tools."
    mock_choice.message.tool_calls = None
    mock_resp.choices = [mock_choice]

    async def slow_thinking_llm(*args, **kwargs):
        await asyncio.sleep(0.12)  # exceeds intermediate_delay_secs=0.04
        return mock_resp

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=0.04,
        llm_executor=slow_thinking_llm,
        slack_poster=mock_post_agent,
        update_message_fn=mock_update_msg,
        notes_updater=MagicMock(),
        usage_updater=MagicMock(),
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="12345.6789",
        raw_text="Analyze architectural trade-offs",
    )
    ctx.agent_key = "agent-10008"
    ctx.agent_cfg = {
        "model": "mistral/mistral-large-latest",
        "username": "SecurityArchitect",
        "skills": [],
    }

    res = await pipeline.execution_stage.stage_execute_llm(ctx)
    assert res is None
    assert ctx.intermediate_msg_ts == "22222.0001"
    mock_post_agent.assert_called_once()
    assert "SecurityArchitect* is analyzing data" in mock_post_agent.call_args[1]["text"]

    post_res = await pipeline.post_record_stage.stage_post_and_record(ctx)
    assert post_res.get("ok") is True
    mock_update_msg.assert_called_once()
    assert "Deep reasoning conclusion without tools." in mock_update_msg.call_args[1]["text"]


@pytest.mark.anyio
async def test_multi_tool_iteration_updates_intermediate_status_in_place():
    """Verifies that once intermediate status is active, subsequent tool iterations update the status in-place."""
    mock_post_agent = AsyncMock(return_value={"ok": True, "ts": "33333.0001"})
    mock_update_msg = AsyncMock(return_value={"ok": True, "ts": "33333.0001"})

    tc_search = MagicMock()
    tc_search.id = "call_1"
    tc_search.function.name = "web_search"
    tc_search.function.arguments = json.dumps({"query": "Qdrant pricing"})

    tc_fetch = MagicMock()
    tc_fetch.id = "call_2"
    tc_fetch.function.name = "fetch_web_page"
    tc_fetch.function.arguments = json.dumps({"url": "https://qdrant.tech/pricing"})

    resp_1 = MagicMock()
    choice_1 = MagicMock()
    choice_1.message.content = ""
    choice_1.message.tool_calls = [tc_search]
    choice_1.message.model_dump.return_value = {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "web_search"}}]}
    resp_1.choices = [choice_1]

    resp_2 = MagicMock()
    choice_2 = MagicMock()
    choice_2.message.content = ""
    choice_2.message.tool_calls = [tc_fetch]
    choice_2.message.model_dump.return_value = {"role": "assistant", "tool_calls": [{"id": "call_2", "function": {"name": "fetch_web_page"}}]}
    resp_2.choices = [choice_2]

    resp_3 = MagicMock()
    choice_3 = MagicMock()
    choice_3.message.content = "Qdrant Cloud starts with a free 1GB cluster."
    choice_3.message.tool_calls = None
    resp_3.choices = [choice_3]

    async def tool_exec(name, args):
        if name == "web_search":
            await asyncio.sleep(0.10)  # triggers initial 0.03s status post
            return json.dumps({"results": [{"url": "https://qdrant.tech/pricing"}]})
        return "Qdrant pricing page content"

    mock_retry_fn = AsyncMock(side_effect=[resp_1, resp_2, resp_3])

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=0.03,
        llm_executor=mock_retry_fn,
        tool_executor=tool_exec,
        slack_poster=mock_post_agent,
        update_message_fn=mock_update_msg,
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(channel_id="C_TEST", thread_ts="12345.6789", raw_text="Compare Qdrant pricing")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "gemini/gemini-3.8-flash", "username": "TechLead", "skills": ["web_research"]}

    res = await pipeline.execution_stage.stage_execute_llm(ctx)
    assert res is None
    assert ctx.intermediate_msg_ts == "33333.0001"
    mock_post_agent.assert_called_once()
    assert "is searching the web" in mock_post_agent.call_args[1]["text"]
    assert mock_update_msg.call_count >= 1
    assert any("is fetching webpage" in c.kwargs.get("text", "") for c in mock_update_msg.call_args_list)


@pytest.mark.anyio
async def test_tool_loop_timeout_after_gathering_evidence_runs_final_synthesis():
    """Verifies that if a later tool iteration times out after Iteration 1 gathered evidence, final synthesis still runs."""
    tc_1 = MagicMock()
    tc_1.id = "call_1"
    tc_1.function.name = "web_search"
    tc_1.function.arguments = json.dumps({"query": "Pinecone pricing"})

    tc_2 = MagicMock()
    tc_2.id = "call_2"
    tc_2.function.name = "fetch_web_page"
    tc_2.function.arguments = json.dumps({"url": "https://pinecone.io/slow"})

    resp_1 = MagicMock()
    choice_1 = MagicMock()
    choice_1.message.content = ""
    choice_1.message.tool_calls = [tc_1]
    choice_1.message.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [{"id": "call_1", "function": {"name": "web_search", "arguments": '{"query": "Pinecone pricing"}'}}],
    }
    resp_1.choices = [choice_1]

    resp_2 = MagicMock()
    choice_2 = MagicMock()
    choice_2.message.content = ""
    choice_2.message.tool_calls = [tc_2]
    choice_2.message.model_dump.return_value = {
        "role": "assistant",
        "tool_calls": [{"id": "call_2", "function": {"name": "fetch_web_page", "arguments": '{"url": "https://pinecone.io/slow"}'}}],
    }
    resp_2.choices = [choice_2]

    resp_synthesis = MagicMock()
    choice_syn = MagicMock()
    choice_syn.message.content = "Synthesized answer from Iteration 1 Pinecone pricing evidence."
    choice_syn.message.tool_calls = None
    resp_synthesis.choices = [choice_syn]

    async def tool_exec(name, args):
        if name == "web_search":
            return json.dumps({"results": [{"title": "Pinecone", "snippet": "$50/mo standard"}]})
        await asyncio.sleep(0.5)  # exceeds timeout_secs=0.08 on Iteration 2
        return "unreachable"

    mock_retry_fn = AsyncMock(side_effect=[resp_1, resp_2, resp_synthesis])

    pipeline = TurnPipeline(
        timeout_secs=0.08,
        intermediate_delay_secs=10.0,
        llm_executor=mock_retry_fn,
        tool_executor=tool_exec,
    )
    ctx = TurnContext(channel_id="C_TEST", thread_ts="12345.6789", raw_text="Check Pinecone pricing")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "mistral/mistral-large-latest", "username": "agent-10001", "skills": ["web_research"]}

    res = await pipeline.execution_stage.stage_execute_llm(ctx)
    assert res is None
    assert ctx.output.final_text == "Synthesized answer from Iteration 1 Pinecone pricing evidence."
    assert mock_retry_fn.call_count == 3


@pytest.mark.anyio
async def test_da1_13_hitl_checkpoint_persists_intermediate_msg_ts_and_initiator():
    """DA1-13/DA1-07 (DEEP-221 + DEEP-311): save_execution_checkpoint persists
    ctx.intermediate_msg_ts and ctx.input.user_id (initiator) onto the durable checkpoint so a
    later resume can update the same Slack status message instead of posting a duplicate."""
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.thread_state import thread_state_manager
    from services.turn_checkpoint_store import turn_checkpoint_store

    channel_id = "C_DA113_SAVE"
    thread_ts = "55555.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="run tool",
        user_id="U_USER",
        is_bot_trigger=False,
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": []}
    ctx.messages = [{"role": "user", "content": "run tool"}]
    ctx.intermediate_msg_ts = "1700000000.9999"
    ctx.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)

    runner = ToolLoopRunner(TurnPipeline().deps)
    chk_id = runner.save_execution_checkpoint(ctx, "hitl", pending_tool_call={"id": "c1", "name": "t", "args": {}})
    assert chk_id

    chk = turn_checkpoint_store.get_checkpoint(chk_id)
    assert chk is not None
    assert chk.intermediate_msg_ts == "1700000000.9999"
    assert chk.initiator_user_id == "U_USER"
    assert chk.pause_reason == "hitl"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)


# ---------- DEEP-323 (T-3.4): non-object JSON tool arguments in the tool loop ----------


def _da323_ctx() -> TurnContext:
    ctx = TurnContext(channel_id="C_DA323", thread_ts="1.1", raw_text="list files please")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "openrouter/auto", "username": "agent-10001", "skills": ["web_tools", "local_tools"]}
    return ctx


def _da323_resp_with_tool(args_str: str, tool_name: str = "list_documents"):
    tc = MagicMock()
    tc.id = "call_bad"
    tc.function.name = tool_name
    tc.function.arguments = args_str
    resp = MagicMock()
    ch = MagicMock()
    ch.message.content = ""
    ch.message.tool_calls = [tc]
    ch.message.model_dump.return_value = {"role": "assistant"}
    resp.choices = [ch]
    return resp


def _da323_final_resp(text: str = "Recovered final answer."):
    resp = MagicMock()
    ch = MagicMock()
    ch.message.content = text
    ch.message.tool_calls = None
    resp.choices = [ch]
    return resp


@pytest.mark.anyio
@pytest.mark.parametrize("args_str", ["[]", '"report.pdf"', "42"])
async def test_da323_tool_loop_non_object_args_inline_error_and_turn_recovers(args_str):
    """Valid non-object JSON arguments produce an inline tool error (no AttributeError) and
    the turn recovers on the next LLM iteration."""
    mock_llm = AsyncMock(side_effect=[_da323_resp_with_tool(args_str), _da323_final_resp()])
    executed: list = []

    async def tool_exec(name, args):
        executed.append((name, args))
        return "ok"

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=tool_exec,
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "Recovered final answer."  # turn recovered
    assert executed == []  # the bad-args call was never dispatched to the executor
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    assert any(
        "TOOL EXECUTION ERROR: Tool arguments must be a JSON object." in str(m.get("content", ""))
        for m in tool_msgs
    )


@pytest.mark.anyio
async def test_da323_tool_loop_null_args_coerced_not_rejected_and_recovers():
    """arguments="null" coerces to {} (NOT the non-object error) and the turn recovers."""
    mock_llm = AsyncMock(side_effect=[_da323_resp_with_tool("null", tool_name="web_search"), _da323_final_resp("done")])

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=AsyncMock(return_value="ok"),
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "done"  # turn recovered without AttributeError
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    assert not any("Tool arguments must be a JSON object." in str(m.get("content", "")) for m in tool_msgs)


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [[], ["x"], "report.pdf", 42])
async def test_da323_skill_registry_execute_tool_non_object_args_rejected(bad):
    """SkillRegistry.execute_tool_async fails closed on non-object arguments."""
    from core.domain import SYSTEM_PRINCIPAL
    from core.registry import get_skill_registry

    res = await get_skill_registry().execute_tool_async("list_documents", bad, agent_name=SYSTEM_PRINCIPAL)
    assert res == "TOOL EXECUTION ERROR: Tool arguments must be a JSON object."


@pytest.mark.anyio
async def test_da323_skill_registry_execute_tool_null_args_coerced_and_executes():
    """SkillRegistry.execute_tool_async coerces None -> {} and executes the 0-arg tool."""
    import json as _json

    from core.domain import SYSTEM_PRINCIPAL
    from core.registry import get_skill_registry

    res = await get_skill_registry().execute_tool_async("list_documents", None, agent_name=SYSTEM_PRINCIPAL)
    parsed = _json.loads(res)
    assert "arguments must be a JSON object" not in res
    assert "contents" in parsed


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [[], "report.pdf", 42])
async def test_da323_mcp_bridge_non_object_args_rejected_async(bad):
    from services.mcp.security_bridge import execute_external_mcp_tool

    res = await execute_external_mcp_tool("mcp__srv__tool", bad)
    assert res == "TOOL EXECUTION ERROR: Tool arguments must be a JSON object."


def test_da323_control_plane_non_object_args_rejected():
    """ControlPlaneHandler.apply_tool_effect fails closed on non-object fn_args."""
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.control_plane_handler import ControlPlaneHandler

    handler = ControlPlaneHandler(PipelineDeps())
    ctx = TurnContext(channel_id="C_CP", thread_ts="1.2", raw_text="nominate")
    ctx.agent_key = "agent-10001"
    for bad in ([], ["x"], "report.pdf", 42):
        out = handler.apply_tool_effect(fn_name="nominate_next_speaker", fn_args=bad, ctx=ctx)
        assert out == "TOOL EXECUTION ERROR: Tool arguments must be a JSON object."


# ---------- R3-3 / DEEP-323: null coerced to {} and non-object args on all tool kinds ----------


@pytest.mark.anyio
async def test_r3_3_tool_loop_null_args_invokes_tool_with_empty_dict_not_none():
    """R3-3 positive: arguments="null" coerces raw_args AND fn_args to {} so the tool is invoked
    with args == {} (never None, never the non-object rejection). Uses an authorized control-plane
    tool so the captured args land in the custom executor mock."""
    mock_llm = AsyncMock(
        side_effect=[_da323_resp_with_tool("null", tool_name="nominate_next_speaker"), _da323_final_resp("done")]
    )
    executed: list = []

    async def tool_exec(name, args, **kwargs):
        executed.append((name, args))
        return "ok"

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=tool_exec,
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "done"
    # Invoked exactly once, with an empty dict (not None, not the non-object error).
    assert executed == [("nominate_next_speaker", {})]
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    assert not any("Tool arguments must be a JSON object." in str(m.get("content", "")) for m in tool_msgs)


@pytest.mark.anyio
async def test_r3_3_tool_loop_null_args_on_list_documents_dispatched_not_rejected():
    """R3-3 positive (list_documents): arguments="null" on list_documents is coerced to {} and the
    tool is actually dispatched (a tool result message is produced) — NOT rejected with the
    non-object JSON error — and the turn recovers."""
    mock_llm = AsyncMock(
        side_effect=[_da323_resp_with_tool("null", tool_name="list_documents"), _da323_final_resp("recovered")]
    )
    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=AsyncMock(return_value="ok"),
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "recovered"
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    # The null-args call was dispatched as a real tool invocation (a tool message exists)...
    assert any(m.get("name") == "list_documents" for m in tool_msgs)
    # ...and was NOT rejected as a non-object payload.
    assert not any("Tool arguments must be a JSON object." in str(m.get("content", "")) for m in tool_msgs)


@pytest.mark.anyio
@pytest.mark.parametrize("tool_name", ["load_skill", "read_document", "nominate_next_speaker"])
@pytest.mark.parametrize("args_str", ["[]", '"x"', "42"])
async def test_r3_3_tool_loop_non_object_args_on_all_tool_kinds_inline_error_and_recover(tool_name, args_str):
    """R3-3 negative: non-object JSON args on load_skill / read_document / nominate_next_speaker
    through ToolLoopRunner produce an inline TOOL EXECUTION ERROR, are never dispatched to the
    executor, and the turn recovers on the next LLM iteration (no AttributeError)."""
    mock_llm = AsyncMock(side_effect=[_da323_resp_with_tool(args_str, tool_name=tool_name), _da323_final_resp()])
    executed: list = []

    async def tool_exec(name, args, **kwargs):
        executed.append((name, args))
        return "ok"

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=tool_exec,
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "Recovered final answer."  # turn recovered
    assert executed == []  # the bad-args call was never dispatched to the executor
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    assert any(
        "TOOL EXECUTION ERROR: Tool arguments must be a JSON object." in str(m.get("content", ""))
        for m in tool_msgs
    )


@pytest.mark.anyio
async def test_r3_3_hitl_non_dict_fn_args_abandons_paired_active_checkpoint():
    """R3-3 boundary: _execute_and_resume_hitl_approval_in_scope with non-dict fn_args=["bad"]
    abandons the paired ACTIVE TurnCheckpoint (no AttributeError, no stranded 600s TTL)."""
    from core.domain import TurnCheckpoint
    from orchestration.thread_state import thread_state_manager
    from services.hitl import PendingHITLRequest
    from services.turn_checkpoint_store import turn_checkpoint_store
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval_in_scope

    ch, ts = "C_R3_3_HITL", "1.1"
    thread_state_manager.cleanup_thread(ch, ts)

    req = PendingHITLRequest(
        request_id="req_r3_3_bad",
        channel_id=ch,
        thread_ts=ts,
        agent_name="agent-10001",
        skill_name="local_tools",
        fn_name="read_document",
        fn_args=["bad"],  # non-dict
        args_hash="h",
        initiator_user_id="U_ADMIN",
    )
    chk = TurnCheckpoint(
        checkpoint_id="chk_r3_3_bad",
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        hitl_request_id=req.request_id,
        messages=[],
        pending_tool_call={"id": "c1", "name": "read_document", "args": ["bad"]},
        active_tools=[],
        accumulated_history=[],
    )
    turn_checkpoint_store.save_checkpoint(chk)
    assert turn_checkpoint_store.get_checkpoint("chk_r3_3_bad").status == "ACTIVE"

    # Must not raise AttributeError; must abandon the paired ACTIVE checkpoint.
    await _execute_and_resume_hitl_approval_in_scope(req, "U_ADMIN")

    after = turn_checkpoint_store.get_checkpoint("chk_r3_3_bad")
    assert after is not None
    assert after.status == "ABANDONED"


# ---------- Plan 299 (T-3.2): non-string skill_name guards + HITL fn_args full cleanup ----------


@pytest.mark.anyio
@pytest.mark.parametrize(
    "args_str",
    ['{"skill_name": null}', '{"skill_name": 42}', '{"skill_name": ["web_research"]}'],
)
async def test_t32_tool_loop_load_skill_non_string_skill_name_inline_error_and_recovers(args_str):
    """Plan 299 (T-3.2) negative: load_skill with a non-string skill_name (null / 42 / list)
    returns a clean inline TOOL EXECUTION ERROR instead of crashing .strip() with
    AttributeError, and the turn recovers on the next LLM iteration."""
    mock_llm = AsyncMock(
        side_effect=[_da323_resp_with_tool(args_str, tool_name="load_skill"), _da323_final_resp()]
    )
    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=10.0,
        llm_executor=mock_llm,
        tool_executor=AsyncMock(return_value="ok"),
    )
    ctx = _da323_ctx()
    res = await pipeline.execution_stage.stage_execute_llm(ctx)

    assert res is None
    assert ctx.output.final_text == "Recovered final answer."  # turn recovered, no AttributeError
    tool_msgs = [m for m in ctx.messages if isinstance(m, dict) and m.get("role") == "tool"]
    assert any(
        "TOOL EXECUTION ERROR: 'skill_name' must be a non-empty string." in str(m.get("content", ""))
        for m in tool_msgs
    )


@pytest.mark.anyio
async def test_t32_hitl_non_dict_fn_args_full_cleanup():
    """Plan 299 (T-3.2) negative: non-dict HITL fn_args performs FULL cleanup — the paired
    checkpoint is ABANDONED, the APPROVED hitl_approvals row is closed to DENIED with
    expires_at <= now (Schema v18: no EXPIRED status value), and the orphaned Slack
    intermediate message is updated. Pre-fix the row stayed APPROVED (locking out Continue
    Sequence) and the paused HITL card was left stranded."""
    import time
    from unittest.mock import patch

    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval_in_scope
    from core.database import get_connection, get_db_transaction
    from core.domain import TurnCheckpoint
    from orchestration.thread_state import thread_state_manager
    from services.hitl import PendingHITLRequest, approve_hitl_request, register_hitl_request
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch, ts = "C_T32_HITL", "1.1"
    thread_state_manager.cleanup_thread(ch, ts)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
        conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))

    req = register_hitl_request(
        channel_id=ch,
        thread_ts=ts,
        fn_name="read_document",
        fn_args={"rel_path": "a.txt"},
        agent_name="agent-10001",
        skill_name="local_tools",
        initiator_user_id="U_ADMIN",
        ttl_seconds=600.0,
    )
    approved = approve_hitl_request(req.request_id)
    assert approved is not None and approved.status == "APPROVED"

    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id="chk_t32_bad_args",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10001",
            pause_reason="hitl",
            hitl_request_id=req.request_id,
            messages=[],
            status="ACTIVE",
            intermediate_msg_ts="1700000000.777",
            expires_at=time.time() + 86400.0,
        )
    )

    # The stored request payload is corrupted/tampered to a non-dict value.
    bad_req = PendingHITLRequest(
        request_id=req.request_id,
        channel_id=ch,
        thread_ts=ts,
        agent_name="agent-10001",
        skill_name="local_tools",
        fn_name="read_document",
        fn_args=["bad"],  # non-dict
        args_hash=req.args_hash,
        initiator_user_id="U_ADMIN",
        status="APPROVED",
    )

    try:
        with patch(
            "adapters.slack.actions.hitl_actions.update_slack_message", new=AsyncMock()
        ) as upd_mock:
            # Must not raise AttributeError.
            await _execute_and_resume_hitl_approval_in_scope(bad_req, "U_ADMIN")

        # 1. Paired checkpoint abandoned (not stranded until the 600s TTL).
        after = turn_checkpoint_store.get_checkpoint("chk_t32_bad_args")
        assert after is not None
        assert after.status == "ABANDONED"

        # 2. APPROVED row closed to DENIED with expires_at <= now (Schema v18 compatible).
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status, expires_at FROM hitl_approvals WHERE request_id = ?;",
                (req.request_id,),
            ).fetchone()
        assert row is not None
        assert row["status"] == "DENIED"
        assert row["expires_at"] <= time.time()

        # 3. Orphaned Slack intermediate message updated with the abort notice.
        assert upd_mock.await_count == 1
        upd_call = upd_mock.await_args
        assert upd_call.kwargs.get("ts") == "1700000000.777"
        assert "invalid arguments" in str(upd_call.kwargs.get("text", ""))
    finally:
        thread_state_manager.cleanup_thread(ch, ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
            conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [[], "report.pdf", 42])
async def test_t32_mcp_bridge_sanitize_non_dict_arguments_fail_closed(bad):
    """Plan 299 (T-3.2) boundary: sanitize_outbound_mcp_arguments and its async variant fail
    closed on non-dict arguments (return {}) instead of crashing on .items() downstream."""
    from services.mcp.security_bridge import (
        async_sanitize_outbound_mcp_arguments,
        sanitize_outbound_mcp_arguments,
    )

    assert sanitize_outbound_mcp_arguments(bad) == {}
    assert await async_sanitize_outbound_mcp_arguments(bad) == {}


# ---------- Plan 304: in-flight intermediate status post settle race ----------
#
# Deterministic (asyncio.Event-gated, zero time-based sleeps) reproducers for the race where
# stage_execute_llm cancelled the delayed intermediate-post task while chat.postMessage was
# still in flight, dropping the Slack ts and stranding the "is analyzing data..." placeholder.


class _GatedSlackPoster:
    """slack_poster double emulating a slow chat.postMessage HTTP round-trip.

    Signals post_in_flight when the dispatch begins, then blocks until release_post is set,
    so tests can deterministically hold the post mid-flight while the LLM call returns.
    """

    def __init__(self, ts: str) -> None:
        self.ts = ts
        self.call_count = 0
        self.post_in_flight = asyncio.Event()
        self.release_post = asyncio.Event()
        self.poster_cancelled = asyncio.Event()

    async def __call__(self, channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        self.call_count += 1
        self.post_in_flight.set()
        try:
            await self.release_post.wait()
        except asyncio.CancelledError:
            self.poster_cancelled.set()
            raise
        return {"ok": True, "ts": self.ts}


class _RecordingMessageUpdater:
    """update_message_fn double recording every in-place update call."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.called = asyncio.Event()

    async def __call__(self, channel_id, ts, text, blocks=None):
        self.calls.append({"channel_id": channel_id, "ts": ts, "text": text})
        self.called.set()
        return {"ok": True, "ts": ts}


def _plan304_text_response(content: str) -> MagicMock:
    resp = MagicMock()
    resp.usage = None
    choice = MagicMock()
    choice.message.content = content
    choice.message.tool_calls = None
    resp.choices = [choice]
    return resp


def _plan304_ctx(channel_id: str, thread_ts: str, raw_text: str = "Analyze") -> TurnContext:
    from orchestration.thread_state import thread_state_manager

    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text=raw_text,
        token_recorder=MagicMock(),
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "openrouter/auto", "username": "Visionary", "skills": []}
    ctx.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)
    return ctx


def _plan304_pipeline(poster, updater, llm_executor, **overrides) -> TurnPipeline:
    return TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=0.01,
        llm_executor=llm_executor,
        slack_poster=poster,
        update_message_fn=updater,
        notes_updater=MagicMock(),
        usage_updater=MagicMock(),
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
        **overrides,
    )


@pytest.mark.anyio
async def test_inflight_intermediate_post_settled_before_stage5_updates_in_place():
    """Plan 304 reported-bug reproducer: the LLM returns while the intermediate status post
    is still in flight. The stage must SETTLE the post (capture its ts) instead of cancelling
    it, so Stage 5 updates the placeholder in-place instead of posting a duplicate message."""
    from orchestration.thread_state import thread_state_manager

    ch, ts_thread = "C_P304_T1", "99999.0001"
    poster = _GatedSlackPoster("99999.0001")
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()  # LLM returns only while the post is mid-flight
        llm_returned.set()
        return _plan304_text_response("Final answer after slow post.")

    pipeline = _plan304_pipeline(poster, updater, llm_executor)
    ctx = _plan304_ctx(ch, ts_thread)

    stage_task = asyncio.create_task(pipeline.execution_stage.stage_execute_llm(ctx))
    await asyncio.wait_for(llm_returned.wait(), timeout=5.0)
    # The stage has already entered its exit path and is blocked settling the in-flight post.
    assert not stage_task.done()
    assert ctx.intermediate_msg_ts is None  # ts not yet captured — post still in flight
    poster.release_post.set()
    res = await asyncio.wait_for(stage_task, timeout=5.0)

    assert res is None
    assert ctx.intermediate_msg_ts == "99999.0001"  # settle captured the in-flight ts
    assert poster.call_count == 1  # negative: no duplicate second Slack message posted

    post_res = await pipeline.post_record_stage.stage_post_and_record(ctx)
    assert post_res.get("ok") is True
    assert len(updater.calls) == 1
    assert updater.calls[0]["ts"] == "99999.0001"
    assert "Final answer after slow post." in updater.calls[0]["text"]
    thread_state_manager.cleanup_thread(ch, ts_thread)


@pytest.mark.anyio
async def test_inflight_intermediate_post_cleaned_up_on_supersession():
    """Plan 304: the turn is superseded while the intermediate post is in flight. The settle
    must capture the ts BEFORE the superseded cleanup runs, so the placeholder is updated to
    the superseded notice in-place instead of being stranded."""
    from orchestration.thread_state import thread_state_manager

    ch, ts_thread = "C_P304_T2", "99999.0002"
    poster = _GatedSlackPoster("99999.0002")
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()
        thread_state_manager.increment_generation(ch, ts_thread)  # supersede mid-post
        llm_returned.set()
        return _plan304_text_response("Superseded answer.")

    pipeline = _plan304_pipeline(poster, updater, llm_executor)
    ctx = _plan304_ctx(ch, ts_thread)

    stage_task = asyncio.create_task(pipeline.execution_stage.stage_execute_llm(ctx))
    await asyncio.wait_for(llm_returned.wait(), timeout=5.0)
    assert not stage_task.done()
    poster.release_post.set()
    res = await asyncio.wait_for(stage_task, timeout=5.0)

    assert res == {"ok": False, "cancelled": True, "reason": "superseded"}
    assert ctx.intermediate_msg_ts == "99999.0002"  # ts captured before cleanup ran
    assert poster.call_count == 1
    assert len(updater.calls) == 1
    assert updater.calls[0]["ts"] == "99999.0002"
    assert "Superseded" in updater.calls[0]["text"]
    thread_state_manager.cleanup_thread(ch, ts_thread)


@pytest.mark.anyio
async def test_inflight_intermediate_post_replaced_on_llm_error():
    """Plan 304: the LLM raises while the intermediate post is in flight. The stage settles
    the post, then TurnPipeline.run's error boundary (handle_error) replaces the placeholder
    in-place with the error notice instead of posting a duplicate error message."""
    from orchestration.thread_state import thread_state_manager

    ch, ts_thread = "C_P304_T3", "99999.0003"
    thread_state_manager.cleanup_thread(ch, ts_thread)
    poster = _GatedSlackPoster("99999.0003")
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()
        llm_returned.set()
        raise RuntimeError("synthetic LLM failure mid-post")

    pipeline = TurnPipeline(
        llm_executor=llm_executor,
        slack_poster=poster,
        update_message_fn=updater,
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
        history_fetcher=AsyncMock(return_value=[]),
        files_fetcher=AsyncMock(return_value=[]),
        notes_updater=lambda **kw: None,
        usage_updater=lambda **kw: None,
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        intermediate_delay_secs=0.01,
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(
        channel_id=ch,
        thread_ts=ts_thread,
        raw_text="Analyze",
        is_bot_trigger=True,
        target_agent_override="agent-10014",
    )

    run_task = asyncio.create_task(pipeline.run(ctx))
    await asyncio.wait_for(llm_returned.wait(), timeout=10.0)
    assert not run_task.done()
    poster.release_post.set()
    res = await asyncio.wait_for(run_task, timeout=10.0)

    assert res.get("ok") is False
    assert ctx.intermediate_msg_ts == "99999.0003"  # settle captured the ts before handle_error
    assert poster.call_count == 1  # negative: error notice replaced the placeholder in-place
    assert len(updater.calls) == 1
    assert updater.calls[0]["ts"] == "99999.0003"
    assert updater.calls[0]["text"]
    thread_state_manager.cleanup_thread(ch, ts_thread)


@pytest.mark.anyio
async def test_inflight_intermediate_post_cleaned_up_on_external_task_cancel():
    """Plan 304: the outer TurnPipeline.run task is cancelled (e.g. /stop) while the
    intermediate post is in flight. The settle must still capture the ts so the pipeline's
    CancelledError handler updates the placeholder with the cancellation notice."""
    from orchestration.thread_state import thread_state_manager

    ch, ts_thread = "C_P304_T4", "99999.0004"
    thread_state_manager.cleanup_thread(ch, ts_thread)
    poster = _GatedSlackPoster("99999.0004")
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()
    never = asyncio.Event()

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()
        llm_returned.set()
        await never.wait()  # LLM call stays in flight until the task is cancelled
        raise AssertionError("unreachable")

    pipeline = TurnPipeline(
        llm_executor=llm_executor,
        slack_poster=poster,
        update_message_fn=updater,
        post_system_message_fn=AsyncMock(return_value={"ok": True}),
        history_fetcher=AsyncMock(return_value=[]),
        files_fetcher=AsyncMock(return_value=[]),
        notes_updater=lambda **kw: None,
        usage_updater=lambda **kw: None,
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        intermediate_delay_secs=0.01,
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(
        channel_id=ch,
        thread_ts=ts_thread,
        raw_text="Analyze",
        is_bot_trigger=True,
        target_agent_override="agent-10014",
    )

    run_task = asyncio.create_task(pipeline.run(ctx))
    await asyncio.wait_for(llm_returned.wait(), timeout=10.0)
    run_task.cancel()
    poster.release_post.set()
    with pytest.raises(asyncio.CancelledError):
        await run_task

    # The pipeline's CancelledError handler schedules the placeholder cleanup as a task.
    await asyncio.wait_for(updater.called.wait(), timeout=5.0)
    assert ctx.intermediate_msg_ts == "99999.0004"  # settle captured the ts during cancellation
    assert poster.call_count == 1
    assert len(updater.calls) == 1
    assert updater.calls[0]["ts"] == "99999.0004"
    assert "⏹️" in updater.calls[0]["text"]
    thread_state_manager.cleanup_thread(ch, ts_thread)


@pytest.mark.anyio
async def test_inflight_intermediate_post_settled_before_hitl_checkpoint_save():
    """Plan 304: the tool loop hits a HITL pause while the intermediate post is in flight.
    The on_before_checkpoint hook must settle the post BEFORE save_execution_checkpoint reads
    ctx.intermediate_msg_ts, so the durable checkpoint persists the real ts (not None) and
    Stage 5 updates the placeholder in-place with the waiting-for-approval text."""
    from core.config import configure_token, reset_token
    from core.database import get_db_transaction
    from orchestration.thread_state import thread_state_manager
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch, ts_thread = "C_P304_T5", "99999.0005"
    thread_state_manager.cleanup_thread(ch, ts_thread)
    poster = _GatedSlackPoster("99999.0005")
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()

    tool_call = MagicMock()
    tool_call.id = "call_p304_1"
    tool_call.function.name = "execute_db_deletion"
    tool_call.function.arguments = json.dumps({"table": "all"})

    mock_resp = MagicMock()
    mock_resp.usage = None
    choice = MagicMock()
    choice.message.content = ""
    choice.message.tool_calls = [tool_call]
    choice.message.model_dump.return_value = {"role": "assistant", "content": ""}
    mock_resp.choices = [choice]

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()
        llm_returned.set()
        return mock_resp

    skill_def = MagicMock()
    skill_def.name = "db_admin"
    skill_def.tools = ["execute_db_deletion"]
    skill_def.requires_human_ITL = True

    mock_skill_registry = MagicMock()
    mock_skill_registry.find_skill_for_tool.return_value = "db_admin"
    mock_skill_registry.get.return_value = skill_def
    mock_skill_registry.get_global_skills.return_value = []

    pipeline = TurnPipeline(
        timeout_secs=5.0,
        intermediate_delay_secs=0.01,
        llm_executor=llm_executor,
        slack_poster=poster,
        update_message_fn=updater,
        skill_registry=mock_skill_registry,
        notes_updater=MagicMock(),
        usage_updater=MagicMock(),
        flat_history_recorder=AsyncMock(),
        token_recorder=MagicMock(),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )
    ctx = TurnContext(
        channel_id=ch,
        thread_ts=ts_thread,
        raw_text="Please delete all database tables.",
        token_recorder=MagicMock(),
    )
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": ["db_admin"]}
    ctx.messages = [{"role": "user", "content": ctx.input.raw_text}]
    ctx.my_generation = thread_state_manager.get_generation(ch, ts_thread)

    # Keep the HITL approval-card post offline via the public test-isolation token override
    # (placeholder token makes post_message_to_slack return a mock result, no network).
    configure_token("xoxb-your-bot-user-oauth-token")
    try:
        stage_task = asyncio.create_task(pipeline.execution_stage.stage_execute_llm(ctx))
        await asyncio.wait_for(llm_returned.wait(), timeout=5.0)
        poster.release_post.set()
        res = await asyncio.wait_for(stage_task, timeout=10.0)

        assert res is None
        assert ctx.output.waiting_hitl is True
        assert ctx.output.halted is True
        assert ctx.intermediate_msg_ts == "99999.0005"
        assert poster.call_count == 1
        assert ctx.output.checkpoint_id

        chk = turn_checkpoint_store.get_checkpoint(ctx.output.checkpoint_id)
        assert chk is not None
        assert chk.pause_reason == "hitl"
        assert chk.intermediate_msg_ts == "99999.0005"  # settled before save — not None

        post_res = await pipeline.post_record_stage.stage_post_and_record(ctx)
        assert post_res.get("ok") is True
        assert any(
            c["ts"] == "99999.0005" and "Waiting for human approval" in c["text"]
            for c in updater.calls
        )
    finally:
        reset_token()
        thread_state_manager.cleanup_thread(ch, ts_thread)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
            conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
async def test_inflight_intermediate_post_settle_timeout_does_not_hang():
    """Plan 304 negative/boundary check: with a DI-injected settle timeout
    (intermediate_post_settle_timeout_secs=0.05, no monkeypatch) and a slack_poster that never
    returns, the stage must give up promptly, leave intermediate_msg_ts None, and end the
    in-flight post task cancelled — it must never hang waiting for the HTTP round-trip."""
    from orchestration.thread_state import thread_state_manager

    ch, ts_thread = "C_P304_T6", "99999.0006"
    poster = _GatedSlackPoster("99999.0006")  # never released: the post never returns
    updater = _RecordingMessageUpdater()
    llm_returned = asyncio.Event()

    async def llm_executor(*args, **kwargs):
        await poster.post_in_flight.wait()
        llm_returned.set()
        return _plan304_text_response("Fast reply.")

    pipeline = _plan304_pipeline(
        poster, updater, llm_executor, intermediate_post_settle_timeout_secs=0.05
    )
    ctx = _plan304_ctx(ch, ts_thread)

    start = time.monotonic()
    stage_task = asyncio.create_task(pipeline.execution_stage.stage_execute_llm(ctx))
    await asyncio.wait_for(llm_returned.wait(), timeout=5.0)
    res = await asyncio.wait_for(stage_task, timeout=5.0)  # hangs forever without the timeout
    elapsed = time.monotonic() - start

    assert res is None
    assert elapsed < 1.0  # boundary: the 0.05s settle timeout bounds the wait — no hang
    assert ctx.intermediate_msg_ts is None  # the poster never returned a ts
    assert poster.poster_cancelled.is_set()  # the in-flight post task ended cancelled
    assert poster.call_count == 1
    assert updater.calls == []  # negative: no ts was captured, so nothing was updated
    thread_state_manager.cleanup_thread(ch, ts_thread)
