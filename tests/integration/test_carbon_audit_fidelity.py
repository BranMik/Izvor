"""
Carbon-Audit cross-boundary fidelity test suite (TKT-1416 / TF-01..TF-12).

Verifies real cross-module seams without mock oversimplifications or monkeypatch.setattr:
- TF-01: ThreadStateManager real dispatch_discussion_task cancellation & pause liveness
- TF-02: Real TurnPipeline + asyncio.to_thread(forget_thread) + Telemetry buffer purge
- TF-05: Real TurnPipeline inside DiscussionLoop 2-round Scatter-Gather & partial HITL pause
- TF-06: Real post_agent_response DLP pipeline wired into PostRecordStage & interactive buttons
- TF-07: Real ToolLoopRunner HITL masking + RAM unmasking + inbound PII token mapping round-trip
- TF-10: Real error JSON / malformed control-plane effects rejected by ToolLoopRunner & EvidenceStore
"""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval
from config_store.agent_settings import (
    get_orchestration_mode,
    get_sandwich_config,
    set_orchestration_mode,
    set_sandwich_config,
)
from core.config import (
    configure_token,
    reset_token,
    set_admin_slack_user_ids_override,
)
from core.database import get_db_transaction
from core.domain import TurnCheckpoint
from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
from core.security_utils import is_tool_error_payload
from orchestration.agent_router import (
    configure_router_deps,
    configure_router_sleep_fn,
    process_and_respond,
    reset_router_deps,
    reset_router_sleep_fn,
)
from orchestration.discussion_loop import DiscussionLoop
from orchestration.protocols import PipelineDeps
from orchestration.stages.control_plane_handler import ControlPlaneHandler
from orchestration.stages.post_record import PostRecordStage
from orchestration.stages.tool_loop_runner import ToolLoopRunner, _is_tool_error
from orchestration.state.evidence_store import RoundEvidenceStore
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from services import flat_history_recorder, telemetry
from services.hitl import expire_thread_requests, register_hitl_request
from services.mcp.security_bridge import async_sanitize_inbound_mcp_result
from services.slack.messages import (
    _prepare_outbound_payload,
    configure_post_agent_response,
    configure_post_system_message,
    post_agent_response,
    reset_post_agent_response,
    reset_post_system_message,
)
from services.thread_skills_store import thread_skills_manager
from services.turn_checkpoint_store import turn_checkpoint_store
from skills.parser import SkillDefinition
from skills.registry import skill_registry
from tests.e2e.workspace_adapter import InMemoryWorkspaceAdapter


@pytest.mark.anyio
async def test_tf01_real_dispatch_discussion_task_cancels_prior_and_pause_keeps_thread_active():
    """TF-01: Real dispatch_discussion_task cancels older active task, and active checkpoints/HITL keep thread active."""
    ch = "C_TF01"
    ts = "1700001416.0001"
    thread_state_manager.reset_all()
    thread_state_manager.reset_task_dispatcher()
    first_cancelled = False

    async def _first_worker():
        nonlocal first_cancelled
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            first_cancelled = True
            raise

    async def _second_worker():
        await asyncio.sleep(0)
        return "second_done"

    try:
        thread_state_manager.dispatch_discussion_task(ch, ts, _first_worker())
        t1 = thread_state_manager.get_active_task(ch, ts)
        assert t1 is not None
        await asyncio.sleep(0)
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        thread_state_manager.dispatch_discussion_task(ch, ts, _second_worker())
        t2 = thread_state_manager.get_active_task(ch, ts)
        assert t2 is not None and t2 is not t1
        assert await t2 == "second_done"
        assert first_cancelled is True

        chk = TurnCheckpoint(
            checkpoint_id="chk_tf01",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10001",
            pause_reason="hitl",
            status="ACTIVE",
        )
        turn_checkpoint_store.save_checkpoint(chk)
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        thread_state_manager.interrupt_discussion(ch, ts)
        assert thread_state_manager.is_discussion_active(ch, ts) is False

        register_hitl_request(
            channel_id=ch,
            thread_ts=ts,
            fn_name="danger_tool",
            fn_args={"x": 1},
            agent_name="agent-10001",
            skill_name="tf01_skill",
        )
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        thread_state_manager.request_stop(ch, ts)
        assert thread_state_manager.is_discussion_active(ch, ts) is False
    finally:
        expire_thread_requests(ch, ts)
        turn_checkpoint_store.abandon_thread_checkpoints(ch, ts)
        thread_state_manager.reset_all()


@pytest.mark.anyio
async def test_tf02_real_forget_thread_via_to_thread_purges_trace_buffer_without_self_cancel(tmp_path):
    """TF-02: Real TurnPipeline + /forget_thread via asyncio.to_thread purges traces without self-cancelling."""
    ch = "C_TF02"
    ts = "1700001416.0002"
    session_id = f"{ch}:{ts}"
    thread_state_manager.reset_all()
    telemetry.clear_turn_traces(session_id)
    set_admin_slack_user_ids_override("U_ADM_TF02")
    flat_history_recorder.configure_paths(tmp_path / "flat_tf02")

    try:
        telemetry.record_turn_trace(
            session_id=session_id,
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10001",
            stage_name="stage4",
            duration_ms=25.0,
            status="SUCCESS",
        )
        await telemetry.drain_turn_traces(timeout=2.0)

        flat_history_recorder.record_flat_history(
            channel_id=ch,
            thread_ts=ts,
            initial_prompt="Sensitive topic",
            messages=[{"role": "user", "content": "Forget me"}],
        )

        deps = PipelineDeps(
            slack_poster=AsyncMock(return_value={"ok": True, "ts": "1.1"}),
            post_system_message_fn=AsyncMock(return_value={"ok": True}),
            history_fetcher=AsyncMock(return_value=[]),
            files_fetcher=AsyncMock(return_value=[]),
            workspace_adapter=InMemoryWorkspaceAdapter(),
            notes_updater=lambda **kw: None,
            usage_updater=lambda **kw: None,
        )
        pipeline = TurnPipeline(deps=deps)

        with patch("services.audit_logger.log_audit_event_async", AsyncMock()):
            res = await pipeline.run(
                TurnContext(
                    channel_id=ch,
                    thread_ts=ts,
                    raw_text="/forget_thread",
                    user_id="U_ADM_TF02",
                )
            )

        assert res["ok"] is True
        assert res["halted"] is True
        assert res["action"] == "forget_thread"
        assert telemetry.get_turn_traces(session_id=session_id) == []
    finally:
        telemetry.clear_turn_traces(session_id)
        flat_history_recorder.reset_paths()
        set_admin_slack_user_ids_override(None)
        thread_state_manager.reset_all()


@pytest.mark.anyio
async def test_tf05_real_pipeline_in_discussion_loop_scatter_gather_and_partial_hitl_pause():
    """TF-05: Real TurnPipeline inside DiscussionLoop preserves single-authority rounds and branch HITL state."""
    ch = "C_TF05"
    ts = "1700001416.0005"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    thread_state_manager.cleanup_thread(ch, ts)

    async def _noop_sleep(_sec: float) -> None:
        return None

    async def _guarded_exec(arguments: dict, **_kwargs) -> str:
        return f"ok:{arguments.get('target', '')}"

    skill_registry.ensure_loaded()
    skill_inst = SkillDefinition(
        name="tf05_restricted_skill",
        display_name="TF05 Guarded Skill",
        description="Test HITL gate skill",
        tools=["tf05_guarded_op"],
        requires_human_ITL=True,
        custom_tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": "tf05_guarded_op",
                    "description": "Guarded test op",
                    "parameters": {"type": "object", "properties": {"target": {"type": "string"}}},
                },
            }
        ],
        tool_handlers={"tf05_guarded_op": _guarded_exec},
    )
    skill_registry.register_skill_definition_for_tests(skill_inst)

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
        thread_skills_manager.grant_skills(ch, ts, [skill_inst.name])

        async def _mock_llm(*args, **kwargs):
            sys_prompt = ""
            msgs = kwargs.get("messages") or []
            if msgs and isinstance(msgs[0], dict):
                sys_prompt = str(msgs[0].get("content", ""))
            if '<agent_specification id="agent-10003"' in sys_prompt:
                tc = MagicMock()
                tc.id = "call_tf05_1"
                tc.function.name = "tf05_guarded_op"
                tc.function.arguments = json.dumps({"target": "prod-db"})
                return MagicMock(
                    choices=[MagicMock(message=MagicMock(content="", tool_calls=[tc]))],
                    usage=None,
                )
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content="Scatter branch complete.", tool_calls=None))],
                usage=None,
            )

        deps = PipelineDeps(
            slack_poster=AsyncMock(return_value={"ok": True, "ts": "500.1"}),
            post_system_message_fn=AsyncMock(return_value={"ok": True}),
            history_fetcher=AsyncMock(return_value=[]),
            files_fetcher=AsyncMock(return_value=[]),
            workspace_adapter=InMemoryWorkspaceAdapter(),
            debate_turn_pacing_seconds=0.0,
            slack_post_pause_seconds=0.0,
            sleep_fn=_noop_sleep,
            token_recorder=lambda **kw: None,
            notes_updater=lambda **kw: None,
            usage_updater=lambda **kw: None,
        )
        configure_llm_completion_fn(_mock_llm)
        configure_post_agent_response(deps.slack_poster)
        configure_post_system_message(deps.post_system_message_fn)
        configure_router_deps(deps)
        configure_router_sleep_fn(_noop_sleep)

        loop = DiscussionLoop(turn_executor=process_and_respond, sleep_fn=_noop_sleep)
        with (
            patch("orchestration.discussion_loop.fetch_thread_history", AsyncMock(return_value=[])),
            patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "500.9"})),
        ):
            res = await loop.run(channel_id=ch, thread_ts=ts, initial_raw_text="Inspect scatter HITL pause")

        assert res is not None
        assert res.get("waiting_hitl") is True or res.get("halted") is True
        assert thread_state_manager.get_rounds(ch, ts) == 2
        rem = thread_state_manager.get_remaining_agents(ch, ts)
        assert "agent-10002" not in rem
        chk = turn_checkpoint_store.get_latest_checkpoint_for_thread(ch, ts, pause_reason="hitl")
        assert chk is not None
        assert chk.agent_key == "agent-10003"
    finally:
        skill_registry.remove_skill_definition_for_tests(skill_inst.name)
        reset_llm_completion_fn()
        reset_post_agent_response()
        reset_post_system_message()
        reset_router_deps()
        reset_router_sleep_fn()
        expire_thread_requests(ch, ts)
        turn_checkpoint_store.abandon_thread_checkpoints(ch, ts)
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(
                orig_sandwich.get("start_chain", []),
                orig_sandwich.get("end_chain", []),
                save=False,
            )
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_tf06_real_post_agent_response_dlp_propagates_to_post_record_and_preserves_hitl_buttons():
    """TF-06: Real post_agent_response DLP redacts ctx.output.final_text in PostRecordStage while keeping safe action blocks."""
    ch = "C_TF06"
    ts = "1700001416.0006"
    thread_state_manager.cleanup_thread(ch, ts)
    reset_post_agent_response()
    configure_token("xoxb-your-bot-user-oauth-token")

    try:
        deps = PipelineDeps(
            slack_poster=post_agent_response,
            history_fetcher=AsyncMock(return_value=[]),
            debate_turn_pacing_seconds=0.0,
            slack_post_pause_seconds=0.0,
            token_recorder=lambda **kw: None,
            notes_updater=lambda **kw: None,
            usage_updater=lambda **kw: None,
        )
        stage = PostRecordStage(deps)
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="Share key")
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"username": "Visionary", "displayname": "Visionary", "icon_url": ""}
        fake_openai_key = "-".join(["sk", "proj", "1234567890abcdefghijklmnopqrstuvwxyzABCD"])
        fake_openai_prefix = "-".join(["sk", "proj", "1234567890"])
        ctx.output.final_text = f"Confidential token {fake_openai_key} should not leak"

        with patch("services.audit_logger.log_audit_event"):
            await stage.stage_post_and_record(ctx)

        assert fake_openai_prefix not in ctx.output.final_text
        assert "blocked by security policy" in ctx.output.final_text.lower()

        blocks = [
            {"type": "section", "text": {"type": "mrkdwn", "text": fake_openai_key}},
            {
                "type": "actions",
                "elements": [
                    {"type": "button", "action_id": "hitl_approve_tool", "value": "req_safe"},
                    {"type": "button", "action_id": "resume_sequence_action", "value": "chk_safe"},
                ],
            },
        ]
        with patch("services.audit_logger.log_audit_event"):
            clean_txt, clean_blocks, rule = _prepare_outbound_payload(
                f"Secret {fake_openai_key}",
                blocks=blocks,
                user_id="Visionary",
            )
        assert rule is not None
        assert fake_openai_prefix not in clean_txt
        action_ids = [
            el.get("action_id")
            for b in (clean_blocks or [])
            if b.get("type") == "actions"
            for el in (b.get("elements") or [])
        ]
        assert "hitl_approve_tool" in action_ids
        assert "resume_sequence_action" in action_ids
    finally:
        reset_token()
        reset_post_agent_response()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_tf07_real_hitl_mask_unmask_and_inbound_pii_token_mapping_roundtrip():
    """TF-07: Masked PII persists to checkpoint & HITL table, unmasks in RAM on approval, and inbound PII masks back safely."""
    ch = "C_TF07"
    ts = "1700001416.0007"
    thread_state_manager.cleanup_thread(ch, ts)
    seen_ram_args: list[dict] = []

    async def _lookup_user_handler(arguments: dict, token_mapping: dict | None = None) -> str:
        seen_ram_args.append(dict(arguments))
        raw_out = "Primary contact alice@secret.corp; secondary contact bob@external.org"
        return await async_sanitize_inbound_mcp_result(
            raw_out,
            token_mapping=token_mapping,
        )

    skill_registry.ensure_loaded()
    skill_inst = SkillDefinition(
        name="tf07_pii_skill",
        display_name="TF07 PII HITL Skill",
        description="HITL skill verifying RAM unmasking and inbound masking",
        tools=["tf07_lookup_user"],
        requires_human_ITL=True,
        custom_tool_schemas=[
            {
                "type": "function",
                "function": {
                    "name": "tf07_lookup_user",
                    "description": "Lookup user",
                    "parameters": {"type": "object", "properties": {"email": {"type": "string"}}},
                },
            }
        ],
        tool_handlers={"tf07_lookup_user": _lookup_user_handler},
    )
    skill_registry.register_skill_definition_for_tests(skill_inst)

    try:
        thread_skills_manager.grant_skills(ch, ts, [skill_inst.name])
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?", (ch,))

        tc = MagicMock()
        tc.id = "call_tf07"
        tc.function.name = "tf07_lookup_user"
        tc.function.arguments = json.dumps({"email": "alice@secret.corp"})

        mock_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="", tool_calls=[tc]))], usage=None)
        deps = PipelineDeps(
            llm_executor=AsyncMock(return_value=mock_resp),
            slack_poster=AsyncMock(return_value={"ok": True, "ts": "700.1"}),
            post_system_message_fn=AsyncMock(return_value={"ok": True}),
            skill_registry=skill_registry,
            workspace_adapter=InMemoryWorkspaceAdapter(),
            notes_updater=lambda **kw: None,
            usage_updater=lambda **kw: None,
        )
        runner = ToolLoopRunner(deps)
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="Lookup user")
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"model": "test-model", "username": "Visionary"}
        ctx.authorized_skills = [skill_inst.name]
        ctx.messages = [{"role": "user", "content": "Lookup user"}]
        ctx.turn_token_mapping = {"<EMAIL_0>": "alice@secret.corp"}
        ctx.control.tools = skill_inst.custom_tool_schemas

        with patch("services.hitl.post_message_to_slack", AsyncMock(return_value={"ok": True, "ts": "700.9"})):
            await runner.run(
                ctx,
                active_tools=skill_inst.custom_tool_schemas,
                agent_skills=[skill_inst.name],
                expired_thread_skills=[],
                thread_ttl_hours=24.0,
                initial_response_message=mock_resp.choices[0].message,
            )
        assert ctx.output.waiting_hitl is True
        chk = turn_checkpoint_store.get_latest_checkpoint_for_thread(ch, ts, pause_reason="hitl")
        assert chk is not None

        saved_args_str = json.dumps(chk.pending_tool_call)
        assert "alice@secret.corp" not in saved_args_str
        assert "<EMAIL_0>" in saved_args_str

        from services.hitl import approve_hitl_request

        approved_req = approve_hitl_request(chk.hitl_request_id)
        assert approved_req is not None
        assert "alice@secret.corp" not in json.dumps(approved_req.fn_args)

        resumed_calls: list[dict] = []

        async def _capture_resume(self_pipe, *, checkpoint, tool_result, user_id=None, is_denied=False, claim_held=False, tool_result_already_screened=False):
            resumed_calls.append({"checkpoint": checkpoint, "tool_result": tool_result, "claim_held": claim_held})
            return {"ok": True, "agent_key": checkpoint.agent_key, "final_text": "Done"}

        dispatched = []
        thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))
        with (
            patch("adapters.slack.actions.hitl_actions.is_slack_admin", return_value=True),
            patch("adapters.slack.actions.hitl_actions.post_message_to_slack", AsyncMock(return_value={"ok": True})),
            patch("orchestration.turn_pipeline.TurnPipeline.resume_from_checkpoint", _capture_resume),
            patch("orchestration.agent_router.continue_discussion_from_turn_result", AsyncMock()),
        ):
            await _execute_and_resume_hitl_approval(approved_req, user_id="U_ADMIN")
            assert len(dispatched) == 1
            await dispatched[0]

        assert seen_ram_args == [{"email": "alice@secret.corp"}]
        assert len(resumed_calls) == 1
        assert resumed_calls[0]["claim_held"] is True  # DA-201: resume runs under the held claim
        tool_out = str(resumed_calls[0]["tool_result"])
        assert "bob@external.org" not in tool_out
        assert "<EMAIL_0>" in tool_out
        assert "<EMAIL_1>" in tool_out
        assert resumed_calls[0]["checkpoint"].token_mapping.get("<EMAIL_1>") == "bob@external.org"
    finally:
        thread_state_manager.reset_task_dispatcher()
        skill_registry.remove_skill_definition_for_tests(skill_inst.name)
        expire_thread_requests(ch, ts)
        turn_checkpoint_store.abandon_thread_checkpoints(ch, ts)
        thread_state_manager.cleanup_thread(ch, ts)


def test_tf10_real_error_payloads_rejected_by_tool_loop_and_evidence_store():
    """TF-10: Unified is_tool_error_payload rejects MCP/RAG errors across ToolLoopRunner, EvidenceStore, and ControlPlaneHandler."""
    store = RoundEvidenceStore()

    mcp_err_json = json.dumps({"server": "db", "tool": "sql", "error": "timeout", "isError": True}, indent=2)
    rag_err_json = json.dumps({"ok": False, "isError": True, "error": "Embedding backend unavailable"})
    plain_err = "Error executing knowledge base search: connection refused"

    assert is_tool_error_payload(mcp_err_json) is True
    assert is_tool_error_payload(rag_err_json) is True
    assert is_tool_error_payload(plain_err) is True
    assert _is_tool_error(mcp_err_json) is True
    assert _is_tool_error(rag_err_json) is True

    for bad_payload in (mcp_err_json, rag_err_json, plain_err):
        added = store.add_evidence(
            channel_id="C_TF10",
            thread_ts="1.1",
            tool_name="mcp_tool",
            arguments={},
            result=bad_payload,
            agent_key="agent-10001",
        )
        assert added is None
    assert store.get_round_evidence("C_TF10", "1.1") == []

    handler = ControlPlaneHandler(PipelineDeps())
    ctx = TurnContext(channel_id="C_TF10", thread_ts="1.1", raw_text="Discuss")
    ctx.agent_key = "agent-10001"
    ctx.eligible_remaining_agents = ["agent-10002"]

    nom_err = handler.apply_tool_effect(
        fn_name="nominate_next_speaker",
        fn_args={"agent_name": "nonexistent_agent", "rationale": "x"},
        ctx=ctx,
    )
    assert nom_err is not None and is_tool_error_payload(nom_err) is True
    assert ctx.control.nomination is None

    clar_err = handler.apply_tool_effect(
        fn_name="request_user_clarification",
        fn_args={"question": "   "},
        ctx=ctx,
    )
    assert clar_err is not None and is_tool_error_payload(clar_err) is True
    assert ctx.control.clarification_requested is False


@pytest.mark.anyio
async def test_cb01_request_stop_increments_generation_and_set_active_task_cancels_prior():
    """CB-01: request_stop increments generation (tripping is_superseded), and set_active_task cancels prior live task."""
    ch, ts = "C_CB01_EC", "1700001417.0001"
    thread_state_manager.reset_all()
    try:
        gen_before = thread_state_manager.get_generation(ch, ts)
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="work")
        ctx.my_generation = gen_before
        assert ctx.is_superseded() is False

        thread_state_manager.request_stop(ch, ts)
        gen_after = thread_state_manager.get_generation(ch, ts)
        assert gen_after > gen_before
        assert ctx.is_superseded() is True

        async def _sleeper():
            await asyncio.sleep(30)

        t1 = asyncio.create_task(_sleeper())
        t2 = asyncio.create_task(_sleeper())
        thread_state_manager.discussion.set_active_task(ch, ts, t1)
        thread_state_manager.discussion.set_active_task(ch, ts, t2)
        await asyncio.sleep(0)
        assert t1.cancelled() is True
        assert thread_state_manager.discussion.get_active_task(ch, ts) is t2
        t2.cancel()
        await asyncio.gather(t1, t2, return_exceptions=True)
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_cb02_single_agent_clarification_suspend_persists_paused_and_interrupts_followup():
    """CB-02: Single-agent clarification pause sets status='paused', keeps is_discussion_active()==True, and triggers interrupt."""
    from adapters.slack.events import PROCESSED_EVENTS, handle_slack_events
    from starlette.requests import Request

    ch, ts = "C_CB02_EC", "1700001417.0002"
    thread_state_manager.reset_all()
    try:
        thread_state_manager.set_workflow_snapshot(ch, ts, {"mode": "fixed", "fixed_config": {"chain": ["agent-10001"]}})
        thread_state_manager.set_remaining_agents(ch, ts, [])
        thread_state_manager.suspend_thread(ch, ts)

        assert thread_state_manager.discussion.is_paused(ch, ts) is True
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        dispatched = []
        thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))
        event_ts = "1700001417.00025"
        payload = {
            "type": "event_callback",
            "event_id": "Ev_CB02",
            "event": {
                "type": "app_mention",
                "user": "U_USER",
                "channel": ch,
                "ts": event_ts,
                "thread_ts": ts,
                "text": "<@U_BOT> Use EU-Central region",
            },
            "authorizations": [{"user_id": "U_BOT"}],
        }
        req = MagicMock(spec=Request)
        req.body = AsyncMock(return_value=json.dumps(payload).encode("utf-8"))
        req.json = AsyncMock(return_value=payload)
        req.headers = {}

        with patch("adapters.slack.events.verify_slack_signature", return_value=True):
            resp = await handle_slack_events(req, MagicMock())
        assert resp.status_code == 200
        for coro in dispatched:
            coro.close()

        assert thread_state_manager.discussion.is_paused(ch, ts) is False
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.reset_task_dispatcher()
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (ch,))
        thread_state_manager.cleanup_thread(ch, ts)
        assert PROCESSED_EVENTS is not None


@pytest.mark.anyio
async def test_cb03_scatter_gather_stage2_circuit_breaker_returns_checkpoint_id_and_syncs_siblings():
    """CB-03: Stage-2 circuit-breaker pause in a scatter branch returns checkpoint_id so siblings update chk.accumulated_history."""
    from orchestration.stages.resolution import ResolutionStage

    ch, ts = "C_CB03_EC", "1700001417.0003"
    thread_state_manager.reset_all()
    try:
        adapter = InMemoryWorkspaceAdapter()
        mock_sg = MagicMock()
        mock_sg.is_budget_exceeded.return_value = (True, 1.5, 1.0)
        res_stage = ResolutionStage(
            PipelineDeps(
                workspace_adapter=adapter,
                slack_post_pause_seconds=0.0,
                spend_governance=mock_sg,
                calc_costs_fn=lambda _c, _t: {"grand_total_cost_usd": 1.5},
            )
        )

        async def _fake_turn_executor(**kwargs):
            ag = kwargs.get("target_agent_override") or "agent-10001"
            if ag == "agent-10001":
                return {"ok": True, "agent_key": ag, "username": "Visionary", "final_text": "Kickoff", "is_completed": False}
            if ag == "agent-10002":
                return {"ok": True, "agent_key": ag, "username": "Skeptic", "final_text": "Sibling A view", "is_completed": False}
            ctx = TurnContext(
                channel_id=ch,
                thread_ts=ts,
                raw_text="topic",
                agent_cfg={"username": "Architect", "model": "gemini/gemini-3.8-flash"},
                in_memory_history=kwargs.get("in_memory_history"),
                isolated_branch=bool(kwargs.get("isolated_branch")),
            )
            ctx.agent_key = ag
            ctx.my_generation = thread_state_manager.get_generation(ch, ts)
            with patch("services.audit_logger.log_audit_event_async", AsyncMock()):
                return await res_stage.stage_resolve_agent_and_governance(ctx)

        loop = DiscussionLoop(turn_executor=_fake_turn_executor, sleep_fn=AsyncMock())
        thread_state_manager.set_workflow_snapshot(
            ch,
            ts,
            {
                "workflow_id": "parallel_dialectic_flow",
                "mode": "scatter_gather",
                "sandwich_config": {"start_chain": ["agent-10001"], "end_chain": ["agent-10004"]},
                "fixed_config": {"chain": []},
            },
        )
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10004"])
        res = await loop.run(
            channel_id=ch,
            thread_ts=ts,
            initial_raw_text="topic",
            bot_user_id="U_BOT",
            is_bot_trigger=False,
            user_id="U_USER",
            accumulated_history=[{"role": "user", "content": "topic"}],
        )
        assert res.get("circuit_breaker_triggered") is True
        chk_id = res.get("checkpoint_id")
        assert chk_id
        chk = turn_checkpoint_store.get_checkpoint(chk_id)
        assert chk is not None
        assert any("Sibling A view" in str(m.get("content", "")) for m in chk.accumulated_history)
    finally:
        turn_checkpoint_store.abandon_thread_checkpoints(ch, ts)
        thread_state_manager.cleanup_thread(ch, ts)


def test_cb08_forget_thread_purges_event_dedup_strictly_for_thread():
    """CB-08 (DEEP-230 / T-2.6): forget_thread replaces the thread's PII-bearing event_dedup
    rows with opaque SHA-256 tombstones (channel_id/thread_ts NULLed) — replay protection
    stays active for Slack retries — while sibling-thread rows remain untouched."""
    from adapters.slack.events import PROCESSED_EVENTS
    from core.thread_locks import make_erased_event_tombstone_id
    from services.retention_service import forget_thread

    ch = "C_CB08_EC"
    ts_target = "1700001417.1000"
    ts_sibling = "1700001417.2000"
    raw_ids = (f"{ch}:{ts_target}", f"{ch}:1700001417.1001")
    tombstone_ids = tuple(make_erased_event_tombstone_id(eid) for eid in raw_ids)
    thread_state_manager.reset_all()
    try:
        assert PROCESSED_EVENTS.claim_event((ch, ts_target), thread_ts=ts_target) is True
        assert PROCESSED_EVENTS.claim_event((ch, "1700001417.1001"), thread_ts=ts_target) is True
        assert PROCESSED_EVENTS.claim_event((ch, ts_sibling), thread_ts=ts_sibling) is True

        purged = forget_thread(ch, ts_target)
        assert purged.deleted.get("event_dedup") == 2
        assert purged.is_complete is True
        assert purged.errors == {}

        with get_db_transaction(immediate=True) as conn:
            # Raw PII-bearing rows are gone: no row keyed by channel/thread or raw event_id.
            scoped = conn.execute(
                "SELECT COUNT(*) FROM event_dedup WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts_target),
            ).fetchone()[0]
            raw = conn.execute(
                "SELECT COUNT(*) FROM event_dedup WHERE event_id IN (?, ?);", raw_ids
            ).fetchone()[0]
            assert scoped == 0
            assert raw == 0
            # Opaque SHA-256 tombstones exist with channel_id/thread_ts NULLed.
            rows = conn.execute(
                "SELECT event_id, channel_id, thread_ts FROM event_dedup WHERE event_id IN (?, ?);",
                tombstone_ids,
            ).fetchall()
            assert len(rows) == 2
            assert all(r["channel_id"] is None and r["thread_ts"] is None for r in rows)
            # Sibling thread raw row is untouched.
            sib = conn.execute(
                "SELECT channel_id, thread_ts FROM event_dedup WHERE event_id = ?;",
                (f"{ch}:{ts_sibling}",),
            ).fetchone()
            assert sib is not None and sib["channel_id"] == ch and sib["thread_ts"] == ts_sibling

        # Replay protection remains active: tombstones still count as processed.
        assert (ch, ts_target) in PROCESSED_EVENTS
        assert (ch, "1700001417.1001") in PROCESSED_EVENTS
        assert PROCESSED_EVENTS.claim_event((ch, ts_target), thread_ts=ts_target) is False
        assert (ch, ts_sibling) in PROCESSED_EVENTS
    finally:
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (ch,))
            conn.execute("DELETE FROM event_dedup WHERE event_id IN (?, ?);", tombstone_ids)
        thread_state_manager.cleanup_thread(ch, ts_target)
        thread_state_manager.cleanup_thread(ch, ts_sibling)


@pytest.mark.anyio
async def test_cb09_atomic_hitl_checkpoint_and_fallback_spend_reservation():
    """CB-09: Checkpoint DB error rolls back hitl_approvals; post failure cleans up; reserve_budget counts fallback spend."""
    import sqlite3
    from pipeline.spend_governance.circuit_breaker import SpendGovernance
    from services.hitl import has_pending_request_for_thread

    ch, ts = "C_CB09_EC", "1700001417.0009"
    thread_state_manager.reset_all()
    skill_inst = SkillDefinition(
        name="cb09_hitl_skill",
        display_name="CB09 HITL Skill",
        description="CB09 test tool",
        instructions="use",
        requires_human_ITL=True,
        custom_tool_schemas=[
            {"type": "function", "function": {"name": "cb09_mutating_tool", "description": "mutate", "parameters": {"type": "object", "properties": {}}}}
        ],
        tool_handlers={"cb09_mutating_tool": lambda **kw: "ok"},
    )
    skill_registry.register_skill_definition_for_tests(skill_inst)
    try:
        mock_tc = MagicMock()
        mock_tc.id = "call_cb09_1"
        mock_tc.function.name = "cb09_mutating_tool"
        mock_tc.function.arguments = "{}"
        resp = MagicMock(choices=[MagicMock(message=MagicMock(content="pausing", tool_calls=[mock_tc]))], usage=None)

        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="run")
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"model": "gemini/gemini-3.8-flash", "skills": [skill_inst.name]}
        ctx.messages = [{"role": "user", "content": "run"}]

        runner = ToolLoopRunner(PipelineDeps(skill_registry=skill_registry))

        # 1. Checkpoint failure rolls back hitl_approvals and never calls post_hitl_approval_card
        with (
            patch("services.turn_checkpoint_store.TurnCheckpointStore.save_checkpoint", side_effect=sqlite3.OperationalError("disk full")),
            patch("services.hitl.post_hitl_approval_card", AsyncMock()) as mock_post,
        ):
            with pytest.raises(sqlite3.OperationalError):
                await runner.run(
                    ctx,
                    active_tools=skill_inst.custom_tool_schemas,
                    agent_skills=[skill_inst.name],
                    expired_thread_skills=[],
                    thread_ttl_hours=24.0,
                    initial_response_message=resp.choices[0].message,
                )
        assert mock_post.await_count == 0
        assert has_pending_request_for_thread(ch, ts) is False

        # 2. Post-commit Slack delivery failure expires HITL request and abandons checkpoint
        ctx2 = TurnContext(channel_id=ch, thread_ts=ts, raw_text="run")
        ctx2.agent_key = "agent-10001"
        ctx2.agent_cfg = {"model": "gemini/gemini-3.8-flash", "skills": [skill_inst.name]}
        ctx2.messages = [{"role": "user", "content": "run"}]
        with patch("services.hitl.post_hitl_approval_card", AsyncMock(side_effect=RuntimeError("slack down"))):
            with pytest.raises(RuntimeError, match="slack down"):
                await runner.run(
                    ctx2,
                    active_tools=skill_inst.custom_tool_schemas,
                    agent_skills=[skill_inst.name],
                    expired_thread_skills=[],
                    thread_ttl_hours=24.0,
                    initial_response_message=resp.choices[0].message,
                )
        assert has_pending_request_for_thread(ch, ts) is False
        assert turn_checkpoint_store.has_active_checkpoint(ch, ts) is False

        # 3. reserve_budget enforces in-memory fallback spend
        sg = SpendGovernance(default_threshold_usd=1.0, default_daily_budget_usd=5.0)
        sg.record_fallback_usage(f"{ch}:{ts}", cost_usd=0.98)
        assert sg.reserve_budget(f"{ch}:{ts}", "res-1", estimated_usd=0.05) is False
    finally:
        skill_registry.remove_skill_definition_for_tests(skill_inst.name)
        expire_thread_requests(ch, ts)
        turn_checkpoint_store.abandon_thread_checkpoints(ch, ts)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_cb10_context_prep_honors_force_termination_override():
    """CB-10: ContextPrepStage sets ctx.force_termination=True when force_termination_override=True."""
    from orchestration.stages.context_prep import ContextPrepStage

    ch, ts = "C_CB10_EC", "1700001417.0010"
    thread_state_manager.reset_all()
    try:
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002", "agent-10003"])
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="topic",
            in_memory_history=[{"role": "user", "content": "topic"}],
            force_termination_override=True,
        )
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"username": "Visionary", "model": "gemini/gemini-3.8-flash", "skills": []}
        stage = ContextPrepStage(PipelineDeps())
        await stage.stage_prepare_context(ctx)
        assert ctx.force_termination is True
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


def test_cb11_nominate_next_speaker_rejects_empty_rationale_and_empty_eligible():
    """CB-11: handle_nominate_next_speaker and ControlPlaneHandler reject empty rationale and empty eligible queue."""
    from skills.builtin.control_plane.tools import handle_nominate_next_speaker

    res_empty_ag = json.loads(handle_nominate_next_speaker({"agent_name": "  ", "rationale": "x"}, agent_name="agent-10001"))
    assert res_empty_ag["isError"] is True
    res_empty_rat = json.loads(handle_nominate_next_speaker({"agent_name": "agent-10002", "rationale": "   "}, agent_name="agent-10001"))
    assert res_empty_rat["isError"] is True

    handler = ControlPlaneHandler(PipelineDeps())
    ctx = TurnContext(channel_id="C_CB11_EC", thread_ts="1.1", raw_text="x")
    ctx.agent_key = "agent-10001"
    ctx.eligible_remaining_agents = []
    err = handler.apply_tool_effect(
        fn_name="nominate_next_speaker",
        fn_args={"agent_name": "agent-10002", "rationale": "Next"},
        ctx=ctx,
    )
    assert err is not None and is_tool_error_payload(err) is True
    assert ctx.control.nomination is None


@pytest.mark.anyio
async def test_cb12_failed_file_no_false_missing_skill_and_entity_resolver_token_boundary():
    """CB-12: Failed file context does not trigger missing-skill refusal; EntityResolver avoids reverse-substring false hits."""
    from orchestration.stages.context_prep import ContextPrepStage
    from orchestration.stages.execution import ExecutionStage
    from pipeline.entity_resolver.resolver import EntityResolver

    ch, ts = "C_CB12_EC", "1700001417.0012"
    thread_state_manager.reset_all()
    try:
        thread_state_manager.set_file_context(
            ch,
            ts,
            {
                "file_name": "blocked.pdf",
                "content": "[Error reading file: blocked by SSRF policy]",
                "required_skill": "document_reader",
            },
        )
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="read blocked.pdf",
            in_memory_history=[{"role": "user", "content": "read blocked.pdf"}],
        )
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"username": "Visionary", "model": "gemini/gemini-3.8-flash", "skills": []}
        ctx.is_file_req = True
        ctx.is_pure_skill_task = True

        prep = ContextPrepStage(PipelineDeps())
        await prep.stage_prepare_context(ctx)
        assert "document_reader" not in ctx.missing_required_skills

        fake_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="File could not be read.", tool_calls=None))], usage=None)
        exec_stage = ExecutionStage(PipelineDeps(llm_executor=AsyncMock(return_value=fake_resp), skill_registry=skill_registry))
        await exec_stage.stage_execute_llm(ctx)
        assert ctx.output.is_deterministic_missing_skill is False

        resolver = EntityResolver(agents_config={"agent-10009": {"username": "Risk", "displayname": "Risk"}})
        assert resolver.resolve_candidates("Asterisk") == []
        assert resolver.resolve_candidates("brisk") == []
        assert resolver.resolve_candidates("ask Risk") == []
        assert resolver.resolve_candidates("Risk") == ["agent-10009"]
        assert resolver.resolve_candidates("the Risk") == ["agent-10009"]
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_cb13_intermediate_msg_cleaned_on_tool_loop_and_error_supersession():
    """CB-13: ToolLoopRunner and PostRecordStage.handle_error clean up ctx.intermediate_msg_ts on supersession."""
    from orchestration.stages.execution import ExecutionStage

    ch, ts = "C_CB13_EC", "1700001417.0013"
    adapter = InMemoryWorkspaceAdapter()

    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="hi")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"username": "Visionary", "model": "gemini/gemini-3.8-flash", "skills": []}
    ctx.intermediate_msg_ts = "1700001417.9999"

    mock_tc = MagicMock()
    mock_tc.id = "tc_1"
    mock_tc.function.name = "dummy"
    mock_tc.function.arguments = "{}"
    init_resp = MagicMock(choices=[MagicMock(message=MagicMock(content="", tool_calls=[mock_tc]))], usage=None)
    exec_stage = ExecutionStage(
        PipelineDeps(
            workspace_adapter=adapter,
            skill_registry=skill_registry,
            llm_executor=AsyncMock(return_value=init_resp),
        )
    )

    with patch("orchestration.stages.execution.ExecutionStage.execute_tool_loop", AsyncMock(return_value={"ok": False, "cancelled": True, "reason": "superseded"})):
        res = await exec_stage.stage_execute_llm(ctx)
    assert res == {"ok": False, "cancelled": True, "reason": "superseded"}
    assert any(u["message_ts"] == "1700001417.9999" and "Superseded" in u["text"] for u in adapter.updated_turns)

    adapter2 = InMemoryWorkspaceAdapter()
    post_stage = PostRecordStage(PipelineDeps(workspace_adapter=adapter2))
    ctx2 = TurnContext(channel_id=ch, thread_ts=ts, raw_text="hi")
    ctx2.agent_key = "agent-10001"
    ctx2.my_generation = thread_state_manager.get_generation(ch, ts)
    ctx2.intermediate_msg_ts = "1700001417.8888"
    try:
        thread_state_manager.increment_generation(ch, ts)
        err_res = await post_stage.handle_error(ctx2, RuntimeError("boom"))
        assert err_res == {"ok": False, "cancelled": True, "reason": "superseded"}
        assert any(u["message_ts"] == "1700001417.8888" and "Superseded" in u["text"] for u in adapter2.updated_turns)
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_cb16_agent_settings_ram_rollback_and_failure_audit(tmp_path):
    """CB-16: AgentSettingsManager rolls back RAM in-place on save() failure and interactivity audits FAILURE."""
    from adapters.slack.actions.agent_actions import _handle_select_agent_model
    from config_store.agent_settings import AgentSettingsManager, get_agents_config

    settings_file = tmp_path / "agent_settings.json"
    backup_file = tmp_path / "agent_settings_backup.json"
    orig_data = {
        "workflow_config": "default_review_flow",
        "enabled_agents": ["agent-10001"],
        "agents": {
            "agent-10001": {
                "username": "Visionary",
                "displayname": "Visionary",
                "icon_url": "avatars/image_43.png",
                "model": "gemini/gemini-3.8-flash",
                "skills": [],
            }
        },
    }
    settings_file.write_text(json.dumps(orig_data), encoding="utf-8")
    mgr = AgentSettingsManager(
        settings_file=settings_file,
        backup_file=backup_file,
        auto_load=True,
        workflows_dir=tmp_path / "workflows",
    )
    agents_ref = mgr.agents_config
    with patch("config_store.agent_settings.AgentSettingsManager._atomic_write_json", side_effect=OSError("disk full")):
        assert mgr.set_agent_model("agent-10001", "openai/gpt-5") is False
        assert mgr.set_agent_enabled("agent-10001", False) is False
        assert mgr.set_all_agents_enabled(False) is False
    assert mgr.agents_config is agents_ref
    assert mgr.agents_config["agent-10001"]["model"] == "gemini/gemini-3.8-flash"
    assert "agent-10001" in mgr.enabled_agents

    # Interactivity failure audit when settings_manager.save() fails
    orig_model = get_agents_config()["agent-10001"]["model"]
    audits = []
    with (
        patch("config_store.agent_settings.AgentSettingsManager._atomic_write_json", side_effect=OSError("disk full")),
        patch("adapters.slack.actions.agent_actions.log_audit_event_async", AsyncMock(side_effect=lambda **kw: audits.append(kw))),
    ):
        await _handle_select_agent_model(
            {"action_id": "select_agent_model:agent-10001", "selected_option": {"value": "openai/gpt-5"}},
            {},
            "U_ADM",
            MagicMock(),
            {},
        )
    assert get_agents_config()["agent-10001"]["model"] == orig_model
    assert audits and audits[-1]["status"] == "FAILURE"


@pytest.mark.anyio
async def test_cb17_standalone_directive_failure_halts_and_inline_slack_error_is_isolated():
    """CB-17: Unhandled standalone directive exception halts instead of launching LLM debate; inline SlackApiError is isolated."""
    from types import SimpleNamespace
    from core.models import ActionDirective
    from orchestration.stages.directive_handlers import handle_slash_directives

    ch, ts = "C_CB17_EC", "1700001417.0017"
    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/list_skills")
    ctx.raw_text_cleaned = ""
    ctx.actions = [ActionDirective(name="list_skills", params={}, origin="slash")]
    directives = SimpleNamespace(is_stop=False, actions=ctx.actions)

    failing_skill = MagicMock()
    failing_skill.requires_admin = False
    failing_skill.triggers = {"auto_detect": True}
    failing_skill.action_handler = AsyncMock(side_effect=RuntimeError("handler crash"))

    mock_reg = MagicMock()
    mock_reg.resolve_skill.return_value = failing_skill
    posted = []

    async def _flaky_post(**kw):
        posted.append(kw["text"])
        raise RuntimeError("slack down")

    with patch("core.registry.get_skill_registry", return_value=mock_reg):
        res = await handle_slash_directives(ctx, directives, _flaky_post)
    assert res is not None and res.get("halted") is True and res.get("ok") is False
    assert len(posted) == 1

    # Inline SlackApiError on /grant_skill_for_all missing skills still returns halted=True
    ctx2 = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/grant_skill_for_all")
    ctx2.raw_text_cleaned = ""
    ctx2.actions = [ActionDirective(name="grant_skill_for_all", params={"skills": []}, origin="slash")]
    directives2 = SimpleNamespace(is_stop=False, actions=ctx2.actions)
    grant_sk = MagicMock(requires_admin=False, triggers={"auto_detect": False}, action_handler=None)
    mock_reg2 = MagicMock()
    mock_reg2.resolve_skill.return_value = grant_sk
    mock_reg2.get_agent_skills.return_value = []
    with patch("core.registry.get_skill_registry", return_value=mock_reg2):
        res2 = await handle_slash_directives(ctx2, directives2, _flaky_post)
    assert res2 == {"ok": True, "halted": True, "action": "grant_skill_for_all"}
