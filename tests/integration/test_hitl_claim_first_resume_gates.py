"""Phase 1b regression tests: DA-201 (HITL claim-before-execute + compensation),
DA-204 (scatter branch-local remaining), DA-209 (budget re-check + retry-preserving resume)."""

import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from core.domain import TurnCheckpoint
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from services.turn_checkpoint_store import turn_checkpoint_store


def _save_hitl_checkpoint(channel_id, thread_ts, gen, request_id, status="ACTIVE") -> TurnCheckpoint:
    chk = TurnCheckpoint(
        checkpoint_id=f"chk_{request_id}",
        session_id=f"{channel_id}:{thread_ts}",
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        status=status,
        hitl_request_id=request_id,
        my_generation=gen,
        messages=[{"role": "user", "content": "hi"}],
        pending_tool_call={"id": "call_1", "name": "delete_prod_data", "args": {"confirm": True}},
    )
    turn_checkpoint_store.save_checkpoint(chk)
    return chk


def _req(request_id, channel_id, thread_ts):
    return SimpleNamespace(
        request_id=request_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_name="agent-10001",
        fn_name="delete_prod_data",
        fn_args={"confirm": True},
    )


@pytest.mark.anyio
async def test_da201_approve_claims_before_execution_and_skips_superseded_checkpoint():
    """DA-201: with a stale-generation checkpoint, the claim happens first but the approval is
    never consumed and the tool never executes; the checkpoint ends ABANDONED."""
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval

    channel_id, thread_ts = "C_DA201", "1700000800.0001"
    thread_state_manager.reset_all()
    thread_state_manager.increment_generation(channel_id, thread_ts)  # current gen = 1
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=0, request_id="req_da201")

    with (
        patch("services.hitl.consume_tool_approval", return_value=True) as mock_consume,
        patch("skills.registry.skill_registry.execute_tool_async", new_callable=AsyncMock) as mock_exec,
        patch("config_store.agent_settings.settings_manager.get_agents_config", return_value={"agent-10001": {"skills": []}}),
    ):
        await _execute_and_resume_hitl_approval(_req("req_da201", channel_id, thread_ts), user_id="U_ADMIN")

    mock_consume.assert_not_called()
    mock_exec.assert_not_awaited()
    after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after is not None and after.status == "ABANDONED"


@pytest.mark.anyio
async def test_da201_approve_compensates_when_resume_superseded_after_execution():
    """DA-201: approval consumed + tool executed, then a concurrent supersede makes resume return
    cancelled/superseded -> CRITICAL audit + Slack notice + fallback turn re-injecting the result."""
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval

    channel_id, thread_ts = "C_DA201B", "1700000800.0002"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_da201b")

    dispatched = []
    thread_state_manager.configure_task_dispatcher(lambda cid, ts, coro: dispatched.append(coro))
    logged_events: list[dict] = []
    try:
        with (
            patch("services.hitl.consume_tool_approval", return_value=True),
            patch("skills.registry.skill_registry.execute_tool_async", AsyncMock(return_value="TOOL DONE")),
            patch("config_store.agent_settings.settings_manager.get_agents_config", return_value={"agent-10001": {"skills": []}}),
            patch("adapters.slack.actions.hitl_actions.post_message_to_slack", AsyncMock(return_value={"ok": True})) as mock_post,
            patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)),
            patch(
                "orchestration.turn_pipeline.TurnPipeline.resume_from_checkpoint",
                AsyncMock(return_value={"ok": False, "cancelled": True, "reason": "superseded"}),
            ) as mock_resume,
            patch("orchestration.turn_pipeline.TurnPipeline.run", AsyncMock(return_value={"ok": True, "final_text": "fb"})) as mock_run,
            patch("orchestration.agent_router.continue_discussion_from_turn_result", AsyncMock()),
            patch(
                "services.security.guardrail.guardrail_service.screen_untrusted_tool_output",
                AsyncMock(return_value=SimpleNamespace(sanitized_content="TOOL DONE")),
            ),
        ):
            await _execute_and_resume_hitl_approval(_req("req_da201b", channel_id, thread_ts), user_id="U_ADMIN")
            assert len(dispatched) == 1
            await dispatched[0]

        mock_resume.assert_awaited_once()
        assert mock_resume.call_args.kwargs.get("claim_held") is True
        assert any(
            ev.get("event_type") == "HITL_TOOL_EXECUTED_CHECKPOINT_ABANDONED" and ev.get("severity") == "CRITICAL"
            for ev in logged_events
        )
        assert any("interrupted/superseded" in (c.kwargs.get("text") or "") for c in mock_post.await_args_list)
        mock_run.assert_awaited_once()  # fallback turn re-injects the tool result
    finally:
        thread_state_manager.reset_task_dispatcher()


@pytest.mark.anyio
async def test_da209_resume_repauses_without_posting_when_budget_still_exceeded():
    """DA-209: resume_from_checkpoint re-runs the budget gate; when tripped it releases the
    claim (checkpoint back to ACTIVE = still paused) and returns a halted result."""
    from config_store.app_settings import (
        set_circuit_breaker_enabled,
        set_circuit_breaker_threshold,
        set_daily_budget_usd,
    )
    from pipeline.spend_governance import spend_governance

    channel_id, thread_ts = "C_DA209", "1700000900.0001"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_da209")
    session_id = f"{channel_id}:{thread_ts}"

    set_circuit_breaker_enabled(True, save=False)
    set_circuit_breaker_threshold(0.01, save=False)
    set_daily_budget_usd(100000.0, save=False)
    spend_governance.seed_active_reservations_for_tests(session_id, {"res_da209": 100.0})
    try:
        pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())
        res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_ADMIN")
        assert res.get("ok") is False
        assert res.get("halted") is True
        assert res.get("reason") == "budget_exceeded"
        after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
        assert after is not None and after.status == "ACTIVE"  # released claim, still resumable
    finally:
        spend_governance.seed_active_reservations_for_tests(session_id, {})
        spend_governance.clear_session(session_id)


@pytest.mark.anyio
async def test_da209_resume_error_with_retry_scheduled_releases_claim_instead_of_abandoning():
    """DA-209: on the exception path, when handle_error scheduled a retry, the checkpoint claim is
    released (ACTIVE, payload intact) and the retry queue is preserved - not mark_failed_resume."""
    channel_id, thread_ts = "C_DA209B", "1700000900.0002"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_da209b")

    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())
    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=RuntimeError("boom"))

    async def fake_handle_error(ctx, exc):
        thread_state_manager.add_to_retry_queue(channel_id, thread_ts, ctx.agent_key or "agent-10001")
        # DA1-10 (DEEP-214): handle_error now returns an explicit retry_scheduled flag.
        return {"ok": False, "reason": "rate_limit_retry_scheduled", "retry_scheduled": True}

    pipeline.post_record_stage.handle_error = fake_handle_error

    res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_ADMIN")
    assert res.get("reason") == "rate_limit_retry_scheduled"
    after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after is not None and after.status == "ACTIVE"  # claim released, NOT abandoned
    assert "agent-10001" in thread_state_manager.get_retry_queue(channel_id, thread_ts)


@pytest.mark.anyio
async def test_da204_scatter_branch_uses_branch_local_remaining_and_never_writes_shared_row():
    """DA-204: an isolated scatter branch with a branch_remaining snapshot computes its local
    remaining view from the snapshot and leaves the shared remaining_agents row untouched."""
    from orchestration.stages.validation import ValidationStage
    from core.llm_utils import configure_llm_completion_fn
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor

    async def _mock_llm(*args, **kwargs):
        resp = MagicMock()
        msg = MagicMock()
        msg.content = "English"
        msg.tool_calls = None
        resp.choices = [MagicMock(message=msg)]
        resp.usage = None
        return resp

    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
    configure_llm_completion_fn(_mock_llm)

    channel_id, thread_ts = "C_DA204", "1700000950.0001"
    thread_state_manager.reset_all()
    snapshot = ["agent-10002", "agent-10003", "agent-10006"]
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, list(snapshot))

    val_stage = ValidationStage(TurnPipeline().deps)
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Analyze caching",
        is_bot_trigger=False,
        target_agent_override="agent-10002",
        isolated_branch=True,
        branch_remaining=list(snapshot),
    )
    await val_stage.stage_validate_and_parse(ctx)

    assert ctx.agent_key == "agent-10002"
    # Branch-local view: snapshot minus the branch's own agent
    assert ctx.remaining == ["agent-10003", "agent-10006"]
    # Shared row untouched by the branch
    assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == snapshot


@pytest.mark.anyio
async def test_dar05_failed_consume_abandons_claim_instead_of_stranding_resuming():
    """DAR-05: if consume_tool_approval returns False after claim_for_resume succeeded, the
    checkpoint must NOT stay stuck in RESUMING."""
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval

    channel_id, thread_ts = "C_DAR05A", "1700000810.0001"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_dar05a")

    with (
        patch("services.hitl.consume_tool_approval", return_value=False),
        patch("skills.registry.skill_registry.execute_tool_async", new_callable=AsyncMock) as mock_exec,
        patch("adapters.slack.actions.hitl_actions.post_message_to_slack", AsyncMock(return_value={"ok": True})),
        patch("services.audit_logger.log_audit_event"),
        patch("config_store.agent_settings.settings_manager.get_agents_config", return_value={"agent-10001": {"skills": []}}),
    ):
        await _execute_and_resume_hitl_approval(_req("req_dar05a", channel_id, thread_ts), user_id="U_ADMIN")

    mock_exec.assert_not_awaited()
    after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after is not None and after.status == "ABANDONED"


@pytest.mark.anyio
async def test_dar05_stopped_resume_does_not_run_fallback_turn():
    """DAR-05: when resume_from_checkpoint returns cancelled/stopped after tool execution,
    emit CRITICAL audit + stopped notice, and do NOT invoke _run_fallback()."""
    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval

    channel_id, thread_ts = "C_DAR05B", "1700000810.0002"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_dar05b")

    dispatched = []
    thread_state_manager.configure_task_dispatcher(lambda cid, ts, coro: dispatched.append(coro))
    logged_events: list[dict] = []
    try:
        with (
            patch("services.hitl.consume_tool_approval", return_value=True),
            patch("skills.registry.skill_registry.execute_tool_async", AsyncMock(return_value="TOOL DONE")),
            patch("config_store.agent_settings.settings_manager.get_agents_config", return_value={"agent-10001": {"skills": []}}),
            patch("adapters.slack.actions.hitl_actions.post_message_to_slack", AsyncMock(return_value={"ok": True})) as mock_post,
            patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)),
            patch(
                "orchestration.turn_pipeline.TurnPipeline.resume_from_checkpoint",
                AsyncMock(return_value={"ok": False, "cancelled": True, "reason": "stopped"}),
            ),
            patch("orchestration.turn_pipeline.TurnPipeline.run", AsyncMock(return_value={"ok": True})) as mock_run,
        ):
            await _execute_and_resume_hitl_approval(_req("req_dar05b", channel_id, thread_ts), user_id="U_ADMIN")
            assert len(dispatched) == 1
            await dispatched[0]

        assert any(
            ev.get("event_type") == "HITL_TOOL_EXECUTED_CHECKPOINT_ABANDONED" and ev.get("severity") == "CRITICAL"
            for ev in logged_events
        )
        assert any("stopped" in (c.kwargs.get("text") or "").lower() for c in mock_post.await_args_list)
        mock_run.assert_not_awaited()
    finally:
        thread_state_manager.reset_task_dispatcher()


@pytest.mark.anyio
async def test_da1_10_429_on_resumed_checkpoint_releases_claim_and_bot_retry_resumes_from_checkpoint():
    """DA1-10 (DEEP-214): a 429 on a resumed HITL checkpoint returns retry_scheduled=True, releases
    the claim (checkpoint stays ACTIVE with persisted messages), and a subsequent bot-triggered turn
    for the same agent delegates to resume_from_checkpoint instead of a fresh turn."""
    import litellm

    channel_id, thread_ts = "C_DA110_429", "1700001100.0001"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_da110_429")
    chk.initiator_user_id = "U_USER"
    turn_checkpoint_store.save_checkpoint(chk)

    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())
    tool_calls = {"n": 0}

    async def fake_tool_loop(*args, **kwargs):
        tool_calls["n"] += 1
        raise litellm.exceptions.RateLimitError(
            "429 Too Many Requests", llm_provider="openai", model="test-model"
        )

    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=fake_tool_loop)

    res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_USER")
    assert isinstance(res, dict)
    assert res.get("retry_scheduled") is True
    assert "agent-10001" in thread_state_manager.get_retry_queue(channel_id, thread_ts)
    after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after is not None and after.status == "ACTIVE"  # claim released, NOT abandoned
    assert after.messages  # post-tool messages preserved for the retry

    # The retried bot-triggered turn must delegate to resume_from_checkpoint with the ACTIVE checkpoint
    pipeline2 = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())
    pipeline2.validation_stage.stage_validate_and_parse = AsyncMock(return_value=None)
    resume_spy = AsyncMock(return_value={"ok": True, "agent_key": "agent-10001"})
    pipeline2.resume_from_checkpoint = resume_spy

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="",
        is_bot_trigger=True,
        target_agent_override="agent-10001",
        my_generation=gen,
    )
    ctx.agent_key = "agent-10001"
    out = await pipeline2._run_in_scope(ctx)
    assert out.get("ok") is True
    resume_spy.assert_awaited_once()
    call_kwargs = resume_spy.await_args.kwargs
    assert call_kwargs["checkpoint"].checkpoint_id == chk.checkpoint_id
    assert call_kwargs["user_id"] == "U_USER"  # checkpoint initiator principal, not the retry caller
    assert tool_calls["n"] == 1  # the original failing call only; the retry delegated, not re-executed


@pytest.mark.anyio
async def test_da1_10_second_503_marks_failed_resume_and_no_retry_scheduled():
    """DA1-10 (DEEP-214): the first 503 on a resumed checkpoint schedules a retry (claim released);
    a second 503 on the same agent returns retry_scheduled=False and cleanly abandons the resume."""
    import litellm

    channel_id, thread_ts = "C_DA110_503", "1700001200.0001"
    thread_state_manager.reset_all()
    gen = thread_state_manager.increment_generation(channel_id, thread_ts)
    chk = _save_hitl_checkpoint(channel_id, thread_ts, gen=gen, request_id="req_da110_503")

    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())

    async def fake_tool_loop_503(*args, **kwargs):
        raise litellm.exceptions.ServiceUnavailableError(
            "503 Service Unavailable", llm_provider="openai", model="test-model"
        )

    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=fake_tool_loop_503)

    res1 = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_USER")
    assert res1.get("retry_scheduled") is True
    after1 = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after1 is not None and after1.status == "ACTIVE"  # released for retry
    assert thread_state_manager.has_agent_503_errored(channel_id, thread_ts, "agent-10001") is True

    # Second attempt: agent already 503-errored -> no new retry scheduled -> FAILED_RESUME path
    res2 = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result="OK", user_id="U_USER")
    assert res2.get("retry_scheduled") is False
    after2 = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after2 is not None and after2.status == "ABANDONED"
