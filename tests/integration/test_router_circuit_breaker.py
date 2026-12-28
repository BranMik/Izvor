from unittest.mock import AsyncMock, MagicMock

import pytest

from conftest import async_noop_sleep, make_mock_acompletion
from core.llm_utils import configure_llm_completion_fn
from agents import (
    configure_calculate_thread_costs,
    configure_trigger_thread_notes_update,
    configure_trigger_usage_update,
)
from orchestration.agent_router import (
    configure_router_sleep_fn,
    process_and_respond,
)
from config_store.agent_settings import (
    reset_enabled_agents,
    set_fixed_config,
    set_orchestration_mode,
    set_sandwich_config,
)
from config_store.app_settings import (
    get_circuit_breaker_config,
    get_circuit_breaker_threshold,
    is_circuit_breaker_enabled,
    set_circuit_breaker_enabled,
    set_circuit_breaker_threshold,
)
from orchestration.thread_state import thread_state_manager
from services.slack import configure_fetch_thread_history, configure_post_agent_response


@pytest.fixture(autouse=True)
def setup_test_environment():
    reset_enabled_agents()
    set_orchestration_mode("sandwich")
    set_sandwich_config([], [])
    set_fixed_config([])
    thread_state_manager.reset_all()
    configure_router_sleep_fn(async_noop_sleep)
    configure_trigger_thread_notes_update(MagicMock())


def test_circuit_breaker_configuration_methods():
    reset_enabled_agents()
    set_circuit_breaker_enabled(True)
    assert is_circuit_breaker_enabled() is True

    set_circuit_breaker_threshold(2.75)
    assert get_circuit_breaker_threshold() == 2.75

    cfg = get_circuit_breaker_config()
    assert cfg.enabled is True
    assert cfg.threshold_usd == 2.75

    set_circuit_breaker_enabled(False)
    assert is_circuit_breaker_enabled() is False

    # Negative threshold should clamp to 0.0
    set_circuit_breaker_threshold(-1.0)
    assert get_circuit_breaker_threshold() == 0.0


@pytest.mark.anyio
async def test_circuit_breaker_triggers_when_threshold_exceeded():
    thread_state_manager.discussion.reset()
    channel_id = "C_CB_TRIGGER"
    thread_ts = "123456789.9001"
    thread_state_manager.discussion.set_remaining_agents(channel_id, thread_ts, ["agent-10011", "agent-10008"])

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.50)

    # Mock calculate_thread_costs to return $0.75 (> $0.50)
    configure_calculate_thread_costs(lambda ch, ts: {"grand_total_cost_usd": 0.75})

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None, **kwargs
    ):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "12345.9999"}

    llm_called = False

    def mock_agent_turn(*args, **kwargs):
        nonlocal llm_called
        llm_called = True
        raise RuntimeError("LLM should not be called when circuit-breaker is triggered")

    mock_execute_llm = make_mock_acompletion(mock_agent_turn)

    notes_updated = False

    def mock_trigger_notes(channel_id, thread_ts, is_completed=False, **kwargs):
        nonlocal notes_updated
        if is_completed:
            notes_updated = True

    usage_updated = False

    def mock_trigger_usage(channel_id, thread_ts, is_completed=False, **kwargs):
        nonlocal usage_updated
        if is_completed:
            usage_updated = True

    configure_post_agent_response(mock_post_agent_response)
    configure_llm_completion_fn(mock_execute_llm)
    configure_trigger_thread_notes_update(mock_trigger_notes)
    configure_trigger_usage_update(mock_trigger_usage)

    res = await process_and_respond(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Hello agents, continue analysis",
        is_bot_trigger=False,
    )

    assert res.get("circuit_breaker_triggered") is True
    assert llm_called is False
    assert len(posted_messages) == 1
    assert (
        posted_messages[0]["text"]
        == "EXPENSE LIMIT REACHED FOR THE THREAD. ENDING CALLS"
    )
    assert notes_updated is False  # Suppressed to avoid burning LLM tokens after breaker trip
    assert usage_updated is True
    assert thread_state_manager.discussion.has_remaining_agents_key(channel_id, thread_ts)
    assert thread_state_manager.discussion.get_remaining_agents(channel_id, thread_ts) == ["agent-10008"]


@pytest.mark.anyio
async def test_circuit_breaker_allows_normal_response_when_below_threshold():
    thread_state_manager.discussion.reset()
    channel_id = "C_CB_BELOW"
    thread_ts = "123456789.9002"

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(1.00)

    # Cost is $0.20 (< $1.00)
    configure_calculate_thread_costs(lambda ch, ts: {"grand_total_cost_usd": 0.20})

    mock_choice = MagicMock()
    mock_choice.message.content = "Normal agent response /[SecurityArchitect]"
    mock_choice.message.tool_calls = None

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=10)

    mock_execute_llm = make_mock_acompletion(lambda *a, **k: mock_response)

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "12345.9999"}

    configure_post_agent_response(mock_post_agent_response)
    configure_llm_completion_fn(mock_execute_llm)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    res = await process_and_respond(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="/[Visionary] Normal query",
        is_bot_trigger=False,
    )

    assert res.get("ok") is True
    assert res.get("circuit_breaker_triggered") is not True
    assert len(posted_messages) == 1
    assert "Normal agent response" in posted_messages[0]["text"]


@pytest.mark.anyio
async def test_circuit_breaker_allows_normal_response_when_disabled():
    thread_state_manager.discussion.reset()
    channel_id = "C_CB_DISABLED"
    thread_ts = "123456789.9003"

    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(0.10)

    # Cost is $5.00 (> $0.10), but circuit breaker is disabled
    configure_calculate_thread_costs(lambda ch, ts: {"grand_total_cost_usd": 5.00})

    mock_choice = MagicMock()
    mock_choice.message.content = "Normal response despite high cost"
    mock_choice.message.tool_calls = None

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]
    mock_response.usage = MagicMock(prompt_tokens=10, completion_tokens=10)

    mock_execute_llm = make_mock_acompletion(lambda *a, **k: mock_response)

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "12345.9999"}

    configure_post_agent_response(mock_post_agent_response)
    configure_llm_completion_fn(mock_execute_llm)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    try:
        res = await process_and_respond(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text="/[Visionary] Normal query",
            is_bot_trigger=False,
        )

        assert res.get("ok") is True
        assert res.get("circuit_breaker_triggered") is not True
        assert len(posted_messages) == 1
        assert "Normal response despite high cost" in posted_messages[0]["text"]
    finally:
        set_circuit_breaker_enabled(True)


@pytest.mark.anyio
async def test_circuit_breaker_resume_sequence_stage2_and_stage4_checkpoints(tmp_path):
    """TKT-1210 (C7): Resume Sequence action handles both Stage-2 (empty messages) and Stage-4 (mid-turn) CB checkpoints."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from core.config import set_admin_slack_user_ids_override
    from core.domain import TurnCheckpoint
    from main import app
    from services.turn_checkpoint_store import turn_checkpoint_store

    client = TestClient(app)
    set_admin_slack_user_ids_override("U_CB_ADMIN")
    dispatched_coros = []
    thread_state_manager.configure_task_dispatcher(lambda ch, ts, coro: dispatched_coros.append((ch, ts, coro)))

    try:
        # Case B: Stage-2 pre-turn checkpoint (empty messages, populated prompt)
        ch2 = "C_CB_STG2"
        ts2 = "1700000100.0001"
        chk2 = TurnCheckpoint(
            checkpoint_id="chk_cb_stage2",
            session_id=f"{ch2}:{ts2}",
            channel_id=ch2,
            thread_ts=ts2,
            agent_key="agent-10001",
            pause_reason="circuit_breaker",
            prompt="Analyze system reliability",
            messages=[],
        )
        turn_checkpoint_store.save_checkpoint(chk2)

        observed_prompts = []

        async def _fake_orchestrate(**kwargs):
            observed_prompts.append(kwargs)

        with (
            patch("adapters.slack.interactivity.verify_slack_signature", return_value=True),
            patch("orchestration.agent_router.orchestrate_discussion", side_effect=_fake_orchestrate),
        ):
            payload2 = {
                "type": "block_actions",
                "user": {"id": "U_CB_ADMIN"},
                "actions": [{"action_id": "resume_sequence_action"}],
                "channel": {"id": ch2},
                "container": {"thread_ts": ts2},
                "message": {"ts": "1700000100.0002"},
            }
            resp2 = client.post("/slack/actions", json=payload2)
            assert resp2.status_code == 200
            assert len(dispatched_coros) == 1
            await dispatched_coros[0][2]
            assert observed_prompts[0]["raw_text"] == "Analyze system reliability"
            assert observed_prompts[0]["target_agent_override"] == "agent-10001"
            updated2 = turn_checkpoint_store.get_checkpoint("chk_cb_stage2")
            assert updated2 is not None and updated2.status == "RESUMED"

        # Case A: Stage-4 mid-turn checkpoint (non-empty messages) -> calls resume_from_checkpoint
        dispatched_coros.clear()
        ch4 = "C_CB_STG4"
        ts4 = "1700000200.0001"
        chk4 = TurnCheckpoint(
            checkpoint_id="chk_cb_stage4",
            session_id=f"{ch4}:{ts4}",
            channel_id=ch4,
            thread_ts=ts4,
            agent_key="agent-10002",
            pause_reason="circuit_breaker",
            prompt="Mid-turn tool resumption",
            messages=[{"role": "user", "content": "Continue reading file"}],
        )
        turn_checkpoint_store.save_checkpoint(chk4)

        mock_followup = MagicMock()
        mock_followup.choices = [MagicMock(message=MagicMock(content="Finished post-breaker analysis.", tool_calls=None))]
        mock_followup.usage = MagicMock(prompt_tokens=10, completion_tokens=10)
        configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_followup))
        configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "99.99"}))

        with (
            patch("adapters.slack.interactivity.verify_slack_signature", return_value=True),
            patch("orchestration.agent_router.continue_discussion_from_turn_result", new_callable=AsyncMock) as mock_cont,
        ):
            payload4 = {
                "type": "block_actions",
                "user": {"id": "U_CB_ADMIN"},
                "actions": [{"action_id": "resume_sequence_action"}],
                "channel": {"id": ch4},
                "container": {"thread_ts": ts4},
                "message": {"ts": "1700000200.0002"},
            }
            resp4 = client.post("/slack/actions", json=payload4)
            assert resp4.status_code == 200
            assert len(dispatched_coros) == 1
            await dispatched_coros[0][2]
            mock_cont.assert_awaited_once()
            updated4 = turn_checkpoint_store.get_checkpoint("chk_cb_stage4")
            assert updated4 is not None and updated4.status == "RESUMED"

        # Case C (CB-05): Competing HITL checkpoint blocks CB resume, while stop_requested=1 is cleared when no HITL blocks
        dispatched_coros.clear()
        ch_lock = "C_CB_LOCK"
        ts_lock = "1700000300.0001"
        thread_state_manager.cleanup_thread(ch_lock, ts_lock)
        turn_checkpoint_store.save_checkpoint(
            TurnCheckpoint(
                checkpoint_id="chk_cb_bg",
                session_id=f"{ch_lock}:{ts_lock}",
                channel_id=ch_lock,
                thread_ts=ts_lock,
                agent_key="agent-10001",
                pause_reason="circuit_breaker",
                prompt="Suspended on CB",
                messages=[],
            )
        )
        # DEEP-225 (T-2.4): a hitl checkpoint only blocks when a LIVE pending hitl_approvals
        # row exists, so register a real request (not a bare request id).
        from services.hitl import expire_hitl_request, register_hitl_request

        block_req = register_hitl_request(
            channel_id=ch_lock,
            thread_ts=ts_lock,
            fn_name="blocking_tool",
            fn_args={"x": 1},
            agent_name="agent-10002",
            skill_name="s",
        )
        turn_checkpoint_store.save_checkpoint(
            TurnCheckpoint(
                checkpoint_id="chk_hitl_block",
                session_id=f"{ch_lock}:{ts_lock}",
                channel_id=ch_lock,
                thread_ts=ts_lock,
                agent_key="agent-10002",
                pause_reason="hitl",
                hitl_request_id=block_req.request_id,
                messages=[{"role": "user", "content": "Approve first"}],
            )
        )
        with patch("adapters.slack.interactivity.verify_slack_signature", return_value=True):
            resp_blocked = client.post(
                "/slack/actions",
                json={
                    "type": "block_actions",
                    "user": {"id": "U_CB_ADMIN"},
                    "actions": [{"action_id": "resume_sequence_action"}],
                    "channel": {"id": ch_lock},
                    "container": {"thread_ts": ts_lock},
                    "message": {"ts": "1700000300.0002"},
                },
            )
            assert resp_blocked.status_code == 200
            assert len(dispatched_coros) == 0

        # Resolve competing HITL (checkpoint RESOLVED + approval row expired), set
        # stop_requested=1, then verify CB resume clears stop_requested and only consumes circuit_breaker
        turn_checkpoint_store.mark_resolved("chk_hitl_block")
        expire_hitl_request(block_req.request_id)
        thread_state_manager.discussion.request_stop(ch_lock, ts_lock)
        assert thread_state_manager.is_stopped(ch_lock, ts_lock) is True
        with (
            patch("adapters.slack.interactivity.verify_slack_signature", return_value=True),
            patch("orchestration.agent_router.orchestrate_discussion", side_effect=_fake_orchestrate),
        ):
            resp_clear = client.post(
                "/slack/actions",
                json={
                    "type": "block_actions",
                    "user": {"id": "U_CB_ADMIN"},
                    "actions": [{"action_id": "resume_sequence_action"}],
                    "channel": {"id": ch_lock},
                    "container": {"thread_ts": ts_lock},
                    "message": {"ts": "1700000300.0003"},
                },
            )
            assert resp_clear.status_code == 200
            assert thread_state_manager.is_stopped(ch_lock, ts_lock) is False
            assert len(dispatched_coros) == 1
            await dispatched_coros[0][2]

        # Case D (CB-05): fetch_thread_history excludes budget-halt banners posted under agent username
        from core.config import configure_token, reset_token
        from services.slack.client_core import configure_slack_async_client, reset_slack_async_client
        from services.slack.messages import fetch_thread_history

        mock_replies = AsyncMock(
            return_value={
                "messages": [
                    {"text": "Architect perspective", "username": "Architect"},
                    {"text": "EXPENSE LIMIT REACHED FOR THE THREAD. ENDING CALLS", "username": "Architect"},
                    {"text": "DAILY WORKSPACE BUDGET EXCEEDED.", "username": "Tactician"},
                ],
                "has_more": False,
            }
        )
        configure_token("xoxb-real-token")
        configure_slack_async_client(MagicMock(conversations_replies=mock_replies))
        try:
            hist = await fetch_thread_history("C_HIST", "1700.1")
            assert len(hist) == 1
            assert "Architect perspective" in hist[0]["content"]
        finally:
            reset_slack_async_client()
            reset_token()
    finally:
        thread_state_manager.reset_task_dispatcher()
        set_admin_slack_user_ids_override(None)


@pytest.mark.anyio
async def test_mid_turn_budget_does_not_double_count_persisted_tokens():
    """TKT-1214: _is_mid_turn_budget_exceeded subtracts already-persisted tokens and excludes own reservation."""
    from orchestration.stages.execution import ExecutionStage
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.pricing_service import pricing_service

    channel_id = "C_CB_MIDTURN_NODUP"
    thread_ts = "1700000300.0001"
    session_id = f"{channel_id}:{thread_ts}"
    model = "anthropic/claude-opus-5"
    pricing = pricing_service.get_pricing(model)
    in_rate = float(pricing["input_price_per_1m"])

    # Choose token counts cleanly corresponding to ~$0.06 and ~$0.045 based on active model rates
    prompt_toks_1 = int(round((0.06 / max(in_rate, 0.001)) * 1_000_000))
    prompt_toks_2 = int(round((0.045 / max(in_rate, 0.001)) * 1_000_000))

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.10)
    spend_governance.clear_all_sessions()

    pipeline = TurnPipeline()
    stage = ExecutionStage(pipeline.deps)
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Analyze budget",
        agent_cfg={"model": model},
    )
    ctx.agent_key = "agent-10002"

    # Simulate persisted spend from step 1 (~$0.06 < $0.10), plus an active own scatter reservation ($0.05)
    spend_governance.reserve_budget(
        session_id=session_id,
        reservation_id=f"{session_id}:{ctx.agent_key}",
        estimated_usd=0.05,
        threshold_usd=0.50,
        enabled=True,
    )
    try:
        ctx.add_usage(MagicMock(model=model, usage={"prompt_tokens": prompt_toks_1, "completion_tokens": 0}))
        assert ctx.output.persisted_prompt_tokens == prompt_toks_1
        assert stage._is_mid_turn_budget_exceeded(ctx) is False

        # Second tool iteration pushes real persisted spend to ~$0.105 >= $0.10
        ctx.add_usage(MagicMock(model=model, usage={"prompt_tokens": prompt_toks_2, "completion_tokens": 0}))
        assert stage._is_mid_turn_budget_exceeded(ctx) is True
    finally:
        spend_governance.clear_all_sessions()


@pytest.mark.anyio
async def test_scatter_gather_enforces_reserve_budget_with_tight_threshold():
    """TKT-1214 + DEEP-226 (T-2.5): scatter-gather branches check reserve_budget() against the
    thread threshold and halt excess branches. A reserve_budget-denied branch now gets a
    persisted Stage-2 circuit_breaker checkpoint (isolated_branch=True), a pause, a
    CIRCUIT_BREAKER_TRIGGERED audit event, and exactly one budget-halt Continue Sequence card."""
    import asyncio
    from unittest.mock import patch
    from orchestration.discussion_loop import DiscussionLoop
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.turn_checkpoint_store import turn_checkpoint_store

    channel_id = "C_SCATTER_BUDGET"
    thread_ts = "1700000400.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    spend_governance.clear_all_sessions()
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.11)  # Allows 2 x $0.05 reservations, denies the 3rd
    set_orchestration_mode("scatter_gather", save=False)
    set_sandwich_config(["agent-10001"], ["agent-10006"])
    thread_state_manager.set_remaining_agents(
        channel_id,
        thread_ts,
        ["agent-10002", "agent-10003", "agent-10004", "agent-10006"],
    )

    executed_scatter: list[str] = []
    posted_cards: list[dict] = []
    audit_events: list[dict] = []

    async def fake_executor(**kwargs):
        agent_target = kwargs.get("target_agent_override") or "agent-10001"
        if agent_target in ("agent-10002", "agent-10003", "agent-10004"):
            executed_scatter.append(agent_target)
            await asyncio.sleep(0)
        return {
            "ok": True,
            "agent_key": agent_target,
            "final_text": f"Output from {agent_target}",
            "username": agent_target,
            "channel_id": channel_id,
            "thread_ts": thread_ts,
        }

    async def _capture_card(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        posted_cards.append({"text": str(text), "blocks": blocks})
        return {"ok": True, "ts": "940.1"}

    configure_post_agent_response(_capture_card)
    loop = DiscussionLoop(turn_executor=fake_executor, sleep_fn=async_noop_sleep)
    try:
        with patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: audit_events.append(kw)):
            res = await loop.run(
                channel_id=channel_id,
                thread_ts=thread_ts,
                initial_raw_text="Topic",
            )
        assert isinstance(res, dict)
        assert res.get("circuit_breaker_triggered") is True
        assert res.get("halted") is True
        assert len(executed_scatter) == 2

        # DEEP-226 negative assertions: reservation-denied branch produced a Stage-2 checkpoint
        chk_id = res.get("checkpoint_id")
        assert chk_id, "reservation-denied wave must return a persisted checkpoint_id"
        chk = turn_checkpoint_store.get_checkpoint(chk_id)
        assert chk is not None
        assert chk.pause_reason == "circuit_breaker"
        assert chk.isolated_branch is True  # schema v18: scatter branch checkpoints are isolated
        assert chk.agent_key in ("agent-10002", "agent-10003", "agent-10004")
        # Thread paused so Continue Sequence can resume it
        assert thread_state_manager.discussion.is_paused(channel_id, thread_ts) is True
        # Exactly one CIRCUIT_BREAKER_TRIGGERED / scatter_reserve_budget_denied audit event
        cb_audits = [
            e for e in audit_events
            if e.get("event_type") == "CIRCUIT_BREAKER_TRIGGERED"
            and e.get("action") == "scatter_reserve_budget_denied"
        ]
        assert len(cb_audits) == 1
        assert cb_audits[0]["details"]["checkpoint_id"] == chk_id
        # Exactly ONE budget-halt Continue Sequence card posted (deduplicated)
        halt_cards = [
            c for c in posted_cards
            if "EXPENSE LIMIT REACHED" in c["text"]
            and any(
                el.get("action_id") == "resume_sequence_action"
                for b in (c["blocks"] or [])
                if b.get("type") == "actions"
                for el in b.get("elements", [])
            )
        ]
        assert len(halt_cards) == 1
    finally:
        spend_governance.clear_all_sessions()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_deep226_resolution_stage_excludes_own_reservation_on_isolated_branch():
    """Positive (DEEP-226 / T-2.5): a branch holding its own $0.05 reservation passes
    ResolutionStage on a $0.04 threshold when session cost is $0.00 — exclude_reservation_id
    prevents the false self-trip. Negative control: without isolated_branch the same
    reservation trips the breaker (proving the parameter is what makes the difference)."""
    from config_store.app_settings import set_daily_budget_usd
    from orchestration.stages.resolution import ResolutionStage
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from pipeline.spend_governance.circuit_breaker import spend_governance

    channel_id = "C_DEEP226_EXCL"
    thread_ts = "1700000600.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    spend_governance.clear_all_sessions()
    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.04)  # own $0.05 reservation alone would exceed this
    set_daily_budget_usd(1000.0, save=False)

    session_id = f"{channel_id}:{thread_ts}"
    reservation_id = f"{session_id}:agent-10003"
    reserved = spend_governance.reserve_budget(
        session_id=session_id,
        reservation_id=reservation_id,
        estimated_usd=0.05,
        threshold_usd=0.04,
        enabled=False,  # reserve without tripping the breaker at reserve time
    )
    assert reserved is True

    async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
        return {"ok": True, "ts": "941.1"}

    configure_post_agent_response(_capture_post)
    try:
        pipeline = TurnPipeline()
        stage = ResolutionStage(pipeline.deps)

        # Positive: isolated branch excludes its own reservation -> 0.00 < 0.04 -> not tripped
        ctx = TurnContext(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text="branch turn",
            is_bot_trigger=True,
            isolated_branch=True,
            target_agent_override="agent-10003",
        )
        ctx.agent_key = "agent-10003"
        ctx.agent_cfg = {"model": "test-model", "username": "SpecC"}
        ctx.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)
        res = await stage.stage_resolve_agent_and_governance(ctx)
        assert res is None  # NOT tripped: own reservation excluded

        # Negative control: non-isolated turn counts the same reservation -> 0.05 >= 0.04 -> tripped
        ctx2 = TurnContext(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text="main turn",
            is_bot_trigger=True,
            target_agent_override="agent-10003",
        )
        ctx2.agent_key = "agent-10003"
        ctx2.agent_cfg = {"model": "test-model", "username": "SpecC"}
        ctx2.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)
        res2 = await stage.stage_resolve_agent_and_governance(ctx2)
        assert isinstance(res2, dict)
        assert res2.get("circuit_breaker_triggered") is True
        assert res2.get("checkpoint_id")  # CB checkpoint persisted on the non-isolated trip
    finally:
        spend_governance.clear_all_sessions()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_mid_turn_tool_loop_circuit_breaker_renders_blocks_suspends_and_skips_scribe_and_revisor():
    """TKT-1303: Mid-turn CB trip posts Continue Sequence blocks, strips nominations, suspends thread, and skips Scribe & Revisor."""
    from unittest.mock import patch

    from config_store.agent_settings import reset_enabled_agents
    from core.config import set_internal_revisor_enabled_override
    from core.domain import TurnCheckpoint
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.pricing_service import pricing_service
    from services.turn_checkpoint_store import turn_checkpoint_store

    reset_enabled_agents()
    channel_id = "C_CB_MIDTURN_POST"
    thread_ts = "1700000499.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    spend_governance.clear_all_sessions()

    model = "anthropic/claude-opus-5"
    pricing = pricing_service.get_pricing(model)
    in_rate = float(pricing["input_price_per_1m"])
    tokens_to_exceed = int(round((0.15 / max(in_rate, 0.001)) * 1_000_000))

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.10)
    set_internal_revisor_enabled_override(True)
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, ["agent-10002", "agent-10003"])
    import asyncio
    dummy_task = asyncio.create_task(asyncio.sleep(10))
    thread_state_manager.set_active_task(channel_id, thread_ts, dummy_task)

    posted: list[dict] = []
    notes_called: list[bool] = []
    usage_called: list[bool] = []
    revisor_called: list[bool] = []

    async def fake_post(channel_id, thread_ts, text, username, icon_url=None, **kwargs):
        posted.append({"text": text, "username": username, **kwargs})
        return {"ok": True, "ts": "1700000499.0002"}

    async def fake_tool(fn_name, fn_args, **kwargs):
        return "web search evidence"

    tc = MagicMock()
    tc.id = "call_1"
    tc.function.name = "web_search"
    tc.function.arguments = '{"query": "cost"}'
    tc2 = MagicMock()
    tc2.id = "call_2"
    tc2.function.name = "web_search"
    tc2.function.arguments = '{"query": "more"}'

    follow_up_resp = MagicMock()
    follow_up_resp.model = model
    follow_up_resp.choices = [MagicMock(message=MagicMock(content="Partial findings before pause.", tool_calls=[tc2]))]
    follow_up_resp.usage = MagicMock(prompt_tokens=tokens_to_exceed, completion_tokens=10)

    pipeline = TurnPipeline(
        llm_executor=make_mock_acompletion(lambda *a, **k: follow_up_resp),
        tool_executor=fake_tool,
        slack_poster=fake_post,
        notes_updater=lambda **kw: notes_called.append(True),
        usage_updater=lambda **kw: usage_called.append(bool(kw.get("is_completed"))),
        sleep_fn=async_noop_sleep,
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
    )

    ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="Analyze", user_id="U1")
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": model, "username": "Visionary"}
    ctx.remaining = ["agent-10002", "agent-10003"]
    ctx.eligible_remaining_agents = ["agent-10002", "agent-10003"]
    ctx.next_designated_agent = "agent-10002"
    ctx.messages = [{"role": "user", "content": "Analyze"}]

    init_msg = MagicMock(content="", tool_calls=[tc])
    try:
        with (
            patch("services.local_tools.is_agent_authorized_for_tool", return_value=True),
            patch("orchestration.revisor_service.run_internal_revisor", side_effect=lambda *a, **k: revisor_called.append(True)),
        ):
            halt = await pipeline.execution_stage.execute_tool_loop(
                ctx,
                active_tools=[],
                agent_skills=[],
                expired_thread_skills=[],
                thread_ttl_hours=24.0,
                initial_response_message=init_msg,
            )
            assert halt is None
            res = await pipeline.post_record_stage.stage_post_and_record(ctx)
            await pipeline._execute_revisor_barrier(ctx, res)

        assert res["circuit_breaker_triggered"] is True
        assert res["halted"] is True
        assert res["is_completed"] is False
        assert len(posted) == 1
        assert "/[Innovator]" not in posted[0]["text"]
        assert "/[agent-10002]" not in posted[0]["text"]
        assert "blocks" in posted[0]
        btn_actions = [
            el.get("action_id")
            for b in posted[0]["blocks"]
            for el in b.get("elements", [])
        ]
        assert "resume_sequence_action" in btn_actions
        assert thread_state_manager.get_active_task(channel_id, thread_ts) is None
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == ["agent-10002", "agent-10003"]
        assert notes_called == []
        assert usage_called == [True]
        assert revisor_called == []
        assert ctx.output.checkpoint_id
        chk = turn_checkpoint_store.get_checkpoint(ctx.output.checkpoint_id)
        assert isinstance(chk, TurnCheckpoint)
        assert chk.pause_reason == "circuit_breaker"
    finally:
        if not dummy_task.done():
            dummy_task.cancel()
        set_internal_revisor_enabled_override(None)
        spend_governance.clear_all_sessions()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_da1_07_deep316_resumed_checkpoint_restores_persisted_tokens_no_false_budget_retrip():
    """DEEP-316 (DA1-07): a thread that spent $0.60 (threshold $1.00) pre-pause saves a checkpoint;
    on resume BOTH total and persisted counters are restored, so a follow-up $0.10 tool call
    ($0.70 < $1.00) does not falsely re-trip the mid-turn budget gate."""
    from core.domain import TurnCheckpoint
    from orchestration.stages.execution import ExecutionStage
    from orchestration.turn_pipeline import TurnPipeline
    from orchestration.thread_state import thread_state_manager
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.pricing_service import pricing_service
    from services.turn_checkpoint_store import turn_checkpoint_store

    from core.config import set_internal_revisor_enabled_override
    set_internal_revisor_enabled_override(False)
    channel_id = "C_DEEP316"
    thread_ts = "1700000400.0001"
    session_id = f"{channel_id}:{thread_ts}"
    model = "anthropic/claude-opus-5"
    pricing = pricing_service.get_pricing(model)
    in_rate = float(pricing["input_price_per_1m"])
    prompt_toks_pre = int(round((0.60 / max(in_rate, 0.001)) * 1_000_000))
    prompt_toks_followup = int(round((0.10 / max(in_rate, 0.001)) * 1_000_000))

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(1.00)
    spend_governance.clear_all_sessions()
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    gen = thread_state_manager.get_generation(channel_id, thread_ts)

    chk = TurnCheckpoint(
        checkpoint_id="chk_deep316",
        session_id=session_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        messages=[{"role": "user", "content": "hi"}],
        my_generation=gen,
        initiator_user_id="U_USER",
        prompt_tokens=prompt_toks_pre,
        completion_tokens=0,
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: dict = {}
    pipeline = TurnPipeline(llm_executor=AsyncMock(), skill_registry=MagicMock())

    async def capture_tool_loop(ctx, **kwargs):
        captured["ctx"] = ctx
        return None

    pipeline.execution_stage.execute_tool_loop = AsyncMock(side_effect=capture_tool_loop)
    pipeline.post_record_stage.stage_post_and_record = AsyncMock(return_value={"ok": True, "final_text": "done"})

    try:
        res = await pipeline.resume_from_checkpoint(checkpoint=chk, tool_result=None, user_id="U_ADMIN")
        assert isinstance(res, dict) and res.get("ok") is True
        ctx = captured["ctx"]
        assert ctx.output.total_prompt_tokens == prompt_toks_pre
        assert ctx.output.persisted_prompt_tokens == prompt_toks_pre  # DEEP-316: persisted restored too

        # Persisted pre-pause spend ~$0.60 in the ledger, follow-up call adds ~$0.10 -> $0.70 < $1.00
        from agents import record_thread_tokens

        record_thread_tokens(
            channel_id=channel_id,
            thread_ts=thread_ts,
            model_name=model,
            prompt_tokens=prompt_toks_pre,
            completion_tokens=0,
        )
        ctx.add_usage(MagicMock(model=model, usage={"prompt_tokens": prompt_toks_followup, "completion_tokens": 0}))
        stage = ExecutionStage(pipeline.deps)
        assert stage._is_mid_turn_budget_exceeded(ctx) is False
    finally:
        spend_governance.clear_all_sessions()
        set_circuit_breaker_threshold(0.0)
        set_circuit_breaker_enabled(False)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_da1_07_cb_resume_sequence_uses_initiator_principal_not_admin_clicker():
    """DA1-07 (DEEP-311) CB path: admin U_ADMIN clicks 'Continue Sequence' on a checkpoint initiated
    by U_USER — the resumed turn must run with user_id=U_USER (never escalated to the admin)."""
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from core.config import set_admin_slack_user_ids_override
    from core.domain import TurnCheckpoint
    from main import app
    from services.turn_checkpoint_store import turn_checkpoint_store

    client = TestClient(app)
    set_admin_slack_user_ids_override("U_ADMIN")
    dispatched_coros = []
    thread_state_manager.configure_task_dispatcher(lambda ch, ts, coro: dispatched_coros.append((ch, ts, coro)))

    ch = "C_DA107_CB"
    ts = "1700000500.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_initiator_user_id(ch, ts, "U_USER")
    chk = TurnCheckpoint(
        checkpoint_id="chk_da107_cb",
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key="agent-10001",
        pause_reason="circuit_breaker",
        prompt="Resume me",
        messages=[{"role": "user", "content": "continue"}],
        initiator_user_id="U_USER",
    )
    turn_checkpoint_store.save_checkpoint(chk)

    captured: dict = {}

    async def fake_resume(self, checkpoint, tool_result=None, user_id=None, **kwargs):
        captured["user_id"] = user_id
        captured["checkpoint_id"] = checkpoint.checkpoint_id
        return {"ok": True, "is_completed": True, "agent_key": checkpoint.agent_key}

    try:
        with (
            patch("adapters.slack.interactivity.verify_slack_signature", return_value=True),
            patch("orchestration.turn_pipeline.TurnPipeline.resume_from_checkpoint", new=fake_resume),
            patch("orchestration.agent_router.continue_discussion_from_turn_result", new_callable=AsyncMock),
        ):
            payload = {
                "type": "block_actions",
                "user": {"id": "U_ADMIN"},
                "actions": [{"action_id": "resume_sequence_action"}],
                "channel": {"id": ch},
                "container": {"thread_ts": ts},
                "message": {"ts": "1700000500.0002"},
            }
            resp = client.post("/slack/actions", json=payload)
            assert resp.status_code == 200
            assert len(dispatched_coros) == 1
            for _, _, coro in dispatched_coros:
                await coro

        assert captured.get("checkpoint_id") == "chk_da107_cb"
        assert captured.get("user_id") == "U_USER"  # initiator principal, not U_ADMIN
    finally:
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_deep225_continue_sequence_after_hitl_expiry_abandons_orphan_checkpoint():
    """Boundary (DEEP-225 / T-2.4): after a HITL request expires past its TTL, Continue Sequence
    (_handle_resume_sequence) succeeds instead of rejecting with the active-HITL lockout — the
    orphaned still-ACTIVE checkpoint (no live hitl_approvals row) is abandoned and a discussion
    task is dispatched."""
    import asyncio
    import time
    from unittest.mock import MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from core.domain import TurnCheckpoint
    from services.hitl import has_pending_request_for_thread, register_hitl_request
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_DEEP225_CB"
    ts = "1700000500.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(1000.0)

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    req = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_x", fn_args={"k": 1},
        agent_name="agent-10002", skill_name="s", ttl_seconds=0.2,
    )
    # Pre-fix-style paired checkpoint: 86400s TTL while the hitl row expires at ~0.2s
    chk = TurnCheckpoint(
        checkpoint_id="chk_225_cb",
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key="agent-10002",
        pause_reason="hitl",
        hitl_request_id=req.request_id,
        messages=[{"role": "user", "content": "x"}],
        status="ACTIVE",
        expires_at=time.time() + 86400.0,
    )
    turn_checkpoint_store.save_checkpoint(chk)
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002"])

    # Prime the prune throttle so the handler's internal prune is skipped (30s window)
    assert has_pending_request_for_thread(ch, ts) is True
    await asyncio.sleep(0.3)  # hitl_approvals row now expired

    background_tasks = MagicMock()
    payload = {
        "channel": {"id": ch},
        "container": {"thread_ts": ts},
        "message": {"ts": "1700000500.0001"},
    }
    try:
        res = await _handle_resume_sequence(
            action={"action_id": "resume_sequence_action"},
            payload=payload,
            user_id="U_ADMIN",
            background_tasks=background_tasks,
            view_state={},
        )
        assert res is None
        # No "pending HITL" lockout ephemeral was queued
        ephemeral_texts = [
            str(c.kwargs.get("text", "")) for c in background_tasks.add_task.call_args_list
        ]
        assert not any("pending HITL tool approval is active" in t for t in ephemeral_texts)
        # The orphaned ACTIVE checkpoint was abandoned and Continue Sequence proceeded
        after = turn_checkpoint_store.get_checkpoint("chk_225_cb")
        assert after is not None and after.status == "ABANDONED"
        assert len(dispatched) == 1  # discussion task dispatched to resume the sequence
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_r2_resume_sequence_abandons_every_orphaned_hitl_checkpoint():
    """Boundary (R-2 / DEEP-225 follow-up): with TWO expired orphaned HITL checkpoints on
    one thread (prune throttle primed so the rows are still present but expired),
    _handle_resume_sequence abandons BOTH (not just LIMIT 1) and the sequence proceeds."""
    import asyncio
    import time
    from unittest.mock import MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from core.database import get_db_transaction
    from core.domain import TurnCheckpoint
    from services.hitl import has_pending_request_for_thread, register_hitl_request
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_R2_MULTI_ORPHAN"
    ts = "1700000700.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(1000.0)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    req1 = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_a", fn_args={"k": 1},
        agent_name="agent-10002", skill_name="s", ttl_seconds=0.2,
    )
    req2 = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_b", fn_args={"k": 2},
        agent_name="agent-10003", skill_name="s", ttl_seconds=0.2,
    )
    for chk_id, rid in (("chk_r2_orphan_a", req1.request_id), ("chk_r2_orphan_b", req2.request_id)):
        turn_checkpoint_store.save_checkpoint(
            TurnCheckpoint(
                checkpoint_id=chk_id,
                session_id=f"{ch}:{ts}",
                channel_id=ch,
                thread_ts=ts,
                agent_key="agent-10002",
                pause_reason="hitl",
                hitl_request_id=rid,
                messages=[{"role": "user", "content": "x"}],
                status="ACTIVE",
                expires_at=time.time() + 86400.0,
            )
        )
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002"])

    # Prime the prune throttle so the handler's internal prune is skipped (30s window)
    assert has_pending_request_for_thread(ch, ts) is True
    await asyncio.sleep(0.3)  # both hitl_approvals rows now expired

    background_tasks = MagicMock()
    payload = {
        "channel": {"id": ch},
        "container": {"thread_ts": ts},
        "message": {"ts": "1700000700.0001"},
    }
    try:
        res = await _handle_resume_sequence(
            action={"action_id": "resume_sequence_action"},
            payload=payload,
            user_id="U_ADMIN",
            background_tasks=background_tasks,
            view_state={},
        )
        assert res is None
        # BOTH orphaned HITL checkpoints abandoned (not just the latest one)
        a = turn_checkpoint_store.get_checkpoint("chk_r2_orphan_a")
        b = turn_checkpoint_store.get_checkpoint("chk_r2_orphan_b")
        assert a is not None and a.status == "ABANDONED"
        assert b is not None and b.status == "ABANDONED"
        # No "pending HITL" lockout ephemeral; the sequence proceeded and dispatched
        ephemeral_texts = [
            str(c.kwargs.get("text", "")) for c in background_tasks.add_task.call_args_list
        ]
        assert not any("pending HITL tool approval is active" in t for t in ephemeral_texts)
        assert len(dispatched) == 1
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
async def test_r2_resume_sequence_keeps_approved_in_flight_hitl_checkpoint():
    """Boundary (R-2): with one APPROVED (unclaimed, in-flight) HITL checkpoint on the
    thread, _handle_resume_sequence must NOT abandon it — it keeps the live lockout and
    returns without dispatching."""
    import time
    from unittest.mock import MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from core.database import get_db_transaction
    from core.domain import TurnCheckpoint
    from services.hitl import approve_hitl_request, register_hitl_request
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_R2_APPROVED_INFLIGHT"
    ts = "1700000700.0002"
    thread_state_manager.cleanup_thread(ch, ts)
    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(1000.0)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    req = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_x", fn_args={"k": 1},
        agent_name="agent-10002", skill_name="s", ttl_seconds=600.0,
    )
    approved = approve_hitl_request(req.request_id)
    assert approved is not None and approved.status == "APPROVED"
    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id="chk_r2_inflight",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10002",
            pause_reason="hitl",
            hitl_request_id=req.request_id,
            messages=[{"role": "user", "content": "x"}],
            status="ACTIVE",
            expires_at=time.time() + 86400.0,
        )
    )
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002"])

    background_tasks = MagicMock()
    payload = {
        "channel": {"id": ch},
        "container": {"thread_ts": ts},
        "message": {"ts": "1700000700.0002"},
    }
    try:
        res = await _handle_resume_sequence(
            action={"action_id": "resume_sequence_action"},
            payload=payload,
            user_id="U_ADMIN",
            background_tasks=background_tasks,
            view_state={},
        )
        assert res is None
        # The APPROVED in-flight checkpoint was NOT abandoned
        after = turn_checkpoint_store.get_checkpoint("chk_r2_inflight")
        assert after is not None and after.status == "ACTIVE"
        # Lockout ephemeral sent and no discussion dispatched
        ephemeral_texts = [
            str(c.kwargs.get("text", "")) for c in background_tasks.add_task.call_args_list
        ]
        assert any("pending HITL tool approval is active" in t for t in ephemeral_texts)
        assert len(dispatched) == 0
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
async def test_r3_multi_branch_budget_denial_stamps_checkpoint_only_on_denied_agent():
    """Boundary (R-3 / DEEP-226 follow-up): 4 scatter agents on a $0.11 budget — 2 run, 2 are
    denied by reserve_budget. Only the denied_agent branch carries the Stage-2
    checkpoint_id; the other uncheckpointed denied sibling and the end_chain remain in
    remaining_agents (not permanently dropped)."""
    import asyncio
    from unittest.mock import patch

    from orchestration.discussion_loop import DiscussionLoop
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.turn_checkpoint_store import turn_checkpoint_store

    channel_id = "C_R3_BUDGET"
    thread_ts = "1700000800.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    spend_governance.clear_all_sessions()
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(0.11)  # allows 2 x $0.05 reservations, denies the rest
    set_orchestration_mode("scatter_gather", save=False)
    set_sandwich_config(["agent-10001"], ["agent-10006"])
    thread_state_manager.set_remaining_agents(
        channel_id,
        thread_ts,
        ["agent-10002", "agent-10003", "agent-10004", "agent-10005", "agent-10006"],
    )

    executed_scatter: list[str] = []
    audit_events: list[dict] = []

    async def fake_executor(**kwargs):
        agent_target = kwargs.get("target_agent_override") or "agent-10001"
        if agent_target in ("agent-10002", "agent-10003", "agent-10004", "agent-10005"):
            executed_scatter.append(agent_target)
            await asyncio.sleep(0)
        return {
            "ok": True,
            "agent_key": agent_target,
            "final_text": f"Output from {agent_target}",
            "username": agent_target,
            "channel_id": channel_id,
            "thread_ts": thread_ts,
        }

    configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "940.1"}))
    loop = DiscussionLoop(turn_executor=fake_executor, sleep_fn=async_noop_sleep)
    try:
        with patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: audit_events.append(kw)):
            res = await loop.run(
                channel_id=channel_id,
                thread_ts=thread_ts,
                initial_raw_text="Topic",
            )
        assert isinstance(res, dict)
        assert res.get("circuit_breaker_triggered") is True
        assert res.get("halted") is True
        # Exactly 2 branches executed; 2 were denied
        assert executed_scatter == ["agent-10002", "agent-10003"]
        # The returned halted result carries the Stage-2 checkpoint of the denied_agent
        chk_id = res.get("checkpoint_id")
        assert chk_id, "reservation-denied wave must return the denied_agent's checkpoint_id"
        chk = turn_checkpoint_store.get_checkpoint(chk_id)
        assert chk is not None
        assert chk.agent_key == "agent-10004"  # first denied branch owns the checkpoint
        assert chk.pause_reason == "circuit_breaker"
        assert chk.isolated_branch is True
        # R-3: only the checkpointed denied_agent is pruned — the 2nd uncheckpointed
        # denied sibling (agent-10005) and the end_chain (agent-10006) stay queued
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == [
            "agent-10005",
            "agent-10006",
        ]
        assert thread_state_manager.discussion.is_paused(channel_id, thread_ts) is True
        cb_audits = [
            e for e in audit_events
            if e.get("event_type") == "CIRCUIT_BREAKER_TRIGGERED"
            and e.get("action") == "scatter_reserve_budget_denied"
        ]
        assert len(cb_audits) == 1
        assert cb_audits[0]["details"]["agent_key"] == "agent-10004"
        assert cb_audits[0]["details"]["checkpoint_id"] == chk_id
    finally:
        spend_governance.clear_all_sessions()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_t22_expired_approved_row_never_locks_out_continue_sequence():
    """Plan 299 (T-2.2) negative: an APPROVED hitl_approvals row whose expires_at lapsed
    (handler crashed after approving, before consuming) must NOT lock out Continue Sequence
    forever — has_live_or_in_flight_hitl_request_for_thread returns False, the orphaned hitl
    checkpoint is abandoned, and the sequence proceeds."""
    import time
    from unittest.mock import MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from core.database import get_db_transaction
    from core.domain import TurnCheckpoint
    from services.hitl import (
        approve_hitl_request,
        has_live_or_in_flight_hitl_request_for_thread,
        register_hitl_request,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_T22_EXPIRED_APPR"
    ts = "1700000710.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(1000.0)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
        conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    req = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_x", fn_args={"k": 1},
        agent_name="agent-10002", skill_name="s", ttl_seconds=600.0,
    )
    approved = approve_hitl_request(req.request_id)
    assert approved is not None and approved.status == "APPROVED"
    # Simulate the post-approval crash: the row's TTL lapses while status stays APPROVED.
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE hitl_approvals SET expires_at = ? WHERE request_id = ?;",
            (time.time() - 5.0, req.request_id),
        )
    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id="chk_t22_expired_appr",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10002",
            pause_reason="hitl",
            hitl_request_id=req.request_id,
            messages=[{"role": "user", "content": "x"}],
            status="ACTIVE",
            expires_at=time.time() + 86400.0,
        )
    )
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10002"])

    # The expired APPROVED row no longer counts as live/in-flight.
    assert has_live_or_in_flight_hitl_request_for_thread(ch, ts) is False

    background_tasks = MagicMock()
    payload = {
        "channel": {"id": ch},
        "container": {"thread_ts": ts},
        "message": {"ts": "1700000710.0002"},
    }
    try:
        res = await _handle_resume_sequence(
            action={"action_id": "resume_sequence_action"},
            payload=payload,
            user_id="U_ADMIN",
            background_tasks=background_tasks,
            view_state={},
        )
        assert res is None
        # The orphaned hitl checkpoint was abandoned and the sequence proceeded.
        after = turn_checkpoint_store.get_checkpoint("chk_t22_expired_appr")
        assert after is not None and after.status == "ABANDONED"
        ephemeral_texts = [
            str(c.kwargs.get("text", "")) for c in background_tasks.add_task.call_args_list
        ]
        assert not any("pending HITL tool approval is active" in t for t in ephemeral_texts)
        assert len(dispatched) == 1
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
            conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
async def test_t22_live_denied_in_flight_hitl_respected_by_continue_sequence():
    """Plan 299 (T-2.2) boundary: while a live unexpired DENIED request still has an ACTIVE
    paired checkpoint (_resume_hitl_denial in flight), has_live_or_in_flight_hitl_request_for_thread
    returns True so Continue Sequence waits cleanly instead of racing/stranding the denial handler."""
    import time
    from unittest.mock import MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from core.database import get_db_transaction
    from core.domain import TurnCheckpoint
    from services.hitl import (
        deny_hitl_request,
        has_live_or_in_flight_hitl_request_for_thread,
        register_hitl_request,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch = "C_T22_LIVE_DENIED"
    ts = "1700000720.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    set_circuit_breaker_enabled(False)
    set_circuit_breaker_threshold(1000.0)
    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
        conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    req = register_hitl_request(
        channel_id=ch, thread_ts=ts, fn_name="tool_y", fn_args={"k": 2},
        agent_name="agent-10003", skill_name="s", ttl_seconds=600.0,
    )
    denied = deny_hitl_request(req.request_id)
    assert denied is not None and denied.status == "DENIED"
    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id="chk_t22_live_denied",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10003",
            pause_reason="hitl",
            hitl_request_id=req.request_id,
            messages=[{"role": "user", "content": "x"}],
            status="ACTIVE",
            expires_at=time.time() + 86400.0,
        )
    )
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003"])

    # Live unexpired DENIED row + live paired ACTIVE checkpoint => still in flight.
    assert has_live_or_in_flight_hitl_request_for_thread(ch, ts) is True

    background_tasks = MagicMock()
    payload = {
        "channel": {"id": ch},
        "container": {"thread_ts": ts},
        "message": {"ts": "1700000720.0002"},
    }
    try:
        res = await _handle_resume_sequence(
            action={"action_id": "resume_sequence_action"},
            payload=payload,
            user_id="U_ADMIN",
            background_tasks=background_tasks,
            view_state={},
        )
        assert res is None
        # Continue Sequence waited: checkpoint NOT abandoned, lockout notice sent, nothing dispatched.
        after = turn_checkpoint_store.get_checkpoint("chk_t22_live_denied")
        assert after is not None and after.status == "ACTIVE"
        ephemeral_texts = [
            str(c.kwargs.get("text", "")) for c in background_tasks.add_task.call_args_list
        ]
        assert any("pending HITL tool approval is active" in t for t in ephemeral_texts)
        assert len(dispatched) == 0
    finally:
        for coro in dispatched:
            coro.close()
        thread_state_manager.reset_task_dispatcher()
        thread_state_manager.cleanup_thread(ch, ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))
            conn.execute("DELETE FROM hitl_approvals WHERE channel_id = ?;", (ch,))


@pytest.mark.anyio
async def test_t23_budget_denial_resume_sequence_propagates_isolated_branch():
    """Plan 299 (T-2.3) positive: a Stage-2 reserve_budget-denied scatter checkpoint must
    persist the ORIGINAL user prompt (never a completed sibling's final_text), and Continue
    Sequence must resume the denied agent as an isolated branch (no [NextAgent] nomination
    appended), then run the remaining scatter sibling with the original prompt and the Gather
    speaker last with the synthesis prompt."""
    import asyncio
    import re
    from unittest.mock import AsyncMock, MagicMock

    from adapters.slack.actions.governance_actions import _handle_resume_sequence
    from conftest import make_mock_acompletion
    from core.config import set_internal_revisor_enabled_override
    from core.llm_utils import configure_llm_completion_fn, reset_llm_completion_fn
    from orchestration.agent_router import configure_guardrail_checker
    from orchestration.discussion_loop import DiscussionLoop
    from pipeline.spend_governance.circuit_breaker import spend_governance
    from services.slack import (
        configure_fetch_thread_history,
        configure_post_agent_response,
        configure_post_system_message,
        reset_fetch_thread_history,
        reset_post_agent_response,
        reset_post_system_message,
    )
    from services.turn_checkpoint_store import turn_checkpoint_store

    channel_id = "C_T23_BUDGET_RESUME"
    thread_ts = "1700000900.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    spend_governance.clear_all_sessions()

    try:
        # --- Part 1: reproduce the R-3 budget denial (2 of 4 scatter branches denied) ---
        set_circuit_breaker_enabled(True)
        set_circuit_breaker_threshold(0.11)  # allows 2 x $0.05 reservations, denies the rest
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"])
        thread_state_manager.set_remaining_agents(
            channel_id,
            thread_ts,
            ["agent-10002", "agent-10003", "agent-10004", "agent-10005", "agent-10006"],
        )
        # The thread began with a human prompt — production validation persists it; part 1
        # uses a mock executor, so seed the prompts the real pipeline would have stored.
        thread_state_manager.set_initial_prompt(channel_id, thread_ts, "Topic")
        thread_state_manager.set_active_prompt(channel_id, thread_ts, "Topic")
        configure_fetch_thread_history(AsyncMock(return_value=[]))

        executed_scatter: list[str] = []

        async def fake_executor(**kwargs):
            agent_target = kwargs.get("target_agent_override") or "agent-10001"
            if agent_target in ("agent-10002", "agent-10003", "agent-10004", "agent-10005"):
                executed_scatter.append(agent_target)
                # Yield so all wave branches reserve budget before any branch releases its
                # reservation (instant executors would never accumulate and never deny).
                await asyncio.sleep(0)
            return {
                "ok": True,
                "agent_key": agent_target,
                "final_text": f"Output from {agent_target}",
                "username": agent_target,
                "channel_id": channel_id,
                "thread_ts": thread_ts,
            }

        configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "940.1"}))
        loop = DiscussionLoop(turn_executor=fake_executor, sleep_fn=async_noop_sleep)
        res = await loop.run(channel_id=channel_id, thread_ts=thread_ts, initial_raw_text="Topic")
        assert isinstance(res, dict) and res.get("circuit_breaker_triggered") is True
        chk_id = res.get("checkpoint_id")
        assert chk_id, "reservation-denied wave must return the denied_agent's checkpoint_id"
        chk = turn_checkpoint_store.get_checkpoint(chk_id)
        assert chk is not None and chk.isolated_branch is True
        # T-2.3: the checkpoint persists the ORIGINAL user prompt, not the completed
        # sibling's final_text ("Output from agent-10001" would be the pre-fix value).
        assert chk.prompt == "Topic"
        assert thread_state_manager.get_remaining_agents(channel_id, thread_ts) == [
            "agent-10005",
            "agent-10006",
        ]

        # --- Part 2: raise the budget and invoke Continue Sequence end-to-end ---
        set_circuit_breaker_enabled(False)
        set_circuit_breaker_threshold(1000.0)

        llm_agent_order: list[str] = []
        llm_user_texts: dict[str, list[str]] = {}
        posted: list[dict] = []

        async def _capture_post(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
            posted.append({"username": username, "text": str(text)})
            return {"ok": True, "ts": f"941.{len(posted)}"}

        async def _capture_system(channel_id, thread_ts, text, **kw):
            return {"ok": True}

        def _llm_handler(*args, **kwargs):
            messages = kwargs.get("messages")
            if messages is None and args and isinstance(args[0], dict):
                messages = args[0].get("messages")
            msgs = [m for m in (messages or []) if isinstance(m, dict)]
            sys_content = "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
            am = re.search(r'id="(agent-\d+)"', sys_content)
            agent_id = am.group(1) if am else "unknown"
            llm_agent_order.append(agent_id)
            user_text = "\n".join(
                str(m.get("content", "")) for m in msgs if m.get("role") == "user"
            )
            llm_user_texts.setdefault(agent_id, []).append(user_text)
            speak = {
                "agent-10004": "Resumed denied branch output.",
                "agent-10005": "Spec4 scatter output.",
                "agent-10006": "Final synthesis output.",
            }.get(agent_id, "Opener output.")
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content=speak, tool_calls=None))],
                usage=MagicMock(prompt_tokens=10, completion_tokens=5),
            )

        configure_llm_completion_fn(make_mock_acompletion(_llm_handler))
        configure_post_agent_response(_capture_post)
        configure_post_system_message(_capture_system)
        configure_guardrail_checker(AsyncMock(return_value=False))
        set_internal_revisor_enabled_override(False)
        thread_state_manager.set_language(channel_id, thread_ts, "English")

        dispatched: list = []
        thread_state_manager.configure_task_dispatcher(
            lambda cid, tts, coro: dispatched.append(coro)
        )
        background_tasks = MagicMock()
        payload = {
            "channel": {"id": channel_id},
            "container": {"thread_ts": thread_ts},
            "message": {"ts": "1700000900.0002"},
        }
        try:
            res2 = await _handle_resume_sequence(
                action={"action_id": "resume_sequence_action"},
                payload=payload,
                user_id="U_ADMIN",
                background_tasks=background_tasks,
                view_state={},
            )
            assert res2 is None
            assert len(dispatched) == 1, "Continue Sequence must dispatch the resume discussion"
            await dispatched[0]

            # The denied agent (Spec3) ran FIRST as an isolated branch with the original prompt —
            # exactly once (the isolated Turn 1 must pop it from the shared queue so the
            # scatter-gather driver never re-runs it as a duplicate branch).
            assert llm_agent_order[0] == "agent-10004"
            assert llm_agent_order.count("agent-10004") == 1
            assert "Topic" in llm_user_texts["agent-10004"][0]
            assert "Output from agent-10001" not in llm_user_texts["agent-10004"][0]
            # Isolated branch: no /[NextAgent] nomination tag was appended to its posted reply.
            spec3_posts = [p for p in posted if "Resumed denied branch output." in p["text"]]
            assert spec3_posts, "the resumed denied agent must post its reply"
            assert all("/[" not in p["text"] for p in spec3_posts)

            # Spec4 ran as a scatter branch with the ORIGINAL user prompt...
            assert "agent-10005" in llm_agent_order
            assert any("Topic" in t for t in llm_user_texts["agent-10005"])
            # ...and the Gather speaker (Synth) ran LAST with the synthesis prompt.
            assert llm_agent_order[-1] == "agent-10006"
            assert any(
                "Synthesize the parallel specialist perspectives" in t
                for t in llm_user_texts["agent-10006"]
            )
        finally:
            for coro in dispatched:
                coro.close()
            thread_state_manager.reset_task_dispatcher()
    finally:
        reset_llm_completion_fn()
        reset_post_agent_response()
        reset_post_system_message()
        reset_fetch_thread_history()
        set_internal_revisor_enabled_override(None)
        spend_governance.clear_all_sessions()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)
