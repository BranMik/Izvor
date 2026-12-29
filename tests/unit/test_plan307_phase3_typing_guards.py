"""Plan 307 Phase 3: targeted positive/negative tests for newly guarded None/edge branches.

Covers the runtime branches introduced while resolving mypy errors in
engine/orchestration and engine/adapters:
- ThreadContextStore getters narrowing non-dict JSON payloads to None
- DiscussionStateStore.get_workflow_snapshot narrowing non-dict JSON to None
- DiscussionStateStore._mutate_fields default_result on corrupt column data
- ToolLoopRunner.save_execution_checkpoint with optional pending_tool_call None/dict
- get_initial_agents falling back to {} when a workflow snapshot lacks chain configs
- ValidationStage coercing a missing (None) agent key to "" (str-typed contract)
- get_initial_agents falling back to the settings orchestration mode when a workflow
  snapshot lacks the "mode" key (Plan 308)
- PostRecordStage 503 error-skip nomination guarding a None next agent (Plan 308)
"""

from unittest.mock import AsyncMock

import pytest

from core.database import db_manager


def test_context_store_getters_return_none_for_non_dict_json():
    """Negative: non-dict JSON in history_limit_config/file_context must yield None, not the raw payload."""
    from orchestration.state import ThreadContextStore

    ch, ts = "C_P307_CTX", "1700000301.0001"
    store = ThreadContextStore()
    store.set_history_limit(ch, ts, 3, 1)
    store.set_file_context(ch, ts, {"file_name": "a.md", "authorized_agents": ["agent-10002"]})

    # Positive control: valid dict JSON round-trips through the getters.
    assert store.get_history_limit(ch, ts) == {"limit": 3, "prior_cutoff_index": 1}
    fc = store.get_file_context(ch, ts)
    assert fc is not None
    assert fc["file_name"] == "a.md"
    assert fc["authorized_agents"] == {"agent-10002"}

    # Corrupt both columns with non-dict JSON payloads (direct SQL seeding).
    with db_manager.get_connection() as conn:
        conn.execute(
            "UPDATE thread_context SET history_limit_config = ?, file_context = ? "
            "WHERE channel_id = ? AND thread_ts = ?",
            ("[1, 2]", '["x"]', ch, ts),
        )

    # Negative: isinstance narrowing must reject list payloads instead of returning them.
    assert store.get_history_limit(ch, ts) is None
    assert store.get_file_context(ch, ts) is None
    store.clear_thread(ch, ts)


def test_discussion_store_workflow_snapshot_non_dict_json_returns_none():
    """Negative: a non-dict JSON workflow_snapshot must yield None; positive: dict round-trips."""
    from orchestration.state import DiscussionStateStore

    ch, ts = "C_P307_WF", "1700000302.0002"
    store = DiscussionStateStore()
    store.set_workflow_snapshot(ch, ts, {"mode": "fixed"})
    assert store.get_workflow_snapshot(ch, ts) == {"mode": "fixed"}

    with db_manager.get_connection() as conn:
        conn.execute(
            "UPDATE thread_sessions SET workflow_snapshot = ? WHERE channel_id = ? AND thread_ts = ?",
            ('["x"]', ch, ts),
        )
    assert store.get_workflow_snapshot(ch, ts) is None
    store.clear_thread(ch, ts)


def test_discussion_store_decrement_rounds_returns_default_on_corrupt_value():
    """Negative edge: a corrupt non-numeric rounds column must return the default (0), not raise."""
    from orchestration.state import DiscussionStateStore

    ch, ts = "C_P307_ROUNDS", "1700000303.0003"
    store = DiscussionStateStore()
    store.set_rounds(ch, ts, 5)
    assert store.decrement_rounds(ch, ts) == 4

    with db_manager.get_connection() as conn:
        conn.execute(
            "UPDATE thread_sessions SET rounds = ? WHERE channel_id = ? AND thread_ts = ?",
            ("abc", ch, ts),
        )
    # The mutator's int() raises ValueError inside the transaction; _mutate_fields
    # catches it and returns default_result=0 instead of propagating.
    assert store.decrement_rounds(ch, ts) == 0
    store.clear_thread(ch, ts)


def test_tool_loop_checkpoint_optional_pending_tool_call_branches():
    """Edge/positive: pending_tool_call None with an active mapping, and dict passthrough without one."""
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.tool_loop_runner import ToolLoopRunner
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch, ts = "C_P307_CHK", "1700000304.0004"
    thread_state_manager.cleanup_thread(ch, ts)
    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="hello from Paris")
    ctx.agent_key = "agent-10002"
    ctx.agent_cfg = {"model": "gemini/gemini-3.8-flash", "skills": []}
    ctx.messages = [{"role": "user", "content": "hello from Paris"}]
    runner = ToolLoopRunner(PipelineDeps())

    # Edge: mapping active but pending_tool_call is None -> else branch stores None,
    # while messages are still remasked (proving the mapping path was active).
    ctx.turn_token_mapping = {"<LOCATION_0>": "Paris"}
    chk_id = runner.save_execution_checkpoint(ctx=ctx, pause_reason="hitl", pending_tool_call=None)
    saved = turn_checkpoint_store.get_checkpoint(chk_id)
    assert saved is not None
    assert saved.pending_tool_call is None
    assert saved.messages[0]["content"] == "hello from <LOCATION_0>"

    # Positive: no mapping -> dict pending tool call passes through unchanged.
    ctx.turn_token_mapping = {}
    pending = {"id": "c1", "name": "write_document", "args": {"content": "Paris"}}
    chk_id2 = runner.save_execution_checkpoint(ctx=ctx, pause_reason="hitl", pending_tool_call=pending)
    saved2 = turn_checkpoint_store.get_checkpoint(chk_id2)
    assert saved2 is not None
    assert saved2.pending_tool_call == pending

    turn_checkpoint_store.mark_abandoned(chk_id)
    turn_checkpoint_store.mark_abandoned(chk_id2)
    thread_state_manager.cleanup_thread(ch, ts)


def test_get_initial_agents_snapshot_missing_chain_configs_falls_back():
    """Edge: a workflow snapshot without sandwich_config/fixed_config keys must not crash
    (previously None.get AttributeError); the {} fallback yields the enabled agent sequence."""
    from config_store.agent_settings import settings_manager
    from core.config import AGENTS_CONFIG
    from orchestration.nomination import get_initial_agents
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_P307_NOM", "1700000305.0005"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.set_workflow_snapshot(ch, ts, {"mode": "fixed"})
    try:
        seq = get_initial_agents(ch, ts)
        agents = settings_manager.agents_config or AGENTS_CONFIG
        enabled = settings_manager.get_enabled_agents()
        assert seq == [k for k in agents if k in enabled]
    finally:
        thread_state_manager.clear_workflow_snapshot(ch, ts)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_validation_stage_coerces_missing_agent_key_to_empty_string():
    """Edge: with no remaining agents and no tags, parse yields a None agent key which the
    stage coerces to "" (str-typed contract); the turn still halts cleanly."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_P307_VAL", "1700000306.0006"
    thread_state_manager.cleanup_thread(ch, ts)
    # Explicitly empty remaining-agents key so parse_agent_and_prompt yields a None agent key
    # (no tags in the prompt, no remaining agents to pop).
    thread_state_manager.set_remaining_agents(ch, ts, [])
    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="hello there", user_id="U_BOT", is_bot_trigger=True)
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert ctx.agent_key == ""
        assert res is not None and res.get("halted") is True
        assert res.get("reason") == "no_agents_available"
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(ch, ts)


def test_get_initial_agents_snapshot_missing_mode_falls_back_to_settings():
    """Edge: a workflow snapshot missing the "mode" key must fall back to
    settings_manager.get_orchestration_mode() instead of passing None into
    SandwichOrchestrator (the nomination.py arg-type error). The settings mode is pinned
    to FIXED via the public manager API (in-memory, save=False) so a None mode is
    observably different: FIXED follows fixed_chain strictly, while a None mode degrades
    to the sandwich branch and returns every enabled agent."""
    from config_store.agent_settings import settings_manager
    from core.config import AGENTS_CONFIG
    from core.models import OrchestrationMode
    from orchestration.nomination import get_initial_agents
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_P307_MODE", "1700000308.0008"
    original_mode = settings_manager.get_orchestration_mode()
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        assert settings_manager.set_orchestration_mode(OrchestrationMode.FIXED, save=False)

        agents_map = settings_manager.agents_config or AGENTS_CONFIG
        enabled = settings_manager.get_enabled_agents()
        chain_agents = [k for k in agents_map if k in enabled]
        assert len(chain_agents) >= 2, "test environment must have at least two enabled agents"
        chain_agent = chain_agents[0]

        # Positive control: snapshot carries the mode explicitly; FIXED must follow the
        # snapshot's fixed_chain strictly.
        thread_state_manager.set_workflow_snapshot(
            ch, ts, {"mode": OrchestrationMode.FIXED.value, "fixed_config": {"chain": [chain_agent]}}
        )
        expected = get_initial_agents(ch, ts)
        assert expected == [chain_agent]

        # Edge 1 (literal empty snapshot): {} is falsy, so every read falls back to the
        # settings manager; the result must match a no-snapshot call exactly.
        thread_state_manager.set_workflow_snapshot(ch, ts, {})
        assert get_initial_agents(ch, ts) == get_initial_agents()

        # Edge 2 (truthy snapshot missing only "mode"): the guarded expression must fall
        # back to the settings mode (FIXED) and reproduce the control sequence; unguarded,
        # a None mode degraded to the sandwich branch and returned every enabled agent.
        thread_state_manager.set_workflow_snapshot(ch, ts, {"fixed_config": {"chain": [chain_agent]}})
        assert get_initial_agents(ch, ts) == expected
    finally:
        settings_manager.set_orchestration_mode(original_mode, save=False)
        thread_state_manager.clear_workflow_snapshot(ch, ts)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_post_record_error_skip_none_next_agent_keeps_nomination_none():
    """Negative + positive guards for the 503 error-skip nomination sites in handle_error.

    _select_error_skip_next_agent declares `str | None` (empty candidate pool -> None), so
    the format_nomination call sites must guard the result; format_nomination(None) would
    raise AttributeError on .strip(). Verifies: (a) the selector's None branch, (b) a
    first-503 skip with valid candidates still nominates cleanly through the guarded call
    site, and (c) a first-503 skip whose remaining-agents payload contains a null entry
    (corrupt persisted state) drives the selector's None return through the real call
    site: next_nomination must stay None — no nomination tag posted, turn completes
    cleanly instead of crashing with AttributeError."""
    from config_store.agent_settings import settings_manager
    from core.config import AGENTS_CONFIG
    from core.models import OrchestrationMode
    from orchestration.protocols import PipelineDeps
    from orchestration.stages.post_record import PostRecordStage
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext

    def noop_notes_updater(**_kwargs):
        return None

    def noop_usage_updater(**_kwargs):
        return None

    posted = []

    async def fake_slack_poster(channel_id, thread_ts, text, username, icon_url=None):
        posted.append({"text": text, "username": username})
        return {"ok": True, "ts": "1700000307.9999"}

    deps = PipelineDeps(
        slack_poster=fake_slack_poster,
        slack_post_pause_seconds=0,
        notes_updater=noop_notes_updater,
        usage_updater=noop_usage_updater,
    )
    stage = PostRecordStage(deps)

    agents_map = settings_manager.agents_config or AGENTS_CONFIG
    standby = {
        k
        for k in (settings_manager.get_challenger_agent(), settings_manager.get_arbitrator_agent())
        if k
    }
    agent_key = "agent-10002"
    others = [k for k in agents_map if k != agent_key and k not in standby]
    assert others, "test environment must provide a non-standby agent besides the errored one"
    other = others[0]

    ch, ts = "C_P307_PR", "1700000307.0007"
    ch2, ts2 = "C_P307_PR2", "1700000307.0008"
    thread_state_manager.cleanup_thread(ch, ts)
    thread_state_manager.cleanup_thread(ch2, ts2)
    try:
        # (a) Negative: the selector's empty-pool branch returns None — the exact union
        # member that previously reached format_nomination unguarded at the call sites.
        ctx_probe = TurnContext(channel_id=ch, thread_ts=ts, raw_text="probe")
        assert stage._select_error_skip_next_agent(ctx_probe, [], OrchestrationMode.FIXED) is None

        # (b) Positive control: a first 503 with another valid candidate routes through the
        # guarded _select_error_skip_next_agent call site and must nominate without raising.
        thread_state_manager.set_workflow_snapshot(ch, ts, {"mode": "fixed"})
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="analyze backend")
        ctx.agent_key = agent_key
        ctx.agent_cfg = {"username": "Innovator"}
        ctx.remaining = [agent_key, other]
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await stage.handle_error(ctx, RuntimeError("503 Service Unavailable (high demand)"))
        assert res["classified_error"] == "service_unavailable"
        assert res["retry_scheduled"] is True
        assert res["is_completed"] is False
        assert "Skipping for now" in res["final_text"]
        assert "/[" in res["final_text"]
        assert posted and posted[-1]["text"] == res["final_text"]

        # (c) Negative behavioral: a first 503 on a fresh thread whose remaining-agents
        # payload holds a null entry (corrupt persisted state). The null survives the
        # candidate filter, so _select_error_skip_next_agent resolves it to None through
        # the real call site; the guard must keep next_nomination None (pre-fix,
        # format_nomination(None) raised AttributeError here).
        thread_state_manager.set_workflow_snapshot(ch2, ts2, {"mode": "fixed"})
        ctx2 = TurnContext(channel_id=ch2, thread_ts=ts2, raw_text="retry please")
        ctx2.agent_key = agent_key
        ctx2.agent_cfg = {"username": "Innovator"}
        ctx2.remaining = [agent_key, None]
        ctx2.my_generation = thread_state_manager.get_generation(ch2, ts2)
        res2 = await stage.handle_error(ctx2, RuntimeError("503 Service Unavailable (high demand)"))
        assert res2["classified_error"] == "service_unavailable"
        assert res2["retry_scheduled"] is True
        assert res2["is_completed"] is True
        assert "Skipping for now" in res2["final_text"]
        assert "/[" not in res2["final_text"]
    finally:
        thread_state_manager.cleanup_thread(ch, ts)
        thread_state_manager.cleanup_thread(ch2, ts2)
