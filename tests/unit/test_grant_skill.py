import time
from unittest.mock import AsyncMock, patch

import pytest

from services.thread_skills_store import thread_skills_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from pipeline.directive_parser import directive_parser
from core.llm_utils import configure_llm_completion_fn
from core.registry import get_skill_registry
from conftest import make_mock_acompletion, noop_intent_extractor
from nlp.intent_extractor import configure_intent_extractor

skill_registry = get_skill_registry()


@pytest.fixture(autouse=True)
def stub_intent_extractor_for_grant_tests():
    configure_intent_extractor(noop_intent_extractor)
    configure_llm_completion_fn(make_mock_acompletion())


# ---------------------------------------------------------------------------
# 1. Directive Parser Tests for /grant_skill and /grant_for_all
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_grant_skill_basic():
    raw = "/grant_skill web_research SecurityArchitect"
    parsed = await directive_parser.parse(raw)
    act = next((a for a in parsed.actions if a.name == "grant_skill"), None)
    assert act is not None
    assert act.params.get("skill") == "web_research"
    assert act.params.get("agents") == ["SecurityArchitect"]


@pytest.mark.anyio
async def test_directive_parser_grant_skill_bracketed():
    raw = "/grant_skill [web_research] [SecurityArchitect]"
    parsed = await directive_parser.parse(raw)
    act = next((a for a in parsed.actions if a.name == "grant_skill"), None)
    assert act is not None
    assert act.params.get("skill") == "web_research"
    assert act.params.get("agents") == ["SecurityArchitect"]


@pytest.mark.anyio
async def test_directive_parser_grant_skill_multiple_agents():
    raw = "/grant_skill [web_research] [SecurityArchitect] [Visionary]"
    parsed = await directive_parser.parse(raw)
    act = next((a for a in parsed.actions if a.name == "grant_skill"), None)
    assert act is not None
    assert act.params.get("skill") == "web_research"
    assert "SecurityArchitect" in act.params.get("agents", [])
    assert "Visionary" in act.params.get("agents", [])


@pytest.mark.anyio
async def test_directive_parser_grant_skill_alias():
    raw = "/grant-skill web_research SecurityArchitect"
    parsed = await directive_parser.parse(raw)
    act = next((a for a in parsed.actions if a.name == "grant_skill"), None)
    assert act is not None
    assert act.params.get("skill") == "web_research"
    assert act.params.get("agents") == ["SecurityArchitect"]


@pytest.mark.anyio
async def test_directive_parser_grant_skill_trailing_text_ignored():
    raw = "/grant_skill web_research SecurityArchitect and please tell me about python"
    parsed = await directive_parser.parse(raw)
    act = next((a for a in parsed.actions if a.name == "grant_skill"), None)
    assert act is not None
    assert act.params.get("skill") == "web_research"
    assert act.params.get("agents") == ["SecurityArchitect"]


# ---------------------------------------------------------------------------
# 2. Exclusivity Tests: /grant_for_all and /grant_skill Unconditionally Halt
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def configure_admin_env():
    from core.config import set_admin_slack_user_ids_override
    set_admin_slack_user_ids_override("U_ADMIN")
    yield
    set_admin_slack_user_ids_override(None)


@pytest.mark.anyio
async def test_grant_skill_for_all_standalone_halts():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.1"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    # Pure directive without prompt halts cleanly
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/grant_skill_for_all web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is not None
    assert res.get("ok") is True
    assert res.get("halted") is True
    assert res.get("action") == "grant_skill_for_all"
    post_mock.assert_awaited_once()
    assert "Thread-Global Skills Granted" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_for_all_with_prompt_continues():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.15"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    # Combined directive with substantive prompt must not halt
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/grant_skill_for_all web_research Now discuss everything",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is None
    post_mock.assert_awaited_once()
    assert "Thread-Global Skills Granted" in post_mock.call_args.kwargs["text"]
    assert "web_research" in thread_skills_manager.get_active_skills(channel_id, thread_ts)
    assert ctx.raw_text_cleaned == "Now discuss everything"


@pytest.mark.anyio
async def test_grant_skill_for_all_halts_on_bot_mention():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.2"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="<@U0812345> /grant_skill_for_all web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is not None
    assert res.get("ok") is True
    assert res.get("halted") is True
    assert res.get("action") == "grant_skill_for_all"


@pytest.mark.anyio
async def test_grant_skill_standalone_halts():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.3"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    # Pure directive without prompt halts cleanly
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/grant_skill web_research SecurityArchitect",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is not None
    assert res.get("ok") is True
    assert res.get("halted") is True
    assert res.get("action") == "grant_skill"
    post_mock.assert_awaited_once()
    assert "Agent Skill Granted" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_with_prompt_continues():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.35"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    # Combined directive with prompt must not halt
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/grant_skill web_research SecurityArchitect And continue debate",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is None
    post_mock.assert_awaited_once()
    assert "Agent Skill Granted" in post_mock.call_args.kwargs["text"]
    assert "web_research" in thread_skills_manager.get_active_agent_skills(channel_id, thread_ts, "agent-10008")
    assert ctx.raw_text_cleaned == "And continue debate"


@pytest.mark.anyio
async def test_revoke_skill_for_all_standalone_halts():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.36"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    thread_skills_manager.grant_skills(channel_id, thread_ts, ["web_research"])
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/revoke_skill_for_all web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is not None
    assert res.get("ok") is True
    assert res.get("halted") is True
    assert res.get("action") == "revoke_skill_for_all"
    post_mock.assert_awaited_once()
    assert "Revoked" in post_mock.call_args.kwargs["text"]
    assert "web_research" not in thread_skills_manager.get_active_skills(channel_id, thread_ts)


@pytest.mark.anyio
async def test_revoke_skill_for_all_with_prompt_continues():
    pipeline = TurnPipeline()
    channel_id = "C_TEST"
    thread_ts = "1726000000.37"

    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    thread_skills_manager.grant_skills(channel_id, thread_ts, ["web_research"])
    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text="/revoke_skill_for_all web_research Now discuss from memory",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res is None
    post_mock.assert_awaited_once()
    assert "Revoked" in post_mock.call_args.kwargs["text"]
    assert "web_research" not in thread_skills_manager.get_active_skills(channel_id, thread_ts)
    assert ctx.raw_text_cleaned == "Now discuss from memory"


# ---------------------------------------------------------------------------
# 3. Validation Error Handling for /grant_skill
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_grant_skill_missing_params():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.4",
        user_id="U_ADMIN",
        raw_text="/grant_skill",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res.get("halted") is True
    assert res.get("action") == "grant_skill"
    assert "Missing Parameters" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_missing_agent():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.5",
        user_id="U_ADMIN",
        raw_text="/grant_skill web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res.get("halted") is True
    assert res.get("action") == "grant_skill"
    assert "Missing Agent" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_unknown_skill():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.6",
        user_id="U_ADMIN",
        raw_text="/grant_skill nonexistent_skill SecurityArchitect",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res.get("halted") is True
    assert "Unknown or non-agent skill" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_unknown_agent():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.7",
        user_id="U_ADMIN",
        raw_text="/grant_skill web_research FakeAgentName",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    assert res.get("halted") is True
    assert "Unknown agent(s)" in post_mock.call_args.kwargs["text"]


@pytest.mark.anyio
async def test_grant_skill_for_all_non_admin_denied():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.100",
        user_id="U_REGULAR",
        raw_text="/grant_skill_for_all web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is not None
        assert res.get("ok") is False
        assert res.get("halted") is True
        assert res.get("reason") == "unauthorized"
        post_mock.assert_awaited_once()
        assert "Permission Denied" in post_mock.call_args.kwargs["text"]

        audit_calls = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"]
        assert len(audit_calls) >= 1
        assert audit_calls[0].kwargs["action"] == "grant_skill_for_all"
        assert audit_calls[0].kwargs["severity"] == "CRITICAL"


@pytest.mark.anyio
async def test_grant_skill_non_admin_denied():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.101",
        user_id="U_REGULAR",
        raw_text="/grant_skill web_research SecurityArchitect",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is not None
        assert res.get("ok") is False
        assert res.get("halted") is True
        assert res.get("reason") == "unauthorized"
        post_mock.assert_awaited_once()
        assert "Permission Denied" in post_mock.call_args.kwargs["text"]
        audit_calls = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"]
        assert len(audit_calls) >= 1


@pytest.mark.anyio
async def test_revoke_skill_for_all_non_admin_denied():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.102",
        user_id="U_REGULAR",
        raw_text="/revoke_skill_for_all web_research",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions

    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is not None
        assert res.get("ok") is False
        assert res.get("halted") is True
        assert res.get("reason") == "unauthorized"
        post_mock.assert_awaited_once()
        assert "Permission Denied" in post_mock.call_args.kwargs["text"]
        audit_calls = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"]
        assert len(audit_calls) >= 1


@pytest.mark.anyio
async def test_revoke_constraint_non_admin_denied():
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    ctx = TurnContext(
        channel_id="C_TEST",
        thread_ts="1726000000.103",
        user_id="U_REGULAR",
        raw_text="/revoke_constraint max_words",
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.revoke_target = directives.revoke_target

    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is not None
        assert res.get("ok") is False
        assert res.get("halted") is True
        assert res.get("reason") == "unauthorized"
        post_mock.assert_awaited_once()
        assert "Permission Denied" in post_mock.call_args.kwargs["text"]
        audit_calls = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"]
        assert len(audit_calls) >= 1


@pytest.mark.anyio
async def test_custom_skill_requires_admin_blocked_for_non_admin():
    from skills.registry import SkillDefinition
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock

    custom_admin_skill = SkillDefinition(
        name="custom_admin_op",
        display_name="Custom Admin Op",
        description="Dangerous admin operation",
        scope="orchestrator",
        requires_admin=True,
        triggers={"slash": ["/custom_admin_op"]},
    )
    skill_registry.register_skill_definition_for_tests(custom_admin_skill)
    try:
        ctx = TurnContext(
            channel_id="C_TEST",
            thread_ts="1726000000.999",
            user_id="U_REGULAR",
            raw_text="/custom_admin_op",
        )

        with (
            patch("services.audit_logger.log_audit_event") as mock_audit,
            patch("orchestration.stages.validation.fetch_thread_files", AsyncMock(return_value=[])),
        ):
            res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
            assert res is not None
            assert res.get("ok") is False
            assert res.get("halted") is True
            assert res.get("reason") == "unauthorized"
            post_mock.assert_awaited_once()
            assert "Permission Denied" in post_mock.call_args.kwargs["text"]
            assert any(
                c.kwargs.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"
                and c.kwargs.get("action") == "custom_admin_op"
                for c in mock_audit.call_args_list
            )
    finally:
        skill_registry.remove_skill_definition_for_tests("custom_admin_op")


# ---------------------------------------------------------------------------
# 4. ThreadSkillsManager Per-Agent Tests
# ---------------------------------------------------------------------------


def test_thread_skills_manager_agent_grants():
    mgr = thread_skills_manager
    channel_id = "C_TEST"
    thread_ts = "1726000000.8"

    res, exp_ts = mgr.grant_agent_skills(channel_id, thread_ts, "web_research", ["agent-10008"])
    assert "agent-10008" in res
    assert res["agent-10008"] == ["web_research"]
    assert exp_ts > time.time()

    # SecurityArchitect has skill
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10008") == ["web_research"]
    # Visionary does not
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10001") == []

    # Check all active
    all_active = mgr.get_all_active_agent_skills(channel_id, thread_ts)
    assert all_active.get("agent-10008") == ["web_research"]
    assert "agent-10001" not in all_active


def test_thread_skills_manager_agent_expiry():
    from core.database import get_db_transaction

    mgr = thread_skills_manager
    channel_id = "C_TEST"
    thread_ts = "1726000000.9"

    mgr.grant_agent_skills(channel_id, thread_ts, "web_research", ["agent-10008"])

    # Simulate expiry by backdating SQLite record
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE thread_skills SET expires_at = ? WHERE channel_id = ? AND thread_ts = ?",
            (time.time() - 3600.0, channel_id, thread_ts),
        )

    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10008") == []
    assert mgr.get_expired_agent_skills(channel_id, thread_ts, "agent-10008") == ["web_research"]


def test_thread_skills_manager_agent_revocation():
    mgr = thread_skills_manager
    channel_id = "C_TEST"
    thread_ts = "1726000000.10"

    mgr.grant_agent_skills(channel_id, thread_ts, "web_research", ["agent-10008", "agent-10001"])
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10008") == ["web_research"]
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10001") == ["web_research"]

    # Revoke only SecurityArchitect
    mgr.revoke_skills(channel_id, thread_ts, ["web_research"], agent_key="agent-10008")
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10008") == []
    # Visionary still has it
    assert mgr.get_active_agent_skills(channel_id, thread_ts, "agent-10001") == ["web_research"]


# ---------------------------------------------------------------------------
# 5. Loader Authorizations with Agent Thread Grants
# ---------------------------------------------------------------------------


def test_loader_authorizations_with_agent_grant():
    channel_id = "C_TEST"
    thread_ts = "1726000000.11"

    thread_skills_manager.grant_agent_skills(channel_id, thread_ts, "web_research", ["agent-10008"])

    auth_map = skill_registry.get_skill_agent_mapping(channel_id, thread_ts)
    wr_agents = auth_map.get("web_research", {}).get("authorized_agents", [])
    assert any("agent-10008" in a for a in wr_agents)


# ---------------------------------------------------------------------------
# DA1-18 (DEEP-318) required tests: ADMIN_DIRECTIVE_EXECUTED / THREAD_SKILL_*
# admin-actor attribution for grant/revoke/off directives, and fail-fast on DB error.
# ---------------------------------------------------------------------------


def _actor_id(actor) -> str | None:
    return actor.get("id") if isinstance(actor, dict) else getattr(actor, "id", None)


def _actor_type(actor) -> str | None:
    return actor.get("type") if isinstance(actor, dict) else getattr(actor, "type", None)


async def _run_directive(raw_text: str, thread_ts: str):
    pipeline = TurnPipeline()
    post_mock = AsyncMock()
    pipeline.post_system_message_fn = post_mock
    ctx = TurnContext(
        channel_id="C_DA18",
        thread_ts=thread_ts,
        user_id="U_ADMIN",
        raw_text=raw_text,
    )
    directives = await directive_parser.parse(ctx.input.raw_text)
    ctx.actions = directives.actions
    ctx.raw_text_cleaned = directives.cleaned_prompt
    res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
    return res, post_mock


@pytest.mark.anyio
async def test_da1_18_grant_skill_for_all_emits_admin_and_skill_audits_with_actor():
    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res, post_mock = await _run_directive("/grant_skill_for_all web_research", "1726000100.1")
    assert res is not None and res.get("halted") is True
    assert any("Thread-Global Skills Granted" in c.kwargs.get("text", "") for c in post_mock.await_args_list)

    admin = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED"]
    assert any(
        c.kwargs.get("action") == "grant_skill_for_all"
        and c.kwargs.get("status") == "SUCCESS"
        and _actor_id(c.kwargs.get("actor")) == "U_ADMIN"
        for c in admin
    )
    granted = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "THREAD_SKILL_GRANTED"]
    assert any(_actor_id(c.kwargs.get("actor")) == "U_ADMIN" for c in granted)


@pytest.mark.anyio
async def test_da1_18_grant_skill_emits_admin_audit_with_actor():
    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res, _post = await _run_directive("/grant_skill web_research SecurityArchitect", "1726000100.2")
    assert res is not None and res.get("halted") is True
    admin = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED"]
    assert any(
        c.kwargs.get("action") == "grant_skill"
        and c.kwargs.get("status") == "SUCCESS"
        and _actor_id(c.kwargs.get("actor")) == "U_ADMIN"
        for c in admin
    )
    granted = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "THREAD_SKILL_GRANTED"]
    assert any(_actor_id(c.kwargs.get("actor")) == "U_ADMIN" for c in granted)


@pytest.mark.anyio
async def test_da1_18_revoke_skill_for_all_emits_admin_and_revoked_audits_with_actor():
    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res, _post = await _run_directive("/revoke_skill_for_all web_research", "1726000100.3")
    assert res is not None and res.get("halted") is True
    admin = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED"]
    assert any(
        c.kwargs.get("action") == "revoke_skill_for_all"
        and c.kwargs.get("status") == "SUCCESS"
        and _actor_id(c.kwargs.get("actor")) == "U_ADMIN"
        for c in admin
    )
    revoked = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "THREAD_SKILL_REVOKED"]
    assert any(_actor_id(c.kwargs.get("actor")) == "U_ADMIN" for c in revoked)


@pytest.mark.anyio
async def test_da1_18_max_words_off_emits_admin_directive_off_audit():
    with patch("services.audit_logger.log_audit_event") as mock_audit:
        res, _post = await _run_directive("/max_words off", "1726000100.4")
    assert res is not None and res.get("halted") is True
    admin = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED"]
    assert any(
        c.kwargs.get("action") == "max_words_off"
        and c.kwargs.get("status") == "SUCCESS"
        and _actor_id(c.kwargs.get("actor")) == "U_ADMIN"
        and c.kwargs.get("details", {}).get("constraint") == "max_words"
        for c in admin
    )


@pytest.mark.anyio
async def test_da1_18_grant_skill_for_all_db_failure_fails_fast_no_false_success():
    """Negative: SQLite failure in grant_skills -> FAILED audits, exception contained, no 'Skills Granted'."""
    import sqlite3
    from contextlib import contextmanager

    @contextmanager
    def _fail_txn(*_a, **_k):
        raise sqlite3.OperationalError("disk I/O error")
        yield

    with patch("services.thread_skills_store.get_db_transaction", _fail_txn), patch(
        "services.audit_logger.log_audit_event"
    ) as mock_audit:
        res, post_mock = await _run_directive("/grant_skill_for_all web_research", "1726000100.5")

    assert res is not None and res.get("ok") is False and res.get("halted") is True
    posted = [c.kwargs.get("text", "") for c in post_mock.await_args_list]
    assert not any("Thread-Global Skills Granted" in t for t in posted)
    assert any("Failed to grant" in t for t in posted)

    granted = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "THREAD_SKILL_GRANTED"]
    assert any(
        c.kwargs.get("status") == "FAILED" and c.kwargs.get("severity") == "ERROR"
        and _actor_id(c.kwargs.get("actor")) == "U_ADMIN"
        for c in granted
    )
    admin = [c for c in mock_audit.call_args_list if c.kwargs.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED"]
    assert any(
        c.kwargs.get("action") == "grant_skill_for_all" and c.kwargs.get("status") == "FAILURE" for c in admin
    )
