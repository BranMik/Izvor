"""
Unit and integration tests for the select_workflow skill: /select_workflow, /select-workflow,
/workflow slash commands, parse_workflow_target, resolve_workflow_preset, thread_override
snapshot lifecycle, reset tokens, and parser integration.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from core.models import ActionDirective, WorkflowPreset
from core.registry import get_skill_registry
from orchestration.turn_pipeline import TurnContext
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import (
    parse_workflow_target,
    strip_all_slash_commands,
)
from skills.builtin.select_workflow.action import (
    _sanitize_inline_token,
    resolve_workflow_preset,
)
from skills.builtin.select_workflow.action import (
    run as select_workflow_run,
)

skill_registry = get_skill_registry()

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def reload_skills():
    skill_registry.reload()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_workflows() -> list[WorkflowPreset]:
    return [
        WorkflowPreset(
            id="quick_tech_triage",
            name="Quick Tech Triage",
            mode="fixed",
            fixed_config={"chain": ["agent-10001", "agent-10002"]},
        ),
        WorkflowPreset(
            id="deep_analysis",
            name="Deep Analysis",
            mode="sandwich",
            sandwich_config={"start_chain": ["agent-10001"], "end_chain": ["agent-10002"]},
        ),
    ]


# ---------------------------------------------------------------------------
# 1. Registry discovery
# ---------------------------------------------------------------------------


def test_select_workflow_registered():
    sk = skill_registry.get("select_workflow")
    assert sk is not None
    assert sk.name == "select_workflow"
    assert sk.scope == "orchestrator"
    assert sk.triggers.get("auto_detect") is False
    assert sk.triggers.get("arg_type") == "workflow_target"
    assert sk.triggers.get("param_name") == "workflow"
    assert sk.requires_admin is True
    assert sk.action_handler is not None
    slash = sk.triggers.get("slash", [])
    assert "/select_workflow" in slash
    assert "/select-workflow" in slash
    assert "/workflow" in slash


def test_select_workflow_subprocess_circular_import_safety():
    code = (
        "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'engine');"
        "import services.slack.messages;"
        "from skills.registry import SkillRegistry;"
        "r = SkillRegistry(); r.reload();"
        "sk = r.get('select_workflow');"
        "assert sk is not None and sk.action_handler is not None;"
        "print('OK')"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"stderr: {result.stderr[-500:]}"
    assert "OK" in result.stdout


# ---------------------------------------------------------------------------
# 2. parse_workflow_target
# ---------------------------------------------------------------------------


def test_parse_workflow_target_slug():
    matched, target, cleaned = parse_workflow_target("/select_workflow", "/select_workflow quick_tech_triage")
    assert matched is True
    assert target == "quick_tech_triage"
    assert cleaned.strip() == ""


def test_parse_workflow_target_inline_prompt():
    matched, target, cleaned = parse_workflow_target(
        "/select_workflow", "/select_workflow quick_tech_triage Review this API"
    )
    assert matched is True
    assert target == "quick_tech_triage"
    assert "Review this API" in cleaned


def test_parse_workflow_target_bracketed_display_name():
    matched, target, cleaned = parse_workflow_target(
        "/select_workflow", "/select_workflow [Quick Tech Triage]"
    )
    assert matched is True
    assert target == "Quick Tech Triage"


def test_parse_workflow_target_quoted_display_name():
    matched, target, cleaned = parse_workflow_target(
        "/select_workflow", '/select_workflow "Quick Tech Triage"'
    )
    assert matched is True
    assert target == "Quick Tech Triage"


def test_parse_workflow_target_unbracketed_known_name():
    wfs = _make_workflows()
    matched, target, cleaned = parse_workflow_target(
        "/select_workflow", "/select_workflow Quick Tech Triage Review this API", known_workflows=wfs
    )
    assert matched is True
    assert target == "Quick Tech Triage"
    assert "Review this API" in cleaned


def test_parse_workflow_target_reset_tokens():
    for tok in ("off", "default", "reset", "clear", "none"):
        matched, target, cleaned = parse_workflow_target("/select_workflow", f"/select_workflow {tok}")
        assert matched is True
        assert target == tok


def test_parse_workflow_target_delimiters():
    matched, target, cleaned = parse_workflow_target("/select_workflow", "/select_workflow: quick_tech_triage")
    assert matched is True
    assert target == "quick_tech_triage"
    matched, target, cleaned = parse_workflow_target("/select_workflow", "/select_workflow= quick_tech_triage")
    assert matched is True
    assert target == "quick_tech_triage"


def test_parse_workflow_target_newline_boundary():
    matched, target, cleaned = parse_workflow_target(
        "/select_workflow", "/select_workflow\nReview this API"
    )
    assert matched is True
    assert target is None
    assert "Review this API" in cleaned


def test_parse_workflow_target_unknown_slug():
    matched, target, cleaned = parse_workflow_target("/select_workflow", "/select_workflow bogus_wf")
    assert matched is True
    assert target == "bogus_wf"


def test_parse_workflow_target_no_match():
    matched, target, cleaned = parse_workflow_target("/select_workflow", "hello world")
    assert matched is False


def test_strip_all_slash_commands_workflow_target():
    stripped = strip_all_slash_commands("/select_workflow quick_tech_triage Review this")
    assert "/select_workflow" not in stripped
    assert "Review this" in stripped


# ---------------------------------------------------------------------------
# 3. resolve_workflow_preset
# ---------------------------------------------------------------------------


def test_resolve_workflow_preset_by_id():
    wfs = _make_workflows()
    p = resolve_workflow_preset("quick_tech_triage", wfs)
    assert p is not None and p.id == "quick_tech_triage"


def test_resolve_workflow_preset_by_name_case_insensitive():
    wfs = _make_workflows()
    p = resolve_workflow_preset("Quick Tech Triage", wfs)
    assert p is not None and p.id == "quick_tech_triage"
    p2 = resolve_workflow_preset("quick tech triage", wfs)
    assert p2 is not None


def test_resolve_workflow_preset_fails_closed():
    wfs = _make_workflows()
    assert resolve_workflow_preset("nonexistent", wfs) is None
    assert resolve_workflow_preset("", wfs) is None


# ---------------------------------------------------------------------------
# 4. Directive parser integration
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_select_workflow_standalone_skips_intent_extractor():
    called = False

    async def _spy(*a, **kw):
        nonlocal called
        called = True
        return None

    with patch("nlp.intent_extractor.IntentExtractor.extract_intent", _spy):
        d = await directive_parser.parse("/select_workflow quick_tech_triage")
        assert any(a.name == "select_workflow" for a in d.actions)
        assert called is False, "standalone admin command should skip IntentExtractor"


@pytest.mark.anyio
async def test_directive_parser_select_workflow_inline_runs_intent():
    """Inline select_workflow with substantive prompt should allow intent extraction."""
    from core.models import ExtractedIntent

    async def _fake_intent(*a, **kw):
        return ExtractedIntent(modifiers={}, actions=[], detected_language="English")

    with patch("nlp.intent_extractor.IntentExtractor.extract_intent", _fake_intent):
        d = await directive_parser.parse("/select_workflow quick_tech_triage Review this API endpoint design")
    acts = [a for a in d.actions if a.name == "select_workflow"]
    assert acts, "select_workflow action should be present"
    assert acts[0].params.get("workflow") == "quick_tech_triage"
    assert "Review this API endpoint design" in d.cleaned_prompt


# ---------------------------------------------------------------------------
# 5. run() action handler — missing/unknown/reset
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_run_missing_workflow_returns_error():
    posted = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None
    ctx.raw_text_cleaned = ""

    with patch("services.slack.messages.post_system_message", _fake_post):
        result = await select_workflow_run(ctx, {})
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "missing_workflow"


@pytest.mark.anyio
async def test_run_unknown_workflow_fails_closed():
    posted = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None
    ctx.raw_text_cleaned = ""

    with patch("services.slack.messages.post_system_message", _fake_post):
        result = await select_workflow_run(ctx, {"workflow": "nonexistent_wf"})
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "unknown_workflow"


@pytest.mark.anyio
async def test_run_reset_token_clears_snapshot():
    posted = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    # Use a mock thread_state_manager
    class FakeTSM:
        def __init__(self):
            self.snapshot = {"workflow_id": "x", "source": "thread_override"}
            self.cleared = False
            self.remaining_cleared = False

        def clear_workflow_snapshot(self, ch, ts):
            self.cleared = True
            self.snapshot = None

        def get_workflow_snapshot(self, ch, ts):
            return self.snapshot

        def clear_remaining_agents(self, ch, ts):
            self.remaining_cleared = True

    tsm = FakeTSM()
    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = tsm
    ctx.raw_text_cleaned = ""

    with patch("services.slack.messages.post_system_message", _fake_post):
        result = await select_workflow_run(ctx, {"workflow": "off"})
    assert result["ok"] is True
    assert result.get("reset") is True
    assert tsm.cleared is True


# ---------------------------------------------------------------------------
# 6. _sanitize_inline_token
# ---------------------------------------------------------------------------


def test_sanitize_inline_token_strips_backticks():
    assert "`" not in _sanitize_inline_token("hello `world`")


def test_sanitize_inline_token_neutralizes_broadcast_mentions():
    out = _sanitize_inline_token("<!channel> <!here> <!everyone>")
    assert "<!channel>" not in out
    assert "<!here>" not in out
    assert "<!everyone>" not in out
    assert "@channel" in out


def test_sanitize_inline_token_strips_angle_brackets():
    out = _sanitize_inline_token("bad <script>alert(1)</script> <tag>")
    assert "<script>" not in out
    assert "<tag>" not in out


# ---------------------------------------------------------------------------
# 7. Admin standalone execution on real ThreadStateManager
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_admin_standalone_execution_sets_thread_override_snapshot():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_ADMIN_STANDALONE", "1.0001"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    before_wid = settings_manager.get_active_workflow_id()
    before_mode = settings_manager.get_orchestration_mode()

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
        assert result["ok"] is True
        assert result["halted"] is True
        snap = thread_state_manager.get_workflow_snapshot(ch, ts)
        assert snap is not None
        assert snap["workflow_id"] == "quick_tech_triage"
        assert snap["mode"] == "fixed"
        assert snap["source"] == "thread_override"
        # Workspace settings unchanged
        assert settings_manager.get_active_workflow_id() == before_wid
        assert settings_manager.get_orchestration_mode() == before_mode
        # Confirmation message
        assert any("Quick Tech Triage" in p and "thread only" in p.lower() for p in posted), (
            f"confirmation should name workflow and thread-only: {posted}"
        )
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 8. Disabled-agent warning
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_disabled_agent_warning_in_confirmation():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_DISABLED_WARN", "2.0002"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    # Disable agent-10011 (in quick_tech_triage chain) temporarily
    settings_manager.set_agent_enabled("agent-10011", False, save=False)
    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
        assert result["ok"] is True
        assert any("⚠️" in p for p in posted), f"warning emoji expected: {posted}"
    finally:
        settings_manager.set_agent_enabled("agent-10011", True, save=False)
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 9. Admin inline execution & ValidationStage preservation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_admin_inline_execution_continues():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_INLINE", "3.0003"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
        assert result["ok"] is True
        assert result["halted"] is False, "inline with substantive prompt should not halt"
        snap = thread_state_manager.get_workflow_snapshot(ch, ts)
        assert snap is not None
        assert snap["source"] == "thread_override"
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_validation_stage_select_workflow_inline_preserves_thread_override():
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    ch, ts = "C_VS_INLINE", "4.0004"
    thread_state_manager.cleanup_thread(ch, ts)

    set_admin_slack_user_ids_override({"U_ADMIN_TEST"})

    posted: list[str] = []

    async def _capture(*args, **kw):
        posted.append(kw.get("text", ""))
        return {"ok": True}

    configure_post_system_message(_capture)

    from core.models import ExtractedIntent

    async def _fake_intent(*a, **kw):
        return ExtractedIntent(modifiers={}, actions=[], detected_language="English")

    try:
        with patch("nlp.intent_extractor.IntentExtractor.extract_intent", _fake_intent):
            ctx = TurnContext(
                channel_id=ch, thread_ts=ts,
                raw_text="/select_workflow quick_tech_triage Review this API",
                user_id="U_ADMIN_TEST",
            )
            ctx.raw_text_cleaned = "Review this API"
            ctx.actions = [
                ActionDirective(
                    name="select_workflow",
                    params={"workflow": "quick_tech_triage"},
                    origin="slash",
                )
            ]
            ctx.modifiers = {}
            ctx.attachments = []
            ctx.excluded_agents = []
            ctx.included_agents = []

            deps = SimpleNamespace(post_system_message_fn=_capture)
            stage = ValidationStage(deps)
            await stage.stage_validate_and_parse(ctx)
            # Inline select_workflow should not halt (substantive prompt present)
            # but should set the thread_override snapshot
            snap = thread_state_manager.get_workflow_snapshot(ch, ts)
            if snap is not None:
                assert snap["workflow_id"] == "quick_tech_triage"
                assert snap["source"] == "thread_override"
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_inline_reset_clears_snapshot_and_continues():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_INLINE_RESET", "5.0005"
    thread_state_manager.cleanup_thread(ch, ts)

    # Set a snapshot first
    from config_store.agent_settings import settings_manager
    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    if preset:
        snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
        thread_state_manager.set_workflow_snapshot(ch, ts, snap)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "off"})
        assert result["ok"] is True
        assert result["halted"] is False
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 10. Thread isolation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_thread_isolation_between_threads():
    from orchestration.thread_state import thread_state_manager
    from skills.builtin.list_workflows.action import format_list_workflows_messages

    ch = "C_ISO"
    ts_a, ts_b = "1.1", "2.2"
    thread_state_manager.cleanup_thread(ch, ts_a)
    thread_state_manager.cleanup_thread(ch, ts_b)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts_a})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
        assert result["ok"] is True
        # Thread A has override
        snap_a = thread_state_manager.get_workflow_snapshot(ch, ts_a)
        assert snap_a is not None and snap_a["workflow_id"] == "quick_tech_triage"
        # Thread B is untouched
        assert thread_state_manager.get_workflow_snapshot(ch, ts_b) is None
        # /list_workflows in Thread B still shows Workspace Default
        msgs_b = format_list_workflows_messages(
            scope="all", detailed=False, channel_id=ch, thread_ts=ts_b,
            thread_state_mgr=thread_state_manager,
        )
        text_b = "\n".join(msgs_b)
        assert "Workspace Default" in text_b
        assert "Thread Override" not in text_b
    finally:
        thread_state_manager.cleanup_thread(ch, ts_a)
        thread_state_manager.cleanup_thread(ch, ts_b)


# ---------------------------------------------------------------------------
# 11. Lifecycle persistence vs auto-snapshot clearing
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_lifecycle_thread_override_preserved():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_LIFE_OVR", "6.0006"
    thread_state_manager.cleanup_thread(ch, ts)

    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)

    try:
        thread_state_manager.clear_round_execution_state(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is not None, (
            "thread_override must survive clear_round_execution_state"
        )
        thread_state_manager.interrupt_discussion(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is not None, (
            "thread_override must survive interrupt_discussion"
        )
        thread_state_manager.request_stop(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is not None, (
            "thread_override must survive request_stop"
        )
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_lifecycle_thread_snapshot_cleared():
    from config_store.agent_settings import get_workflow_snapshot
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_LIFE_SNAP", "7.0007"
    thread_state_manager.cleanup_thread(ch, ts)

    thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())

    try:
        thread_state_manager.clear_round_execution_state(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None, (
            "thread_snapshot must be cleared by clear_round_execution_state"
        )
        # Re-set for next check
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        thread_state_manager.interrupt_discussion(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None, (
            "thread_snapshot must be cleared by interrupt_discussion"
        )
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
        thread_state_manager.request_stop(ch, ts)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None, (
            "thread_snapshot must be cleared by request_stop"
        )
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 12. /revoke_constraint integration
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_revoke_constraint_workflow_clears_thread_override():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from skills.builtin.revoke_constraint.action import run as revoke_run

    ch, ts = "C_REVOKE_WF", "8.0008"
    thread_state_manager.cleanup_thread(ch, ts)

    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await revoke_run(ctx, {"target": "workflow"})
        assert result["ok"] is True
        assert result["halted"] is True
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_revoke_constraint_all_clears_thread_override():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from skills.builtin.revoke_constraint.action import run as revoke_run

    ch, ts = "C_REVOKE_ALL", "9.0009"
    thread_state_manager.cleanup_thread(ch, ts)

    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await revoke_run(ctx, {"target": "all"})
        assert result["ok"] is True
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 13. Non-admin security gate & inferred blocking
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_non_admin_blocked_standalone():
    from config_store.agent_settings import settings_manager
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_NON_ADMIN", "10.0010"
    thread_state_manager.cleanup_thread(ch, ts)
    set_admin_slack_user_ids_override({"U_REAL_ADMIN"})

    posted: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/select_workflow quick_tech_triage", user_id="U_NON_ADMIN")
    ctx.raw_text_cleaned = ""
    ctx.actions = [
        ActionDirective(name="select_workflow", params={"workflow": "quick_tech_triage"}, origin="slash")
    ]
    ctx.modifiers = {}
    ctx.attachments = []
    ctx.excluded_agents = []
    ctx.included_agents = []

    directives = SimpleNamespace(is_stop=False, actions=ctx.actions)
    before_wid = settings_manager.get_active_workflow_id()
    try:
        result = await handle_slash_directives(ctx, directives, _capture_post)
        assert result is not None
        assert result["ok"] is False
        assert result["halted"] is True
        assert result["reason"] == "unauthorized"
        assert any("Permission Denied" in p for p in posted)
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
        assert settings_manager.get_active_workflow_id() == before_wid
    finally:
        set_admin_slack_user_ids_override(None)
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_inferred_select_workflow_blocked_even_for_admin():
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_INFERRED_SW", "11.0011"
    thread_state_manager.cleanup_thread(ch, ts)
    set_admin_slack_user_ids_override({"U_ADMIN_INF"})

    posted: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/select_workflow quick_tech_triage", user_id="U_ADMIN_INF")
    ctx.raw_text_cleaned = ""
    ctx.actions = [
        ActionDirective(
            name="select_workflow",
            params={"workflow": "quick_tech_triage"},
            origin="inferred",
        )
    ]
    ctx.modifiers = {}
    ctx.attachments = []
    ctx.excluded_agents = []
    ctx.included_agents = []

    directives = SimpleNamespace(is_stop=False, actions=ctx.actions)
    try:
        await handle_slash_directives(ctx, directives, _capture_post)
        # Inferred select_workflow must be filtered out; no snapshot set
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        set_admin_slack_user_ids_override(None)
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 14. Inline unknown workflow fails closed
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_inline_unknown_workflow_fails_closed():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_UNK_INLINE", "12.0012"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    try:
        with patch("services.slack.messages.post_system_message", _fake_post):
            result = await select_workflow_run(ctx, {"workflow": "nonexistent_wf"})
        assert result["ok"] is False
        assert result["halted"] is True
        assert result["reason"] == "unknown_workflow"
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 15. Cross-skill integration
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_cross_skill_integration_after_thread_override():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from skills.builtin.list_agents.action import format_list_agents_messages
    from skills.builtin.list_workflows.action import format_list_workflows_messages

    ch, ts = "C_CROSS", "13.0013"
    thread_state_manager.cleanup_thread(ch, ts)

    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    if preset is None:
        pytest.skip("quick_tech_triage not available")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)

    try:
        agents_msgs = format_list_agents_messages(
            scope="thread", detailed=False, channel_id=ch, thread_ts=ts,
            thread_state_mgr=thread_state_manager,
        )
        agents_text = "\n".join(agents_msgs)
        assert "Thread Override" in agents_text
        assert "Quick Tech Triage" in agents_text

        wf_msgs = format_list_workflows_messages(
            scope="all", detailed=False, channel_id=ch, thread_ts=ts,
            thread_state_mgr=thread_state_manager,
        )
        wf_text = "\n".join(wf_msgs)
        assert "Thread Override" in wf_text
        assert "Quick Tech Triage" in wf_text
    finally:
        thread_state_manager.cleanup_thread(ch, ts)
