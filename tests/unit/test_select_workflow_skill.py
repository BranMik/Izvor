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

import pytest
from core.models import ActionDirective, WorkflowPreset
from core.registry import get_skill_registry
from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
from orchestration.turn_pipeline import TurnContext
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import (
    parse_workflow_target,
    strip_all_slash_commands,
)
from services.slack.messages import configure_post_system_message, reset_post_system_message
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

    configure_intent_extractor(_spy)
    try:
        d = await directive_parser.parse("/select_workflow quick_tech_triage")
        assert any(a.name == "select_workflow" for a in d.actions)
        assert called is False, "standalone admin command should skip IntentExtractor"
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_directive_parser_select_workflow_inline_runs_intent():
    """Inline select_workflow with substantive prompt should allow intent extraction."""
    from core.models import ExtractedIntent

    async def _fake_intent(*a, **kw):
        return ExtractedIntent(modifiers={}, actions=[], detected_language="English")

    configure_intent_extractor(_fake_intent)
    try:
        d = await directive_parser.parse("/select_workflow quick_tech_triage Review this API endpoint design")
    finally:
        reset_intent_extractor()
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {})
    finally:
        reset_post_system_message()
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "missing_workflow"


@pytest.mark.anyio
async def test_run_unknown_workflow_fails_closed():
    posted = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "nonexistent_wf"})
    finally:
        reset_post_system_message()
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "unknown_workflow"


@pytest.mark.anyio
async def test_run_reset_token_clears_snapshot():
    posted = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    # Use a mock thread_state_manager
    class FakeTSM:
        def __init__(self):
            self.snapshot = {"workflow_id": "x", "source": "thread_override"}
            self.cleared = False
            self.remaining_cleared = False
            self.round_sequence_cleared = False
            self.stop_snapshot_cleared = False

        def clear_workflow_snapshot(self, ch, ts):
            self.cleared = True
            self.snapshot = None

        def get_workflow_snapshot(self, ch, ts):
            return self.snapshot

        def clear_remaining_agents(self, ch, ts):
            self.remaining_cleared = True

        def clear_round_sequence(self, ch, ts):
            self.round_sequence_cleared = True

        def clear_stop_snapshot(self, ch, ts):
            self.stop_snapshot_cleared = True

    tsm = FakeTSM()
    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = tsm
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "off"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result.get("reset") is True
    assert tsm.cleared is True
    assert tsm.remaining_cleared is True
    assert tsm.round_sequence_cleared is True
    assert tsm.stop_snapshot_cleared is True  # DEEP-227 (T-3.1): /select_workflow off also clears any resumable /stop snapshot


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


def test_sanitize_inline_token_labeled_mentions_neutralized():
    out = _sanitize_inline_token("<!channel|channel> <!here|here> <!subteam^S123|@devs>")
    assert "<" not in out
    assert ">" not in out
    assert "@channel" in out
    assert "@here" in out
    assert "@subteam^S123" in out


def test_sanitize_inline_token_closing_tags_and_links_stripped():
    out = _sanitize_inline_token("</script> <https://evil.test|click>")
    assert "<" not in out
    assert ">" not in out
    assert "`" not in out
    assert "</script>" not in out
    assert "click" in out


def test_sanitize_inline_token_full_attack_string():
    out = _sanitize_inline_token(
        "bad <script>alert(1)</script> <!channel|channel> <!subteam^S123|@devs> `x` <https://evil|click>"
    )
    assert "<" not in out
    assert ">" not in out
    assert "`" not in out
    assert "@channel" in out
    assert "@subteam^S123" in out
    assert "click" in out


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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    before_wid = settings_manager.get_active_workflow_id()
    before_mode = settings_manager.get_orchestration_mode()

    # Record on-disk agent_state file state before
    state_path = Path(settings_manager.default_agent_state_file)
    before_exists = state_path.exists()
    before_mtime = state_path.stat().st_mtime_ns if before_exists else None
    before_bytes = state_path.read_bytes() if before_exists else None

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
    finally:
        reset_post_system_message()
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
    # On-disk agent_state.json not created or modified
    after_exists = state_path.exists()
    assert after_exists == before_exists, "agent_state.json existence must not change"
    if before_exists:
        assert state_path.stat().st_mtime_ns == before_mtime, "agent_state.json mtime must not change"
        assert state_path.read_bytes() == before_bytes, "agent_state.json bytes must not change"
    # Confirmation message
    assert any("Quick Tech Triage" in p and "thread only" in p.lower() for p in posted), (
        f"confirmation should name workflow and thread-only: {posted}"
    )
    thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 8. Disabled-agent warning
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_disabled_agent_warning_in_confirmation():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from pipeline.entity_resolver import entity_resolver

    ch, ts = "C_DISABLED_WARN", "2.0002"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    # Disable agent-10011 (in quick_tech_triage chain) temporarily
    settings_manager.set_agent_enabled("agent-10011", False, save=False)
    disabled_username = entity_resolver.get_username("agent-10011")
    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
    finally:
        reset_post_system_message()
        settings_manager.set_agent_enabled("agent-10011", True, save=False)
        thread_state_manager.cleanup_thread(ch, ts)
    assert result["ok"] is True
    assert any("⚠️" in p for p in posted), f"warning emoji expected: {posted}"
    assert any(disabled_username in p for p in posted), (
        f"disabled agent username '{disabled_username}' should appear in confirmation: {posted}"
    )


# ---------------------------------------------------------------------------
# 9. Admin inline execution & ValidationStage preservation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_admin_inline_execution_continues():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_INLINE", "3.0003"
    thread_state_manager.cleanup_thread(ch, ts)

    posted: list[str] = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result["halted"] is False, "inline with substantive prompt should not halt"
    snap = thread_state_manager.get_workflow_snapshot(ch, ts)
    assert snap is not None
    assert snap["source"] == "thread_override"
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

    configure_intent_extractor(_fake_intent)
    try:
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
        res = await stage.stage_validate_and_parse(ctx)
        assert res is None, f"inline select_workflow should not halt, got {res}"
        snap = thread_state_manager.get_workflow_snapshot(ch, ts)
        assert snap is not None, "thread_override snapshot must be set"
        assert snap["workflow_id"] == "quick_tech_triage"
        assert snap["source"] == "thread_override"
    finally:
        set_admin_slack_user_ids_override(None)
        reset_intent_extractor()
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "off"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result["halted"] is False
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts_a})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
    finally:
        reset_post_system_message()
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager

    configure_post_system_message(_fake_post)
    try:
        result = await revoke_run(ctx, {"target": "workflow"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result["halted"] is True
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager

    configure_post_system_message(_fake_post)
    try:
        result = await revoke_run(ctx, {"target": "all"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 13. Non-admin security gate & inferred blocking
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("workflow_target,raw_text,raw_cleaned", [
    ("quick_tech_triage", "/select_workflow quick_tech_triage", ""),
    ("quick_tech_triage", "/select_workflow quick_tech_triage Review this API", "Review this API"),
    ("off", "/select_workflow off", ""),
])
async def test_non_admin_blocked_standalone(workflow_target, raw_text, raw_cleaned, tmp_path):
    from config_store.agent_settings import settings_manager
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from services.audit_logger import audit_logger

    ch, ts = "C_NON_ADMIN", "10.0010"
    thread_state_manager.cleanup_thread(ch, ts)
    set_admin_slack_user_ids_override({"U_REAL_ADMIN"})
    audit_logger.configure_paths(audit_dir=tmp_path)

    posted: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text=raw_text, user_id="U_NON_ADMIN")
    ctx.raw_text_cleaned = raw_cleaned
    ctx.actions = [
        ActionDirective(name="select_workflow", params={"workflow": workflow_target}, origin="slash")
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
        # Audit log verification: UNAUTHORIZED_DIRECTIVE_ATTEMPT with BLOCKED status
        audit_files = list(tmp_path.glob("*.jsonl"))
        assert audit_files, f"expected audit JSONL file in {tmp_path}"
        import json as _json
        found = False
        for af in audit_files:
            for line in af.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = _json.loads(line)
                if (
                    rec.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT"
                    and rec.get("action") == "select_workflow"
                    and rec.get("status") == "BLOCKED"
                ):
                    found = True
                    break
            if found:
                break
        assert found, f"expected UNAUTHORIZED_DIRECTIVE_ATTEMPT/BLOCKED audit record in {audit_files}"
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        audit_logger.configure_paths(audit_dir=None)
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

    configure_post_system_message(_capture_post)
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
        reset_post_system_message()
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

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = "Review this API"

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "nonexistent_wf"})
    finally:
        reset_post_system_message()
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "unknown_workflow"
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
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


# ---------------------------------------------------------------------------
# 16. Mid-thread round_sequence switch & reset regression tests [CHK-257-01]
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_mid_thread_workflow_switch_clears_round_sequence():
    """Switching workflow mid-thread must clear round_sequence and remaining_agents."""
    from orchestration.nomination import parse_agent_and_prompt
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_MID_SWITCH", "14.0014"
    thread_state_manager.cleanup_thread(ch, ts)

    # Seed round_sequence simulating a completed Round 1 under default_review_flow
    thread_state_manager.set_round_sequence(ch, ts, ["agent-10001", "agent-10002", "agent-10003"])

    posted: list[str] = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        result = await select_workflow_run(ctx, {"workflow": "quick_tech_triage"})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert thread_state_manager.get_round_sequence(ch, ts) == []
    assert thread_state_manager.has_remaining_agents_key(ch, ts) is False
    # parse_agent_and_prompt should pick quick_tech_triage's first agent, NOT agent-10001
    agent_key, _, _ = parse_agent_and_prompt("Review this API", ch, ts)
    snap = thread_state_manager.get_workflow_snapshot(ch, ts)
    assert snap is not None and snap["workflow_id"] == "quick_tech_triage"
    assert agent_key == snap["fixed_config"]["chain"][0]
    assert agent_key != "agent-10001"
    thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
@pytest.mark.parametrize("reset_cmd", ["off", "workflow", "all"])
async def test_mid_thread_reset_clears_round_sequence(reset_cmd):
    """Reset via /select_workflow off, /revoke_constraint workflow, or /revoke_constraint all must clear round_sequence."""
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = f"C_MID_RESET_{reset_cmd}", f"15.{hash(reset_cmd) % 10000:04d}"
    thread_state_manager.cleanup_thread(ch, ts)

    # Seed a thread override + round_sequence
    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    if preset is None:
        pytest.skip("quick_tech_triage not available")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)
    thread_state_manager.set_round_sequence(ch, ts, ["agent-10001", "agent-10002"])

    posted: list[str] = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = ""

    configure_post_system_message(_fake_post)
    try:
        if reset_cmd == "off":
            result = await select_workflow_run(ctx, {"workflow": "off"})
            assert result["ok"] is True
        elif reset_cmd == "workflow":
            from skills.builtin.revoke_constraint.action import run as revoke_run
            result = await revoke_run(ctx, {"target": "workflow"})
            assert result["ok"] is True
        else:  # all
            from skills.builtin.revoke_constraint.action import run as revoke_run
            result = await revoke_run(ctx, {"target": "all"})
            assert result["ok"] is True
    finally:
        reset_post_system_message()
    assert thread_state_manager.get_round_sequence(ch, ts) == []
    assert thread_state_manager.has_remaining_agents_key(ch, ts) is False
    thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 17. strip_all_slash_commands with custom workflow name [CHK-257-03]
# ---------------------------------------------------------------------------


def test_strip_all_slash_commands_custom_workflow_name(tmp_path):
    """strip_all_slash_commands must strip an unbracketed custom workflow name."""
    import json as _json
    from config_store.agent_settings import settings_manager

    wm = settings_manager.workflow_manager
    wm.configure_paths(workflows_dir=tmp_path)
    try:
        custom = {
            "id": "my_custom_flow",
            "name": "My Custom Flow",
            "mode": "sandwich",
            "sandwich_config": {"start_chain": ["agent-10001"], "end_chain": []},
        }
        (tmp_path / "my_custom_flow.json").write_text(_json.dumps(custom), encoding="utf-8")
        stripped = strip_all_slash_commands("/select_workflow My Custom Flow please review this")
        assert "/select_workflow" not in stripped
        assert "My Custom Flow" not in stripped
        assert "please review this" in stripped
    finally:
        wm.reset_paths()
