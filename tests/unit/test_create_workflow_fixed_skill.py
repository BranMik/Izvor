"""
Unit and integration tests for the create_workflow_fixed skill: /create_workflow_fixed,
/create-workflow-fixed slash commands, parse_create_workflow_fixed, end-to-end creation &
immediate activation, fail-closed validation, security boundaries, and output sanitization.
"""

from __future__ import annotations

import json as _json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from core.models import ActionDirective
from core.registry import get_skill_registry
from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
from orchestration.turn_pipeline import TurnContext
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import (
    has_substantive_prompt,
    parse_create_workflow_fixed,
    strip_all_slash_commands,
)
from services.slack.messages import configure_post_system_message, reset_post_system_message
from skills.builtin.create_workflow_fixed.action import (
    _sanitize_inline_token,
)
from skills.builtin.create_workflow_fixed.action import (
    run as create_workflow_fixed_run,
)

skill_registry = get_skill_registry()

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def reload_skills():
    skill_registry.reload()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ctx(ch: str, ts: str, raw_text_cleaned: str = "", actions=None, modifiers=None):
    from orchestration.thread_state import thread_state_manager

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": ch, "thread_ts": ts, "user_id": "U_ADMIN_TEST"})()
    ctx.thread_state_manager = thread_state_manager
    ctx.raw_text_cleaned = raw_text_cleaned
    ctx.actions = actions if actions is not None else []
    ctx.modifiers = modifiers if modifiers is not None else {}
    return ctx


async def _capture_post(posted: list[str]):
    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    return _fake_post


# ---------------------------------------------------------------------------
# 1. Registry discovery
# ---------------------------------------------------------------------------


def test_create_workflow_fixed_registered():
    sk = skill_registry.get("create_workflow_fixed")
    assert sk is not None
    assert sk.name == "create_workflow_fixed"
    assert sk.scope == "orchestrator"
    assert sk.triggers.get("auto_detect") is False
    assert sk.triggers.get("arg_type") == "workflow_fixed_def"
    assert sk.requires_admin is True
    assert sk.action_handler is not None
    slash = sk.triggers.get("slash", [])
    assert "/create_workflow_fixed" in slash
    assert "/create-workflow-fixed" in slash


def test_create_workflow_fixed_subprocess_circular_import_safety():
    code = (
        "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'engine');"
        "import services.slack.messages;"
        "from skills.registry import SkillRegistry;"
        "r = SkillRegistry(); r.reload();"
        "sk = r.get('create_workflow_fixed');"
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
# 2. parse_create_workflow_fixed — format coverage
# ---------------------------------------------------------------------------


def test_parse_single_token_name():
    matched, d, cleaned = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed quick_security_review Visionary Sceptic"
    )
    assert matched is True
    assert d["name"] == "quick_security_review"
    assert len(d["raw_agents"]) == 2
    assert d["raw_agents"][0]["clean"] == "Visionary"
    assert d["raw_agents"][1]["clean"] == "Sceptic"
    assert d["parse_error"] is None
    assert cleaned.strip() == ""


def test_parse_quoted_name_double():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", '/create_workflow_fixed "Quick Security Review" Visionary Sceptic'
    )
    assert matched is True
    assert d["name"] == "Quick Security Review"
    assert len(d["raw_agents"]) == 2


def test_parse_quoted_name_single():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed 'Quick Security Review' Visionary"
    )
    assert matched is True
    assert d["name"] == "Quick Security Review"


def test_parse_quoted_name_smart_quotes():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed “Quick Security Review” Visionary"
    )
    assert matched is True
    assert d["name"] == "Quick Security Review"


def test_parse_bracketed_name():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed [Quick Security Review] Visionary Sceptic"
    )
    assert matched is True
    assert d["name"] == "Quick Security Review"


def test_parse_colon_delimiter():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed: my_flow Visionary Sceptic"
    )
    assert matched is True
    assert d["name"] == "my_flow"


def test_parse_equals_delimiter():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed= my_flow Visionary"
    )
    assert matched is True
    assert d["name"] == "my_flow"


def test_parse_comma_separated_agents():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow Visionary, Sceptic"
    )
    assert matched is True
    assert d["name"] == "my_flow"
    cleans = [a["clean"] for a in d["raw_agents"]]
    assert cleans == ["Visionary", "Sceptic"]


def test_parse_bracketed_agents():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow [Security Architect] [Risk Auditor]"
    )
    assert matched is True
    cleans = [a["clean"] for a in d["raw_agents"]]
    assert cleans == ["Security Architect", "Risk Auditor"]
    assert all(a["bracketed"] for a in d["raw_agents"])


def test_parse_slash_bracketed_agents():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow /[Visionary] /[Sceptic]"
    )
    assert matched is True
    cleans = [a["clean"] for a in d["raw_agents"]]
    assert cleans == ["Visionary", "Sceptic"]


def test_parse_leading_slack_mention():
    matched, d, cleaned = parse_create_workflow_fixed(
        "/create_workflow_fixed", "<@U_BOT> /create_workflow_fixed my_flow Visionary"
    )
    assert matched is True
    assert d["name"] == "my_flow"
    assert not has_substantive_prompt(cleaned)
    assert [a["clean"] for a in d["raw_agents"]] == ["Visionary"]


def test_parse_trailing_prompt_remains_in_cleaned():
    matched, d, cleaned = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow Visionary please review this"
    )
    assert matched is True
    assert d["name"] == "my_flow"
    # All same-line tokens are consumed as raw_agents; action.py validation rejects non-agent tokens
    cleans = [a["clean"] for a in d["raw_agents"]]
    assert cleans == ["Visionary", "please", "review", "this"]
    assert cleaned.strip() == ""


def test_parse_second_line_remains_in_cleaned():
    matched, d, cleaned = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow Visionary\nReview this API"
    )
    assert matched is True
    assert "Review this API" in cleaned


def test_parse_unterminated_quote():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", '/create_workflow_fixed "My Flow Visionary'
    )
    assert matched is True
    assert d["parse_error"] == "unterminated_quote"


def test_parse_unclosed_bracket():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed [My Flow Visionary"
    )
    assert matched is True
    assert d["parse_error"] == "unclosed_bracket"


def test_parse_no_match():
    matched, d, cleaned = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/select_workflow something"
    )
    assert matched is False
    assert d is None


def test_strip_all_slash_commands_create_workflow_fixed():
    stripped = strip_all_slash_commands("/create_workflow_fixed my_flow Visionary Sceptic")
    assert "/create_workflow_fixed" not in stripped
    assert "my_flow" not in stripped
    assert "Visionary" not in stripped


def test_strip_all_slash_commands_create_workflow_fixed_preserves_prompt():
    stripped = strip_all_slash_commands("/create_workflow_fixed my_flow Visionary\nReview this API")
    assert "/create_workflow_fixed" not in stripped
    assert "Review this API" in stripped


# ---------------------------------------------------------------------------
# 3. Zero LLM guarantee
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_create_workflow_fixed_skips_intent_extractor():

    class _RaisingExtractor:
        def should_skip(self, **kw):
            return False

        async def extract_intent(self, *a, **kw):
            raise AssertionError("intent_extractor must NOT be called for create_workflow_fixed")

    _spy = _RaisingExtractor()
    configure_intent_extractor(_spy)
    try:
        d = await directive_parser.parse("/create_workflow_fixed test_flow_no_llm Visionary Sceptic")
        acts = [a for a in d.actions if a.name == "create_workflow_fixed"]
        assert len(acts) == 1
        wf_def = acts[0].params.get("workflow_def", {})
        assert wf_def.get("name") == "test_flow_no_llm"
    finally:
        reset_intent_extractor()


# ---------------------------------------------------------------------------
# 4. End-to-end creation & immediate activation
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_end_to_end_creation_and_activation(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from pipeline.entity_resolver import entity_resolver

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_E2E_CREATE", "1.0001"
        thread_state_manager.cleanup_thread(ch, ts)

        # Seed a stale thread snapshot to verify it gets cleared
        thread_state_manager.set_workflow_snapshot(ch, ts, {"workflow_id": "old_wf", "mode": "sandwich", "source": "thread_override"})
        thread_state_manager.set_round_sequence(ch, ts, ["agent-10001"])
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10001"])
        assert thread_state_manager.has_remaining_agents_key(ch, ts) is True

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "E2E Test Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
                {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        expected_chain = [
            entity_resolver.resolve_candidates("Visionary", strict=False)[0],
            entity_resolver.resolve_candidates("Sceptic", strict=False)[0],
        ]
        assert result["ok"] is True
        assert result["halted"] is True
        assert result["action"] == "create_workflow_fixed"
        assert result["workflow_id"] == "e2e_test_flow"
        assert result["chain"] == expected_chain

        # File written to disk
        wf_file = tmp_path / "workflows" / "e2e_test_flow.json"
        assert wf_file.exists()
        data = _json.loads(wf_file.read_text(encoding="utf-8"))
        assert data["mode"] == "fixed"
        assert data["fixed_config"]["chain"] == expected_chain

        # Immediately visible in workflow manager
        wm = settings_manager.workflow_manager
        assert wm.get_workflow("e2e_test_flow") is not None
        assert any(p.id == "e2e_test_flow" for p in wm.list_workflows())

        # Workspace default activated
        assert settings_manager.get_active_workflow_id() == "e2e_test_flow"
        assert settings_manager.get_orchestration_mode() == "fixed"
        fc = settings_manager.get_fixed_config()
        assert fc["chain"] == expected_chain

        # agent_state.json reflects the new workflow
        state_file = tmp_path / "agent_state.json"
        assert state_file.exists()
        state_data = _json.loads(state_file.read_text(encoding="utf-8"))
        assert state_data.get("workflow_config") == "e2e_test_flow"

        # Thread snapshot cleared
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
        assert thread_state_manager.get_round_sequence(ch, ts) == []
        assert thread_state_manager.has_remaining_agents_key(ch, ts) is False

        # Confirmation posted
        assert any("E2E Test Flow" in p and "workspace-wide default" in p.lower() for p in posted), (
            f"confirmation message expected: {posted}"
        )
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_thread_isolation_other_thread_untouched(tmp_path):
    """Other already-running threads keep their Turn-1 snapshot."""
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch_a, ts_a = "C_ISO_A", "1.0001"
        ch_b, ts_b = "C_ISO_B", "2.0002"
        thread_state_manager.cleanup_thread(ch_a, ts_a)
        thread_state_manager.cleanup_thread(ch_b, ts_b)

        # Thread B has an existing snapshot
        thread_b_snapshot = {"workflow_id": "old_wf_b", "mode": "sandwich", "source": "thread_snapshot"}
        thread_state_manager.set_workflow_snapshot(ch_b, ts_b, thread_b_snapshot)

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Iso Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch_a, ts_a, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        assert result["ok"] is True
        # Thread A cleared
        assert thread_state_manager.get_workflow_snapshot(ch_a, ts_a) is None
        # Thread B untouched
        snap_b = thread_state_manager.get_workflow_snapshot(ch_b, ts_b)
        assert snap_b is not None
        assert snap_b["workflow_id"] == "old_wf_b"

        thread_state_manager.cleanup_thread(ch_a, ts_a)
        thread_state_manager.cleanup_thread(ch_b, ts_b)
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 5. Disabled agent warning
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_disabled_agent_warning(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from pipeline.entity_resolver import entity_resolver

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_DISABLED", "3.0003"
        thread_state_manager.cleanup_thread(ch, ts)

        # Disable an agent temporarily
        settings_manager.set_agent_enabled("agent-10003", False, save=False)
        disabled_username = entity_resolver.get_username("agent-10003")

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Disabled Warn Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
                {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
            settings_manager.set_agent_enabled("agent-10003", True, save=False)

        assert result["ok"] is True
        assert any("⚠️" in p and disabled_username in p for p in posted), (
            f"disabled agent warning expected with username '{disabled_username}': {posted}"
        )
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 6. Audit logging
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_audit_logging_emits_workflow_preset_mutation(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from services.audit_logger import audit_logger

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    audit_logger.configure_paths(audit_dir=tmp_path / "audit")
    try:
        ch, ts = "C_AUDIT", "4.0004"
        thread_state_manager.cleanup_thread(ch, ts)

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Audit Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        assert result["ok"] is True
        audit_files = list((tmp_path / "audit").glob("*.jsonl"))
        assert audit_files, "expected audit JSONL file"
        found = False
        for af in audit_files:
            for line in af.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = _json.loads(line)
                if rec.get("event_type") == "WORKFLOW_PRESET_MUTATION" and rec.get("action") == "create_workflow_fixed":
                    found = True
                    break
            if found:
                break
        assert found, "expected WORKFLOW_PRESET_MUTATION audit record"
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)
        audit_logger.configure_paths(audit_dir=None)


# ---------------------------------------------------------------------------
# 7. Negative / fail-closed tests
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_command_only_rejects_trailing_prompt(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_TRAILING", "5.0005"
        thread_state_manager.cleanup_thread(ch, ts)
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Should Not Create",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="please review this")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        before_wid = settings_manager.get_active_workflow_id()
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        assert result["ok"] is False
        assert result["halted"] is True
        assert result["reason"] == "extra_prompt_text"
        assert not (tmp_path / "workflows" / "should_not_create.json").exists()
        assert settings_manager.get_active_workflow_id() == before_wid
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
@pytest.mark.parametrize("raw_input,seed_snapshot", [
    ("/grant_skill_for_all web_research\n/create_workflow_fixed ComboFlow Visionary", False),
    ("/forget_thread\n/create_workflow_fixed ComboFlow Visionary", True),
    ("/select_workflow default_review_flow\n/create_workflow_fixed ComboFlow Visionary", False),
])
async def test_command_only_rejects_combined_directive(tmp_path, raw_input, seed_snapshot):
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from config_store.agent_settings import settings_manager
    from services.audit_logger import audit_logger
    from services.thread_skills_store import thread_skills_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    audit_logger.configure_paths(audit_dir=tmp_path / "audit")
    set_admin_slack_user_ids_override({"U_ADMIN_TEST"})
    try:
        ch, ts = "C_COMBINED", "6.0006"
        thread_state_manager.cleanup_thread(ch, ts)
        if seed_snapshot:
            thread_state_manager.set_workflow_snapshot(ch, ts, {"workflow_id": "old_wf", "mode": "sandwich", "source": "thread_override"})
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        d = await directive_parser.parse(raw_input)
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text=raw_input, user_id="U_ADMIN_TEST")
        ctx.raw_text_cleaned = d.cleaned_prompt
        ctx.actions = d.actions
        ctx.modifiers = d.modifiers

        directives = SimpleNamespace(is_stop=False, actions=d.actions)
        try:
            result = await handle_slash_directives(ctx, directives, await _capture_post(posted))
        finally:
            reset_post_system_message()

        assert result is not None
        assert result["ok"] is False
        assert result["halted"] is True
        assert result["action"] == "create_workflow_fixed"
        assert result["reason"] == "extra_prompt_text"
        # Zero mutations
        assert thread_skills_manager.get_active_skills(ch, ts) == []
        assert list((tmp_path / "workflows").glob("*.json")) == []
        if seed_snapshot:
            # Thread snapshot still present (zero GDPR purge)
            snap = thread_state_manager.get_workflow_snapshot(ch, ts)
            assert snap is not None and snap["workflow_id"] == "old_wf"
        else:
            assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
        # Audit: ADMIN_DIRECTIVE_EXECUTED with FAILURE
        audit_files = list((tmp_path / "audit").glob("*.jsonl"))
        found_failure = False
        for af in audit_files:
            for line in af.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = _json.loads(line)
                if rec.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED" and rec.get("action") == "create_workflow_fixed":
                    assert rec.get("status") == "FAILURE"
                    found_failure = True
                    break
            if found_failure:
                break
        assert found_failure, "expected ADMIN_DIRECTIVE_EXECUTED FAILURE audit record"
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        audit_logger.configure_paths(audit_dir=None)
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_syntax_error_unterminated_quote(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_SYNTAX", "7.0007"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {"name": None, "raw_agents": [], "parse_error": "unterminated_quote"}
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "syntax_error"
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
@pytest.mark.parametrize("bad_name,expected_reason", [
    ("", "missing_name"),
    ("!!!", "invalid_name"),
    ("x" * 81, "invalid_name"),
    ("bad<name", "invalid_name"),
    ("bad`name", "invalid_name"),
    ("<!channel>", "invalid_name"),
    ("ping @channel", "invalid_name"),
    ("ping @here", "invalid_name"),
    ("ping @everyone", "invalid_name"),
    ("bad\x07name", "invalid_name"),
    ("my[flow", "invalid_name"),
    ("my]flow", "invalid_name"),
    ("off", "reserved_name"),
    ("default", "reserved_name"),
    ("reset", "reserved_name"),
    ("clear", "reserved_name"),
    ("none", "reserved_name"),
    ("Visionary", "name_matches_agent"),
    ("default_review_flow", "reserved_system_workflow"),
    ("default_sandwich", "reserved_system_workflow"),
    ("parallel_dialectic_flow", "reserved_system_workflow"),
])
async def test_name_validation_failures(tmp_path, bad_name, expected_reason):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = f"C_NAME_{expected_reason}", f"8.{hash(bad_name) % 10000:04d}"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": bad_name,
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == expected_reason, f"name='{bad_name}' expected {expected_reason}, got {result.get('reason')}"
        assert posted
        for p in posted:
            assert "[" not in p and "]" not in p, f"bracket leak in posted message: {p}"
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
@pytest.mark.parametrize("colliding_name", ["Existing Flow", "existing flow", "Existing-Flow"])
async def test_existing_custom_workflow_collision(tmp_path, colliding_name):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        # Pre-create an existing custom workflow
        existing = {
            "id": "existing_flow",
            "name": "Existing Flow",
            "mode": "fixed",
            "fixed_config": {"chain": ["agent-10001"]},
        }
        (tmp_path / "workflows").mkdir(parents=True, exist_ok=True)
        (tmp_path / "workflows" / "existing_flow.json").write_text(_json.dumps(existing), encoding="utf-8")

        ch, ts = f"C_COLLISION_{abs(hash(colliding_name)) % 10000}", "9.0009"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": colliding_name,
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "workflow_already_exists"
        assert posted
        # Existing file untouched
        data = _json.loads((tmp_path / "workflows" / "existing_flow.json").read_text(encoding="utf-8"))
        assert data["name"] == "Existing Flow"
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
@pytest.mark.parametrize("agent_raw,expected_bucket", [
    ("Visionry", "unknown"),       # typo
    ("agent-10001", "unknown"),    # raw internal ID
    ("Challenger", "system"),      # system agent
    ("Arbitrator", "system"),      # system agent
])
async def test_agent_validation_failures(tmp_path, agent_raw, expected_bucket):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = f"C_AGENT_{expected_bucket}_{abs(hash(agent_raw)) % 10000}", "10.0010"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": "Agent Fail Flow",
            "raw_agents": [
                {"raw": agent_raw, "clean": agent_raw, "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        assert posted
        body = "\n".join(posted)
        if expected_bucket == "unknown":
            assert "Unrecognized" in body
            assert "System agents not allowed" not in body
        elif expected_bucket == "system":
            assert "System agents not allowed" in body
            assert "Unrecognized" not in body
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_duplicate_agent_rejected(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_DUP", "11.0011"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": "Dup Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
                {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        assert any("Duplicate" in p for p in posted)
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_missing_agents(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_NO_AGENTS", "12.0012"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {"name": "No Agents Flow", "raw_agents": [], "parse_error": None}
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "missing_agents"
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 8. Rollback on apply failure
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_rollback_on_apply_failure(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "workflows",  # a directory, not a file — write will fail with OSError
    )
    try:
        ch, ts = "C_ROLLBACK", "13.0013"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": "Rollback Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        before_wid = settings_manager.get_active_workflow_id()
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "apply_failed"
        assert settings_manager.get_active_workflow_id() == before_wid
        # Preset file should be rolled back (deleted)
        assert not (tmp_path / "workflows" / "rollback_flow.json").exists()
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 9. Security boundaries
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_non_admin_blocked(tmp_path):
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from config_store.agent_settings import settings_manager
    from services.audit_logger import audit_logger

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    audit_logger.configure_paths(audit_dir=tmp_path / "audit")
    set_admin_slack_user_ids_override({"U_REAL_ADMIN"})
    try:
        ch, ts = "C_NON_ADMIN_SEC", "14.0014"
        thread_state_manager.cleanup_thread(ch, ts)
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/create_workflow_fixed sec_flow Visionary", user_id="U_NON_ADMIN")
        ctx.raw_text_cleaned = ""
        ctx.actions = [
            ActionDirective(
                name="create_workflow_fixed",
                params={"workflow_def": {"name": "sec_flow", "raw_agents": [{"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False}], "parse_error": None}},
                origin="slash",
            )
        ]
        ctx.modifiers = {}

        directives = SimpleNamespace(is_stop=False, actions=ctx.actions)
        before_wid = settings_manager.get_active_workflow_id()
        try:
            result = await handle_slash_directives(ctx, directives, await _capture_post(posted))
            assert result is not None
            assert result["ok"] is False
            assert result["halted"] is True
            assert result["reason"] == "unauthorized"
            assert settings_manager.get_active_workflow_id() == before_wid
            assert list((tmp_path / "workflows").glob("*.json")) == []
            # Audit: UNAUTHORIZED_DIRECTIVE_ATTEMPT
            audit_files = list((tmp_path / "audit").glob("*.jsonl"))
            found = False
            for af in audit_files:
                for line in af.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    rec = _json.loads(line)
                    if rec.get("event_type") == "UNAUTHORIZED_DIRECTIVE_ATTEMPT" and rec.get("action") == "create_workflow_fixed":
                        found = True
                        break
                if found:
                    break
            assert found, "expected UNAUTHORIZED_DIRECTIVE_ATTEMPT audit record"
        finally:
            thread_state_manager.cleanup_thread(ch, ts)
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        audit_logger.configure_paths(audit_dir=None)
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_inferred_origin_blocked_even_for_admin(tmp_path):
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    set_admin_slack_user_ids_override({"U_ADMIN_INF"})
    try:
        ch, ts = "C_INFERRED_CWF", "15.0015"
        thread_state_manager.cleanup_thread(ch, ts)
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/create_workflow_fixed inf_flow Visionary", user_id="U_ADMIN_INF")
        ctx.raw_text_cleaned = ""
        ctx.actions = [
            ActionDirective(
                name="create_workflow_fixed",
                params={"workflow_def": {"name": "inf_flow", "raw_agents": [{"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False}], "parse_error": None}},
                origin="inferred",
            )
        ]
        ctx.modifiers = {}

        directives = SimpleNamespace(is_stop=False, actions=ctx.actions)
        before_wid = settings_manager.get_active_workflow_id()
        try:
            res = await handle_slash_directives(ctx, directives, await _capture_post(posted))
            assert res is None
            assert ctx.actions == []
            assert settings_manager.get_active_workflow_id() == before_wid
            assert list((tmp_path / "workflows").glob("*.json")) == []
        finally:
            thread_state_manager.cleanup_thread(ch, ts)
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 10. Output sanitization
# ---------------------------------------------------------------------------


def test_sanitize_inline_token_strips_brackets():
    assert "[" not in _sanitize_inline_token("[brackets]")
    assert "]" not in _sanitize_inline_token("[brackets]")


def test_sanitize_inline_token_neutralizes_broadcast_mentions():
    pairs = [
        ("<!channel> hello", "@channel hello"),
        ("<!channel|channel>", "@channel"),
        ("<!here>", "@here"),
        ("<!everyone>", "@everyone"),
        ("<!subteam^S12345|@eng>", "@subteam^S12345"),
        ("@channel", "@channel"),
        ("@here", "@here"),
        ("@everyone", "@everyone"),
    ]
    for raw_input, expected in pairs:
        out = _sanitize_inline_token(raw_input)
        assert out == expected, f"expected {expected!r}, got {out!r} for input {raw_input!r}"
        assert "<!" not in out and "<" not in out and ">" not in out


def test_sanitize_inline_token_strips_links():
    out = _sanitize_inline_token("<http://evil.com|click>")
    assert out == "click"
    assert "<" not in out
    assert ">" not in out


def test_sanitize_inline_token_strips_backticks():
    assert "`" not in _sanitize_inline_token("`code`")


def test_sanitize_inline_token_full_attack():
    attack = "<!channel> <http://evil.com|click> `code` [brackets] <tag>"
    out = _sanitize_inline_token(attack)
    assert "[" not in out and "]" not in out
    assert "`" not in out
    assert "<" not in out and ">" not in out


# ---------------------------------------------------------------------------
# 11. Unclosed bracket in agent list (parser + action) — no infinite loop
# ---------------------------------------------------------------------------


def test_parse_unclosed_bracket_in_agent_list():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow [Visionary"
    )
    assert matched is True
    assert d["parse_error"] == "unclosed_bracket"


def test_parse_unclosed_slash_bracket_in_agent_list():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow /[Visionary"
    )
    assert matched is True
    assert d["parse_error"] == "unclosed_bracket"


@pytest.mark.anyio
@pytest.mark.parametrize("raw_cmd", [
    "/create_workflow_fixed my_flow [Visionary",
    "/create_workflow_fixed my_flow /[Visionary",
])
async def test_action_unclosed_bracket_in_agent_list_no_hang(tmp_path, raw_cmd):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_UNCLOSED_AGENT", "16.0016"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        matched, wf_def, cleaned = parse_create_workflow_fixed("/create_workflow_fixed", raw_cmd)
        assert matched is True
        assert wf_def["parse_error"] == "unclosed_bracket"
        ctx = _make_ctx(ch, ts, raw_text_cleaned=cleaned)
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "syntax_error"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 12. Empty quotes / brackets for name
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name_input", ['""', "''", "[]"])
def test_parse_empty_name_delimiters(name_input):
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", f"/create_workflow_fixed {name_input} Visionary"
    )
    assert matched is True
    assert d["name"] == ""
    assert d["parse_error"] is None


@pytest.mark.anyio
@pytest.mark.parametrize("name_input", ['""', "''", "[]"])
async def test_action_empty_name_returns_missing_name(tmp_path, name_input):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = f"C_EMPTY_NAME_{abs(hash(name_input)) % 10000}", "17.0017"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        matched, wf_def, cleaned = parse_create_workflow_fixed(
            "/create_workflow_fixed", f"/create_workflow_fixed {name_input} Visionary"
        )
        assert matched is True
        assert wf_def is not None
        assert wf_def["name"] == ""
        assert wf_def["parse_error"] is None
        ctx = _make_ctx(ch, ts, raw_text_cleaned=cleaned)
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "missing_name"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 13. Atomic Slack link token with space in label
# ---------------------------------------------------------------------------


def test_parse_atomic_slack_link_token_with_spaces():
    matched, d, _ = parse_create_workflow_fixed(
        "/create_workflow_fixed", "/create_workflow_fixed my_flow <http://evil.com|click here>"
    )
    assert matched is True
    assert len(d["raw_agents"]) == 1
    assert d["raw_agents"][0]["raw"] == "<http://evil.com|click here>"
    assert d["raw_agents"][0]["is_slack_token"] is True


@pytest.mark.anyio
async def test_action_atomic_slack_token_rejected_and_sanitized(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_SLACK_TOKEN", "18.0018"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        matched, wf_def, cleaned = parse_create_workflow_fixed(
            "/create_workflow_fixed", "/create_workflow_fixed SlackTokenFlow <http://evil.com|click here>"
        )
        assert matched is True
        assert len(wf_def["raw_agents"]) == 1
        assert wf_def["raw_agents"][0]["is_slack_token"] is True
        ctx = _make_ctx(ch, ts, raw_text_cleaned=cleaned)
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        assert posted
        for p in posted:
            assert "<" not in p and ">" not in p, f"sanitization failed: {p}"
        assert "click here" in "\n".join(posted)
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 14. Ambiguous agent token
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_ambiguous_agent_token_rejected(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_AMBIGUOUS", "19.0019"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": "Ambiguous Flow",
            "raw_agents": [
                {"raw": "Advisor", "clean": "Advisor", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        warning_text = "\n".join(posted)
        assert "Ambiguous" in warning_text
        assert "`SalesAdvisor`" in warning_text
        assert "`LegalAdvisor`" in warning_text
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 15. Immediate visibility in /list_workflows and /select_workflow
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_immediate_visibility_in_list_and_select_workflows(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager
    from skills.builtin.list_workflows.action import format_list_workflows_messages
    from skills.builtin.select_workflow.action import resolve_workflow_preset

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_VISIBILITY", "20.0020"
        thread_state_manager.cleanup_thread(ch, ts)

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Visibility Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]

        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        assert result["ok"] is True
        saved_id = result["workflow_id"]

        # Immediately visible in /list_workflows as workspace default
        msgs = format_list_workflows_messages(scope="all", detailed=False, channel_id=ch, thread_ts=ts)
        all_text = "\n".join(msgs)
        assert any(saved_id in line and "⭐ Workspace Default" in line for line in all_text.splitlines()), (
            f"expected saved_id '{saved_id}' and '⭐ Workspace Default' on same line in: {all_text}"
        )

        # Immediately resolvable by /select_workflow
        wm = settings_manager.workflow_manager
        resolved = resolve_workflow_preset(saved_id, wm.list_workflows())
        assert resolved is not None
        assert resolved.id == saved_id

        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 16. Full admin audit trail via handle_slash_directives
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_full_admin_audit_trail_via_handle_slash_directives(tmp_path):
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from config_store.agent_settings import settings_manager
    from services.audit_logger import audit_logger

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    audit_logger.configure_paths(audit_dir=tmp_path / "audit")
    set_admin_slack_user_ids_override({"U_ADMIN_TEST"})
    try:
        ch, ts = "C_FULL_AUDIT", "21.0021"
        thread_state_manager.cleanup_thread(ch, ts)
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/create_workflow_fixed audit_flow Visionary", user_id="U_ADMIN_TEST")
        ctx.raw_text_cleaned = ""
        ctx.actions = [
            ActionDirective(
                name="create_workflow_fixed",
                params={"workflow_def": {
                    "name": "audit_flow",
                    "raw_agents": [{"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False}],
                    "parse_error": None,
                }},
                origin="slash",
            )
        ]
        ctx.modifiers = {}

        directives = SimpleNamespace(is_stop=False, actions=ctx.actions)
        try:
            result = await handle_slash_directives(ctx, directives, await _capture_post(posted))
        finally:
            reset_post_system_message()

        assert result is not None
        assert result["ok"] is True

        # Verify both audit events
        audit_files = list((tmp_path / "audit").glob("*.jsonl"))
        assert audit_files, "expected audit JSONL file"
        admin_exec_found = False
        preset_mutation_found = False
        for af in audit_files:
            for line in af.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = _json.loads(line)
                if rec.get("event_type") == "ADMIN_DIRECTIVE_EXECUTED" and rec.get("action") == "create_workflow_fixed":
                    assert rec.get("status") == "SUCCESS"
                    admin_exec_found = True
                if rec.get("event_type") == "WORKFLOW_PRESET_MUTATION" and rec.get("action") == "create_workflow_fixed":
                    assert rec.get("actor", {}).get("type") == "slack_admin"
                    assert rec.get("target") == f"workflow:{result['workflow_id']}"
                    assert rec.get("actor", {}).get("id") == "U_ADMIN_TEST"
                    assert rec.get("details", {}).get("set_as_default") is True
                    assert rec.get("details", {}).get("channel_id") == ch
                    assert rec.get("details", {}).get("thread_ts") == ts
                    preset_mutation_found = True
        assert admin_exec_found, "expected ADMIN_DIRECTIVE_EXECUTED audit record"
        assert preset_mutation_found, "expected WORKFLOW_PRESET_MUTATION audit record"
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        audit_logger.configure_paths(audit_dir=None)
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 17. Additional command-only rejection paths
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_command_only_rejects_text_before_command(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_BEFORE_CMD", "22.0022"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        d = await directive_parser.parse("Please do this /create_workflow_fixed my_flow Visionary")
        acts = [a for a in d.actions if a.name == "create_workflow_fixed"]
        assert len(acts) == 1
        wf_def = acts[0].params.get("workflow_def", {})

        assert "Please do this" in d.cleaned_prompt
        ctx = _make_ctx(ch, ts, raw_text_cleaned=d.cleaned_prompt, actions=d.actions, modifiers=d.modifiers)
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "extra_prompt_text"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_command_only_rejects_trailing_prompt_on_line2(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_LINE2_PROMPT", "23.0023"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        d = await directive_parser.parse("/create_workflow_fixed my_flow Visionary\nReview this API")
        acts = [a for a in d.actions if a.name == "create_workflow_fixed"]
        assert len(acts) == 1
        wf_def = acts[0].params.get("workflow_def", {})

        assert "Review this API" in d.cleaned_prompt
        ctx = _make_ctx(ch, ts, raw_text_cleaned=d.cleaned_prompt, actions=d.actions, modifiers=d.modifiers)
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "extra_prompt_text"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_command_only_rejects_non_empty_modifiers(tmp_path):
    from core.config import set_admin_slack_user_ids_override
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    set_admin_slack_user_ids_override({"U_ADMIN_TEST"})
    try:
        ch, ts = "C_MODIFIERS", "24.0024"
        thread_state_manager.cleanup_thread(ch, ts)
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        raw_input = "/max_words 50\n/create_workflow_fixed ModifiersFlow Visionary"
        d = await directive_parser.parse(raw_input)
        assert "max_words" in d.modifiers
        assert "create_workflow_fixed" in [a.name for a in d.actions]

        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text=raw_input, user_id="U_ADMIN_TEST")
        ctx.raw_text_cleaned = d.cleaned_prompt
        ctx.actions = d.actions
        ctx.modifiers = d.modifiers

        directives = SimpleNamespace(is_stop=False, actions=d.actions)
        try:
            result = await handle_slash_directives(ctx, directives, await _capture_post(posted))
        finally:
            reset_post_system_message()

        assert result is not None
        assert result["ok"] is False
        assert result["reason"] == "extra_prompt_text"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
        # max_words state not persisted
        assert thread_state_manager.get_max_words(ch, ts) is None
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        set_admin_slack_user_ids_override(None)
        reset_post_system_message()
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 18. Zero square brackets & zero internal agent-ID leak in rendered messages
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_rendered_confirmation_has_no_brackets_or_internal_ids(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_NO_LEAK", "25.0025"
        thread_state_manager.cleanup_thread(ch, ts)

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Leak Check Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
                {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()

        assert result["ok"] is True
        assert posted
        for p in posted:
            assert "[" not in p and "]" not in p, f"square bracket leak in message: {p}"
            assert "agent-100" not in p, f"internal agent ID leak in message: {p}"
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


@pytest.mark.anyio
async def test_disabled_agent_warning_has_no_brackets_or_internal_ids(tmp_path):
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_NO_LEAK_WARN", "26.0026"
        thread_state_manager.cleanup_thread(ch, ts)

        settings_manager.set_agent_enabled("agent-10003", False, save=False)

        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        wf_def = {
            "name": "Leak Warn Flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
                {"raw": "Sceptic", "clean": "Sceptic", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
            settings_manager.set_agent_enabled("agent-10003", True, save=False)

        assert result["ok"] is True
        assert posted
        warning_msgs = [p for p in posted if "Warning" in p or "OFF" in p]
        assert warning_msgs
        for p in warning_msgs:
            assert "[" not in p and "]" not in p, f"square bracket leak in warning: {p}"
            assert "agent-100" not in p, f"internal agent ID leak in warning: {p}"
        for p in posted:
            assert "[" not in p and "]" not in p, f"square bracket leak in message: {p}"
            assert "agent-100" not in p, f"internal agent ID leak in message: {p}"
        thread_state_manager.cleanup_thread(ch, ts)
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 19. Same-line trailing prompt end-to-end
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_same_line_trailing_prompt_aborts_end_to_end(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = "C_SAME_LINE", "27.0027"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))

        d = await directive_parser.parse("/create_workflow_fixed my_flow Visionary please review this")
        acts = [a for a in d.actions if a.name == "create_workflow_fixed"]
        assert len(acts) == 1
        wf_def = acts[0].params.get("workflow_def", {})

        before_wid = settings_manager.get_active_workflow_id()
        ctx = _make_ctx(ch, ts, raw_text_cleaned=d.cleaned_prompt, actions=d.actions, modifiers=d.modifiers)
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        assert posted
        assert list((tmp_path / "workflows").glob("*.json")) == []
        assert settings_manager.get_active_workflow_id() == before_wid
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 20. Hyphen alias /create-workflow-fixed
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_hyphen_alias_create_workflow_fixed():
    d = await directive_parser.parse("/create-workflow-fixed HyphenFlow Visionary Sceptic")
    assert len(d.actions) == 1
    assert d.actions[0].name == "create_workflow_fixed"
    assert d.actions[0].origin == "slash"
    wf_def = d.actions[0].params["workflow_def"]
    assert wf_def["name"] == "HyphenFlow"
    assert [a["clean"] for a in wf_def["raw_agents"]] == ["Visionary", "Sceptic"]


# ---------------------------------------------------------------------------
# 21. Empty bracket agent token renders (empty) placeholder
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize("raw_cmd", [
    "/create_workflow_fixed EmptyBrk []",
    "/create_workflow_fixed EmptyBrk /[]",
])
async def test_empty_bracket_agent_token_renders_empty_placeholder(tmp_path, raw_cmd):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        ch, ts = f"C_EMPTY_BRK_{abs(hash(raw_cmd)) % 10000}", "28.0028"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        matched, wf_def, cleaned = parse_create_workflow_fixed("/create_workflow_fixed", raw_cmd)
        assert matched is True
        ctx = _make_ctx(ch, ts, raw_text_cleaned=cleaned)
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "invalid_agents"
        assert posted
        all_text = "\n".join(posted)
        assert "`(empty)`" in all_text
        assert "``" not in all_text
        for p in posted:
            assert "[" not in p and "]" not in p, f"bracket leak: {p}"
        assert list((tmp_path / "workflows").glob("*.json")) == []
    finally:
        settings_manager.restore_paths(prev_paths)


# ---------------------------------------------------------------------------
# 22. Secondary display-name collision branch (distinct slug)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_existing_custom_workflow_display_name_collision_distinct_id(tmp_path):
    from config_store.agent_settings import settings_manager

    prev_paths = settings_manager.snapshot_paths()
    settings_manager.configure_paths(
        workflows_dir=tmp_path / "workflows",
        engine_workflows_dir=tmp_path / "engine_workflows",
        agent_state_file=tmp_path / "agent_state.json",
    )
    try:
        # Seed a custom workflow whose id differs from the slug of the colliding name
        existing = {
            "id": "custom_preset_id",
            "name": "Existing Flow",
            "mode": "fixed",
            "fixed_config": {"chain": ["agent-10001"]},
        }
        (tmp_path / "workflows").mkdir(parents=True, exist_ok=True)
        (tmp_path / "workflows" / "custom_preset_id.json").write_text(_json.dumps(existing), encoding="utf-8")

        ch, ts = "C_COLLISION_DISTINCT", "29.0029"
        posted: list[str] = []
        configure_post_system_message(await _capture_post(posted))
        wf_def = {
            "name": "existing flow",
            "raw_agents": [
                {"raw": "Visionary", "clean": "Visionary", "bracketed": False, "is_slack_token": False},
            ],
            "parse_error": None,
        }
        ctx = _make_ctx(ch, ts, raw_text_cleaned="")
        ctx.actions = [ActionDirective(name="create_workflow_fixed", params={"workflow_def": wf_def}, origin="slash")]
        try:
            result = await create_workflow_fixed_run(ctx, {"workflow_def": wf_def})
        finally:
            reset_post_system_message()
        assert result["ok"] is False
        assert result["reason"] == "workflow_already_exists"
        assert posted
        # Original file untouched
        data = _json.loads((tmp_path / "workflows" / "custom_preset_id.json").read_text(encoding="utf-8"))
        assert data["id"] == "custom_preset_id"
        assert data["name"] == "Existing Flow"
        # No new file created
        assert not (tmp_path / "workflows" / "existing_flow.json").exists()
    finally:
        settings_manager.restore_paths(prev_paths)
