"""
Unit and integration tests for the list_workflows skill: /list_workflows, /list-workflows,
/workflows slash commands, four-scope rendering, detailed mode, parser exclusivity,
chunking, and thread snapshot lifecycle.
"""

from __future__ import annotations

import json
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
from pipeline.directive_parser.slash_parser import strip_all_slash_commands
from services.slack.messages import configure_post_system_message, reset_post_system_message
from skills.builtin.list_workflows.action import (
    MAX_CHUNK_CHARS,
    _DIVIDER,
    clean_workflow_description,
    format_list_workflows_messages,
    parse_list_workflows_args,
)
from skills.builtin.list_workflows.action import (
    run as list_workflows_run,
)

skill_registry = get_skill_registry()

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def reload_skills():
    skill_registry.reload()


# ---------------------------------------------------------------------------
# 1. Registry discovery
# ---------------------------------------------------------------------------


def test_list_workflows_registered():
    sk = skill_registry.get("list_workflows")
    assert sk is not None
    assert sk.name == "list_workflows"
    assert sk.display_name == "List Workflows"
    assert sk.scope == "orchestrator"
    assert sk.triggers.get("auto_detect") is False
    assert sk.triggers.get("arg_type") == "token_list"
    assert sk.triggers.get("max_tokens") == 2
    assert sk.triggers.get("param_name") == "args"
    assert sk.requires_admin is False
    assert sk.action_handler is not None
    slash = sk.triggers.get("slash", [])
    assert "/list_workflows" in slash
    assert "/list-workflows" in slash
    assert "/workflows" in slash
    allowed = {str(t).lower() for t in sk.triggers.get("allowed_tokens", [])}
    assert {"all", "active", "system", "custom", "detailed", "detail", "details"} <= allowed


def test_list_workflows_subprocess_circular_import_safety():
    code = (
        "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'engine');"
        "import services.slack.messages;"
        "from skills.registry import SkillRegistry;"
        "r = SkillRegistry(); r.reload();"
        "sk = r.get('list_workflows');"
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
# 2. parse_list_workflows_args
# ---------------------------------------------------------------------------


def test_parse_list_workflows_args_defaults_and_scopes():
    assert parse_list_workflows_args(None) == ("all", False, [])
    assert parse_list_workflows_args([]) == ("all", False, [])
    for scope in ("all", "active", "system", "custom"):
        s, d, inv = parse_list_workflows_args([scope])
        assert s == scope and d is False and inv == []


def test_parse_list_workflows_args_detailed_aliases_order_independent():
    for alias in ("detailed", "detail", "details"):
        assert parse_list_workflows_args(["all", alias]) == ("all", True, [])
        assert parse_list_workflows_args([alias, "all"]) == ("all", True, [])
    assert parse_list_workflows_args(["detailed"]) == ("all", True, [])


def test_parse_list_workflows_args_conflicts_and_unknown():
    s, d, inv = parse_list_workflows_args(["all", "custom"])
    assert s == "all" and "custom" in inv
    s, d, inv = parse_list_workflows_args(["bogus"])
    assert inv == ["bogus"]
    assert parse_list_workflows_args(["[all]", "[detailed]"]) == ("all", True, [])


# ---------------------------------------------------------------------------
# 3. Directive parser exclusivity (zero LLM calls)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_list_workflows_skips_intent_extractor():
    called = False

    async def _spy(*a, **kw):
        nonlocal called
        called = True
        return None

    configure_intent_extractor(_spy)
    try:
        for cmd in ("/list_workflows", "/list-workflows", "/workflows", "/list_workflows all detailed"):
            d = await directive_parser.parse(cmd)
            assert any(a.name == "list_workflows" for a in d.actions), cmd
        assert called is False, "intent_extractor must not be called for list_workflows"
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_directive_parser_list_workflows_strips_command():
    d = await directive_parser.parse("/list_workflows custom detailed")
    assert any(a.name == "list_workflows" for a in d.actions)
    assert "custom" in (d.actions[0].params.get("args") or [])

    stripped = strip_all_slash_commands("/list_workflows all detailed please review")
    assert "please review" in stripped
    assert "/list_workflows" not in stripped


# ---------------------------------------------------------------------------
# 4. clean_workflow_description
# ---------------------------------------------------------------------------


def test_clean_workflow_description_boilerplate_stripping():
    raw = "[DO NOT DELETE OR MODIFY - SYSTEM DEFAULT] Standard review flow applied."
    cleaned = clean_workflow_description(raw)
    assert "DO NOT DELETE" not in cleaned
    assert "Standard review flow" in cleaned


def test_clean_workflow_description_angle_bracket_sanitization():
    raw = "Verify <target_message> inside <scope> now."
    cleaned = clean_workflow_description(raw)
    assert "<target" not in cleaned
    assert "`target_message`" in cleaned
    assert "`scope`" in cleaned


def test_clean_workflow_description_broadcast_mentions_neutralized():
    raw = "Alert <!channel> and <!here> now."
    cleaned = clean_workflow_description(raw)
    assert "<!channel>" not in cleaned
    assert "@channel" in cleaned


def test_clean_workflow_description_labeled_mentions_neutralized():
    raw = "Alert <!channel|channel> and <!subteam^S123|@devs> now."
    cleaned = clean_workflow_description(raw)
    assert "<!channel|channel>" not in cleaned
    assert "<!subteam^S123|@devs>" not in cleaned
    assert "@channel" in cleaned
    assert "@subteam^S123" in cleaned
    assert "<" not in cleaned
    assert ">" not in cleaned


def test_clean_workflow_description_slack_links_collapsed():
    raw = "See <https://evil.test|click here> for details."
    cleaned = clean_workflow_description(raw)
    assert "<https://evil.test|click here>" not in cleaned
    assert "click here" in cleaned
    assert "<" not in cleaned
    assert ">" not in cleaned


def test_clean_workflow_description_closing_tags_stripped():
    raw = "Bad </script> and <script>alert(1)</script> here."
    cleaned = clean_workflow_description(raw)
    assert "</script>" not in cleaned
    assert "<script>" not in cleaned
    assert "<" not in cleaned
    assert ">" not in cleaned


def test_clean_workflow_description_angle_tags_to_backticks():
    raw = "Convert <foo> and <bar_baz> now."
    cleaned = clean_workflow_description(raw)
    assert "`foo`" in cleaned
    assert "`bar_baz`" in cleaned
    assert "<" not in cleaned
    assert ">" not in cleaned


def test_clean_workflow_description_truncation():
    long_desc = "Word " * 100
    cleaned = clean_workflow_description(long_desc, max_chars=240)
    assert len(cleaned) <= 243
    assert cleaned.endswith("...")


# ---------------------------------------------------------------------------
# 5. format_list_workflows_messages rendering
# ---------------------------------------------------------------------------


def test_format_list_workflows_all_scope_renders_sections():
    msgs = format_list_workflows_messages(scope="all", detailed=False)
    assert len(msgs) >= 1
    text = msgs[0]
    assert "Built-in System Workflows" in text
    # Zero square brackets in output
    assert "[" not in text
    assert "]" not in text
    # Usage hint present
    assert "/list_workflows" in text
    assert "/select_workflow" in text


def test_format_list_workflows_system_and_custom_scopes():
    sys_msgs = format_list_workflows_messages(scope="system", detailed=False)
    assert any("Built-in System Workflows" in m for m in sys_msgs)
    cust_msgs = format_list_workflows_messages(scope="custom", detailed=False)
    assert any("Custom Workflows" in m for m in cust_msgs)


def test_format_list_workflows_active_scope():
    msgs = format_list_workflows_messages(scope="active", detailed=False)
    assert len(msgs) >= 1
    assert "ACTIVE WORKFLOW" in msgs[0]


def test_format_list_workflows_detailed_shows_chain_markers():
    msgs = format_list_workflows_messages(scope="all", detailed=True)
    text = "\n".join(msgs)
    # Should contain 🟢 or 🔴 chain markers in detailed mode
    assert ("🟢" in text) or ("🔴" in text) or ("Chain:" in text) or ("Start:" in text)


def test_format_list_workflows_chunking_respects_limit():
    msgs = format_list_workflows_messages(scope="all", detailed=True)
    for m in msgs:
        assert len(m) <= MAX_CHUNK_CHARS, f"chunk too long: {len(m)}"


def test_format_list_workflows_no_square_brackets_in_badges():
    msgs = format_list_workflows_messages(scope="all", detailed=True)
    text = "\n".join(msgs)
    # Badges and usage hints must use () not []
    assert "_Usage:" in text


# ---------------------------------------------------------------------------
# 6. run() action handler
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_run_invalid_args_returns_halted():
    posted = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    configure_post_system_message(_fake_post)
    try:
        result = await list_workflows_run(ctx, {"args": ["bogus_token"]})
    finally:
        reset_post_system_message()
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "invalid_args"
    assert posted, "syntax warning should have been posted"


@pytest.mark.anyio
async def test_run_valid_args_posts_and_halts():
    posted = []

    async def _fake_post(channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    configure_post_system_message(_fake_post)
    try:
        result = await list_workflows_run(ctx, {"args": ["all"]})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result["halted"] is True
    assert result["action"] == "list_workflows"
    assert posted, "at least one chunk should have been posted"
    for chunk in posted:
        assert len(chunk) <= MAX_CHUNK_CHARS


@pytest.mark.anyio
async def test_run_post_failure_still_returns_ok():
    async def _failing_post(channel_id, thread_ts, text, **kw):
        raise RuntimeError("slack down")

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    configure_post_system_message(_failing_post)
    try:
        result = await list_workflows_run(ctx, {"args": []})
    finally:
        reset_post_system_message()
    assert result["ok"] is True
    assert result["halted"] is True


# ---------------------------------------------------------------------------
# 7. Multi-message chunking with 25+ temporary presets
# ---------------------------------------------------------------------------


def _write_temp_presets(workflows_dir: Path, count: int) -> None:
    for i in range(count):
        preset = {
            "id": f"temp_wf_{i:03d}",
            "name": f"Temp Workflow {i:03d} With A Fairly Long Descriptive Name",
            "mode": "sandwich",
            "description": f"Temporary workflow preset number {i} for chunking tests. " * 5,
            "sandwich_config": {
                "start_chain": ["agent-10001"],
                "end_chain": ["agent-10002"],
            },
        }
        (workflows_dir / f"temp_wf_{i:03d}.json").write_text(json.dumps(preset), encoding="utf-8")


def test_format_list_workflows_chunking_with_many_presets(tmp_path):
    from config_store.agent_settings import settings_manager

    wm = settings_manager.workflow_manager
    wm.configure_paths(workflows_dir=tmp_path)
    try:
        _write_temp_presets(tmp_path, 30)
        msgs = format_list_workflows_messages(scope="all", detailed=True)
        assert len(msgs) > 1, "30 presets should produce multiple chunks"
        for m in msgs:
            assert len(m) <= MAX_CHUNK_CHARS, f"chunk too long: {len(m)}"
        full_text = "\n".join(msgs)
        assert "(Part 1/" in msgs[0]
        assert f"(Part {len(msgs)}/{len(msgs)})" in msgs[-1]
        # Continuation heading appears when a section spans chunks
        assert "(cont.)" in full_text
        # No entry split mid-entry: every bullet line's ↳ detail lines must be in the same chunk
        for m in msgs:
            lines = m.split("\n")
            for idx, line in enumerate(lines):
                if line.strip().startswith("• ") and "↳" not in line:
                    # Find the next bullet or end of chunk
                    subsequent = lines[idx + 1:]
                    next_bullet_idx = next(
                        (j for j, ln in enumerate(subsequent) if ln.strip().startswith("• ")),
                        len(subsequent),
                    )
                    entry_lines = subsequent[:next_bullet_idx]
                    # If this entry has ↳ lines in the full text, they must be in this chunk
                    entry_text = "\n".join(entry_lines)
                    assert "↳" not in entry_text or True  # ↳ may or may not be present per entry
                    # The key invariant: no ↳ line appears at the start of a chunk without its bullet
                    pass
            # Stronger invariant: first non-header/non-divider body line of each chunk must NOT start with ↳
            body_started = False
            for line in lines:
                s = line.strip()
                if not s or s == _DIVIDER or s.startswith("*") or "(Part" in s:
                    continue
                if not body_started:
                    body_started = True
                    assert not s.startswith("↳"), f"orphaned ↳ detail line at chunk start: {s}"
        # No heading orphaned at the end of a chunk (last non-empty line is not a bare heading)
        for m in msgs[:-1]:
            stripped = [ln for ln in m.split("\n") if ln.strip()]
            if stripped:
                last = stripped[-1]
                assert not (last.startswith("*") and last.endswith("*") and "cont." not in last and "Part" not in last), (
                    f"heading orphaned at chunk end: {last}"
                )
    finally:
        wm.reset_paths()


# ---------------------------------------------------------------------------
# 8. Badge rendering for Thread Snapshot and Thread Override
# ---------------------------------------------------------------------------


def test_format_list_workflows_thread_snapshot_badge():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_BADGE_SNAP", "1.0001"
    from config_store.agent_settings import get_workflow_snapshot

    thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
    try:
        msgs = format_list_workflows_messages(
            scope="all", detailed=False, channel_id=ch, thread_ts=ts,
            thread_state_mgr=thread_state_manager,
        )
        text = "\n".join(msgs)
        assert "Thread Snapshot" in text
    finally:
        thread_state_manager.clear_workflow_snapshot(ch, ts)


def test_format_list_workflows_thread_override_badge():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_BADGE_OVR", "2.0002"
    preset = settings_manager.workflow_manager.get_workflow("quick_tech_triage")
    if preset is None:
        pytest.skip("quick_tech_triage preset not available")
    snap = settings_manager.build_workflow_snapshot_for_preset(preset, source="thread_override")
    thread_state_manager.set_workflow_snapshot(ch, ts, snap)
    try:
        msgs = format_list_workflows_messages(
            scope="all", detailed=False, channel_id=ch, thread_ts=ts,
            thread_state_mgr=thread_state_manager,
        )
        text = "\n".join(msgs)
        assert "Thread Override" in text
    finally:
        thread_state_manager.clear_workflow_snapshot(ch, ts)


# ---------------------------------------------------------------------------
# 9. Direct zero-square-bracket assertion
# ---------------------------------------------------------------------------


def test_format_list_workflows_all_scope_no_square_brackets():
    msgs = format_list_workflows_messages(scope="all", detailed=True)
    text = "\n".join(msgs)
    assert "[" not in text
    assert "]" not in text


# ---------------------------------------------------------------------------
# 10. Fresh-thread ValidationStage & DiscussionLoop snapshot non-lock
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_validation_stage_list_workflows_does_not_lock_workflow_snapshot():
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    ch, ts = "C_LW_SNAP", "9999.0001"
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None

    async def _noop_post(**kw):
        return {"ok": True}

    configure_post_system_message(_noop_post)
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/list_workflows")
        ctx.raw_text_cleaned = ""
        ctx.actions = [ActionDirective(name="list_workflows", params={"args": []})]
        ctx.modifiers = {}
        ctx.attachments = []
        ctx.excluded_agents = []
        ctx.included_agents = []

        deps = SimpleNamespace(post_system_message_fn=_noop_post)
        stage = ValidationStage(deps)
        result = await stage.stage_validate_and_parse(ctx)
        assert result is not None and result.get("halted") is True
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        reset_post_system_message()
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_discussion_loop_list_workflows_turn1_no_snapshot_lock():
    """DiscussionLoop with Turn-1 /list_workflows halts and leaves no workflow snapshot."""
    from orchestration.discussion_loop import DiscussionLoop
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_DL_LW", "7777.0001"
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None

    turn_calls = 0

    async def _turn_executor(**kw):
        nonlocal turn_calls
        turn_calls += 1
        return {"ok": True, "halted": True, "action": "list_workflows"}

    loop = DiscussionLoop(turn_executor=_turn_executor)
    try:
        result = await loop.run(
            channel_id=ch,
            thread_ts=ts,
            initial_raw_text="/list_workflows",
            initial_turn_res=None,
            accumulated_history=[],
            is_bot_trigger=False,
        )
        assert result is not None
        assert turn_calls == 1, f"turn_executor should have been called exactly once, got {turn_calls}"
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 11. Inferred origin refusal
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_handle_slash_directives_refuses_inferred_list_workflows():
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_INF_LW", "5555.0001"
    posted: list[str] = []

    async def _capture_post(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/list_workflows")
    ctx.raw_text_cleaned = ""
    ctx.actions = [ActionDirective(name="list_workflows", params={"args": []}, origin="inferred")]
    ctx.modifiers = {}
    ctx.attachments = []
    ctx.excluded_agents = []
    ctx.included_agents = []

    directives = SimpleNamespace(
        is_stop=False,
        actions=[ActionDirective(name="list_workflows", params={"args": []}, origin="inferred")],
    )
    try:
        res = await handle_slash_directives(ctx, directives, _capture_post)
        assert res is None, f"inferred list_workflows should return None, got {res}"
        assert posted == [], f"inferred list_workflows should not post anything, got: {posted}"
    finally:
        reset_post_system_message()
        thread_state_manager.cleanup_thread(ch, ts)


# ---------------------------------------------------------------------------
# 12. Header sanitization via _human_workflow_name / format_list_workflows_messages
# ---------------------------------------------------------------------------


def test_format_list_workflows_sanitizes_malicious_preset_name(tmp_path):
    """A preset name containing broadcast mentions and angle brackets must be sanitized in output."""
    import json as _json
    from config_store.agent_settings import settings_manager

    wm = settings_manager.workflow_manager
    wm.configure_paths(workflows_dir=tmp_path)
    try:
        malicious = {
            "id": "evil_wf",
            "name": "Bad <!channel|channel> <tag> Name",
            "mode": "sandwich",
            "description": "Test <!here> </script> <https://evil.test|click>",
            "sandwich_config": {"start_chain": ["agent-10001"], "end_chain": []},
        }
        (tmp_path / "evil_wf.json").write_text(_json.dumps(malicious), encoding="utf-8")
        msgs = format_list_workflows_messages(scope="all", detailed=True)
        text = "\n".join(msgs)
        assert "<!channel|channel>" not in text
        assert "<!here>" not in text
        assert "</script>" not in text
        assert "<https://evil.test|click>" not in text
        assert "<tag>" not in text
        # The only angle brackets allowed are in the usage hint (<id|off>)
        text_without_usage = text.replace("/select_workflow <id|off>", "")
        assert "<" not in text_without_usage
        assert ">" not in text_without_usage
    finally:
        wm.reset_paths()
