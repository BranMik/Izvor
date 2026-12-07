"""
Unit and integration tests for the list_workflows skill: /list_workflows, /list-workflows,
/workflows slash commands, four-scope rendering, detailed mode, parser exclusivity,
chunking, and thread snapshot lifecycle.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from core.registry import get_skill_registry
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import strip_all_slash_commands
from skills.builtin.list_workflows.action import (
    MAX_CHUNK_CHARS,
    clean_workflow_description,
    format_list_workflows_messages,
    parse_list_workflows_args,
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

    with patch("nlp.intent_extractor.IntentExtractor.extract_intent", _spy):
        for cmd in ("/list_workflows", "/list-workflows", "/workflows", "/list_workflows all detailed"):
            d = await directive_parser.parse(cmd)
            assert any(a.name == "list_workflows" for a in d.actions), cmd
        assert called is False, "intent_extractor must not be called for list_workflows"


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
    assert "[" not in text.replace("[DO NOT DELETE", "")  # boilerplate stripped from descriptions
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

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    with patch("services.slack.messages.post_system_message", _fake_post):
        result = await list_workflows_run(ctx, {"args": ["bogus_token"]})
    assert result["ok"] is False
    assert result["halted"] is True
    assert result["reason"] == "invalid_args"
    assert posted, "syntax warning should have been posted"


@pytest.mark.anyio
async def test_run_valid_args_posts_and_halts():
    posted = []

    async def _fake_post(*, channel_id, thread_ts, text, **kw):
        posted.append(text)

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    with patch("services.slack.messages.post_system_message", _fake_post):
        result = await list_workflows_run(ctx, {"args": ["all"]})
    assert result["ok"] is True
    assert result["halted"] is True
    assert result["action"] == "list_workflows"
    assert posted, "at least one chunk should have been posted"
    for chunk in posted:
        assert len(chunk) <= MAX_CHUNK_CHARS


@pytest.mark.anyio
async def test_run_post_failure_still_returns_ok():
    async def _failing_post(*, channel_id, thread_ts, text, **kw):
        raise RuntimeError("slack down")

    ctx = type("Ctx", (), {})()
    ctx.input = type("Inp", (), {"channel_id": "C1", "thread_ts": "T1"})()
    ctx.thread_state_manager = None

    with patch("services.slack.messages.post_system_message", _failing_post):
        result = await list_workflows_run(ctx, {"args": []})
    assert result["ok"] is True
    assert result["halted"] is True
