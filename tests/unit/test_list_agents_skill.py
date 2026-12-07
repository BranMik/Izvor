"""
Unit and integration tests for the list_agents skill: /list_agents, /list-agents, /agents
slash commands, five-scope rendering, detailed mode, dynamic description extraction,
multi-message chunking, parser exclusivity, and validation-stage snapshot ordering.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import pytest

from core.models import ActionDirective
from core.registry import get_skill_registry
from orchestration.turn_pipeline import TurnContext
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import strip_all_slash_commands
from skills.builtin.list_agents.action import (
    MAX_CHUNK_CHARS,
    extract_agent_description,
    extract_first_sentence,
    format_list_agents_messages,
    parse_list_agents_args,
    run as list_agents_run,
)

skill_registry = get_skill_registry()

ROOT_DIR = Path(__file__).resolve().parents[2]
PERSONAS_DIR = ROOT_DIR / "config" / "personas"
SYSTEM_AGENTS_DIR = ROOT_DIR / "engine" / "prompts" / "system_agents"


@pytest.fixture(autouse=True)
def reload_skills():
    skill_registry.reload()


# ---------------------------------------------------------------------------
# 1. Registry discovery
# ---------------------------------------------------------------------------


def test_list_agents_registered():
    sk = skill_registry.get("list_agents")
    assert sk is not None
    assert sk.name == "list_agents"
    assert sk.display_name == "List Agents"
    assert sk.scope == "orchestrator"
    assert sk.triggers.get("auto_detect") is False
    assert sk.triggers.get("arg_type") == "token_list"
    assert sk.triggers.get("max_tokens") == 2
    assert sk.triggers.get("param_name") == "args"
    assert sk.requires_admin is False
    assert sk.action_handler is not None
    slash = sk.triggers.get("slash", [])
    assert "/list_agents" in slash
    assert "/list-agents" in slash
    assert "/agents" in slash
    allowed = {str(t).lower() for t in sk.triggers.get("allowed_tokens", [])}
    assert {"thread", "workflow", "active", "system", "all", "detailed", "detail", "details"} <= allowed


def test_list_agents_subprocess_circular_import_safety():
    """Importing services.slack.messages before skills.registry must not fail."""
    code = (
        "import sys; sys.path.insert(0, '.');"
        "import services.slack.messages;"
        "from skills.registry import SkillRegistry;"
        "r = SkillRegistry(); r.reload();"
        "assert r.get('list_agents') is not None;"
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
# 2. parse_list_agents_args
# ---------------------------------------------------------------------------


def test_parse_list_agents_args_defaults_and_scopes():
    assert parse_list_agents_args(None) == ("thread", False, [])
    assert parse_list_agents_args([]) == ("thread", False, [])
    for scope in ("thread", "workflow", "active", "system", "all"):
        s, d, inv = parse_list_agents_args([scope])
        assert s == scope and d is False and inv == []


def test_parse_list_agents_args_detailed_aliases_order_independent():
    for alias in ("detailed", "detail", "details"):
        assert parse_list_agents_args(["all", alias]) == ("all", True, [])
        assert parse_list_agents_args([alias, "all"]) == ("all", True, [])
    assert parse_list_agents_args(["detailed"]) == ("thread", True, [])


def test_parse_list_agents_args_conflicts_and_unknown():
    s, d, inv = parse_list_agents_args(["thread", "all"])
    assert s == "thread" and "all" in inv
    s, d, inv = parse_list_agents_args(["bogus"])
    assert inv == ["bogus"]
    # Bracketed tokens are stripped
    assert parse_list_agents_args(["[all]", "[detailed]"]) == ("all", True, [])


# ---------------------------------------------------------------------------
# 3. Directive parser exclusivity (zero LLM calls)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_list_agents_skips_intent_extractor():
    from unittest.mock import patch

    called = False

    async def _spy(*a, **kw):
        nonlocal called
        called = True
        return None

    with patch("nlp.intent_extractor.IntentExtractor.extract_intent", _spy):
        for cmd in ("/list_agents", "/list-agents", "/agents", "/list_agents all detailed"):
            d = await directive_parser.parse(cmd)
            assert any(a.name == "list_agents" for a in d.actions), cmd
        assert called is False, "intent_extractor must not be called for list_agents"


@pytest.mark.anyio
async def test_directive_parser_list_agents_does_not_consume_agent_tags():
    d = await directive_parser.parse("/list_agents [SecurityArchitect]")
    assert any(a.name == "list_agents" for a in d.actions)
    assert "[SecurityArchitect]" in d.cleaned_prompt

    stripped = strip_all_slash_commands("/list_agents all detailed [Visionary] please")
    assert "[Visionary]" in stripped
    assert "please" in stripped


# ---------------------------------------------------------------------------
# 4. extract_agent_description
# ---------------------------------------------------------------------------


def test_extract_first_sentence_basic_and_truncation():
    assert extract_first_sentence("Hello world. Second sentence.") == "Hello world."
    assert extract_first_sentence("No period here") == "No period here"
    long_text = "Word " * 100 + ". Tail."
    result = extract_first_sentence(long_text, max_chars=240)
    assert len(result) <= 243  # 240 + "..."
    assert result.endswith("...")


def test_extract_agent_description_real_persona_cognitive_objective():
    desc = extract_agent_description("agent-10006", is_system=False, personas_dir=PERSONAS_DIR)
    assert "resource-allocation efficiency" in desc or "ROI" in desc or "unit economics" in desc.lower()
    assert len(desc) <= 243


def test_extract_agent_description_system_task_objective():
    desc = extract_agent_description("Challenger", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR)
    assert "stress-test" in desc.lower() or "dialectical" in desc.lower()
    desc_scribe = extract_agent_description(
        "DiscussionScribe", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR
    )
    assert desc_scribe and desc_scribe != "No description available."


def test_extract_agent_description_custom_fallback_and_missing():
    # Custom persona without XML tags -> role= fallback or first prose sentence
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "agent-99999.md"
        p.write_text(
            '<agent_specification id="agent-99999" role="Custom Test Role">\nSome prose here.\n</agent_specification>',
            encoding="utf-8",
        )
        desc = extract_agent_description("agent-99999", is_system=False, personas_dir=Path(td))
        assert "Custom Test Role" in desc

    # Missing file
    desc_missing = extract_agent_description("agent-00000", is_system=False, personas_dir=PERSONAS_DIR)
    assert desc_missing == "No description available."


# ---------------------------------------------------------------------------
# 5. Scope rendering (compact & detailed)
# ---------------------------------------------------------------------------


def test_format_thread_scope_compact():
    msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(msgs) == 1
    text = msgs[0]
    assert "THREAD AGENTS" in text
    assert "[" not in text and "]" not in text
    assert "agent-100" not in text


def test_format_workflow_scope_shows_all_chain_members():
    msgs = format_list_agents_messages(scope="workflow", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(msgs) == 1
    assert "WORKFLOW" in msgs[0]


def test_format_active_scope_lists_enabled():
    msgs = format_list_agents_messages(scope="active", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(msgs) == 1
    assert "ACTIVE" in msgs[0]


def test_format_system_scope_lists_system_agents():
    msgs = format_list_agents_messages(scope="system", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(msgs) == 1
    text = msgs[0]
    assert "SYSTEM" in text
    assert "Challenger" in text or "Arbitrator" in text


def test_format_all_scope_compact_and_detailed():
    compact = format_list_agents_messages(scope="all", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(compact) == 1
    detailed = format_list_agents_messages(scope="all", detailed=True, channel_id="C1", thread_ts="T1")
    assert len(detailed) >= 2  # >10 agents -> chunked
    for chunk in detailed:
        assert len(chunk) <= MAX_CHUNK_CHARS
        assert "[" not in chunk and "]" not in chunk
        assert "agent-100" not in chunk
    # Part labels
    assert "(Part 1/" in detailed[0]
    assert "(Part " in detailed[-1]
    # Usage hint on final chunk
    assert "/list_agents" in detailed[-1]


def test_format_detailed_shows_model_skills_objective():
    msgs = format_list_agents_messages(scope="active", detailed=True, channel_id="C1", thread_ts="T1")
    assert len(msgs) >= 1
    text = "\n".join(msgs)
    assert "Model:" in text
    assert "Skills:" in text
    # At least one agent should have a description line
    assert "↳" in text


def test_format_thread_scope_with_exclusions():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_EXCL_TEST", "9999.0001"
    thread_state_manager.set_excluded_agents(ch, ts, ["agent-10001"])
    thread_state_manager.set_included_agents(ch, ts, ["agent-10002"])
    try:
        msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id=ch, thread_ts=ts)
        text = msgs[0]
        assert "excluded in thread" in text.lower()
        assert "included in thread" in text.lower() or "Included" in text
    finally:
        thread_state_manager.set_excluded_agents(ch, ts, [])
        thread_state_manager.set_included_agents(ch, ts, [])


# ---------------------------------------------------------------------------
# 6. Multi-message chunking & run() posting
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_run_posts_chunks_sequentially_and_halts():
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    posted: list[dict] = []

    async def _capture(channel_id, thread_ts, text, **kw):
        posted.append({"channel_id": channel_id, "thread_ts": thread_ts, "text": text})
        return {"ok": True, "ts": "1.0"}

    configure_post_system_message(_capture)
    try:
        ctx = SimpleNamespace(
            input=SimpleNamespace(channel_id="C_CHUNK", thread_ts="9998.0001"),
        )
        result = await list_agents_run(ctx, {"args": ["all", "detailed"]})
        assert result == {"ok": True, "halted": True, "action": "list_agents"}
        assert len(posted) >= 2
        for p in posted:
            assert len(p["text"]) <= MAX_CHUNK_CHARS
            assert "[" not in p["text"] and "]" not in p["text"]
    finally:
        reset_post_system_message()


@pytest.mark.anyio
async def test_run_invalid_tokens_posts_hint_and_halts():
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    posted: list[str] = []

    async def _capture(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture)
    try:
        ctx = SimpleNamespace(input=SimpleNamespace(channel_id="C_BAD", thread_ts="9997.0001"))
        result = await list_agents_run(ctx, {"args": ["bogus"]})
        assert result["halted"] is True
        assert len(posted) == 1
        assert "Invalid" in posted[0]
        assert "bogus" in posted[0]
    finally:
        reset_post_system_message()


# ---------------------------------------------------------------------------
# 7. ValidationStage: snapshot not locked on read-only directive
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_validation_stage_list_agents_does_not_lock_workflow_snapshot():
    """Running /list_agents on a fresh thread must NOT create a workflow snapshot."""
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_SNAP_TEST", "8888.0001"
    # Ensure clean state
    assert thread_state_manager.get_workflow_snapshot(ch, ts) is None

    ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/list_agents")
    ctx.raw_text_cleaned = ""
    ctx.actions = [ActionDirective(name="list_agents", params={"args": ["thread"]})]
    ctx.modifiers = {}
    ctx.attachments = []
    ctx.excluded_agents = []
    ctx.included_agents = []

    from services.slack.messages import configure_post_system_message, reset_post_system_message

    async def _noop_post(**kw):
        return {"ok": True}

    configure_post_system_message(_noop_post)
    deps = SimpleNamespace(post_system_message_fn=_noop_post)
    stage = ValidationStage(deps)
    try:
        result = await stage.stage_validate_and_parse(ctx)
        # Should halt (list_agents action handler runs) without locking snapshot
        assert result is not None and result.get("halted") is True
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None, (
            "workflow snapshot must NOT be locked when a read-only directive halts the turn"
        )
    finally:
        reset_post_system_message()
