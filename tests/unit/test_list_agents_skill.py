"""
Unit and integration tests for the list_agents skill: /list_agents, /list-agents, /agents
slash commands, five-scope rendering, detailed mode, dynamic description extraction,
atomic multi-message chunking, parser exclusivity, and validation-stage snapshot ordering.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
        "import sys; sys.path.insert(0, '.'); sys.path.insert(0, 'engine');"
        "import services.slack.messages;"
        "from skills.registry import SkillRegistry;"
        "r = SkillRegistry(); r.reload();"
        "sk = r.get('list_agents');"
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
    assert parse_list_agents_args(["[all]", "[detailed]"]) == ("all", True, [])


# ---------------------------------------------------------------------------
# 3. Directive parser exclusivity (zero LLM calls)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_directive_parser_list_agents_skips_intent_extractor():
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
# 4. extract_first_sentence / extract_agent_description
# ---------------------------------------------------------------------------


def test_extract_first_sentence_basic_truncation_and_tag_sanitization():
    assert extract_first_sentence("Hello world. Second sentence.") == "Hello world."
    assert extract_first_sentence("No period here") == "No period here"
    long_text = "Word " * 100 + ". Tail."
    result = extract_first_sentence(long_text, max_chars=240)
    assert len(result) <= 243
    assert result.endswith("...")
    # Angle-bracket tags are backticked so Slack mrkdwn does not swallow them
    sanitized = extract_first_sentence("Verify <target_message_to_verify> inside <verification_scope> now.")
    assert "<target" not in sanitized
    assert "`target_message_to_verify`" in sanitized
    assert "`verification_scope`" in sanitized


def test_extract_agent_description_real_persona_cognitive_objective():
    desc = extract_agent_description("agent-10006", is_system=False, personas_dir=PERSONAS_DIR)
    assert "resource-allocation" in desc or "ROI" in desc or "unit economics" in desc.lower()
    assert len(desc) <= 243


def test_extract_agent_description_system_task_objective():
    desc = extract_agent_description("Challenger", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR)
    assert "stress-test" in desc.lower() or "dialectical" in desc.lower()
    desc_scribe = extract_agent_description("DiscussionScribe", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR)
    assert desc_scribe and desc_scribe != "No description available."
    desc_pricing = extract_agent_description("PricingAgent", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR)
    assert desc_pricing and desc_pricing != "No description available."


def test_extract_agent_description_internal_revisor_angle_bracket_sanitization():
    desc = extract_agent_description("InternalRevisor", is_system=True, system_agents_dir=SYSTEM_AGENTS_DIR)
    assert desc
    # No raw angle-bracket tag literals should survive
    assert not __import__("re").search(r"<[a-zA-Z]", desc), f"raw XML tag in description: {desc}"


def test_extract_agent_description_custom_fallback_and_missing():
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        # Custom persona with role= attribute
        p = Path(td) / "agent-99999.md"
        p.write_text(
            '<agent_specification id="agent-99999" role="Custom Test Role">\nSome prose here.\n</agent_specification>',
            encoding="utf-8",
        )
        desc = extract_agent_description("agent-99999", is_system=False, personas_dir=Path(td))
        assert "Custom Test Role" in desc

        # Plain-prose persona without XML tags or role attribute
        p2 = Path(td) / "agent-99998.md"
        p2.write_text("This agent does plain prose analysis without any tags.\nMore text.", encoding="utf-8")
        desc2 = extract_agent_description("agent-99998", is_system=False, personas_dir=Path(td))
        assert "plain prose analysis" in desc2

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


def test_format_all_scope_has_both_section_headings():
    compact = format_list_agents_messages(scope="all", detailed=False, channel_id="C1", thread_ts="T1")
    assert len(compact) == 1
    assert "*Debate Agents:*" in compact[0]
    assert "*⚙️ System Agents:*" in compact[0] or "*System Agents:*" in compact[0].replace("⚙️ ", "")

    detailed = format_list_agents_messages(scope="all", detailed=True, channel_id="C1", thread_ts="T1")
    all_text = "\n".join(detailed)
    assert "*Debate Agents:*" in all_text
    assert "System Agents" in all_text


def test_format_all_detailed_chunking_atomic_and_within_budget():
    msgs = format_list_agents_messages(scope="all", detailed=True, channel_id="C1", thread_ts="T1")
    assert len(msgs) >= 2  # >10 agents -> chunked
    divider = "━" * 30
    for i, chunk in enumerate(msgs):
        assert len(chunk) <= MAX_CHUNK_CHARS, f"chunk {i+1} exceeds {MAX_CHUNK_CHARS}: {len(chunk)}"
        assert "[" not in chunk and "]" not in chunk
        assert "agent-100" not in chunk
        # No orphaned agent continuation line right after the header divider
        lines = chunk.split("\n")
        if divider in lines:
            div_idx = lines.index(divider)
            if div_idx + 1 < len(lines):
                assert not lines[div_idx + 1].startswith("   ↳"), (
                    f"chunk {i+1} has orphaned ↳ line after divider"
                )
    assert "(Part 1/" in msgs[0]
    assert "/list_agents" in msgs[-1]  # usage hint on final chunk
    # Continuation headings must appear when a section spans chunks
    all_text = "\n".join(msgs)
    assert "(cont.):" in all_text, "expected at least one (cont.): continuation heading when a section spans chunks"


def test_format_char_budget_guarantee_all_chunks_within_limit():
    """Every emitted chunk (compact or detailed, single or multi) must be <= MAX_CHUNK_CHARS with no brackets."""
    for scope in ("thread", "workflow", "active", "system", "all"):
        for detailed in (False, True):
            msgs = format_list_agents_messages(scope=scope, detailed=detailed, channel_id="C1", thread_ts="T1")
            assert len(msgs) >= 1
            for chunk in msgs:
                assert len(chunk) <= MAX_CHUNK_CHARS, f"{scope} detailed={detailed}: chunk {len(chunk)} > {MAX_CHUNK_CHARS}"
                assert "[" not in chunk and "]" not in chunk
                assert "agent-100" not in chunk


def test_format_detailed_shows_model_skills_objective():
    msgs = format_list_agents_messages(scope="active", detailed=True, channel_id="C1", thread_ts="T1")
    text = "\n".join(msgs)
    assert "Model:" in text
    assert "Skills:" in text
    assert "↳" in text


def test_format_system_detailed_output_modes():
    msgs = format_list_agents_messages(scope="system", detailed=True, channel_id="C1", thread_ts="T1")
    text = msgs[0]
    # DiscussionScribe, InternalRevisor, PricingAgent are short-output; Challenger/Arbitrator are standard
    assert "Output: `short`" in text
    assert "Output: `standard`" in text


def test_format_thread_scope_with_exclusions_and_inclusions():
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_EXCL_TEST", "9999.0001"
    thread_state_manager.set_excluded_agents(ch, ts, ["agent-10001"])
    thread_state_manager.set_included_agents(ch, ts, ["agent-10008"])  # outside default_review_flow
    try:
        msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id=ch, thread_ts=ts)
        text = msgs[0]
        assert "excluded in thread" in text.lower()
        assert "Included in Thread" in text
        assert "agent-100" not in text
    finally:
        thread_state_manager.set_excluded_agents(ch, ts, [])
        thread_state_manager.set_included_agents(ch, ts, [])


def test_format_thread_scope_all_excluded_empty_state():
    from config_store.agent_settings import settings_manager
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_ALLEXCL", "9996.0001"
    snap = settings_manager.snapshot_state()
    try:
        enabled = list(settings_manager.get_enabled_agents())
        thread_state_manager.set_excluded_agents(ch, ts, enabled)
        msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id=ch, thread_ts=ts)
        text = msgs[0]
        assert "No agents available in this thread" in text
    finally:
        thread_state_manager.set_excluded_agents(ch, ts, [])
        settings_manager.restore_state(snap)


def test_format_fixed_mode_filters_disabled_agents_in_thread_but_not_workflow():
    from config_store.agent_settings import settings_manager

    snap = settings_manager.snapshot_state()
    try:
        # Disable agent-10001 in-memory
        settings_manager.set_agent_enabled("agent-10001", False, save=False)
        enabled = settings_manager.get_enabled_agents()
        assert "agent-10001" not in enabled

        from pipeline.entity_resolver import entity_resolver

        u = entity_resolver.get_username("agent-10001")

        thread_msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id="C_FIX", thread_ts="T_FIX")
        thread_text = "\n".join(thread_msgs)
        workflow_msgs = format_list_agents_messages(scope="workflow", detailed=False, channel_id="C_FIX", thread_ts="T_FIX")
        workflow_text = "\n".join(workflow_msgs)

        # In thread scope, disabled agent must NOT appear as an operational speaker
        assert f"`{u}`" not in thread_text, f"disabled agent {u} should be absent from thread scope"
        # In workflow scope, it SHOULD appear with OFF badge
        assert f"`{u}`" in workflow_text, f"disabled agent should appear in workflow scope: {u}"
        assert "(OFF)" in workflow_text
    finally:
        settings_manager.restore_state(snap)


def test_format_sandwich_and_scatter_gather_topologies():
    from config_store.agent_settings import settings_manager

    snap = settings_manager.snapshot_state()
    try:
        # Sandwich default — expect phase headings and human-readable workflow name
        settings_manager.apply_workflow("default_sandwich", save=False)
        msgs = format_list_agents_messages(scope="thread", detailed=False, channel_id="C_SW", thread_ts="T_SW")
        text = msgs[0]
        header = text.split("\n")[0]
        assert "THREAD AGENTS" in text
        assert "Workflow:" in header  # human-readable name in header
        assert "Start Chain" in text or "Middle Pool" in text or "End Chain" in text

        # Scatter-gather — expect Parallel Specialists / Synthesis Agent phases
        settings_manager.apply_workflow("parallel_dialectic_flow", save=False)
        msgs2 = format_list_agents_messages(scope="thread", detailed=False, channel_id="C_SG", thread_ts="T_SG")
        text2 = msgs2[0]
        header2 = text2.split("\n")[0]
        assert "THREAD AGENTS" in text2
        assert "Workflow:" in header2
        assert "Parallel Specialists" in text2 or "Synthesis Agent" in text2 or "Middle Pool" in text2
    finally:
        settings_manager.restore_state(snap)


def test_format_workflow_header_shows_human_readable_name():
    msgs = format_list_agents_messages(scope="workflow", detailed=False, channel_id="C1", thread_ts="T1")
    header = msgs[0].split("\n")[0]
    # Should contain a workflow name (not just raw id) — check it has backticked name + mode
    assert "Workflow:" in header
    assert "(" in header  # mode in parens


def test_format_thread_granted_skills_and_provenance_in_detailed():
    from services.thread_skills_store import thread_skills_manager

    ch, ts = "C_SKILLS", "9995.0001"
    try:
        # Thread-wide grant
        thread_skills_manager.grant_skills(ch, ts, ["web_research"])
        # Agent-specific grant
        thread_skills_manager.grant_agent_skills(ch, ts, "agent-10001", ["document_reader"])
        msgs = format_list_agents_messages(scope="active", detailed=True, channel_id=ch, thread_ts=ts)
        text = "\n".join(msgs)
        assert "(thread)" in text
        assert "web_research (thread)" in text or "document_reader (thread)" in text
    finally:
        thread_skills_manager.revoke_skills(ch, ts)


def test_format_provenance_badges_in_detailed():
    """Custom / Custom Override provenance badges render inside (...) in detailed mode."""
    msgs = format_list_agents_messages(scope="all", detailed=True, channel_id="C_PROV", thread_ts="T_PROV")
    text = "\n".join(msgs)
    # At least the badge mechanism must not leak raw brackets; provenance appears when sources differ from base
    assert "[" not in text and "]" not in text
    # If any custom agents exist in the test config, their badge should render
    from config_store.agent_settings import settings_manager

    sources = settings_manager.get_agent_sources()
    custom_keys = [k for k, v in sources.items() if v != "base"]
    for ck in custom_keys:
        from pipeline.entity_resolver import entity_resolver

        uname = entity_resolver.get_username(ck)
        assert f"`{uname}`" in text


# ---------------------------------------------------------------------------
# 6. run() posting & DI
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_run_posts_chunks_sequentially_and_halts():
    import litellm
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    posted: list[dict] = []
    llm_called = False

    async def _capture(channel_id, thread_ts, text, **kw):
        posted.append({"channel_id": channel_id, "thread_ts": thread_ts, "text": text})
        return {"ok": True, "ts": "1.0"}

    async def _llm_spy(*a, **kw):
        nonlocal llm_called
        llm_called = True
        raise AssertionError("litellm.acompletion must never be called by list_agents")

    original_acompletion = litellm.acompletion
    litellm.acompletion = _llm_spy  # DI swap on module attr (not monkeypatch.setattr on singleton)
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
        assert llm_called is False, "list_agents must make zero LLM calls"
    finally:
        litellm.acompletion = original_acompletion
        reset_post_system_message()


@pytest.mark.anyio
async def test_run_respects_ctx_thread_state_manager_di():
    """run() must use ctx.thread_state_manager when provided (DI wiring)."""
    from services.slack.messages import configure_post_system_message, reset_post_system_message

    posted: list[str] = []

    async def _capture(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture)

    class _FakeTSM:
        def get_workflow_snapshot(self, ch, ts):
            return {"workflow_id": "default_review_flow", "mode": "sandwich",
                    "sandwich_config": {"start_chain": [], "end_chain": []},
                    "fixed_config": {"chain": []}}

        def get_excluded_agents(self, ch, ts):
            return []

        def get_included_agents(self, ch, ts):
            return []

    try:
        ctx = SimpleNamespace(
            input=SimpleNamespace(channel_id="C_DI", thread_ts="9994.0001"),
            thread_state_manager=_FakeTSM(),
        )
        result = await list_agents_run(ctx, {"args": ["thread"]})
        assert result["halted"] is True
        assert len(posted) == 1
        assert "Thread Snapshot" in posted[0]  # proves the DI tsm was used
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
        assert result is not None and result.get("halted") is True
        assert thread_state_manager.get_workflow_snapshot(ch, ts) is None, (
            "workflow snapshot must NOT be locked when a read-only directive halts the turn"
        )
    finally:
        reset_post_system_message()


@pytest.mark.anyio
async def test_validation_stage_snapshotted_thread_shows_thread_snapshot():
    """When a thread already has a workflow snapshot, /list_agents thread shows 'Thread Snapshot'."""
    from config_store.agent_settings import get_workflow_snapshot
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_SNAP2", "8887.0001"
    thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())

    from services.slack.messages import configure_post_system_message, reset_post_system_message

    posted: list[str] = []

    async def _capture(channel_id, thread_ts, text, **kw):
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture)
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/list_agents thread")
        ctx.raw_text_cleaned = ""
        ctx.actions = [ActionDirective(name="list_agents", params={"args": ["thread"]})]
        ctx.modifiers = {}
        ctx.attachments = []
        ctx.excluded_agents = []
        ctx.included_agents = []

        deps = SimpleNamespace(post_system_message_fn=_capture)
        stage = ValidationStage(deps)
        result = await stage.stage_validate_and_parse(ctx)
        assert result is not None and result.get("halted") is True
        assert any("Thread Snapshot" in p for p in posted), f"expected Thread Snapshot in output: {posted}"
    finally:
        reset_post_system_message()
