"""
Unit and integration tests for the select_workflow skill: /select_workflow, /select-workflow,
/workflow slash commands, parse_workflow_target, resolve_workflow_preset, thread_override
snapshot lifecycle, reset tokens, and parser integration.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from core.models import WorkflowPreset
from core.registry import get_skill_registry
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import (
    parse_workflow_target,
    strip_all_slash_commands,
)
from skills.builtin.select_workflow.action import (
    resolve_workflow_preset,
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

        def clear_workflow_snapshot(self, ch, ts):
            self.cleared = True
            self.snapshot = None

        def get_workflow_snapshot(self, ch, ts):
            return self.snapshot

        class discussion:
            @staticmethod
            def _update_fields(ch, ts, **kw):
                pass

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
