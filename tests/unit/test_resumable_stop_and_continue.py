"""
Phase 1 tests for Implementation Plan 293 (resumable /stop + /continue (/resume) skill).

Covers plan section 6.1 item 1 only: `continue_discussion` built-in skill discovery,
`SkillRegistry.get_continue_slash_triggers` / `is_continue_command`, and the
`DirectiveParser` wiring (`is_continue_command` export, `ParsedDirectives.is_continue`,
exclusive bare-skip of micro-LLM extraction, LLM-inferred `continue_discussion` exclusion).

Phase 2 (stop-snapshot state engine) and Phase 3 (pipeline/ingress wiring) tests land
with those phases.

Test hygiene: no monkeypatch fixture, no direct private-attribute mutation — DI via
`configure_intent_extractor()` / `reset_intent_extractor()` and the registry's
`snapshot_skills_for_tests()` / `restore_skills_for_tests()` helpers.
"""

import pytest

from core.models import ActionDirective, ExtractedIntent
from core.registry import get_skill_registry
from pipeline.directive_parser import DirectiveParser, ParsedDirectives, is_continue_command, is_stop_command

skill_registry = get_skill_registry()

BOT_MENTION = "<@U0BR4EH6XMY>"


def _counting_extractor(calls: list[str], intent: ExtractedIntent | None = None):
    """DI fake intent extractor: records every micro-LLM call and returns a fixed intent."""

    def fake_extractor(text, **kwargs):
        calls.append(text)
        return intent if intent is not None else ExtractedIntent()

    return fake_extractor


# ==============================================================================
# 1. Skill discovery & registry trigger accessors (positive + negative)
# ==============================================================================


def test_continue_discussion_skill_discovery():
    """The built-in continue_discussion skill is discovered with the exact planned frontmatter."""
    skill = skill_registry.get("continue_discussion")
    assert skill is not None
    assert skill.name == "continue_discussion"
    assert skill.display_name == "Continue Discussion"
    assert skill.scope == "orchestrator"
    assert skill.requires_admin is False
    assert skill.requires_human_ITL is False
    assert skill.triggers.get("slash") == ["/continue", "/resume"]
    assert skill.triggers.get("auto_detect") is False
    assert skill.triggers.get("arg_type") == "none"

    # Package files exist on disk next to the built-in skills root
    assert skill.skill_dir is not None
    assert (skill.skill_dir / "SKILL.md").is_file()
    assert (skill.skill_dir / "__init__.py").is_file()

    # Slash trigger map points both aliases at the skill
    slash_map = skill_registry.get_slash_triggers()
    assert "/continue" in slash_map
    assert slash_map["/continue"][0].name == "continue_discussion"
    assert "/resume" in slash_map
    assert slash_map["/resume"][0].name == "continue_discussion"

    # auto_detect: false -> excluded from the LLM intent-extractor catalog
    auto_detect_names = {s.name for s in skill_registry.get_auto_detect_skills()}
    assert "continue_discussion" not in auto_detect_names

    # Normalized trigger accessor
    assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]


def test_is_continue_command_positive_cases():
    """Explicit /continue and /resume slash commands match, including mention-adjacent forms."""
    cases = [
        "/continue",
        "/resume",
        "Please /continue the discussion",
        "/CONTINUE!",
        "/Resume.",
        f"{BOT_MENTION} /resume",
        f"{BOT_MENTION}/continue",
        f"{BOT_MENTION}/resume!",
        "<@U0BR4EH6XMY|izvor>/continue",
        "<@U_BOT>/resume",
        "@Izvor /resume",
        "@Izvor/continue",
        "@app_mention/resume",
        f"Hey {BOT_MENTION}/continue now",
    ]
    for raw in cases:
        assert skill_registry.is_continue_command(raw) is True, raw
        assert is_continue_command(raw) is True, raw


def test_is_continue_command_negative_cases():
    """Plain prose, URLs, tags, emails, and longer identifiers must NOT match /continue or /resume."""
    cases = [
        "",
        "please continue the analysis",
        "resume writing tips",
        "continuation of the previous topic",
        "resumes should be attached",
        "https://example.com/continue",
        "<https://example.com>/resume",
        "<div>/continue",
        "foo/bar/resume",
        "a>b/continue",
        "user@Izvor/resume",
        f"{BOT_MENTION}/continued",
        f"{BOT_MENTION}/resume_now",
        f"{BOT_MENTION} resume",
        f"{BOT_MENTION}|izvor>/continue",
        "/stop",
    ]
    for raw in cases:
        assert skill_registry.is_continue_command(raw) is False, raw
        assert is_continue_command(raw) is False, raw


def test_continue_slash_triggers_dynamic_override_and_fallback():
    """get_continue_slash_triggers reads the live skill definition; falls back to /continue, /resume."""
    from skills.registry import SkillDefinition

    snapshot = skill_registry.snapshot_skills_for_tests()
    try:
        override = SkillDefinition(
            name="continue_discussion",
            display_name="Continue Discussion",
            description="Override for test",
            scope="orchestrator",
            triggers={"slash": ["/continue", "/go_on"], "auto_detect": False, "arg_type": "none"},
            requires_admin=False,
        )
        skill_registry.register_skill_definition_for_tests(override)
        assert skill_registry.get_continue_slash_triggers() == ["/continue", "/go_on"]
        assert skill_registry.is_continue_command("please /go_on now") is True
        assert is_continue_command("please /go_on now") is True
        # The replaced trigger set no longer matches the built-in alias
        assert skill_registry.is_continue_command("/resume") is False

        skill_registry.remove_skill_definition_for_tests("continue_discussion")
        # Fallback defaults when the built-in skill is absent from the registry
        assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]
        assert skill_registry.is_continue_command("/resume") is True
    finally:
        skill_registry.restore_skills_for_tests(snapshot)

    assert skill_registry.get_continue_slash_triggers() == ["/continue", "/resume"]
    assert skill_registry.get("continue_discussion") is not None


# ==============================================================================
# 2. DirectiveParser: bare-skip, slash origin, LLM-infer exclusion (positive + negative)
# ==============================================================================


@pytest.mark.anyio
async def test_parse_bare_continue_commands_skip_micro_llm():
    """Bare /continue and /resume parse with origin='slash' and never reach the micro-LLM."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        parser = DirectiveParser()
        for raw in ("/continue", "/resume", f"{BOT_MENTION}/resume", f"{BOT_MENTION} /continue", "@Izvor/continue"):
            d = await parser.parse(raw)
            continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
            assert len(continue_actions) == 1, raw
            assert continue_actions[0].origin == "slash", raw
            assert d.is_continue is True, raw
            assert d.is_stop is False, raw
            assert d.to_dict()["is_continue"] is True, raw
        # Zero micro-LLM cost for bare commands
        assert calls == []

        d = await parser.parse("/continue")
        assert d.cleaned_prompt == ""
        d = await parser.parse(f"{BOT_MENTION}/resume")
        assert d.cleaned_prompt == BOT_MENTION
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_parse_continue_with_guidance_runs_llm_once_and_keeps_slash_origin():
    """/continue + substantive guidance runs the micro-LLM on the remaining text, but the
    slash-origin continue_discussion action wins and no inferred duplicate is merged."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    inferred = ExtractedIntent(
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")]
    )
    configure_intent_extractor(_counting_extractor(calls, intent=inferred))
    try:
        d = await DirectiveParser().parse("/continue focus on security risks")
        assert calls == ["focus on security risks"]
        continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
        assert len(continue_actions) == 1
        assert continue_actions[0].origin == "slash"
        assert d.is_continue is True
        assert "focus on security risks" in d.cleaned_prompt
        assert not any(a.name == "continue_discussion" and a.origin == "inferred" for a in d.actions)
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_llm_inferred_continue_discussion_is_never_merged():
    """Negative: even when the micro-LLM infers continue_discussion from prose, the merge
    filter blocks it — only slash-origin continue actions count."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    inferred = ExtractedIntent(
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")]
    )
    configure_intent_extractor(_counting_extractor(calls, intent=inferred))
    try:
        parser = DirectiveParser()
        d = await parser.parse("please continue the discussion about the pricing model")
        assert calls == ["please continue the discussion about the pricing model"]
        assert not any(a.name == "continue_discussion" for a in d.actions)
        assert d.is_continue is False
        assert d.to_dict()["is_continue"] is False

        d = await parser.parse("resume writing tips")
        assert not any(a.name == "continue_discussion" for a in d.actions)
        assert d.is_continue is False
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_parse_combined_grant_skill_for_all_and_resume():
    """`/grant_skill_for_all document_reader /resume` parses both slash actions without halting
    early and without any micro-LLM call (bare-exclusive combination)."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        d = await DirectiveParser().parse("@Izvor /grant_skill_for_all document_reader /resume")
        grant_actions = [a for a in d.actions if a.name == "grant_skill_for_all"]
        assert len(grant_actions) == 1
        assert grant_actions[0].origin == "slash"
        assert grant_actions[0].params.get("skills") == ["document_reader"]
        continue_actions = [a for a in d.actions if a.name == "continue_discussion"]
        assert len(continue_actions) == 1
        assert continue_actions[0].origin == "slash"
        assert d.is_continue is True
        assert calls == []
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_stop_command_takes_precedence_over_resume():
    """A message containing both /stop and /resume executes /stop only (stop is checked first)."""
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls: list[str] = []
    configure_intent_extractor(_counting_extractor(calls))
    try:
        d = await DirectiveParser().parse("/stop /resume")
        assert [a.name for a in d.actions] == ["stop_discussion"]
        assert d.is_stop is True
        assert d.is_continue is False
        assert is_stop_command("/stop /resume") is True
        assert calls == []
    finally:
        reset_intent_extractor()


def test_parsed_directives_is_continue_requires_slash_origin():
    """ParsedDirectives.is_continue is True only for slash-origin continue_discussion actions."""
    slash_only = ParsedDirectives(
        cleaned_prompt="",
        actions=[ActionDirective(name="continue_discussion", params={}, origin="slash")],
    )
    assert slash_only.is_continue is True
    assert slash_only.to_dict()["is_continue"] is True

    inferred_only = ParsedDirectives(
        cleaned_prompt="please continue",
        actions=[ActionDirective(name="continue_discussion", params={}, origin="inferred")],
    )
    assert inferred_only.is_continue is False
    assert inferred_only.to_dict()["is_continue"] is False

    empty = ParsedDirectives(cleaned_prompt="hello")
    assert empty.is_continue is False
    assert empty.is_stop is False
