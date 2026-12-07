import pytest

from pipeline.directive_parser import DirectiveParser, is_stop_command
from pipeline.directive_parser.slash_parser import (
    parse_agent_list,
    parse_file_target,
    parse_int_or_off,
    parse_token,
)
from pipeline.entity_resolver import entity_resolver

# ==============================================================================
# 1. Stop Command Detection
# ==============================================================================


def test_stop_command_detection():
    assert is_stop_command("/stop") is True
    assert is_stop_command("Please /stop the discussion") is True
    assert is_stop_command("Don't stop now") is False
    assert is_stop_command("") is False


# ==============================================================================
# 2. Entity Resolver Agent Name Matching
# ==============================================================================


def test_resolve_agent_name():
    # Option A: external raw agent-100XX IDs are rejected
    assert entity_resolver.resolve_agent_name("[agent-10011]") is None
    assert entity_resolver.resolve_agent_name("agent-10002") is None
    assert entity_resolver.resolve_agent_name("agent-10001") is None
    assert entity_resolver.resolve_agent_name("[agent-10008]") is None

    # Exact username and normalized displayname matching
    assert entity_resolver.resolve_agent_name("legaladvisor") == "agent-10011"
    assert entity_resolver.resolve_agent_name("Legal Advisor") == "agent-10011"
    assert entity_resolver.resolve_agent_name("[Visionary]") == "agent-10001"
    assert entity_resolver.resolve_agent_name("[Innovator]") == "agent-10002"
    assert entity_resolver.resolve_agent_name("[Sceptic]") == "agent-10003"
    assert entity_resolver.resolve_agent_name("[SecurityArchitect]") == "agent-10008"

    # >= 4-char word-prefix & whole-word matching inside non-strict slot
    assert entity_resolver.resolve_agent_name("[Visi]") == "agent-10001"
    assert entity_resolver.resolve_agent_name("Visi") == "agent-10001"
    assert entity_resolver.resolve_agent_name("[Inno]") == "agent-10002"
    assert entity_resolver.resolve_agent_name("[Inno}") == "agent-10002"
    assert entity_resolver.resolve_agent_name("*[Market]*") == "agent-10009"
    assert entity_resolver.resolve_agent_name("[Market]") == "agent-10009"
    assert entity_resolver.resolve_agent_name("[Arch]") == "agent-10008"
    assert entity_resolver.resolve_agent_name("[ROI]") == "agent-10006"

    # < 4-char prefixes, English glue words, and arbitrary substrings are rejected
    assert entity_resolver.resolve_agent_name("[Vis]") is None
    assert entity_resolver.resolve_agent_name("Inn") is None
    assert entity_resolver.resolve_agent_name("[and]") is None
    assert entity_resolver.resolve_agent_name("[there]") is None
    assert entity_resolver.resolve_agent_name("[their]") is None
    assert entity_resolver.resolve_agent_name("[they]") is None
    assert entity_resolver.resolve_agent_name("[rate]") is None
    assert entity_resolver.resolve_agent_name("NonExistentAgent") is None
    assert entity_resolver.resolve_agent_name("") is None

    # Strict mode accepts exact case-insensitive username only
    assert entity_resolver.resolve_agent_name("Visionary", strict=True) == "agent-10001"
    assert entity_resolver.resolve_agent_name("visionary", strict=True) == "agent-10001"
    assert entity_resolver.resolve_agent_name("Visi", strict=True) is None
    assert entity_resolver.resolve_agent_name("Legal Advisor", strict=True) is None

    # Internal key resolver accepts internal keys + external usernames
    assert entity_resolver.resolve_internal_key("agent-10011") == "agent-10011"
    assert entity_resolver.resolve_internal_key("Visionary") == "agent-10001"

    # Test resolve_candidates
    assert entity_resolver.resolve_candidates("[Visi]") == ["agent-10001"]
    assert entity_resolver.resolve_candidates("[agent-10008]") == []
    assert len(entity_resolver.resolve_candidates("[Arch]")) == 1
    assert "agent-10008" in entity_resolver.resolve_candidates("[Arch]")
    assert len(entity_resolver.resolve_candidates("[Strategist]")) == 2
    assert entity_resolver.resolve_candidates("[NonExistent]") == []
    assert entity_resolver.resolve_candidates("[TODO]") == []


# ==============================================================================
# 3. Deterministic Integer & Off Slash Parsing
# ==============================================================================


def test_word_limits_and_off():
    matched, val, text = parse_int_or_off("/max_words", "/max_words 5 Discuss this")
    assert matched is True
    assert val == 5
    assert text == "Discuss this"

    matched, val, text = parse_int_or_off("/max_words", "/max_words off Discuss this")
    assert matched is True
    assert val == "off"
    assert text == "Discuss this"

    # None or invalid int should not match int/off
    matched, val, text = parse_int_or_off("/max_words", "/max_words none Discuss this")
    assert val is None

    matched, val, text = parse_int_or_off("/min_words", "/min_words 20 Elaborate")
    assert matched is True
    assert val == 20
    assert text == "Elaborate"

    matched, val, text = parse_int_or_off("/min_words", "/min_words off Elaborate")
    assert matched is True
    assert val == "off"
    assert text == "Elaborate"


def test_scribe_word_limits():
    matched, val, text = parse_int_or_off("/scribe_max_words", "/scribe_max_words 50 Wrap up summary")
    assert matched is True
    assert val == 50
    assert text == "Wrap up summary"

    matched, val, text = parse_int_or_off("/scribe-max-words", "/scribe-max-words off Wrap up summary")
    assert matched is True
    assert val == "off"
    assert text == "Wrap up summary"

    matched, val, text = parse_int_or_off("/scribe_min_words", "/scribe_min_words 10 Wrap up summary")
    assert matched is True
    assert val == 10
    assert text == "Wrap up summary"

    matched, val, text = parse_int_or_off("/scribe_min_words", "/scribe_min_words off Wrap up summary")
    assert matched is True
    assert val == "off"
    assert text == "Wrap up summary"


# ==============================================================================
# 4. Agent List Slash Parsing (/exclude, /include)
# ==============================================================================


def test_exclude_slash_command_single_and_multi():
    # Single agent slash command
    matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude [LegalAdvisor] Debate this feature")
    assert matched is True
    assert exc == ["agent-10011"]
    assert is_off is False
    assert text == "Debate this feature"

    # Multi-agent syntax: /exclude [Agent1] [Agent2] [Agent3]
    matched, exc, is_off, text = parse_agent_list(
        "/exclude", "/exclude [LegalAdvisor] [Innovator] [ScopeOptimizer] Plan the sprint"
    )
    assert exc == ["agent-10011", "agent-10002", "agent-10005"]
    assert is_off is False
    assert text == "Plan the sprint"

    # Multi-agent whitespace-separated syntax
    matched, exc, is_off, text = parse_agent_list(
        "/exclude", "/exclude [LegalAdvisor] [Innovator] Plan the sprint"
    )
    assert exc == ["agent-10011", "agent-10002"]
    assert is_off is False
    assert text == "Plan the sprint"

    # Colon syntax
    matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude: [LegalAdvisor] test")
    assert exc == ["agent-10011"]
    assert is_off is False
    assert text == "test"

    # Unbracketed names (strict username matching)
    matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude LegalAdvisor Innovator test")
    assert exc == ["agent-10011", "agent-10002"]
    assert is_off is False
    assert text == "test"

    # Unbracketed prefixes or raw IDs must NOT match in unbracketed slash args
    matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude Visi Plan sprint")
    assert exc == []
    assert text == "Visi Plan sprint"

    # Multiple separate /exclude commands
    matched, exc, is_off, text = parse_agent_list(
        "/exclude", "/exclude [LegalAdvisor] Some text /exclude [Innovator]"
    )
    assert exc == ["agent-10011", "agent-10002"]
    assert is_off is False
    assert text == "Some text"


def test_exclude_off():
    _matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude off Continue the debate")
    assert exc == []
    assert is_off is True
    assert text == "Continue the debate"

    # Verify none is NOT treated as off
    _matched, exc, is_off, text = parse_agent_list("/exclude", "/exclude none Continue the debate")
    assert is_off is False


def test_include_slash_command_and_off():
    _matched, inc, is_off, text = parse_agent_list("/include", "/include [LegalAdvisor] Debate this feature")
    assert inc == ["agent-10011"]
    assert is_off is False
    assert text == "Debate this feature"

    _matched, inc, is_off, text = parse_agent_list("/include", "/include [Innovator] [SecurityArchitect] Let's discuss")
    assert inc == ["agent-10002", "agent-10008"]
    assert is_off is False
    assert text == "Let's discuss"

    _matched, inc, is_off, text = parse_agent_list("/include", "/include off Reset inclusions")
    assert inc == []
    assert is_off is True
    assert text == "Reset inclusions"


# ==============================================================================
# 5. File Slash Parsing & Token Revoke
# ==============================================================================


def test_file_slash_command_extraction():
    matched, target, text = parse_file_target("/file", "/file: schema.sql Provjeri indekse")
    assert matched is True
    assert target == "schema.sql"
    assert text == "Provjeri indekse"


def test_revoke_instruction():
    matched, target, text = parse_token("/revoke_constraint", "/revoke_constraint all Let's continue")
    assert matched is True
    assert target == "all"
    assert text == "Let's continue"

    matched, target, text = parse_token("/revoke_constraint", "/revoke_constraint max_words Continue")
    assert target == "max_words"
    assert text == "Continue"

    matched, target, text = parse_token("/revoke_constraint", "/revoke_constraint [exclude] Go ahead")
    assert target == "exclude"
    assert text == "Go ahead"


# ==============================================================================
# 6. End-to-End DirectiveParser with Dynamic Skill Sourcing
# ==============================================================================


@pytest.mark.anyio
async def test_directive_parser_dynamic_skills_sourcing():
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()
    raw = "/max_words 40 /history 5 /exclude [LegalAdvisor] What is our roadmap?"
    directives = await parser.parse(raw)

    assert directives.max_words == 40
    assert directives.history_limit == 5
    assert "agent-10011" in directives.excluded_agents
    assert "What is our roadmap?" in directives.cleaned_prompt
    assert not directives.is_stop


@pytest.mark.anyio
async def test_directive_parser_file_and_revoke():
    parser = DirectiveParser()
    raw = "/file schema.sql /revoke_constraint max_words Check this query"
    directives = await parser.parse(raw)

    assert directives.is_file_req is True
    assert directives.target_filename == "schema.sql"
    assert directives.revoke_target == "max_words"
    assert "Check this query" in directives.cleaned_prompt


def test_strip_all_slash_commands():
    from pipeline.directive_parser.slash_parser import strip_all_slash_commands

    raw = "[LegalAdvisor] /history 3 /max_words 50 /exclude [Innovator] What should we refactor?"
    cleaned = strip_all_slash_commands(raw)
    assert "/history" not in cleaned
    assert "/max_words" not in cleaned
    assert "/exclude" not in cleaned
    assert "[Innovator]" not in cleaned
    assert "[LegalAdvisor]" in cleaned
    assert "What should we refactor?" in cleaned


@pytest.mark.anyio
async def test_directive_numeric_clamps():
    """Verifies that numeric bounds (rounds <= 5, max_words <= 2000, history <= 50) are strictly enforced."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()
    raw = "/rounds 100 /max_words 99999 /history 99 Check bounds"
    directives = await parser.parse(raw)

    assert directives.max_words == 2000
    assert directives.history_limit == 50
    rounds_action = next(a for a in directives.actions if a.name == "rounds")
    assert rounds_action.params["rounds"] == 5


def test_slash_command_preserves_prompt_indentation():
    """Verifies that removing slash commands preserves code block indentation and line breaks."""
    raw = "/rounds 3\ndef process_data(items):\n    result = []\n    for item in items:\n        result.append(item * 2)\n    return result"
    from pipeline.directive_parser.slash_parser import parse_int_or_off

    matched, val, cleaned = parse_int_or_off("/rounds", raw, min_val=1, max_val=5)
    assert matched is True
    assert val == 3
    assert cleaned == "def process_data(items):\n    result = []\n    for item in items:\n        result.append(item * 2)\n    return result"


@pytest.mark.anyio
async def test_documented_shorthand_slash_commands_parse_correctly():
    """Verifies that all documented shorthand slash aliases parse identically to full names."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()

    # /max 120
    res = await parser.parse("/max 120 Analyze architecture")
    assert res.max_words == 120
    assert "Analyze architecture" in res.cleaned_prompt

    # /min 45
    res = await parser.parse("/min 45 Detail the security posture")
    assert res.min_words == 45
    assert "Detail the security posture" in res.cleaned_prompt

    # /grant_for_all web_research
    res = await parser.parse("/grant_for_all web_research Research the competitors")
    grant_actions = [a for a in res.actions if a.name == "grant_skill_for_all"]
    assert len(grant_actions) == 1
    assert "web_research" in grant_actions[0].params.get("skills", [])

    # /revoke_for_all web_research
    res = await parser.parse("/revoke_for_all web_research Keep offline")
    revoke_all_actions = [a for a in res.actions if a.name == "revoke_skill_for_all"]
    assert len(revoke_all_actions) == 1
    assert "web_research" in revoke_all_actions[0].params.get("skills", [])

    # /revoke max_words
    res = await parser.parse("/revoke max_words No limit now")
    assert res.revoke_target == "max_words"

    # /skills
    res = await parser.parse("/skills")
    list_skills_actions = [a for a in res.actions if a.name == "list_skills"]
    assert len(list_skills_actions) == 1


@pytest.mark.anyio
async def test_first_and_open_debate_directive_parsing():
    """Verifies that /first and /open_debate skills parse agent tokens and clean prompt correctly."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()

    # /first [Visionary]
    res = await parser.parse("/first [Visionary] Start the debate")
    assert res.first_agent == "agent-10001"
    assert res.cleaned_prompt == "Start the debate"
    first_actions = [a for a in res.actions if a.name == "first"]
    assert len(first_actions) == 1
    assert first_actions[0].params.get("first_agent") == "agent-10001"
    assert first_actions[0].params.get("unresolved") is not True

    # /first: Visionary (unbracketed requires exact username)
    res = await parser.parse("/first: Visionary What is your view?")
    assert res.first_agent == "agent-10001"
    assert res.cleaned_prompt == "What is your view?"

    # /first: [Visi] (bracketed allows >= 4-char word prefix)
    res = await parser.parse("/first: [Visi] What is your view?")
    assert res.first_agent == "agent-10001"
    assert res.cleaned_prompt == "What is your view?"

    # /first [agent-10001] must be marked unresolved (Option A)
    res = await parser.parse("/first [agent-10001] What is your view?")
    first_actions_raw = [a for a in res.actions if a.name == "first"]
    assert len(first_actions_raw) == 1
    assert first_actions_raw[0].params.get("unresolved") is True

    # /open_debate [SecurityArchitect]
    res = await parser.parse("/open_debate [SecurityArchitect] Let's discuss freely")
    assert res.open_debate_agent == "agent-10008"
    assert res.cleaned_prompt == "Let's discuss freely"
    open_actions = [a for a in res.actions if a.name == "open_debate"]
    assert len(open_actions) == 1
    assert open_actions[0].params.get("first_agent") == "agent-10008"

    # /open-debate alias
    res = await parser.parse("/open-debate [Arch] Let's begin")
    assert res.open_debate_agent == "agent-10008"
    assert res.cleaned_prompt == "Let's begin"


@pytest.mark.anyio
async def test_inline_admin_grant_with_prompt_runs_intent_extractor():
    """Inline-capable admin commands with substantive prompt text must still run intent extraction."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls = []

    def fake_extractor(text, **kwargs):
        calls.append(text)
        return ExtractedIntent(modifiers={"max_words": 10}, detected_language="English")

    configure_intent_extractor(fake_extractor)
    try:
        parser = DirectiveParser()
        raw = "<@U0BR4EH6XMY> From file 01.pdf pick one zone. /grant-for-all document_reader , max 10 words"
        res = await parser.parse(raw)

        assert len(calls) == 1
        assert res.max_words == 10
        assert any(a.name == "grant_skill_for_all" for a in res.actions)
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_standalone_admin_or_exclusive_commands_skip_intent_extractor():
    """Standalone admin commands and strictly halting commands must skip intent extraction."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    calls = []

    def fake_extractor(text, **kwargs):
        calls.append(text)
        return ExtractedIntent(modifiers={"max_words": 10})

    configure_intent_extractor(fake_extractor)
    try:
        parser = DirectiveParser()
        await parser.parse("/grant-for-all document_reader")
        await parser.parse("<@U0BR4EH6XMY> /grant-for-all document_reader")
        await parser.parse("/list_skills please explain")
        await parser.parse("/revoke_constraint max_words ignore rest")

        assert calls == []
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_slash_revoke_word_boundary_ignores_revoked():
    """TKT-1219: /revoked must not match /revoke due to full identifier boundary."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()
    res_ignored = await parser.parse("/revoked access yesterday")
    assert res_ignored.revoke_target is None

    res_matched = await parser.parse("/revoke max_words continue")
    assert res_matched.revoke_target == "max_words"


# ==============================================================================
# 7. Plan 249 Regression Tests (Option A, Word Boundaries, NL Intent & Formatters)
# ==============================================================================


def test_plan249_entity_resolver_boundaries_and_format_nomination():
    from pipeline.entity_resolver import EntityResolver, format_nomination

    custom_resolver = EntityResolver(
        agents_config={
            "agent-10001": {"username": "Visionary", "displayname": "The Visionary"},
            "agent-10003": {"username": "Sceptic", "displayname": "Theo"},
            "agent-10006": {"username": "ROIStrategist", "displayname": "ROI Strategist"},
            "agent-10007": {"username": "UserAdvocate", "displayname": "User Advocate"},
            "agent-10011": {"username": "LegalAdvisor", "displayname": "Legal Advisor"},
            "agent-10013": {"username": "RiskAuditor", "displayname": "Risk Auditor"},
            "agent-10017": {"username": "EngineeringLead", "displayname": "Engineering Lead"},
            "agent-10004": {
                "username": "CompliancePrivacyAndGovernanceOfficer",
                "displayname": "Compliance & Privacy Officer",
            },
        }
    )

    # Option A: external keys rejected; internal resolver accepts both
    assert custom_resolver.resolve_agent_name("agent-10001") is None
    assert custom_resolver.resolve_agent_name("[agent-10001]", strict=False) is None
    assert custom_resolver.resolve_internal_key("agent-10001") == "agent-10001"
    assert custom_resolver.resolve_internal_key("Visionary") == "agent-10001"

    # Arbitrary substrings and short English glue words rejected
    for blocked in ("art", "rate", "harm", "band", "cart", "and", "on", "we", "there", "their", "they"):
        assert custom_resolver.resolve_agent_name(f"[{blocked}]", strict=False) is None, blocked

    # "the " stripping only applies with trailing whitespace ("Theo" stays intact)
    assert custom_resolver.resolve_agent_name("Theo", strict=False) == "agent-10003"
    assert custom_resolver.resolve_agent_name("Visionary", strict=False) == "agent-10001"

    # Whole words >= 4 chars & uppercase acronyms >= 3 chars succeed; < 4 prefixes rejected
    assert custom_resolver.resolve_agent_name("Risk", strict=False) == "agent-10013"
    assert custom_resolver.resolve_agent_name("User", strict=False) == "agent-10007"
    assert custom_resolver.resolve_agent_name("Lead", strict=False) == "agent-10017"
    assert custom_resolver.resolve_agent_name("ROI", strict=False) == "agent-10006"
    assert custom_resolver.resolve_agent_name("Visi", strict=False) == "agent-10001"
    assert custom_resolver.resolve_agent_name("Vis", strict=False) is None
    assert custom_resolver.resolve_agent_name("ro", strict=False) is None

    # strict=True accepts exact case-insensitive username only
    assert custom_resolver.resolve_agent_name("ROIStrategist", strict=True) == "agent-10006"
    assert custom_resolver.resolve_agent_name("ROI", strict=True) is None
    assert custom_resolver.resolve_agent_name("Legal Advisor", strict=True) is None

    # Production formatter emits /[Username]
    assert format_nomination("agent-10001") == "/[Visionary]"


@pytest.mark.anyio
async def test_plan249_slash_direct_commands_reject_internal_keys_and_enforce_strict():
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor

    configure_intent_extractor(noop_intent_extractor)
    parser = DirectiveParser()

    # /first and /open_debate reject raw agent-100XX keys
    res_first_raw = await parser.parse("/first [agent-10001] Analyze this")
    assert res_first_raw.first_agent is None
    assert any(a.name == "first" and a.params.get("unresolved") is True for a in res_first_raw.actions)

    res_open_raw = await parser.parse("/open_debate [agent-10001] Let's debate")
    assert res_open_raw.open_debate_agent is None
    assert any(a.name == "open_debate" and a.params.get("unresolved") is True for a in res_open_raw.actions)

    # /first and /open_debate accept usernames
    res_first_ok = await parser.parse("/first Visionary Analyze this")
    assert res_first_ok.first_agent == "agent-10001"

    res_open_ok = await parser.parse("/open_debate Visionary Let's debate")
    assert res_open_ok.open_debate_agent == "agent-10001"

    # Unbracketed slash args enforce strict username-only matching; bracketed allows >=4 prefix
    _m1, exc_unbracketed, _off1, _t1 = parse_agent_list("/exclude", "/exclude Visi Please analyze")
    assert exc_unbracketed == []
    _m2, exc_bracketed, _off2, _t2 = parse_agent_list("/exclude", "/exclude [Visi] Please analyze")
    assert exc_bracketed == ["agent-10001"]


@pytest.mark.anyio
async def test_plan249_directive_parser_preserves_llm_inferred_include_exclude():
    from core.models import ActionDirective, ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    def fake_extractor(text, **kwargs):
        return ExtractedIntent(
            actions=[
                ActionDirective(name="exclude_agents", params={"agents": ["LegalAdvisor"]}),
                ActionDirective(name="include_agents", params={"agents": ["Visionary", "agent-10002"]}),
            ]
        )

    configure_intent_extractor(fake_extractor)
    try:
        parser = DirectiveParser()
        res = await parser.parse("Please discuss without legal advisor, focus on visionary")
        assert "agent-10011" in res.excluded_agents
        assert "agent-10001" in res.included_agents
        # Canonical internal keys produced by LLM/NLP intent_extractor are preserved via resolve_internal_key
        assert "agent-10002" in res.included_agents
    finally:
        reset_intent_extractor()



