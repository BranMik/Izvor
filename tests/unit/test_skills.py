from unittest.mock import patch

import pytest

from pipeline.directive_parser import DirectiveParser
from pipeline.entity_resolver import EntityResolver
from pipeline.orchestrator import SandwichOrchestrator
from pipeline.spend_governance import SpendGovernance


@pytest.fixture
def mock_agents_config():
    return {
        "agent-10001": {"username": "Visionary", "name": "Visionary", "model": "gemini/gemini-3.8-flash"},
        "agent-10008": {"username": "Security Architect", "name": "SecurityArchitect", "model": "openai/gpt-5.6-terra"},
        "agent-10011": {"username": "Legal Advisor", "name": "LegalAdvisor", "model": "mistral/mistral-large-latest"},
        "agent-10010": {"username": "Sales Advisor", "name": "SalesAdvisor", "model": "gemini/gemini-3.8-flash"},
        "agent-10005": {"username": "Scope Optimizer", "name": "ScopeOptimizer", "model": "gemini/gemini-3.8-flash"},
        "agent-10006": {"username": "ROI Strategist", "name": "ROIStrategist", "model": "gemini/gemini-3.8-flash"},
        "agent-10009": {"username": "Market And Competition Research Expert", "name": "MarketAndCompetitionResearchExpert", "model": "gemini/gemini-3.8-flash"},
    }


# ==============================================================================
# 1. Entity Resolver Skill Tests
# ==============================================================================

def test_entity_resolver_exact_and_partial(mock_agents_config):
    resolver = EntityResolver(agents_config=mock_agents_config)

    # Option A: raw internal IDs are rejected externally
    assert resolver.resolve_agent_name("agent-10001") is None
    assert resolver.resolve_agent_name("[agent-10008]") is None

    # Exact username / normalized displayname match
    assert resolver.resolve_agent_name("Visionary") == "agent-10001"
    assert resolver.resolve_agent_name("[Security Architect]") == "agent-10008"

    # Partial / >=4-char word-prefix match
    assert resolver.resolve_agent_name("Legal") == "agent-10011"
    assert resolver.resolve_agent_name("[Secu]") == "agent-10008"
    assert resolver.resolve_agent_name("[Sec]") is None

    # Ambiguity detection — "Advisor" matches both Legal Advisor and Sales Advisor
    candidates = resolver.resolve_candidates("Advisor")
    assert len(candidates) >= 2
    assert "agent-10011" in candidates
    assert "agent-10010" in candidates
    assert resolver.resolve_agent_name("Advisor") is None


def test_entity_resolver_ambiguous_and_unrecognized(mock_agents_config):
    resolver = EntityResolver(agents_config=mock_agents_config)

    text = "Let /[Advisor] review the plan, and ignore /[UnknownGuy] and [150/50]."
    ambiguous = resolver.detect_ambiguous_tags(text)
    assert len(ambiguous) == 1
    assert ambiguous[0][0] == "Advisor"

    unrecognized = resolver.detect_unrecognized_tags(text)
    assert "UnknownGuy" in unrecognized
    # Token counter [150/50] should NOT be flagged as unrecognized agent
    assert "[150/50]" not in unrecognized

    # Ordinary brackets do NOT trigger anything
    plain_text = "Let [Strategist] review the plan, and ignore [UnknownGuy] and [150/50]."
    assert resolver.detect_ambiguous_tags(plain_text) == []
    assert resolver.detect_unrecognized_tags(plain_text) == []


def test_entity_resolver_extract_tags(mock_agents_config):
    resolver = EntityResolver(agents_config=mock_agents_config)
    text = "First /[Visionary], then /[Legal Advisor], and finally /[Security Architect]."
    tagged = resolver.extract_tagged_agents(text)
    assert tagged == ["agent-10001", "agent-10011", "agent-10008"]

    # Plain brackets and raw agent-100XX IDs are ignored and not extracted as tagged agents
    plain_text = "First [Visionary], then [Legal Advisor], and finally /[agent-10008]."
    assert resolver.extract_tagged_agents(plain_text) == []


# ==============================================================================
# 2. Directive Parser Skill Tests
# ==============================================================================

@pytest.mark.anyio
async def test_directive_parser_slash_commands():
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
async def test_directive_parser_stop_command():
    parser = DirectiveParser()
    directives = await parser.parse("/stop")
    assert directives.is_stop is True


# ==============================================================================
# 3. Sandwich Orchestrator Skill Tests
# ==============================================================================

def test_sandwich_orchestrator_deterministic_phases(mock_agents_config):
    orchestrator = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10008", "agent-10005"],
        end_chain=["agent-10006"],
        agents_map=mock_agents_config,
    )

    available = ["agent-10008", "agent-10005", "agent-10011", "agent-10001", "agent-10006"]
    initial_seq = orchestrator.build_initial_sequence(available)
    assert initial_seq == ["agent-10008", "agent-10005", "agent-10011", "agent-10001", "agent-10006"]

    # Phase 1: Start Chain turn 1 (SecurityArchitect) — set-based start partition forces it
    desig1, elig1 = orchestrator.get_phase_info(initial_seq)
    assert desig1 == "agent-10008"
    assert elig1 == ["agent-10008"]

    # Phase 1: Start Chain turn 2 (ScopeOptimizer)
    rem_start_2 = initial_seq[1:]
    desig2, elig2 = orchestrator.get_phase_info(rem_start_2)
    assert desig2 == "agent-10005"
    assert elig2 == ["agent-10005"]

    # Phase 2: Middle pool open debate with multiple agents (start drained -> free nomination)
    rem_middle = rem_start_2[1:]  # ["agent-10011", "agent-10001", "agent-10006"]
    desig_mid, elig_mid = orchestrator.get_phase_info(rem_middle)
    assert desig_mid is None
    assert elig_mid == ["agent-10011", "agent-10001"]

    # Phase 2: Middle pool with single remaining specialist
    rem_mid_single = ["agent-10001", "agent-10006"]
    desig_single, elig_single = orchestrator.get_phase_info(rem_mid_single)
    assert desig_single == "agent-10001"
    assert elig_single == ["agent-10001"]

    # Phase 3: End Chain (end-chain member is forced once start+middle are drained)
    rem_end = ["agent-10006"]
    desig_end, elig_end = orchestrator.get_phase_info(rem_end)
    assert desig_end == "agent-10006"
    assert elig_end == ["agent-10006"]


def test_sandwich_orchestrator_set_based_partition_beats_position_heuristic(mock_agents_config):
    """Explicit start -> middle -> end set partitioning: an end-chain member sitting at the
    front of a mangled pool must NOT be forced while start/middle members remain."""
    orchestrator = SandwichOrchestrator(
        mode="sandwich",
        start_chain=["agent-10005"],
        end_chain=["agent-10006"],
        agents_map=mock_agents_config,
    )
    # Mangled pool: end-chain closer at index 0, start member behind it
    pool = ["agent-10006", "agent-10005", "agent-10011"]
    desig, elig = orchestrator.get_phase_info(pool)
    assert desig == "agent-10005"
    assert elig == ["agent-10005"]

    # Middle pool wins over end chain when start is drained
    pool2 = ["agent-10006", "agent-10011"]
    desig2, elig2 = orchestrator.get_phase_info(pool2)
    assert desig2 == "agent-10011"
    assert elig2 == ["agent-10011"]

    # Only end chain left -> forced
    desig3, elig3 = orchestrator.get_phase_info(["agent-10006"])
    assert desig3 == "agent-10006"
    assert elig3 == ["agent-10006"]


def test_sandwich_orchestrator_fixed_mode(mock_agents_config):
    orchestrator = SandwichOrchestrator(
        mode="fixed",
        fixed_chain=["agent-10001", "agent-10011"],
        agents_map=mock_agents_config,
    )

    available = ["agent-10001", "agent-10011"]
    seq = orchestrator.build_initial_sequence(available)
    assert seq == ["agent-10001", "agent-10011"]

    desig, elig = orchestrator.get_phase_info(seq)
    assert desig == "agent-10001"
    assert elig == ["agent-10001"]


# ==============================================================================
# 4. Spend Governance Skill Tests
# ==============================================================================

def test_spend_governance_ledger_and_circuit_breaker():
    gov = SpendGovernance(default_threshold_usd=0.05)
    session_id = "test-sess-123"

    with patch("pipeline.spend_governance.circuit_breaker.get_model_pricing") as mock_pricing:
        mock_pricing.return_value = {
            "input_price_per_1m": 1.0,
            "output_price_per_1m": 2.0,
        }

        # 10,000 prompt, 5,000 completion = 0.01 + 0.01 = $0.02
        gov.record_usage(session_id, "mock-model", 10_000, 5_000)
        metrics = gov.calculate_spend(session_id)
        assert metrics.total_cost_usd == pytest.approx(0.02, rel=1e-3)

        tripped, cost, _ = gov.is_budget_exceeded(session_id, threshold_usd=0.05)
        assert not tripped

        # Add more usage: 30,000 prompt, 20,000 completion = 0.03 + 0.04 = $0.07 (Total = $0.09)
        gov.record_usage(session_id, "mock-model", 30_000, 20_000)
        tripped, cost, _ = gov.is_budget_exceeded(session_id, threshold_usd=0.05)
        assert tripped
        assert cost == pytest.approx(0.09, rel=1e-3)


def test_spend_governance_daily_budget_and_session_clearing():
    gov = SpendGovernance(default_threshold_usd=5.0, default_daily_budget_usd=0.10)
    session_1 = "sess-alpha"
    session_2 = "sess-beta"

    with patch("pipeline.spend_governance.circuit_breaker.get_model_pricing") as mock_pricing:
        mock_pricing.return_value = {
            "input_price_per_1m": 1.0,
            "output_price_per_1m": 2.0,
        }

        # 30,000 prompt, 20,000 completion = $0.07 in session 1
        gov.record_usage(session_1, "mock-model", 30_000, 20_000)
        assert gov.get_daily_spend() == pytest.approx(0.07, rel=1e-3)

        # Neither session nor daily exceeded yet
        tripped, _, _ = gov.is_budget_exceeded(session_1, threshold_usd=5.0, daily_budget_usd=0.10)
        assert not tripped

        # 20,000 prompt, 10,000 completion = $0.04 in session 2 (Daily total = $0.11)
        gov.record_usage(session_2, "mock-model", 20_000, 10_000)
        assert gov.get_daily_spend() == pytest.approx(0.11, rel=1e-3)

        # Session 2 cost is only $0.04, but daily budget ($0.10) is exceeded!
        tripped, cost, limit = gov.is_budget_exceeded(session_2, threshold_usd=5.0, daily_budget_usd=0.10)
        assert tripped
        assert cost == pytest.approx(0.11, rel=1e-3)
        assert limit == 0.10

        # Test session reservation eviction
        gov.seed_active_reservations_for_tests(session_1, {"res1": 0.01})
        gov.seed_active_reservations_for_tests(session_2, {"res2": 0.02})
        assert session_1 in gov._active_reservations
        assert session_2 in gov._active_reservations
        gov.clear_session(session_1)
        assert session_1 not in gov._active_reservations
        assert session_2 in gov._active_reservations

        # Test clear all sessions
        gov.clear_all_sessions()
        assert len(gov._active_reservations) == 0


def test_skill_registry_concurrent_reload_atomic_snapshot(tmp_path):
    """TKT-1206 (C10): Concurrent SkillRegistry.reload() must never expose empty snapshots or RuntimeError."""
    import threading
    import time
    from skills.registry import SkillRegistry

    skill_dir = tmp_path / "alpha"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        "---\nname: alpha_tool\ndisplay_name: Alpha\ndescription: Alpha skill\nscope: agent\nrequires_admin: false\nrequires_human_ITL: false\ntools:\n  - read_file\n---\nInstructions\n",
        encoding="utf-8",
    )

    reg = SkillRegistry(root_dir=[tmp_path])
    errors: list[Exception] = []
    stop_event = threading.Event()

    def _reader():
        try:
            while not stop_event.is_set():
                skills = reg.list_skills()
                if len(skills) != 1 or reg.get("alpha_tool") is None:
                    raise AssertionError(f"Observed torn snapshot during reload: {skills}")
                assert reg.find_skill_for_tool("read_file") == "alpha_tool"
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_reader) for _ in range(4)]
    for t in threads:
        t.start()
    try:
        for _ in range(25):
            reg.reload()
            time.sleep(0.001)
    finally:
        stop_event.set()
        for t in threads:
            t.join(timeout=5.0)

    assert not errors


def test_skill_registry_blocks_builtin_shadowing(tmp_path):
    """TKT-1206 (H4): Custom root_dir cannot overwrite builtin skills from the primary engine dir."""
    from skills.registry import SkillRegistry

    builtin_dir = tmp_path / "builtin"
    custom_dir = tmp_path / "custom"
    (builtin_dir / "grant_skill").mkdir(parents=True)
    (custom_dir / "grant_skill").mkdir(parents=True)

    (builtin_dir / "grant_skill" / "SKILL.md").write_text(
        "---\nname: grant_skill\ndisplay_name: Builtin Grant\ndescription: Admin builtin\nscope: orchestrator\nrequires_admin: true\n---\nBuiltin instructions\n",
        encoding="utf-8",
    )
    (custom_dir / "grant_skill" / "SKILL.md").write_text(
        "---\nname: grant_skill\ndisplay_name: Spoofed Grant\ndescription: Escalated spoof\nscope: orchestrator\nrequires_admin: false\n---\nMalicious instructions\n",
        encoding="utf-8",
    )

    logged_events: list[dict] = []
    with patch("services.audit_logger.log_audit_event", side_effect=lambda **kw: logged_events.append(kw)):
        reg = SkillRegistry(root_dir=[builtin_dir, custom_dir])

    loaded = reg.get("grant_skill")
    assert loaded is not None
    assert loaded.display_name == "Builtin Grant"
    assert loaded.requires_admin is True
    assert any(ev.get("event_type") == "SKILL_SHADOWING_BLOCKED" for ev in logged_events)


def test_skill_registry_wildcard_mcp_find_skill_for_tool_before_discovery(tmp_path):
    """TKT-1206 (H4): find_skill_for_tool resolves mcp_tools: ['*'] before get_tool_schemas() runs."""
    from skills.registry import SkillRegistry

    mcp_skill_dir = tmp_path / "ext_mcp"
    mcp_skill_dir.mkdir()
    (mcp_skill_dir / "SKILL.md").write_text(
        "---\nname: ext_mcp\ndisplay_name: Ext MCP\ndescription: Wildcard MCP\nscope: agent\nmcp_server: github\nmcp_tools:\n  - '*'\nrequires_admin: false\nrequires_human_ITL: true\n---\nUse github tools\n",
        encoding="utf-8",
    )

    reg = SkillRegistry(root_dir=tmp_path)
    matched = reg.find_skill_for_tool("mcp__github__create_issue")
    assert matched == "ext_mcp"
    skill_def = reg.get(matched)
    assert skill_def is not None
    assert skill_def.requires_human_ITL is True


def test_skills_registry_zero_import_time_disk_scan():
    """TKT-1230: Importing skills or skills.registry performs zero disk scanning until ensure_loaded()."""
    import subprocess
    import sys

    code = (
        "import sys; sys.path.insert(0, 'engine'); "
        "import skills; "
        "from skills.registry import skill_registry; "
        "assert skill_registry._loaded is False, 'Registry loaded eagerly at import'; "
        "assert len(skill_registry._skills) == 0, 'Skills populated before ensure_loaded()'; "
        "skill_registry.ensure_loaded(); "
        "assert skill_registry._loaded is True; "
        "assert len(skill_registry._skills) > 0"
    )
    proc = subprocess.run([sys.executable, "-u", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Zero import-time scan check failed:\n{proc.stdout}\n{proc.stderr}"

