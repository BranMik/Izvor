import json
import tempfile
from pathlib import Path
from types import MappingProxyType
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.usage_agent import ThreadUsageTracker
from core.models import (
    ActionDirective,
    CircuitBreakerConfig,
    ExtractedIntent,
    FileContext,
    HistoryLimitConfig,
    OrchestrationMode,
)
from nlp.intent_extractor import IntentExtractor
from config_store.agent_settings import AgentSettingsManager, settings_manager
from orchestration.nomination import (
    enforce_valid_nomination,
    get_initial_agents,
    parse_agent_and_prompt,
    resolve_target_file,
)
from orchestration.thread_state import ThreadStateManager
from pipeline.entity_resolver import entity_resolver
from services.pricing_service import PricingService


@pytest.fixture(autouse=True)
def setup_models_and_managers_env():
    from agents.thread_notes_agent import _RUNNING_TASKS
    from agents.usage_agent import usage_tracker

    settings_manager.reset()
    yield
    settings_manager.reset()
    for task in list(_RUNNING_TASKS.values()):
        if not task.done():
            task.cancel()
    _RUNNING_TASKS.clear()
    for task in list(usage_tracker.running_usage_tasks.values()):
        if not task.done():
            task.cancel()
    usage_tracker.running_usage_tasks.clear()


def test_models_serialization():
    # 1. FileContext
    fc = FileContext(
        file_name="app.py",
        content="print('hello')",
        size=14,
        truncated=False,
        authorized_agents={"agent-10001"},
        rel_path="sub/app.py",
    )
    d = fc.to_dict()
    assert d["file_name"] == "app.py"
    assert d["authorized_agents"] == ["agent-10001"]
    assert d["rel_path"] == "sub/app.py"
    fc_restored = FileContext.from_dict(d)
    assert fc_restored.file_name == "app.py"
    assert fc_restored.authorized_agents == {"agent-10001"}
    assert fc_restored.rel_path == "sub/app.py"

    # Legacy dicts without rel_path still deserialize with rel_path=None
    fc_legacy = FileContext.from_dict({"file_name": "old.txt", "content": "x"})
    assert fc_legacy.rel_path is None
    assert fc_legacy.to_dict()["rel_path"] is None

    # 2. ExtractedIntent
    ei = ExtractedIntent(
        actions=[ActionDirective(name="document_reader", params={"target_file": "data.csv"})],
        modifiers={"max_words": 50, "history": 3},
    )
    d_ei = ei.to_dict()
    assert d_ei["modifiers"]["max_words"] == 50
    assert any(a["name"] in ("document_reader", "document_authoring") for a in d_ei["actions"])
    ei_restored = ExtractedIntent.from_dict(d_ei)
    assert ei_restored.modifiers["max_words"] == 50
    assert ei_restored.actions[0].params["target_file"] == "data.csv"

    # 3. CircuitBreakerConfig
    cb = CircuitBreakerConfig(enabled=True, threshold_usd=2.5)
    d_cb = cb.to_dict()
    assert d_cb["enabled"] is True
    assert d_cb["threshold_usd"] == 2.5

    # 4. HistoryLimitConfig
    hl = HistoryLimitConfig(limit=5, prior_cutoff_index=10)
    d_hl = hl.to_dict()
    assert d_hl["limit"] == 5
    assert d_hl["prior_cutoff_index"] == 10


def test_agent_settings_manager():
    with tempfile.TemporaryDirectory() as tmp_dir:
        settings_file = Path(tmp_dir) / "test_settings.json"
        # Plan 279: a custom settings_file without backup_file now isolates its emergency
        # backup under the target dir, so seed an isolated copy of the canonical catalog
        # backup instead of failing over to data/backups/agent_settings_backup.json.
        from core.paths import AGENT_BACKUP_FILE

        (Path(tmp_dir) / "agent_settings_backup.json").write_text(
            AGENT_BACKUP_FILE.read_text(encoding="utf-8"), encoding="utf-8"
        )
        mgr = AgentSettingsManager(settings_file=settings_file)

        # Defaults
        assert "agent-10001" in mgr.get_enabled_agents()
        assert mgr.app_settings.is_circuit_breaker_enabled() is True
        assert mgr.get_orchestration_mode() == "fixed"
        assert isinstance(mgr.get_agents_config(), MappingProxyType)

        # Toggle all agents freely (no locked agents)
        assert mgr.set_agent_enabled("agent-10001", False) is True
        assert "agent-10001" not in mgr.get_enabled_agents()
        assert mgr.set_agent_enabled("agent-10002", False) is True
        assert "agent-10002" not in mgr.get_enabled_agents()

        # Orchestration mode and chain configuration
        mgr.set_orchestration_mode(OrchestrationMode.FIXED)
        assert mgr.get_orchestration_mode() == "fixed"
        assert mgr.get_orchestration_mode() == OrchestrationMode.FIXED
        mgr.set_fixed_config(["agent-10011", "agent-10002"])
        assert mgr.get_fixed_config() == {"chain": ["agent-10011", "agent-10002"]}

        mgr.set_orchestration_mode(OrchestrationMode.SANDWICH)
        assert mgr.get_orchestration_mode() == "sandwich"
        assert mgr.get_orchestration_mode() == OrchestrationMode.SANDWICH
        mgr.set_sandwich_config(["agent-10001"], ["agent-10008"])
        assert mgr.get_sandwich_config() == {
            "start_chain": ["agent-10001"],
            "end_chain": ["agent-10008"],
        }

        # Circuit breaker settings on app_settings
        mgr.app_settings.set_circuit_breaker_enabled(False)
        assert mgr.app_settings.is_circuit_breaker_enabled() is False
        mgr.app_settings.set_circuit_breaker_enabled(True)
        mgr.app_settings.set_circuit_breaker_threshold(3.75)
        assert mgr.app_settings.is_circuit_breaker_enabled() is True
        assert mgr.app_settings.get_circuit_breaker_threshold() == 3.75

        # Persistence reload via agent_state.json without mutating settings_file
        assert not settings_file.exists()
        assert (Path(tmp_dir) / "agent_state.json").exists()
        mgr_reloaded = AgentSettingsManager(settings_file=settings_file)
        mgr_reloaded.load()
        assert mgr_reloaded.app_settings.is_circuit_breaker_enabled() is True
        assert mgr_reloaded.app_settings.get_circuit_breaker_threshold() == 3.75
        assert "agent-10002" not in mgr_reloaded.get_enabled_agents()
        assert mgr_reloaded.get_orchestration_mode() == "fixed"
        assert mgr_reloaded.get_workflow_config() == "default_review_flow"


def test_thread_state_manager():
    mgr = ThreadStateManager()
    channel_id = "C123"
    thread_ts = "1700000000.000100"

    # History limits
    mgr.set_history_limit(channel_id, thread_ts, limit=4, prior_cutoff_index=8)
    assert mgr.get_history_limit(channel_id, thread_ts) == {
        "limit": 4,
        "prior_cutoff_index": 8,
    }

    # Max / Min words
    mgr.set_max_words(channel_id, thread_ts, 100)
    mgr.set_min_words(channel_id, thread_ts, 50)
    assert mgr.get_max_words(channel_id, thread_ts) == 100
    assert mgr.get_min_words(channel_id, thread_ts) == 50

    # File context with FileContext dataclass
    fc = FileContext(file_name="schema.sql", content="CREATE TABLE ...", size=50)
    mgr.set_file_context(channel_id, thread_ts, fc)
    assert mgr.get_file_context(channel_id, thread_ts)["file_name"] == "schema.sql"

    # 503 tracking
    assert mgr.has_agent_503_errored(channel_id, thread_ts, "agent-10001") is False
    mgr.mark_agent_503_errored(channel_id, thread_ts, "agent-10001")
    assert mgr.has_agent_503_errored(channel_id, thread_ts, "agent-10001") is True
    assert mgr.get_503_errored_agents(channel_id, thread_ts) == {"agent-10001"}

    # Stop and clear
    mgr.request_stop(channel_id, thread_ts)
    assert mgr.is_stopped(channel_id, thread_ts) is True

    mgr.cleanup_thread(channel_id, thread_ts)
    assert mgr.get_history_limit(channel_id, thread_ts) is None
    assert mgr.get_max_words(channel_id, thread_ts) is None
    assert mgr.get_file_context(channel_id, thread_ts) is None
    assert mgr.is_stopped(channel_id, thread_ts) is False
    assert mgr.has_agent_503_errored(channel_id, thread_ts, "agent-10001") is False
    assert mgr.get_503_errored_agents(channel_id, thread_ts) == set()

    # Remaining agents operations
    assert mgr.get_remaining_agents(channel_id, thread_ts) == []
    mgr.set_remaining_agents(channel_id, thread_ts, ["agent-10001", "agent-10008", "Critic"])
    assert mgr.get_remaining_agents(channel_id, thread_ts) == ["agent-10001", "agent-10008", "Critic"]
    popped = mgr.pop_remaining_agent(channel_id, thread_ts)
    assert popped == "agent-10001"
    assert mgr.get_remaining_agents(channel_id, thread_ts) == ["agent-10008", "Critic"]
    popped_specific = mgr.pop_remaining_agent(channel_id, thread_ts, "Critic")
    assert popped_specific == "Critic"
    assert mgr.get_remaining_agents(channel_id, thread_ts) == ["agent-10008"]
    mgr.clear_remaining_agents(channel_id, thread_ts)
    assert mgr.get_remaining_agents(channel_id, thread_ts) == []

    # Retry queue operations
    assert mgr.has_pending_retries(channel_id, thread_ts) is False
    mgr.add_to_retry_queue(channel_id, thread_ts, "agent-10011")
    mgr.add_to_retry_queue(channel_id, thread_ts, "agent-10002")
    assert mgr.has_pending_retries(channel_id, thread_ts) is True
    assert mgr.get_retry_queue(channel_id, thread_ts) == ["agent-10011", "agent-10002"]
    popped_retry = mgr.pop_retry_agent(channel_id, thread_ts)
    assert popped_retry == "agent-10011"
    assert mgr.get_retry_queue(channel_id, thread_ts) == ["agent-10002"]
    popped_retry_spec = mgr.pop_retry_agent(channel_id, thread_ts, "agent-10002")
    assert popped_retry_spec == "agent-10002"
    assert mgr.has_pending_retries(channel_id, thread_ts) is False

    # Already retried operations
    assert mgr.is_already_retried(channel_id, thread_ts, "agent-10011") is False
    mgr.mark_already_retried(channel_id, thread_ts, "agent-10011")
    assert mgr.is_already_retried(channel_id, thread_ts, "agent-10011") is True
    assert mgr.get_already_retried(channel_id, thread_ts) == {"agent-10011"}
    mgr.clear_already_retried(channel_id, thread_ts)
    assert mgr.is_already_retried(channel_id, thread_ts, "agent-10011") is False

    # Active task operations
    fake_task = object()
    mgr.set_active_task(channel_id, thread_ts, fake_task)
    assert mgr.get_active_task(channel_id, thread_ts) is fake_task
    other_task = object()
    mgr.clear_active_task(channel_id, thread_ts, other_task)
    assert mgr.get_active_task(channel_id, thread_ts) is fake_task
    mgr.clear_active_task(channel_id, thread_ts, fake_task)
    assert mgr.get_active_task(channel_id, thread_ts) is None

    # Generations operations
    assert mgr.get_generation(channel_id, thread_ts) == 0
    gen1 = mgr.increment_generation(channel_id, thread_ts)
    assert gen1 == 1
    assert mgr.get_generation(channel_id, thread_ts) == 1
    gen2 = mgr.increment_generation(channel_id, thread_ts)
    assert gen2 == 2

    # Custom flow operations
    assert mgr.is_custom_flow(channel_id, thread_ts) is False
    mgr.set_custom_flow(channel_id, thread_ts, True)
    assert mgr.is_custom_flow(channel_id, thread_ts) is True
    mgr.clear_custom_flow(channel_id, thread_ts)
    assert mgr.is_custom_flow(channel_id, thread_ts) is False

    # Reset all
    mgr.set_remaining_agents(channel_id, thread_ts, ["agent-10001"])
    mgr.add_to_retry_queue(channel_id, thread_ts, "agent-10008")
    mgr.increment_generation(channel_id, thread_ts)
    mgr.reset_all()
    assert mgr.get_remaining_agents(channel_id, thread_ts) == []
    assert mgr.get_retry_queue(channel_id, thread_ts) == []
    assert mgr.get_generation(channel_id, thread_ts) == 0


def test_thread_state_manager_eviction():
    """Plan 305: TTL eviction is RAM-only — in-memory tracking/evidence are evicted while
    SQLite thread_context constraints (max_words, history_limit) survive intact."""
    mgr = ThreadStateManager()
    channel = "C_TEST_EVICT"
    ts_inactive = "100.001"
    ts_active = "100.002"

    # Set state on inactive thread
    mgr.set_max_words(channel, ts_inactive, 150)
    mgr.set_history_limit(channel, ts_inactive, 5, 2)
    assert mgr.get_last_activity(channel, ts_inactive) is not None

    # Set state on active thread
    mgr.set_remaining_agents(channel, ts_active, ["agent-10001"])
    assert mgr.is_discussion_active(channel, ts_active) is True
    task_mock = MagicMock()
    task_mock.done.return_value = False
    mgr.set_active_task(channel, ts_active, task_mock)

    # Simulate time passing by artificially backdating timestamps
    mgr.thread_last_activity[(channel, ts_inactive)] = 1000.0
    mgr.thread_last_activity[(channel, ts_active)] = 1000.0

    # Prune with TTL=60s
    pruned = mgr.cleanup_expired_threads(ttl_seconds=60.0)

    # Inactive thread should be evicted from RAM only
    assert pruned == 1
    assert (channel, ts_inactive) not in mgr.thread_last_activity
    # Plan 305: SQLite constraints are PRESERVED by RAM eviction (multi-day retention prunes them)
    assert mgr.get_max_words(channel, ts_inactive) == 150
    assert mgr.get_history_limit(channel, ts_inactive) == {"limit": 5, "prior_cutoff_index": 2}

    # Active thread must be preserved in RAM
    assert mgr.get_remaining_agents(channel, ts_active) == ["agent-10001"]
    assert (channel, ts_active) in mgr.thread_last_activity

    # Clean active thread and ensure it can be evicted from RAM once task is completed
    task_mock.done.return_value = True
    mgr.clear_remaining_agents(channel, ts_active)
    assert mgr.is_discussion_active(channel, ts_active) is False
    pruned_2 = mgr.cleanup_expired_threads(ttl_seconds=60.0)
    assert pruned_2 == 1
    assert (channel, ts_active) not in mgr.thread_last_activity
    # SQLite rows still survive RAM eviction
    assert mgr.get_remaining_agents(channel, ts_active) == []

    # Reset all cleans last activity
    mgr.set_max_words(channel, "999.001", 50)
    assert (channel, "999.001") in mgr.thread_last_activity
    mgr.reset_all()
    assert (channel, "999.001") not in mgr.thread_last_activity


def test_nomination_and_entity_resolver():
    # Initial agents with default workflow preset (default_review_flow: 5-agent fixed flow)
    initial = get_initial_agents()
    assert isinstance(initial, list)
    assert initial == ["agent-10001", "agent-10002", "agent-10003", "agent-10017", "agent-10012"]

    # Tag extraction with exact and partial tags (Option A: external tags use usernames, never agent-100XX)
    tags = entity_resolver.extract_tagged_agents("Hello /[Innovator] and /[LegalAdvisor]")
    assert tags == ["agent-10002", "agent-10011"]
    assert entity_resolver.extract_tagged_agents("Hello /[agent-10002] and /[agent-10011]") == []

    partial_tags = entity_resolver.extract_tagged_agents("Hello /[Visi] and /[LegalAdvisor] and /[Inno]")
    assert partial_tags == ["agent-10001", "agent-10011", "agent-10002"]

    # Plain brackets are NOT extracted as agent tags
    assert entity_resolver.extract_tagged_agents("Hello [Innovator] and [LegalAdvisor]") == []

    # Ambiguous tags should not be extracted as single valid agent tags
    ambig_tags = entity_resolver.extract_tagged_agents("Hello /[Arch] and /[Strategist]")
    assert ambig_tags == ["agent-10008"]

    # Detect ambiguous tags
    detected_ambig = entity_resolver.detect_ambiguous_tags("Hello /[Stra] and /[Visi]")
    assert len(detected_ambig) == 1
    assert detected_ambig[0][0] == "Stra"
    assert "agent-10006" in detected_ambig[0][1]
    assert "agent-10012" in detected_ambig[0][1]

    # Plain brackets do NOT trigger ambiguous tags
    assert entity_resolver.detect_ambiguous_tags("Hello [Arch] and [Visi]") == []

    # Detect unrecognized tags (raw agent-100XX is also unrecognized externally)
    unrecognized = entity_resolver.detect_unrecognized_tags(
        "Hello /[NonExistentAgent] and /[agent-10001] and /[Visi] and [Link](http://a.com)"
    )
    assert unrecognized == ["NonExistentAgent", "agent-10001"]

    # Plain brackets do NOT trigger unrecognized tags
    assert entity_resolver.detect_unrecognized_tags("Hello [NonExistentAgent] and [Visi] and [Link](http://a.com)") == []

    # Parse agent and prompt with partial tag
    agent, prompt, explicit = parse_agent_and_prompt("what do you think /[Inno]", "C1", "T1")
    assert agent == "agent-10002"
    assert "/[Inno]" not in prompt
    assert prompt == "what do you think"
    assert explicit is True

    # Parse multi-agent tags prompt (configure full sandwich pool on a fresh thread)
    from config_store.agent_settings import set_orchestration_mode, set_sandwich_config

    set_orchestration_mode("sandwich", save=False)
    set_sandwich_config([], [], save=False)
    multi_agent, multi_prompt, multi_explicit = parse_agent_and_prompt(
        "/[SecurityArchitect] /[Sceptic] /[Innovator] Pa sad ostatak prompta.", "C1", "T2"
    )
    assert multi_agent == "agent-10008"
    assert multi_prompt == "Pa sad ostatak prompta."
    assert multi_explicit is True

    # Nomination enforcement emits /[Username]
    res = enforce_valid_nomination(
        text="My thoughts on this architecture.",
        current_agent_key="agent-10001",
        remaining=["agent-10002"],
        force_termination=False,
    )
    assert "/[Innovator]" in res

    # Nomination enforcement recognizing valid nomination (username or alias)
    res_partial_nom = enforce_valid_nomination(
        text="Over to you /[Innovator] for your review.",
        current_agent_key="agent-10001",
        remaining=["agent-10002"],
        force_termination=False,
    )
    assert "/[Innovator]" in res_partial_nom

    # Complete nomination removal when blocked from nominating (force_termination=True)
    res_term_inline = enforce_valid_nomination(
        text="My single vision response. /[Sceptic]",
        current_agent_key="agent-10001",
        remaining=[],
        force_termination=True,
    )
    assert res_term_inline == "My single vision response."

    res_term_leadin = enforce_valid_nomination(
        text="My single vision response.\n\nNext: /[Sceptic]",
        current_agent_key="agent-10001",
        remaining=[],
        force_termination=True,
    )
    assert res_term_leadin == "My single vision response."

    res_term_nom_label = enforce_valid_nomination(
        text="My single vision response.\n\nNomination: /[Sceptic]",
        current_agent_key="agent-10001",
        remaining=[],
        force_termination=True,
    )
    assert res_term_nom_label == "My single vision response."

    res_term_over_to = enforce_valid_nomination(
        text="My single vision response. Over to you, /[Sceptic].",
        current_agent_key="agent-10001",
        remaining=[],
        force_termination=True,
    )
    assert res_term_over_to == "My single vision response."

    res_term_intext_mention = enforce_valid_nomination(
        text="As [SecurityArchitect] noted, we agree with the design. /[Sceptic]",
        current_agent_key="agent-10001",
        remaining=[],
        force_termination=True,
    )
    assert res_term_intext_mention == "As [SecurityArchitect] noted, we agree with the design."

    # Complete nomination removal when no agents remain (natural end of panel)
    res_end_of_panel = enforce_valid_nomination(
        text="Final conclusions and recommendations.\n\nNext up: /[Innovator]",
        current_agent_key="agent-10008",
        remaining=[],
        force_termination=False,
    )
    assert res_end_of_panel == "Final conclusions and recommendations."

    # Target file resolution
    files = [{"name": "notes.txt"}, {"name": "schema.sql"}]
    assert resolve_target_file(files, "schema.sql")["name"] == "schema.sql"
    assert resolve_target_file(files, None)["name"] == "schema.sql"


@pytest.mark.anyio
async def test_intent_extractor_class():
    extractor = IntentExtractor()

    # Skip logic
    assert extractor.should_skip("/stop") is True
    assert extractor.should_skip("/file: code.py") is False

    # Extract intent
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {"max_words": 75, "history": 2},
                        "actions": [],
                    }
                )
            )
        )
    ]

    with patch("nlp.intent_extractor.litellm.acompletion", AsyncMock(return_value=mock_resp)):
        intent = await extractor.extract_intent("keep it to 75 words using last 2 messages")
        assert isinstance(intent, ExtractedIntent)
        assert intent.modifiers.get("max_words") == 75
        assert intent.modifiers.get("history") == 2
        assert not intent.has_action("document_reader")


def test_pricing_service_class():
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_file = Path(tmp_dir) / "test_pricing_cache.json"
        ps = PricingService(cache_file=cache_file)

        pricing = ps.get_pricing("gemini/gemini-4-hydrogen")
        assert pricing["input_price_per_1m"] == 1.50
        assert pricing["output_price_per_1m"] == 7.50

        # Save cache
        ps.save_cache({"test-model": {"input_price_per_1m": 5.0, "output_price_per_1m": 15.0}})
        loaded = ps.load_cache()
        assert "test-model" in loaded
        assert loaded["test-model"]["input_price_per_1m"] == 5.0


def test_thread_usage_tracker_class():
    tracker = ThreadUsageTracker()
    tracker.clear_all()

    channel_id = "C999"
    thread_ts = "1700000000.123456"

    tracker.record_tokens(
        channel_id=channel_id,
        thread_ts=thread_ts,
        model_name="gemini/gemini-3.8-flash",
        prompt_tokens=1000,
        completion_tokens=500,
        channel_name="#general",
    )

    costs = tracker.calculate_thread_costs(channel_id, thread_ts)
    assert costs["grand_prompt_tokens"] == 1000
    assert costs["grand_completion_tokens"] == 500
    assert costs["grand_total_tokens"] == 1500
    assert costs["grand_total_cost_usd"] > 0.0

    total_usd = tracker.get_thread_total_cost_usd(channel_id, thread_ts)
    assert total_usd == costs["grand_total_cost_usd"]


def test_orchestration_mode_from_value():
    assert OrchestrationMode.from_value(OrchestrationMode.FIXED) is OrchestrationMode.FIXED
    assert OrchestrationMode.from_value("  SCATTER_GATHER ") is OrchestrationMode.SCATTER_GATHER
    assert OrchestrationMode.from_value("fixed") is OrchestrationMode.FIXED
    assert OrchestrationMode.from_value("invalid_mode") is OrchestrationMode.SANDWICH
    assert OrchestrationMode.from_value("") is OrchestrationMode.SANDWICH

