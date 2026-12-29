import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from agents.thread_notes_agent import configure_trigger_thread_notes_update
from conftest import async_noop_sleep, make_mock_acompletion
from core.llm_utils import configure_llm_completion_fn
from orchestration.agent_router import (
    configure_router_sleep_fn,
    process_and_respond,
)
from config_store.agent_settings import (
    get_enabled_agents,
    load_enabled_agents,
    reset_enabled_agents,
    set_agent_enabled,
    set_fixed_config,
    set_orchestration_mode,
    set_sandwich_config,
    settings_manager,
    toggle_agent,
)
from config_store.app_settings import (
    get_circuit_breaker_threshold,
    is_circuit_breaker_enabled,
    set_circuit_breaker_enabled,
    set_circuit_breaker_threshold,
)
from orchestration.nomination import get_initial_agents, parse_agent_and_prompt
from orchestration.thread_state import thread_state_manager
from pipeline.directive_parser import is_stop_command
from services.slack import configure_fetch_thread_history, configure_post_agent_response
from services.slack_home import build_app_home_view


@pytest.fixture(autouse=True)
def setup_test_environment():
    reset_enabled_agents()
    set_orchestration_mode("sandwich")
    set_sandwich_config([], [])
    set_fixed_config([])
    thread_state_manager.reset_all()
    configure_router_sleep_fn(async_noop_sleep)
    configure_trigger_thread_notes_update(MagicMock())


@pytest.mark.anyio
async def test_scenario_2_multiple_agents_custom_flow():
    """
    Scenario: User tags multiple specific agents.
    Expected: Only those agents speak in order, intermediate choices are validated, and flow ends after the last one.
    """
    thread_state_manager.reset_all()

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append(text)
        return {"ok": True, "ts": f"12345.{len(posted_messages)}"}

    configure_post_agent_response(mock_post_agent_response)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    thread_key = ("C123", "12345.0002")

    # Step 1: User requests 2 specific agents: /[Innovator] and /[LegalAdvisor]
    mock_choice_1 = MagicMock()
    # Innovator attempts to nominate SecurityArchitect prematurely (SecurityArchitect was not in user's list)
    mock_choice_1.message.content = "Innovative idea. /[SecurityArchitect]"
    mock_choice_1.message.tool_calls = None
    mock_response_1 = MagicMock(choices=[mock_choice_1], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_response_1))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0002",
        raw_text="/[Innovator] /[LegalAdvisor] Debate this feature",
        is_bot_trigger=False,
    )

    # Innovator's premature SecurityArchitect nomination should be corrected to LegalAdvisor
    assert thread_state_manager.discussion.is_custom_flow(thread_key[0], thread_key[1])
    assert thread_state_manager.discussion.get_remaining_agents(thread_key[0], thread_key[1]) == ["agent-10011"]
    assert "/[LegalAdvisor]" in posted_messages[0]

    # Step 2: Next bot trigger for LegalAdvisor (the last custom agent)
    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = "Tech lead evaluation and conclusion. /[SecurityArchitect]"
    mock_choice_2.message.tool_calls = None
    mock_response_2 = MagicMock(choices=[mock_choice_2], usage=None)

    def handle_turn_2(*args, **kwargs):
        captured_messages = kwargs.get("messages") or []
        handle_turn_2.captured_user_prompt = captured_messages[-1]["content"]
        return mock_response_2

    configure_llm_completion_fn(make_mock_acompletion(handle_turn_2))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0002",
        raw_text="/[LegalAdvisor] Debate this feature",
        is_bot_trigger=True,
    )

    # Last custom agent cleanly terminates
    assert "CRITICAL CONSTRAINT" in handle_turn_2.captured_user_prompt
    assert not thread_state_manager.discussion.is_custom_flow(thread_key[0], thread_key[1])
    assert not thread_state_manager.discussion.has_remaining_agents_key(thread_key[0], thread_key[1])
    assert "/[SecurityArchitect]" not in posted_messages[1]
    assert "/[agent-10008]" not in posted_messages[1]


@pytest.mark.anyio
async def test_scenario_3_no_agent_tagged_default_flow():
    """
    Scenario: User tags NO agent (plain message / app_mention).
    Expected: Default flow starts with Visionary, initializes all 15 panel agents,
    programmatically prevents premature SecurityArchitect nomination, and finishes with SecurityArchitect.
    """
    thread_state_manager.reset_all()

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append(text)
        return {"ok": True, "ts": f"12345.{len(posted_messages)}"}

    configure_post_agent_response(mock_post_agent_response)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    thread_key = ("C123", "12345.0003")

    # Step 1: Plain user prompt (no tags)
    mock_choice_1 = MagicMock()
    mock_choice_1.message.content = "Vision for the product. /[Sceptic]"
    mock_choice_1.message.tool_calls = None
    mock_response_1 = MagicMock(choices=[mock_choice_1], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_response_1))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0003",
        raw_text="<@U12345> Give me commercial ideas for Benford Law",
        is_bot_trigger=False,
    )

    # Default starts with Visionary and initializes all panel agents (17 total - 1 active = 16 remaining)
    assert not thread_state_manager.discussion.is_custom_flow(thread_key[0], thread_key[1])
    assert len(thread_state_manager.discussion.get_remaining_agents(thread_key[0], thread_key[1])) == 16
    assert "/[Sceptic]" in posted_messages[0]

    # Step 2: Intermediate agent (Monitoring Specialist) tries to prematurely nominate SecurityArchitect
    thread_state_manager.discussion.set_remaining_agents(
        thread_key[0],
        thread_key[1],
        [
            "agent-10007",
            "agent-10008",
            "agent-10003",
        ],
    )

    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = "Monitoring review. /[Innovator]"
    mock_choice_2.message.tool_calls = None
    mock_response_2 = MagicMock(choices=[mock_choice_2], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_response_2))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0003",
        raw_text="/[Sceptic] next",
        is_bot_trigger=True,
    )

    # Premature Innovator tag is programmatically replaced with first remaining agent (UserAdvocate)
    assert "/[UserAdvocate]" in posted_messages[1]
    assert "agent-10007" in thread_state_manager.discussion.get_remaining_agents(thread_key[0], thread_key[1])

    # Step 3: Intermediate agent (UserAdvocate) speaks and nominates next remaining agent (SecurityArchitect)
    thread_state_manager.discussion.set_remaining_agents(thread_key[0], thread_key[1], ["agent-10007", "agent-10008"])

    mock_choice_3 = MagicMock()
    mock_choice_3.message.content = "User experience review finished."
    mock_choice_3.message.tool_calls = None
    mock_response_3 = MagicMock(choices=[mock_choice_3], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_response_3))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0003",
        raw_text="/[UserAdvocate] next",
        is_bot_trigger=True,
    )

    # Next agent is SecurityArchitect
    assert thread_state_manager.discussion.get_remaining_agents(thread_key[0], thread_key[1]) == ["agent-10008"]
    assert "/[SecurityArchitect]" in posted_messages[2]

    # Step 4: SecurityArchitect executes final summary
    mock_choice_4 = MagicMock()
    mock_choice_4.message.content = "Final architecture summary. /[Visionary]"
    mock_choice_4.message.tool_calls = None
    mock_response_4 = MagicMock(choices=[mock_choice_4], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_response_4))

    await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0003",
        raw_text="/[SecurityArchitect] next",
        is_bot_trigger=True,
    )

    # SecurityArchitect finishes, state cleaned up, tags stripped
    assert not thread_state_manager.discussion.has_remaining_agents_key(thread_key[0], thread_key[1])
    assert "/[Visionary]" not in posted_messages[3]
    assert "/[agent-10001]" not in posted_messages[3]


def test_is_stop_command():
    # Valid stop commands (/stop syntax anywhere with whitespace or start/end boundaries)
    assert is_stop_command("<@U12345> /stop") is True
    assert is_stop_command("<@U12345> /STOP!") is True
    assert is_stop_command("<@U12345> /Stop.") is True
    assert is_stop_command("@Izvor Hub /stop") is True
    assert is_stop_command("@Izvor Test /stop") is True
    assert is_stop_command("@Izvor /stop") is True
    assert is_stop_command("@app_mention /stop") is True
    assert is_stop_command("[agent-10001] /stop") is True
    assert is_stop_command("/stop") is True
    assert is_stop_command("anything /stop bla") is True
    assert is_stop_command("/stop bla bla") is True
    assert is_stop_command("bla bla /stop") is True
    assert is_stop_command("<@U12345> /stop discussion") is True
    assert is_stop_command("<@U12345> /stop flow") is True
    assert is_stop_command("<@U12345> /stop please") is True
    assert is_stop_command("<@U12345> please /stop") is True
    assert is_stop_command("<@U12345> @Gemini Visionary /stop") is True

    # Negative cases (should NOT be treated as stop commands)
    assert is_stop_command("<@U12345> /stani") is False
    assert is_stop_command("<@U12345> /zaustavi") is False
    assert is_stop_command("<@U12345> /prekini") is False
    assert is_stop_command("http://example.com/stop") is False
    assert is_stop_command("/stopwatch") is False
    assert is_stop_command("<@U12345> How do I stop a docker container?") is False
    assert is_stop_command("<@U12345> Where is the nearest bus stop?") is False
    assert is_stop_command("<@U12345> Can you stop by our office tomorrow?") is False
    assert (
        is_stop_command("[agent-10001] Design a stop-motion animation pipeline") is False
    )
    assert is_stop_command("<@U12345> stop") is False
    assert is_stop_command("") is False


@pytest.mark.anyio
async def test_thread_stop_during_llm_execution():
    """
    Scenario: While an agent is in the middle of executing its LLM call,
    the user sends a stop command in that thread.
    Expected (CB-01 strict stop supersession):
    1. request_stop increments generation so the in-flight LLM turn is superseded without posting.
    2. State is cleaned up and stop_requested=1 remains persisted.
    """
    thread_state_manager.reset_all()

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append(text)
        return {"ok": True, "ts": "12345.0004"}

    configure_post_agent_response(mock_post_agent_response)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    thread_key = ("C123", "12345.0004")

    mock_choice = MagicMock()
    # Model generates response and tries to nominate next agent
    mock_choice.message.content = "Here is my architecture analysis. /[Innovator]"
    mock_choice.message.tool_calls = None
    mock_response = MagicMock(choices=[mock_choice], usage=None)

    def handle_with_stop_injected(*args, **kwargs):
        # Simulate user posting stop command while LLM call is running in background
        thread_state_manager.request_stop("C123", "12345.0004")
        return mock_response

    configure_llm_completion_fn(make_mock_acompletion(handle_with_stop_injected))

    res = await process_and_respond(
        channel_id="C123",
        thread_ts="12345.0004",
        raw_text="<@U12345> Give me system designs",
        is_bot_trigger=False,
    )

    # 1. In-flight turn was superseded by /stop and did not post
    assert res.get("cancelled") is True and res.get("reason") == "superseded"
    assert len(posted_messages) == 0

    # 2. State cleaned up and stop flag persisted
    assert not thread_state_manager.discussion.has_remaining_agents_key(thread_key[0], thread_key[1])
    assert thread_state_manager.discussion.is_stopped(thread_key[0], thread_key[1])
    assert not thread_state_manager.discussion.is_custom_flow(thread_key[0], thread_key[1])


def test_locked_agents_cannot_be_disabled():
    reset_enabled_agents()
    # All agents can be freely toggled on and off (no locked agents)
    assert set_agent_enabled("agent-10001", False) is True
    assert "agent-10001" not in settings_manager.enabled_agents

    assert set_agent_enabled("agent-10008", False) is True
    assert "agent-10008" not in settings_manager.enabled_agents

    assert set_agent_enabled("agent-10003", False) is True
    assert "agent-10003" not in settings_manager.enabled_agents


def test_toggleable_agent_enable_and_disable():
    reset_enabled_agents()
    assert "agent-10002" in settings_manager.enabled_agents

    # Disable Innovator (agent-10002 is part of default_review_flow)
    assert set_agent_enabled("agent-10002", False) is True
    assert "agent-10002" not in settings_manager.enabled_agents
    assert "agent-10002" not in get_initial_agents()

    # Re-enable via toggle_agent
    assert toggle_agent("agent-10002") is True
    assert "agent-10002" in settings_manager.enabled_agents
    assert "agent-10002" in get_initial_agents()


def test_disabled_agent_can_still_be_explicitly_tagged():
    reset_enabled_agents()
    # Disable LegalAdvisor for automatic debate
    set_agent_enabled("agent-10011", False)
    assert "agent-10011" not in get_initial_agents()

    # User explicitly tags the disabled agent
    agent_key, prompt, was_explicit = parse_agent_and_prompt(
        "/[LegalAdvisor] Direct question to disabled agent",
        "C_TEST",
        "123.001",
    )
    assert agent_key == "agent-10011"
    assert prompt == "Direct question to disabled agent"
    assert was_explicit is True

    # User mentions persona name without brackets -> does NOT tag disabled agent, falls back to default agent
    agent_key_2, _, was_explicit_2 = parse_agent_and_prompt(
        "<@U123> @MistLar LegalAdvisor Direct question to disabled agent",
        "C_TEST",
        "123.002",
    )
    assert agent_key_2 in get_enabled_agents()
    assert was_explicit_2 is False


def test_build_app_home_view():
    reset_enabled_agents()
    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(2.50)
    view = build_app_home_view()
    assert view["type"] == "home"
    blocks = view["blocks"]
    assert len(blocks) > 10

    # Header block
    assert blocks[0]["type"] == "header"

    # Action IDs present
    action_ids = []
    for b in blocks:
        if "accessory" in b:
            action_ids.append(b["accessory"].get("action_id", ""))
        elif "elements" in b:
            for el in b["elements"]:
                action_ids.append(el.get("action_id", ""))
        elif "element" in b and isinstance(b["element"], dict):
            action_ids.append(b["element"].get("action_id", ""))

    assert "bulk_enable_all" in action_ids
    assert "bulk_disable_all" in action_ids
    assert "toggle_agent_radio:agent-10011" in action_ids
    assert "toggle_circuit_breaker_radio" in action_ids
    assert "set_circuit_breaker_threshold_input" in action_ids
    assert "save_circuit_breaker_threshold_button" in action_ids
    assert "set_circuit_breaker_preset:0.50" in action_ids

    # Dynamic block IDs present
    block_ids = [b.get("block_id") for b in blocks if "block_id" in b]
    assert "cb_threshold_block_2.50" in block_ids
    assert "agent_toggle_block_agent-10011_on" in block_ids

    # Agent username heading rendered without internal agent ID brackets
    assert any("Visionary" in b.get("text", {}).get("text", "") for b in blocks)
    assert all("[agent-10011]" not in b.get("text", {}).get("text", "") for b in blocks)


def test_settings_persistence(tmp_path):
    test_state_path = tmp_path / "test_agent_state.json"
    test_state_backup_path = tmp_path / "test_agent_state_backup.json"
    base_bytes_before = settings_manager.active_settings_file.read_bytes()
    settings_manager.configure_paths(
        agent_state_file=test_state_path,
        agent_state_backup_file=test_state_backup_path,
    )

    # 1. Reset and disable specific agents & set circuit-breaker config
    reset_enabled_agents()
    set_agent_enabled("agent-10011", False)
    set_agent_enabled("agent-10002", False)
    set_circuit_breaker_enabled(True)
    set_circuit_breaker_threshold(3.50)

    assert test_state_path.exists()
    assert settings_manager.active_settings_file.read_bytes() == base_bytes_before
    persisted = json.loads(test_state_path.read_text(encoding="utf-8"))
    assert persisted["agent_enabled_overrides"] == {"agent-10011": False, "agent-10002": False}
    assert "agent-10011" not in settings_manager.enabled_agents
    assert "agent-10002" not in settings_manager.enabled_agents
    assert is_circuit_breaker_enabled() is True
    assert get_circuit_breaker_threshold() == 3.50

    # 2. Simulate server restart by clearing memory and calling load_enabled_agents()
    settings_manager.enabled_agents.clear()
    assert len(settings_manager.enabled_agents) == 0

    loaded = load_enabled_agents()
    assert "agent-10011" not in loaded
    assert "agent-10002" not in loaded
    # Verify locked agents are always present even on reload (17 total - 2 disabled = 15)
    assert "agent-10001" in loaded
    assert "agent-10003" in loaded
    assert "agent-10008" in loaded
    assert len(loaded) == 15
    assert is_circuit_breaker_enabled() is True
    assert get_circuit_breaker_threshold() == 3.50


def test_is_discussion_active_behavior():
    thread_key = ("C_ACTIVE_TEST", "12345.1001")
    thread_state_manager.discussion.clear_remaining_agents(thread_key[0], thread_key[1])
    thread_state_manager.retry.clear_retry_queue(*thread_key)
    thread_state_manager.discussion.active_thread_tasks.pop(thread_key, None)

    # 1. Fresh / idle thread is not active
    assert thread_state_manager.is_discussion_active("C_ACTIVE_TEST", "12345.1001") is False

    # 2. Active when remaining agents exist
    thread_state_manager.discussion.set_remaining_agents(thread_key[0], thread_key[1], ["agent-10011"])
    assert thread_state_manager.is_discussion_active("C_ACTIVE_TEST", "12345.1001") is True

    # 3. Active when retry queue has entries
    thread_state_manager.discussion.clear_remaining_agents(thread_key[0], thread_key[1])
    thread_state_manager.retry.clear_retry_queue(*thread_key)
    thread_state_manager.retry.add_to_retry_queue(thread_key[0], thread_key[1], "agent-10002")
    assert thread_state_manager.is_discussion_active("C_ACTIVE_TEST", "12345.1001") is True

    # Clean up
    thread_state_manager.retry.clear_retry_queue(*thread_key)
    assert thread_state_manager.is_discussion_active("C_ACTIVE_TEST", "12345.1001") is False


@pytest.mark.anyio
async def test_interrupt_thread_discussion_clears_state_and_cancels_task():
    import asyncio

    thread_key = ("C_INTERRUPT_TEST", "12345.1002")

    thread_state_manager.discussion.set_remaining_agents(thread_key[0], thread_key[1], ["agent-10011", "agent-10002"])
    thread_state_manager.retry.add_to_retry_queue(thread_key[0], thread_key[1], "agent-10001")
    thread_state_manager.retry.mark_already_retried(thread_key[0], thread_key[1], "agent-10011")
    thread_state_manager.discussion.set_custom_flow(thread_key[0], thread_key[1], True)
    thread_state_manager.discussion.request_stop(thread_key[0], thread_key[1])

    # Create dummy running background task
    async def dummy_coro():
        await asyncio.sleep(100)

    task = asyncio.create_task(dummy_coro())
    thread_state_manager.discussion.active_thread_tasks[thread_key] = task

    initial_gen = thread_state_manager.get_generation(thread_key[0], thread_key[1])

    # Trigger interrupt
    thread_state_manager.interrupt_discussion("C_INTERRUPT_TEST", "12345.1002")

    # Verify task cancelled, generation incremented, state maps wiped
    try:
        await task
    except asyncio.CancelledError:
        pass
    assert task.cancelled() is True
    assert thread_state_manager.get_generation(thread_key[0], thread_key[1]) == initial_gen + 1
    assert not thread_state_manager.discussion.has_remaining_agents_key(thread_key[0], thread_key[1])
    assert not thread_state_manager.retry.has_pending_retries(*thread_key)
    assert not thread_state_manager.retry.get_already_retried(*thread_key)
    assert not thread_state_manager.discussion.is_custom_flow(thread_key[0], thread_key[1])
    assert not thread_state_manager.discussion.is_stopped(thread_key[0], thread_key[1])
    assert thread_state_manager.is_discussion_active("C_INTERRUPT_TEST", "12345.1002") is False


@pytest.mark.anyio
async def test_interruption_during_llm_execution_aborts_superseded_turn():
    """
    Scenario: Agent 1 of Turn 1 is in the middle of litellm call.
    User submits a new prompt in that thread.
    interrupt_thread_discussion is called.
    Expected:
    - Turn 1 LLM response is discarded and Turn 1 DOES NOT post to Slack.
    - Turn 2 (new query) processes and posts to Slack.
    """
    thread_key = ("C_INTERRUPT_LLM", "12345.1003")
    thread_state_manager.discussion.clear_remaining_agents(thread_key[0], thread_key[1])
    thread_state_manager.discussion.active_thread_tasks.pop(thread_key, None)

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "12345.1003"}

    configure_post_agent_response(mock_post_agent_response)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    mock_choice_1 = MagicMock()
    mock_choice_1.message.content = "Turn 1 answer to old query. /[LegalAdvisor]"
    mock_choice_1.message.tool_calls = None
    mock_resp_1 = MagicMock(choices=[mock_choice_1], usage=None)

    def handle_turn_1(*args, **kwargs):
        # Simulate user interruption arriving while Turn 1 is waiting on LLM
        thread_state_manager.interrupt_discussion("C_INTERRUPT_LLM", "12345.1003")
        return mock_resp_1

    configure_llm_completion_fn(make_mock_acompletion(handle_turn_1))

    # Run Turn 1
    res1 = await process_and_respond(
        channel_id="C_INTERRUPT_LLM",
        thread_ts="12345.1003",
        raw_text="<@U12345> Old query topic 1",
        is_bot_trigger=False,
    )

    # Turn 1 should be superseded and post NO message to Slack
    assert res1.get("cancelled") is True
    assert len(posted_messages) == 0

    # Now run Turn 2 (the new user query)
    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = "Turn 2 answer to new query. /[LegalAdvisor]"
    mock_choice_2.message.tool_calls = None
    mock_resp_2 = MagicMock(choices=[mock_choice_2], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_resp_2))

    await process_and_respond(
        channel_id="C_INTERRUPT_LLM",
        thread_ts="12345.1003",
        raw_text="<@U12345> New query topic 2",
        is_bot_trigger=False,
    )

    # Turn 2 successfully posts
    assert len(posted_messages) == 1
    assert "Turn 2 answer to new query." in posted_messages[0]["text"]
    assert "/[LegalAdvisor]" in posted_messages[0]["text"]


@pytest.mark.anyio
async def test_interruption_during_pacing_delay_aborts_superseded_turn():
    """
    Scenario: Agent 1 completes LLM and is during the 3-second pacing delay.
    User submits a new prompt in that thread.
    Expected:
    - Turn 1 does not post to Slack.
    """
    thread_key = ("C_INTERRUPT_SLEEP", "12345.1004")
    thread_state_manager.discussion.clear_remaining_agents(thread_key[0], thread_key[1])
    thread_state_manager.discussion.active_thread_tasks.pop(thread_key, None)

    posted_messages = []

    async def mock_post_agent_response(
        channel_id, thread_ts, text, username, icon_url=None
    ):
        posted_messages.append({"text": text, "username": username})
        return {"ok": True, "ts": "12345.1004"}

    configure_post_agent_response(mock_post_agent_response)
    configure_fetch_thread_history(AsyncMock(return_value=[]))

    mock_choice = MagicMock()
    mock_choice.message.content = "Turn 1 answer before sleep. /[LegalAdvisor]"
    mock_choice.message.tool_calls = None
    mock_resp = MagicMock(choices=[mock_choice], usage=None)

    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: mock_resp))

    # Interrupt injected during asyncio.sleep in router
    async def mock_sleep_with_interrupt(duration):
        thread_state_manager.interrupt_discussion("C_INTERRUPT_SLEEP", "12345.1004")

    configure_router_sleep_fn(mock_sleep_with_interrupt)

    res = await process_and_respond(
        channel_id="C_INTERRUPT_SLEEP",
        thread_ts="12345.1004",
        raw_text="<@U12345> Query that gets interrupted during delay",
        is_bot_trigger=False,
    )

    # Turn 1 should be cancelled/superseded and not post
    assert res.get("cancelled") is True
    assert len(posted_messages) == 0


@pytest.mark.anyio
async def test_process_and_respond_history_limit_subsequent_bot_rounds():
    """
    Scenario: Following the previous prompt (/history 2), a bot trigger occurs (e.g. Mistral_LegalAdvisor).
    Expected:
    - Scribe/Slack history has 5 prior messages + user prompt + Agent 1 reply.
    - LiteLLM receives last 2 prior messages + user prompt + Agent 1 reply + closing user turn.
    """
    # Simulate active history limit from turn 1
    thread_state_manager.set_history_limit(
        "C_HIST_TEST_2", "12345.3001", limit=2, prior_cutoff_index=5
    )

    mock_history = [
        {"role": "user", "content": "Message 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Message 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Message 3"},
        # Discussion started here:
        {"role": "user", "content": "What now?"},
        {
            "role": "assistant",
            "content": "[Visionary]: Visionary response. /[LegalAdvisor]",
        },
    ]

    configure_fetch_thread_history(AsyncMock(return_value=mock_history))

    captured_messages = []

    mock_choice = MagicMock()
    mock_choice.message.content = "LegalAdvisor response. /[Sceptic]"
    mock_choice.message.tool_calls = None
    mock_resp = MagicMock(choices=[mock_choice], usage=None)

    def handle_turn(*args, **kwargs):
        msgs = kwargs.get("messages") or []
        if msgs and not captured_messages:
            captured_messages.extend(msgs)
        return mock_resp

    configure_llm_completion_fn(make_mock_acompletion(handle_turn))
    configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "12345.3003"}))

    await process_and_respond(
        channel_id="C_HIST_TEST_2",
        thread_ts="12345.3001",
        raw_text="Visionary response. /[LegalAdvisor]",
        is_bot_trigger=True,
    )

    # Verify captured_messages:
    # 0: system prompt
    # 1: context prefix (ensures start is user)
    # 2: Reply 2 (prior)
    # 3: Message 3 coalesced with What now? (prior consecutive user turns normalized)
    # 4: Visionary response... (discussion reply 1)
    # 5: user turn prompting LegalAdvisor (ensures conversation ends with user)
    assert len(captured_messages) == 6
    assert captured_messages[0]["role"] == "system"
    assert captured_messages[1]["role"] == "user"
    assert captured_messages[2] == {"role": "assistant", "content": "Reply 2"}
    assert captured_messages[3]["role"] == "user"
    assert "Message 3" in captured_messages[3]["content"]
    assert "What now?" in captured_messages[3]["content"]
    assert captured_messages[4]["role"] == "assistant"
    assert "[Visionary]" in captured_messages[4]["content"]
    assert captured_messages[5]["role"] == "user"
    assert "You have been called to speak as" in captured_messages[5]["content"]


@pytest.mark.anyio
async def test_process_and_respond_subsequent_prompt_resets_full_history():
    """
    Scenario: In a thread that previously had /history 2, a new user prompt is submitted WITHOUT /history.
    Expected:
    - THREAD_HISTORY_LIMITS is cleared.
    - LiteLLM receives ALL prior messages (complete thread history) + new prompt.
    """
    # Simulate pre-existing limit
    thread_state_manager.set_history_limit(
        "C_HIST_TEST_RESET", "12345.4001", limit=2, prior_cutoff_index=3
    )

    mock_history = [
        {"role": "user", "content": "Message 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Message 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "<@U12345> Tell me more"},
    ]

    configure_fetch_thread_history(AsyncMock(return_value=mock_history))

    captured_messages = []

    mock_choice = MagicMock()
    mock_choice.message.content = "Full history response. /[LegalAdvisor]"
    mock_choice.message.tool_calls = None
    mock_resp = MagicMock(choices=[mock_choice], usage=None)

    def handle_turn(*args, **kwargs):
        msgs = kwargs.get("messages") or []
        if msgs and not captured_messages:
            captured_messages.extend(msgs)
        return mock_resp

    configure_llm_completion_fn(make_mock_acompletion(handle_turn))
    configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "12345.4002"}))

    await process_and_respond(
        channel_id="C_HIST_TEST_RESET",
        thread_ts="12345.4001",
        raw_text="<@U12345> Tell me more",
        is_bot_trigger=False,
    )

    # Limit should be cleared
    assert thread_state_manager.get_history_limit("C_HIST_TEST_RESET", "12345.4001") is None

    # Verify all 4 prior messages + new prompt are in context:
    assert len(captured_messages) == 6
    assert captured_messages[0]["role"] == "system"
    assert captured_messages[1] == {"role": "user", "content": "Message 1"}
    assert captured_messages[2] == {"role": "assistant", "content": "Reply 1"}
    assert captured_messages[3] == {"role": "user", "content": "Message 2"}
    assert captured_messages[4] == {"role": "assistant", "content": "Reply 2"}
    assert captured_messages[5]["role"] == "user"
    assert "Tell me more" in captured_messages[5]["content"]


# ---------- DEEP-229 (T-3.3): bot-trigger excluded-agent fallback removed from remaining_agents ----------


@pytest.mark.anyio
async def test_da229_bot_trigger_excluded_fallback_removed_from_remaining_agents():
    """Positive: a bot-trigger turn nominating an excluded agent falls back to eligible[0]
    AND removes it (plus aliases) from remaining_agents so it never runs twice consecutively."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_DA229", "1.1"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.set_excluded_agents(ch, ts, ["agent-10002"])
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/[agent-10002]", user_id="U_BOT", is_bot_trigger=True)
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is None  # turn proceeds
        assert ctx.agent_key == "agent-10003"  # eligible[0] fallback (agent-10002 was excluded)
        # The fallback speaker was removed from remaining_agents before ContextPrepStage,
        # so agent-10003 runs once and agent-10007 is the next in queue.
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10007"]
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_da229_all_remaining_excluded_halts_cleanly():
    """Boundary: when every remaining agent is excluded, ctx.agent_key becomes empty and the
    turn halts cleanly (no error, no crash)."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_DA229B", "1.2"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    # Exclude the nominated agent AND all remaining agents.
    thread_state_manager.set_excluded_agents(ch, ts, ["agent-10002", "agent-10003", "agent-10007"])
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/[agent-10002]", user_id="U_BOT", is_bot_trigger=True)
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert ctx.agent_key == ""  # no eligible fallback (Plan 307: agent_key is always str; "" marks no agent)
        assert res is not None and res.get("halted") is True  # halts cleanly, no exception
        assert res.get("reason") == "no_agents_available"
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_r3_2_excluded_alias_skipped_in_bot_trigger_fallback():
    """R3-2 / DEEP-229 boundary: when the excluded set uses a display-name alias ("Sceptic" ->
    canonical agent-10003) while remaining_agents holds canonical keys, the bot-trigger fallback
    must filter against the canonical excluded set — skipping the excluded agent-10003 and
    selecting agent-10007 (which is then removed from remaining_agents)."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_R3_2", "1.1"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    # Exclude via display-name aliases: "Sceptic" -> agent-10003 (which IS in remaining_agents) and
    # "Innovator" -> agent-10002 (NOT in remaining_agents). Nominating Innovator triggers the
    # excluded-agent fallback while agent-10003 stays in the remaining pool.
    thread_state_manager.set_excluded_agents(ch, ts, ["Sceptic", "Innovator"])
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        # Nominate the excluded Innovator (agent-10002, not in remaining) -> triggers the fallback.
        ctx = TurnContext(channel_id=ch, thread_ts=ts, raw_text="/[Innovator]", user_id="U_BOT", is_bot_trigger=True)
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is None  # turn proceeds
        # The excluded canonical agent-10003 (via the "Sceptic" alias) is skipped; agent-10007 selected.
        assert ctx.agent_key == "agent-10007"
        # The selected fallback was removed from remaining_agents (agent-10003 remains).
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10003"]
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_t31_excluded_alias_override_blocked_on_normal_bot_trigger():
    """Plan 299 (T-3.1) negative: excluded={'Sceptic'} (display-name alias of agent-10003)
    with target_agent_override='agent-10003' must NOT select agent-10003 — the override check
    compares against the canonicalized excluded set, not raw alias spellings. Pre-fix the raw
    membership test missed the alias and executed the excluded agent."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_T31_OVR", "1.1"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.set_excluded_agents(ch, ts, ["Sceptic"])  # alias of agent-10003
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="/[Visionary] status?",
            user_id="U_BOT",
            is_bot_trigger=True,
            target_agent_override="agent-10003",
        )
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is None  # turn proceeds via the raw-text nomination
        # The excluded override was blocked; the parsed nomination (Visionary) wins instead.
        assert ctx.agent_key == "agent-10001"
        assert ctx.agent_key != "agent-10003"
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_t31_excluded_alias_override_blocked_on_isolated_branch():
    """Plan 299 (T-3.1) negative + positive control: on an isolated branch an excluded
    override (agent-10003 via the 'Sceptic' alias) must halt cleanly with no agent instead of
    executing (pre-fix it ran), while a non-excluded override still runs normally."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_T31_ISO", "1.1"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.set_excluded_agents(ch, ts, ["Sceptic"])  # alias of agent-10003
    thread_state_manager.set_remaining_agents(ch, ts, ["agent-10003", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        # Negative: excluded override on an isolated branch -> clean no-agent halt.
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="scatter branch prompt",
            user_id="U_BOT",
            is_bot_trigger=True,
            target_agent_override="agent-10003",
            isolated_branch=True,
        )
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert ctx.agent_key == ""  # excluded override NOT executed (Plan 307: "" marks no agent)
        assert res is not None and res.get("halted") is True
        assert res.get("reason") == "no_agents_available"

        # Positive control: a non-excluded override still runs on an isolated branch.
        ctx2 = TurnContext(
            channel_id=ch,
            thread_ts=ts,
            raw_text="scatter branch prompt",
            user_id="U_BOT",
            is_bot_trigger=True,
            target_agent_override="agent-10007",
            isolated_branch=True,
        )
        ctx2.my_generation = thread_state_manager.get_generation(ch, ts)
        res2 = await pipeline.validation_stage.stage_validate_and_parse(ctx2)
        assert res2 is None
        assert ctx2.agent_key == "agent-10007"
    finally:
        reset_intent_extractor()


@pytest.mark.anyio
async def test_t31_bot_trigger_fallback_assigns_canonical_key_for_alias():
    """Plan 299 (T-3.1) positive: with remaining_agents=['Sceptic', 'agent-10007'] (raw
    display-name alias first), the excluded-nomination fallback must assign the CANONICAL key
    agent-10003 to ctx.agent_key — not the raw 'Sceptic' spelling — so in-flight tracking,
    HITL, and audits never observe an alias as the active speaker. Pre-fix ctx.agent_key was
    the raw alias."""
    from conftest import noop_intent_extractor
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    ch, ts = "C_T31_CANON", "1.1"
    thread_state_manager.reset_all()
    thread_state_manager.set_language(ch, ts, "English")
    thread_state_manager.set_excluded_agents(ch, ts, ["Innovator"])  # alias of agent-10002
    thread_state_manager.set_remaining_agents(ch, ts, ["Sceptic", "agent-10007"])

    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
    )
    pipeline.post_system_message_fn = AsyncMock()

    configure_intent_extractor(noop_intent_extractor)
    try:
        # Nominate the excluded Innovator (agent-10002) -> triggers the eligible[0] fallback.
        ctx = TurnContext(
            channel_id=ch, thread_ts=ts, raw_text="/[Innovator] go", user_id="U_BOT", is_bot_trigger=True
        )
        ctx.my_generation = thread_state_manager.get_generation(ch, ts)
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)
        assert res is None  # turn proceeds with the fallback speaker
        # eligible[0] was the raw alias 'Sceptic'; the assigned key must be canonical.
        assert ctx.agent_key == "agent-10003"
        # The fallback speaker (plus its alias spellings) was removed from remaining_agents.
        assert thread_state_manager.get_remaining_agents(ch, ts) == ["agent-10007"]
        # In-flight tracking observed the canonical key, never the raw alias.
        assert thread_state_manager.pop_in_flight_agents(ch, ts) == ["agent-10003"]
    finally:
        reset_intent_extractor()
