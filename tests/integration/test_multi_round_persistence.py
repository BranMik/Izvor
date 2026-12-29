from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.thread_notes_agent import configure_trigger_thread_notes_update
from conftest import make_mock_acompletion

from core.llm_utils import configure_llm_completion_fn
from orchestration.agent_router import (
    configure_fetch_thread_files,
    configure_fetch_thread_history,
    configure_post_agent_response,
    configure_post_system_message,
    configure_router_sleep_fn,
    process_and_respond,
)
from config_store.agent_settings import (
    reset_enabled_agents,
    set_fixed_config,
    set_orchestration_mode,
    set_sandwich_config,
)
from orchestration.thread_state import thread_state_manager


@pytest.fixture(autouse=True)
def setup_test_environment():
    from core.config import set_admin_slack_user_ids_override

    set_admin_slack_user_ids_override("U_ADMIN")
    reset_enabled_agents()
    set_orchestration_mode("sandwich")

    set_sandwich_config([], [])
    set_fixed_config([])
    thread_state_manager.reset_all()

    # Intercept Slack client calls via DI
    mock_post = AsyncMock(return_value={"ok": True, "ts": "123.45"})
    mock_sys = AsyncMock(return_value={"ok": True, "ts": "123.45"})
    mock_hist = AsyncMock(return_value=[])
    mock_files = AsyncMock(return_value=[])

    configure_post_agent_response(mock_post)
    configure_post_system_message(mock_sys)
    configure_fetch_thread_history(mock_hist)
    configure_fetch_thread_files(mock_files)
    configure_router_sleep_fn(AsyncMock(return_value=None))
    configure_trigger_thread_notes_update(MagicMock())

    yield

    set_admin_slack_user_ids_override(None)


@pytest.mark.anyio
async def test_three_round_five_word_croatian_test():
    """
    Test user requirement:
    - User input: 'Ovo je test, maximum 5 rijeci /max_words 5'
    - Language (Croatian) and /max_words (5) must persist across 3 rounds (/next-round twice).
    - Word limit does NOT affect the Scribe.
    - All debate agents receive max_words=5 constraint in their system prompts and stay in Croatian.
    - Scribe receives thread_language='Croatian' and scribe_max_words=None.
    """
    posted_messages = []

    async def mock_post_agent_response(channel_id, thread_ts, text, username, icon_url=None):
        posted_messages.append(text)
        return {"ok": True, "ts": f"100.{len(posted_messages)}"}

    configure_post_agent_response(mock_post_agent_response)

    # Mock language detection to return 'Croatian' for this initial text
    async def mock_detect_language_llm(text, **_kwargs):
        if "test" in text.lower() or "rijeci" in text.lower() or "ovo" in text.lower():
            return "Croatian"
        return "English"

    captured_system_prompts = []
    captured_scribe_calls = []
    captured_llm_messages = []

    mock_run_turn = MagicMock()

    def mock_agent_turn(*args, **kwargs):
        # Inspect system prompt passed to LLM in kwargs['messages']
        messages = kwargs.get("messages") or (args[0].get("messages") if args and isinstance(args[0], dict) else [])
        captured_llm_messages.extend(m for m in messages if isinstance(m, dict))
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "system":
                captured_system_prompts.append(msg.get("content", ""))
        return mock_run_turn.current_response

    configure_llm_completion_fn(make_mock_acompletion(mock_agent_turn))
    # DA1-19: the new-schema extractor mock reports language="English", which would lock the
    # thread language before the detect_language_llm fallback runs. Pin the extractor result
    # via DI so this Croatian-language test keeps its original intent.
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    configure_intent_extractor(
        AsyncMock(return_value=ExtractedIntent(detected_language="Croatian"))
    )

    async def mock_generate_thread_notes(
        history,
        is_completed=False,
        thread_language="English",
        scribe_max_words=None,
        scribe_min_words=None,
        thread_key=None,
    ):
        captured_scribe_calls.append({
            "is_completed": is_completed,
            "thread_language": thread_language,
            "scribe_max_words": scribe_max_words,
            "scribe_min_words": scribe_min_words,
            "thread_key": thread_key,
        })
        return "Scribe strategic notes in Croatian", {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

    # Plan 299 (T-4.2): production history schema is {"role", "content"} — the stale
    # {"role", "text"} mock normalized to empty content, so history propagation was never
    # actually verified. The mock is a realistic multi-message history ending with the
    # current user message (as production fetch_thread_history returns): context_prep treats
    # history[-1] as the current-prompt slot (prior_messages = history[:-1]), so a lone user
    # message would be consumed and never reach the LLM payload. Fixed schema + the explicit
    # assertion below prove the prior history genuinely reaches the mocked LLM call.
    configure_fetch_thread_history(
        AsyncMock(
            return_value=[
                {"role": "user", "content": "test"},
                {"role": "assistant", "content": "previous agent reply"},
                {
                    "role": "user",
                    "content": "/[Innovator] /[LegalAdvisor] Ovo je test, maximum 5 rijeci /max_words 5",
                },
            ]
        )
    )

    with (
        patch("orchestration.stages.validation.detect_language_llm", side_effect=mock_detect_language_llm),
        patch("agents.thread_notes_agent.generate_thread_notes", side_effect=mock_generate_thread_notes),
    ):
        channel = "C_CROATIAN"
        thread_ts = "555.001"

        # ==================== ROUND 1 ====================
        # Turn 1: Innovator starts Round 1
        mock_choice_1 = MagicMock()
        mock_choice_1.message.content = "Ovo je prva ideja."  # 5 words in Croatian
        mock_choice_1.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_1], usage=None)

        res_1 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/[Innovator] /[LegalAdvisor] Ovo je test, maximum 5 rijeci /max_words 5",
            is_bot_trigger=False,
        )

        assert not res_1.get("is_completed")
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5
        assert any("5 words" in prompt for prompt in captured_system_prompts)
        # Plan 299 (T-4.2): the fetched history must actually reach the mocked LLM payload.
        # History is extended BEFORE the current prompt and consecutive user messages are
        # coalesced, so a user message is exactly "test" or starts with "test\n" (the current
        # raw prompt starts with "Ovo", so this cannot false-positive on it).
        user_contents = [
            str(msg.get("content") or "")
            for msg in captured_llm_messages
            if msg.get("role") == "user"
        ]
        assert any(c == "test" or c.startswith("test\n") for c in user_contents), (
            f"fetched history ('test') never reached the mocked LLM call; user contents: {user_contents!r}"
        )

        # Turn 2: LegalAdvisor finishes Round 1
        mock_choice_2 = MagicMock()
        mock_choice_2.message.content = "LegalAdvisor potvrda za rundu jedan."  # 5 words
        mock_choice_2.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_2], usage=None)

        res_2 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/[LegalAdvisor] LegalAdvisor potvrda",
            is_bot_trigger=True,
        )
        assert res_2.get("is_completed")

        # Verify persistent state after Round 1 completion
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5

        # Check Scribe call for round 1: should have language='Croatian' and scribe_max_words=None
        from agents.thread_notes_agent import update_notes_for_thread
        await update_notes_for_thread(channel, thread_ts, is_completed=True)

        assert len(captured_scribe_calls) >= 1
        last_scribe = captured_scribe_calls[-1]
        assert last_scribe["thread_language"] == "Croatian"
        assert last_scribe["scribe_max_words"] is None  # /max_words 5 does NOT affect scribe!

        # ==================== ROUND 2 ====================
        # User issues /next-round
        captured_system_prompts.clear()
        mock_choice_3 = MagicMock()
        mock_choice_3.message.content = "Innovator nastavak u drugoj rundi."  # 5 words
        mock_choice_3.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_3], usage=None)

        res_3 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/next-round",
            is_bot_trigger=False,
        )
        assert not res_3.get("is_completed")
        # Must STILL be Croatian and max_words=5!
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5
        assert any("5 words" in prompt for prompt in captured_system_prompts)

        # LegalAdvisor finishes Round 2
        mock_choice_4 = MagicMock()
        mock_choice_4.message.content = "LegalAdvisor kraj druge runde sada."  # 5 words
        mock_choice_4.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_4], usage=None)

        res_4 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/[LegalAdvisor] LegalAdvisor runda dva",
            is_bot_trigger=True,
        )
        assert res_4.get("is_completed")
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5

        # ==================== ROUND 3 ====================
        # User issues /next-round for round 3
        captured_system_prompts.clear()
        mock_choice_5 = MagicMock()
        mock_choice_5.message.content = "Treca runda za inovatora ovdje."  # 5 words
        mock_choice_5.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_5], usage=None)

        res_5 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/next-round",
            is_bot_trigger=False,
        )
        assert not res_5.get("is_completed")
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5
        assert any("5 words" in prompt for prompt in captured_system_prompts)

        # LegalAdvisor finishes Round 3
        mock_choice_6 = MagicMock()
        mock_choice_6.message.content = "Kraj trece runde napokon ovdje."  # 5 words
        mock_choice_6.message.tool_calls = None
        mock_run_turn.current_response = MagicMock(choices=[mock_choice_6], usage=None)

        res_6 = await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="/[LegalAdvisor] LegalAdvisor runda tri",
            is_bot_trigger=True,
        )
        assert res_6.get("is_completed")
        # Language and max_words held across all 3 rounds!
        assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
        assert thread_state_manager.get_max_words(channel, thread_ts) == 5
    reset_intent_extractor()


@pytest.mark.anyio
async def test_scribe_max_and_min_words_separation():
    """
    Test skills /scribe_max_words and /scribe_min_words:
    - Sets limits specifically for Scribe.
    - Scribe generator receives scribe_max_words and scribe_min_words.
    - Regular debate agents do not receive them as agent max_words.
    """
    captured_scribe_calls = []

    async def mock_generate_thread_notes(
        history,
        is_completed=False,
        thread_language="English",
        scribe_max_words=None,
        scribe_min_words=None,
        thread_key=None,
    ):
        captured_scribe_calls.append({
            "scribe_max_words": scribe_max_words,
            "scribe_min_words": scribe_min_words,
            "thread_key": thread_key,
        })
        return "Notes", {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

    # Plan 299 (T-4.2): production history schema is {"role", "content"} — the stale
    # {"role", "text"} mock normalized to empty content, so history propagation was never
    # actually verified. Realistic multi-message history ending with the current user message
    # (a lone user message would be consumed as the current-prompt slot and dropped);
    # the explicit assertion below proves the prior history reaches the mocked LLM call.
    configure_fetch_thread_history(
        AsyncMock(
            return_value=[
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "previous agent reply"},
                {
                    "role": "user",
                    "content": "[agent-10002] Discuss feature /scribe_max_words 40 /scribe_min_words 10",
                },
            ]
        )
    )

    channel = "C_SCRIBE"
    thread_ts = "666.001"

    # User issues /scribe_max_words 40 /scribe_min_words 10
    mock_choice = MagicMock()
    mock_choice.message.content = "Agent response"
    mock_choice.message.tool_calls = None
    mock_resp = MagicMock(choices=[mock_choice], usage=None)
    captured_llm_messages = []

    def mock_llm_handler(*args, **kwargs):
        messages = kwargs.get("messages") or (
            args[0].get("messages") if args and isinstance(args[0], dict) else []
        )
        captured_llm_messages.extend(m for m in messages if isinstance(m, dict))
        return mock_resp

    configure_llm_completion_fn(make_mock_acompletion(mock_llm_handler))

    with patch("agents.thread_notes_agent.generate_thread_notes", side_effect=mock_generate_thread_notes):
        await process_and_respond(
            channel_id=channel,
            thread_ts=thread_ts,
            raw_text="[agent-10002] Discuss feature /scribe_max_words 40 /scribe_min_words 10",
            is_bot_trigger=False,
        )

        # Plan 299 (T-4.2): the fetched history ("hi") must reach the mocked LLM payload as a
        # user message — exactly "hi" or coalesced ahead of the current prompt ("hi\n...");
        # the raw prompt itself contains no "hi" substring, so this cannot false-positive.
        user_contents = [
            str(msg.get("content") or "")
            for msg in captured_llm_messages
            if msg.get("role") == "user"
        ]
        assert any(c == "hi" or c.startswith("hi\n") for c in user_contents), (
            f"fetched history ('hi') never reached the mocked LLM call; user contents: {user_contents!r}"
        )

        # Scribe limits are stored in state
        assert thread_state_manager.get_scribe_max_words(channel, thread_ts) == 40
        assert thread_state_manager.get_scribe_min_words(channel, thread_ts) == 10
        # Debate agents do NOT have max_words
        assert thread_state_manager.get_max_words(channel, thread_ts) is None
        assert thread_state_manager.get_min_words(channel, thread_ts) is None

        # Check Scribe call
        from agents.thread_notes_agent import update_notes_for_thread
        await update_notes_for_thread(channel, thread_ts, is_completed=False)

        assert len(captured_scribe_calls) >= 1
        assert captured_scribe_calls[-1]["scribe_max_words"] == 40
        assert captured_scribe_calls[-1]["scribe_min_words"] == 10


@pytest.mark.anyio
async def test_include_overrides_exclude():
    """
    Test skill /include [agent] overrides previous /exclude and adds agent to debate.
    """
    channel = "C_INC"
    thread_ts = "777.001"

    # Initially exclude LegalAdvisor
    thread_state_manager.set_excluded_agents(channel, thread_ts, ["agent-10011"])
    assert thread_state_manager.get_excluded_agents(channel, thread_ts) == ["agent-10011"]

    # Now apply /include [LegalAdvisor]
    from pipeline.directive_parser import directive_parser
    parsed = await directive_parser.parse("/include [LegalAdvisor] [SecurityArchitect]")
    assert parsed.included_agents == ["agent-10011", "agent-10008"]

    # In validation stage logic: include removes from excluded and sets included
    for inc in parsed.included_agents:
        thread_state_manager.remove_excluded_agent(channel, thread_ts, inc)
    thread_state_manager.set_included_agents(channel, thread_ts, parsed.included_agents)

    assert "agent-10011" not in thread_state_manager.get_excluded_agents(channel, thread_ts)
    assert "agent-10011" in thread_state_manager.get_included_agents(channel, thread_ts)
    assert "agent-10008" in thread_state_manager.get_included_agents(channel, thread_ts)


@pytest.mark.anyio
async def test_revoke_skill_functionality():
    """
    Test skill /revoke_constraint [instruction_name | all]:
    - /revoke_constraint max_words: clears max_words
    - /revoke_constraint all: clears all constraints
    """
    channel = "C_REV"
    thread_ts = "888.001"

    thread_state_manager.set_max_words(channel, thread_ts, 50)
    thread_state_manager.set_min_words(channel, thread_ts, 10)
    thread_state_manager.set_scribe_max_words(channel, thread_ts, 100)
    thread_state_manager.set_excluded_agents(channel, thread_ts, ["agent-10002"])
    thread_state_manager.set_included_agents(channel, thread_ts, ["agent-10011"])
    thread_state_manager.set_language(channel, thread_ts, "Croatian")

    # Revoke max_words specifically via pure toggle
    res = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/revoke_constraint max_words",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res.get("ok")
    assert res.get("halted")
    assert thread_state_manager.get_max_words(channel, thread_ts) is None
    # Other state preserved
    assert thread_state_manager.get_min_words(channel, thread_ts) == 10
    assert thread_state_manager.get_scribe_max_words(channel, thread_ts) == 100
    assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"

    # Revoke all
    res_all = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/revoke_constraint all",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res_all.get("ok")
    assert res_all.get("halted")
    assert thread_state_manager.get_min_words(channel, thread_ts) is None
    assert thread_state_manager.get_scribe_max_words(channel, thread_ts) is None
    assert thread_state_manager.get_excluded_agents(channel, thread_ts) == []
    assert thread_state_manager.get_included_agents(channel, thread_ts) == []
    assert thread_state_manager.get_language(channel, thread_ts) is None


@pytest.mark.anyio
async def test_off_toggles_execution():
    """
    Test that /max_words off, /min_words off, /exclude off, /include off,
    /scribe_max_words off, /scribe_min_words off work as toggles.
    """
    channel = "C_OFF"
    thread_ts = "999.001"

    thread_state_manager.set_max_words(channel, thread_ts, 25)
    thread_state_manager.set_min_words(channel, thread_ts, 5)
    thread_state_manager.set_excluded_agents(channel, thread_ts, ["agent-10011"])
    thread_state_manager.set_included_agents(channel, thread_ts, ["agent-10002"])
    thread_state_manager.set_scribe_max_words(channel, thread_ts, 60)
    thread_state_manager.set_scribe_min_words(channel, thread_ts, 15)

    # Test pure toggle: /max_words off
    res = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/max_words off",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res.get("ok")
    assert thread_state_manager.get_max_words(channel, thread_ts) is None

    # Test pure toggle: /exclude off
    res_exc = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/exclude off",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res_exc.get("ok")
    assert thread_state_manager.get_excluded_agents(channel, thread_ts) == []

    # Test pure toggle: /include off
    res_inc = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/include off",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res_inc.get("ok")
    assert thread_state_manager.get_included_agents(channel, thread_ts) == []

    # Test pure toggle: /scribe_max_words off
    res_sm = await process_and_respond(
        channel_id=channel,
        thread_ts=thread_ts,
        raw_text="/scribe_max_words off",
        user_id="U_ADMIN",
        is_bot_trigger=False,
    )
    assert res_sm.get("ok")
    assert thread_state_manager.get_scribe_max_words(channel, thread_ts) is None



# ==============================================================================
# Plan 305: persistent multi-day thread retention & dynamic per-turn language
# ==============================================================================


def test_thread_context_and_sessions_survive_1h_ttl_and_lru_eviction():
    """Plan 305 positive/boundary: 1h TTL and LRU capacity eviction are strictly RAM-only.
    In-memory tracking and round evidence are evicted, while SQLite thread_sessions
    (initial_prompt, round_sequence) and thread_context (max_words, language,
    excluded_agents) remain 100% intact for multi-day retention or /forget_thread."""
    import time

    from core.database import get_connection, get_db_transaction

    ch, ts = "C_TTL_SURVIVE", "555.003"
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        thread_state_manager.set_max_words(ch, ts, 2)
        thread_state_manager.set_language(ch, ts, "Croatian")
        thread_state_manager.set_excluded_agents(ch, ts, ["agent-10011"])
        thread_state_manager.set_initial_prompt(ch, ts, "Ovo je test")
        thread_state_manager.set_round_sequence(ch, ts, ["agent-10001", "agent-10002"])
        thread_state_manager.add_round_evidence(
            ch, ts, tool_name="web_search", arguments={}, result="evidence", agent_key="agent-10001"
        )
        assert thread_state_manager.get_round_evidence(ch, ts) != []

        # Backdate RAM tracking and the DB row by 2 hours
        old = time.time() - 7200.0
        thread_state_manager.thread_last_activity[(ch, ts)] = old
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                (old, ch, ts),
            )

        # 1h TTL eviction: RAM tracking + ephemeral evidence evicted
        evicted = thread_state_manager.cleanup_expired_threads(ttl_seconds=3600.0)
        assert evicted >= 1
        assert (ch, ts) not in thread_state_manager.thread_last_activity
        assert thread_state_manager.get_round_evidence(ch, ts) == []

        # LRU capacity pressure: re-track, then force eviction with max_tracked_threads=0
        thread_state_manager.configure_capacity(max_tracked_threads=0, ttl_seconds=86400.0)
        try:
            thread_state_manager.touch(ch, ts)
            assert (ch, ts) not in thread_state_manager.thread_last_activity
        finally:
            thread_state_manager.reset_capacity()

        # SQLite state remains fully intact through both eviction paths
        assert thread_state_manager.get_max_words(ch, ts) == 2
        assert thread_state_manager.get_language(ch, ts) == "Croatian"
        assert thread_state_manager.get_excluded_agents(ch, ts) == ["agent-10011"]
        assert thread_state_manager.get_initial_prompt(ch, ts) == "Ovo je test"
        assert thread_state_manager.get_round_sequence(ch, ts) == ["agent-10001", "agent-10002"]
        with get_connection() as conn:
            row = conn.execute(
                "SELECT initial_prompt, round_sequence FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
            assert row is not None
            assert row["initial_prompt"] == "Ovo je test"
    finally:
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_language_updates_across_turns_while_preserving_constraints():
    """Plan 305 positive: the thread's active language follows every substantive human prompt
    (Croatian -> English -> German) on immediate follow-up turns, while max_words and other
    constraints stay intact and the Scribe receives the updated thread language."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.turn_pipeline import TurnContext, TurnPipeline

    captured_scribe_calls = []

    async def mock_generate_thread_notes(
        history,
        is_completed=False,
        thread_language="English",
        scribe_max_words=None,
        scribe_min_words=None,
        thread_key=None,
    ):
        captured_scribe_calls.append({"thread_language": thread_language, "is_completed": is_completed})
        return "Notes", {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20}

    mock_choice = MagicMock()
    mock_choice.message.content = "Agent reply."
    mock_choice.message.tool_calls = None
    mock_resp = MagicMock(choices=[mock_choice], usage=None)

    def mock_llm_handler(*args, **kwargs):
        return mock_resp

    configure_llm_completion_fn(make_mock_acompletion(mock_llm_handler))
    # Non-empty history so the Scribe path actually runs
    configure_fetch_thread_history(
        AsyncMock(
            return_value=[
                {"role": "user", "content": "Ovo je test"},
                {"role": "assistant", "content": "Agent reply."},
            ]
        )
    )

    channel, thread_ts = "C_LANG_SWITCH", "555.002"
    thread_state_manager.cleanup_thread(channel, thread_ts)

    async def _run_turn(raw_text: str, detected_language: str):
        configure_intent_extractor(
            AsyncMock(return_value=ExtractedIntent(detected_language=detected_language))
        )
        pipeline = TurnPipeline()
        ctx = TurnContext(
            channel_id=channel, thread_ts=thread_ts, raw_text=raw_text, user_id="U_ADMIN"
        )
        ctx.my_generation = thread_state_manager.get_generation(channel, thread_ts)
        await pipeline.run(ctx)
        return ctx

    try:
        with patch(
            "agents.thread_notes_agent.generate_thread_notes", side_effect=mock_generate_thread_notes
        ):
            # Turn 1: Croatian prompt with /max_words 2
            ctx1 = await _run_turn("/[Innovator] Ovo je test /max_words 2", "Croatian")
            assert thread_state_manager.get_language(channel, thread_ts) == "Croatian"
            assert ctx1.thread_language == "Croatian"
            assert thread_state_manager.get_max_words(channel, thread_ts) == 2

            # Turn 2 (immediate, no 1h wait): English follow-up updates the language while
            # max_words and other constraints are preserved
            ctx2 = await _run_turn("/next-round Give me one more", "English")
            assert thread_state_manager.get_language(channel, thread_ts) == "English"
            assert ctx2.thread_language == "English"
            assert thread_state_manager.get_max_words(channel, thread_ts) == 2

            # Scribe receives the updated thread language
            from agents.thread_notes_agent import update_notes_for_thread

            await update_notes_for_thread(channel, thread_ts, is_completed=False)
            assert captured_scribe_calls, "scribe never ran"
            assert captured_scribe_calls[-1]["thread_language"] == "English"

            # Turn 3: German prompt switches the language again, constraints still intact
            ctx3 = await _run_turn("/next-round Bitte gib mir noch einen", "German")
            assert thread_state_manager.get_language(channel, thread_ts) == "German"
            assert ctx3.thread_language == "German"
            assert thread_state_manager.get_max_words(channel, thread_ts) == 2
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(channel, thread_ts)
