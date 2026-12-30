import json
from unittest.mock import AsyncMock, MagicMock, patch

import litellm
import pytest

from core.llm_utils import configure_llm_sleep_fn
from nlp.intent_extractor import intent_extractor


def test_should_skip_intent_extractor_rules():
    # Only /stop command triggers skip
    assert intent_extractor.should_skip("/stop") is True
    assert intent_extractor.should_skip("<@U123> /stop please") is True
    assert intent_extractor.should_skip("/STOP") is True

    # All other prompts and command combinations do NOT skip intent extraction
    assert intent_extractor.should_skip("/file: schema.sql") is False
    assert intent_extractor.should_skip("/max_words 50 inspect this") is False
    assert intent_extractor.should_skip("/history 3 inspect this") is False
    assert intent_extractor.should_skip("/file: test.py /max_words 50") is False
    assert intent_extractor.should_skip("/file: test.py /history 2") is False
    assert intent_extractor.should_skip("/file: test.py /max_words 50 /history 2") is False
    assert intent_extractor.should_skip("/max_words 50 /history 2") is False
    assert intent_extractor.should_skip("explain how this works in 50 words") is False
    assert intent_extractor.should_skip("/exclude [LegalAdvisor] debate this topic in 50 words") is False
    assert intent_extractor.should_skip("/exclude [LegalAdvisor] /max_words 50 /history 2") is False
    assert intent_extractor.should_skip("<@U0BR4EH6XMY> Test /max_words 5, exclude Visionary") is False
    assert intent_extractor.should_skip("<@U0BR4EH6XMY> Test /max_words 50 /history 2, exclude Visionary") is False
    assert intent_extractor.should_skip("Rasprava /max_words 10, bez Visionary") is False


@pytest.mark.anyio
async def test_stop_discussion_never_inferred_from_llm():
    """
    Verifies that even if an LLM returns action 'stop_discussion' for conversational phrases
    like 'cut scope' or 'please conclude', it is filtered out and never emitted.
    """
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "actions": [{"name": "stop_discussion", "params": {}}],
                    }
                )
            )
        )
    ]

    with patch("nlp.intent_extractor.litellm.acompletion", AsyncMock(return_value=mock_resp)):
        intent = await intent_extractor.extract_intent("Cut scope ruthlessly")
        assert not intent.has_action("stop_discussion")
        assert "stop_discussion" not in [a.name for a in intent.actions]


@pytest.mark.anyio
async def test_extract_user_intent_success():
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {
                            "max_words": 60,
                            "history": 4,
                        },
                        "actions": [
                            {"name": "document_reader", "params": {"target_file": "schema.sql"}},
                            {"name": "exclude_agents", "params": {"agents": ["LegalAdvisor", "Innovator"]}},
                        ],
                    }
                )
            )
        )
    ]

    with patch("nlp.intent_extractor.litellm.acompletion", AsyncMock(return_value=mock_response)):
        intent = await intent_extractor.extract_intent(
            "Please analyze schema.sql based on last 4 messages in under 60 words and exclude LegalAdvisor",
            available_files=[{"name": "schema.sql", "id": "F123"}],
        )

        assert intent.modifiers["max_words"] == 60
        assert intent.modifiers["history"] == 4
        doc_action = next((a for a in intent.actions if a.name == "document_reader"), None)
        assert doc_action is not None
        assert doc_action.params.get("target_file") == "schema.sql"
        exclude_action = next((a for a in intent.actions if a.name == "exclude_agents"), None)
        assert exclude_action is not None
        assert exclude_action.params.get("agents") == ["agent-10011", "agent-10002"]
        assert any(a.name == "document_reader" for a in intent.actions)
        assert any(a.name == "exclude_agents" for a in intent.actions)


@pytest.mark.anyio
async def test_extract_user_intent_empty_text():
    intent = await intent_extractor.extract_intent("")
    assert intent.modifiers.get("max_words") is None
    assert intent.modifiers.get("min_words") is None
    assert intent.modifiers.get("history") is None
    assert not intent.has_action("document_reader")
    assert not intent.has_action("exclude_agents")
    assert intent.actions == []
    assert intent.modifiers == {}


async def _noop_sleep(_seconds: float) -> None:
    return None


# DA-407: exercise the real litellm error shapes, not a generic Exception.
# intent_extractor calls execute_llm_with_retry(..., max_attempts=2):
# RateLimitError is retryable -> acompletion awaited exactly 2 times before fallback;
# AuthenticationError is non-retryable -> fail-fast after exactly 1 call.
@pytest.mark.anyio
@pytest.mark.parametrize(
    "error,expected_calls",
    [
        (litellm.RateLimitError("slow down", llm_provider="test", model="test-model"), 2),
        (litellm.AuthenticationError("bad key", llm_provider="test", model="test-model"), 1),
    ],
    ids=["rate_limit_retried", "auth_fail_fast"],
)
async def test_extract_user_intent_failure_fallback(error, expected_calls):
    configure_llm_sleep_fn(_noop_sleep)  # no real backoff sleeps in tests
    mock_acompletion = AsyncMock(side_effect=error)
    with patch("nlp.intent_extractor.litellm.acompletion", mock_acompletion):
        intent = await intent_extractor.extract_intent("some message")
        assert intent.modifiers.get("max_words") is None
        assert intent.modifiers.get("min_words") is None
        assert intent.modifiers.get("history") is None
        assert not intent.has_action("document_reader")
        assert not intent.has_action("exclude_agents")
        assert intent.actions == []
        assert intent.modifiers == {}
    assert mock_acompletion.await_count == expected_calls


@pytest.mark.anyio
async def test_directive_parser_uses_intent_extractor_for_max_words():
    """
    Verifies that when NL regexes are disabled, DirectiveParser relies
    on IntentExtractor (Micro-LLM) to extract max_words seamlessly.
    """
    from pipeline.directive_parser import directive_parser

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {"max_words": 5},
                        "actions": [],
                    }
                )
            )
        )
    ]

    with patch("nlp.intent_extractor.litellm.acompletion", AsyncMock(return_value=mock_resp)):
        res = await directive_parser.parse("objasni baze podataka u do 5 riječi")
        assert res.max_words == 5
        assert "objasni baze podataka" in res.cleaned_prompt


@pytest.mark.anyio
async def test_directive_parser_uses_intent_extractor_for_all_directives():
    """
    Verifies that all natural language directives (min_words, history, file_use, excluded_agents)
    are extracted purely via IntentExtractor without relying on hardcoded NL regexes.
    """
    from pipeline.directive_parser import directive_parser

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {
                            "max_words": 100,
                            "min_words": 30,
                            "history": 4,
                        },
                        "actions": [
                            {"name": "document_reader", "params": {"target_file": "schema.sql"}},
                            {"name": "exclude_agents", "params": {"agents": ["LegalAdvisor"]}},
                        ],
                    }
                )
            )
        )
    ]

    with patch("nlp.intent_extractor.litellm.acompletion", AsyncMock(return_value=mock_resp)):
        res = await directive_parser.parse(
            "pogledaj priloženi schema.sql, uzmi zadnje 4 poruke, bez LegalAdvisora, između 30 i 100 riječi",
            available_files=[{"name": "schema.sql", "id": "F123"}],
        )
        assert res.max_words == 100
        assert res.min_words == 30
        assert res.history_limit == 4
        assert res.is_file_req is True
        assert res.target_filename == "schema.sql"
        assert res.excluded_agents == ["agent-10011"]


@pytest.mark.anyio
async def test_sandwich_exclusion_and_bot_turn_not_stopped():
    """
    Verifies that when an agent in Sandwich start_chain (e.g. Visionary) is excluded via
    natural language alongside /max_words:
    1. IntentExtractor extracts exclude_agents without being skipped.
    2. Visionary is removed from remaining agents.
    3. ScopeOptimizer speaks first; if it tags [agent-10001], it is corrected.
    4. Turn 2 with is_bot_trigger=True does NOT parse user directives or stop discussion.
    """
    from unittest.mock import AsyncMock

    from agents.usage_agent import configure_record_thread_tokens
    from conftest import async_noop_sleep
    from core.config import AGENTS_CONFIG
    from core.llm_utils import configure_llm_completion_fn
    from orchestration.agent_router import (
        configure_fetch_thread_history,
        configure_post_agent_response,
        configure_router_sleep_fn,
        process_and_respond,
    )
    from config_store.agent_settings import (
        set_agent_enabled,
        set_orchestration_mode,
        set_sandwich_config,
    )
    from orchestration.thread_state import thread_state_manager

    configure_router_sleep_fn(async_noop_sleep)
    set_orchestration_mode("sandwich", save=False)
    set_sandwich_config(
        start_chain=["agent-10005", "agent-10001"],
        end_chain=["agent-10008"],
        save=False,
    )
    for a in AGENTS_CONFIG:
        set_agent_enabled(a, a in ("agent-10005", "agent-10001", "agent-10008", "agent-10011"), save=False)

    posted_messages = []

    async def mock_post(channel_id, thread_ts, text, username, icon_url=None):
        posted_messages.append({"username": username, "text": text})
        return {"ok": True, "ts": f"77777.{len(posted_messages)}"}

    configure_post_agent_response(mock_post)
    configure_fetch_thread_history(AsyncMock(return_value=[]))
    configure_record_thread_tokens(MagicMock())

    mock_intent_resp = MagicMock()
    mock_intent_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {"max_words": 5},
                        "actions": [{"name": "exclude_agents", "params": {"agents": ["Visionary"]}}],
                    }
                )
            )
        )
    ]

    mock_choice_1 = MagicMock()
    mock_choice_1.message.content = "Cut scope ruthlessly. /[Visionary]"
    mock_choice_1.message.tool_calls = None
    mock_llm_1 = MagicMock(choices=[mock_choice_1], usage=None)

    active_turn_llm = mock_llm_1

    async def mock_acompletion(*args, **kwargs):
        msgs = kwargs.get("messages") or (args[0] if args else [])
        if any("intent" in str(m.get("content", "")).lower() for m in msgs if isinstance(m, dict)):
            return mock_intent_resp
        return active_turn_llm

    configure_llm_completion_fn(mock_acompletion)

    thread_key = ("C_TEST", "77777.0001")
    thread_state_manager.cleanup_thread(thread_key[0], thread_key[1])

    # Turn 1: User prompt
    res_1 = await process_and_respond(
        channel_id="C_TEST",
        thread_ts="77777.0001",
        raw_text="<@U0BR4EH6XMY> Test /max_words 5, exclude Visionary",
        is_bot_trigger=False,
    )

    assert res_1.get("ok") is True
    assert len(posted_messages) == 1
    assert posted_messages[0]["username"] == "ScopeOptimizer"
    # Visionary was excluded so remaining sequence corrected nomination to next eligible (LegalAdvisor / SecurityArchitect)
    assert "/[Visionary]" not in posted_messages[0]["text"]
    assert "/[agent-10001]" not in posted_messages[0]["text"]
    remaining = thread_state_manager.get_remaining_agents(thread_key[0], thread_key[1])
    assert "agent-10001" not in remaining

    # Turn 2: Next agent triggered by bot response
    mock_choice_2 = MagicMock()
    mock_choice_2.message.content = "Next agent response."
    mock_choice_2.message.tool_calls = None
    mock_llm_2 = MagicMock(choices=[mock_choice_2], usage=None)
    active_turn_llm = mock_llm_2

    res_2 = await process_and_respond(
        channel_id="C_TEST",
        thread_ts="77777.0001",
        raw_text=posted_messages[0]["text"],
        is_bot_trigger=True,
    )

    assert res_2.get("ok") is True
    assert res_2.get("halted") is not True
    assert len(posted_messages) == 2


@pytest.mark.anyio
async def test_validation_stage_locks_language_from_unified_intent_extractor():
    """Verifies TKT-821: Stage 1 locks language directly from unified intent extraction without extra LLM call."""
    from unittest.mock import AsyncMock, patch
    from orchestration.stages.validation import ValidationStage
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from pipeline.directive_parser.parser import ParsedDirectives

    channel_id = "C_LANG_TEST"
    thread_ts = "12345.6789"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="Molim vas objasnite detalje projekta na hrvatskom jeziku.",
        is_bot_trigger=False,
    )

    detect_llm_called = False

    async def mock_detect_llm(text):
        nonlocal detect_llm_called
        detect_llm_called = True
        return "hr"

    with (
        patch("orchestration.stages.validation.detect_language_llm", side_effect=mock_detect_llm),
        patch(
            "orchestration.stages.validation.directive_parser.parse",
            AsyncMock(return_value=ParsedDirectives(cleaned_prompt=ctx.input.raw_text, detected_language="hr")),
        ),
    ):
        pipeline = TurnPipeline()
        validation_stage = ValidationStage(pipeline.deps)

        res = await validation_stage.stage_validate_and_parse(ctx)

    assert res is None  # no halt
    assert ctx.thread_language == "Croatian"
    assert thread_state_manager.get_language(channel_id, thread_ts) == "Croatian"
    assert not detect_llm_called, "detect_language_llm should NOT be called when intent extractor detected language"



@pytest.mark.anyio
async def test_extract_intent_escalates_timeout_then_succeeds():
    """First inference attempt times out -> re-run once with escalated (x1.5) timeout -> succeeds."""
    import asyncio

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps({"language": "Croatian", "modifiers": {"max_words": 10}, "actions": []})
            )
        )
    ]
    mock_resp.usage = None

    with patch(
        "nlp.intent_extractor.execute_llm_with_retry",
        AsyncMock(side_effect=[asyncio.TimeoutError(), mock_resp]),
    ) as mock_exec:
        intent = await intent_extractor.extract_intent("Novi test, do 10 rijeci.", timeout_seconds=0.01)

    assert intent.modifiers["max_words"] == 10
    assert intent.detected_language == "Croatian"
    assert mock_exec.call_count == 2  # base attempt + one escalated attempt


@pytest.mark.anyio
async def test_extract_intent_timeout_on_all_attempts_falls_back_empty():
    """Both the base and the escalated attempt time out -> empty deterministic fallback (no NL regex)."""
    import asyncio

    with patch(
        "nlp.intent_extractor.execute_llm_with_retry",
        AsyncMock(side_effect=asyncio.TimeoutError()),
    ) as mock_exec:
        intent = await intent_extractor.extract_intent("Novi test, do 10 rijeci.", timeout_seconds=0.01)

    assert intent.modifiers == {}
    assert intent.actions == []
    assert mock_exec.call_count == 2


@pytest.mark.anyio
async def test_extract_intent_coerces_and_clamps_string_numeric_modifiers():
    """LLM-returned numeric strings are coerced to int and clamped to slash-parser bounds."""
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {
                            "max_words": "10",
                            "min_words": "5",
                            "history": "3",
                            "custom_style": "brief",
                            "language": "Croatian<script>",
                        },
                        "actions": [],
                    }
                )
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        intent = await intent_extractor.extract_intent("test", timeout_seconds=0.01)

    assert intent.modifiers["max_words"] == 10 and isinstance(intent.modifiers["max_words"], int)
    assert intent.modifiers["min_words"] == 5
    assert intent.modifiers["history"] == 3
    assert "custom_style" not in intent.modifiers
    # Angle brackets are stripped by sanitize_modifier_value (prompt-injection tag breakout defense)
    assert intent.modifiers["language"] == "Croatianscript"

    mock_resp2 = MagicMock()
    mock_resp2.choices = [
        MagicMock(
            message=MagicMock(content=json.dumps({"modifiers": {"max_words": "99999", "history": "abc"}, "actions": []}))
        )
    ]
    mock_resp2.usage = None
    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp2)):
        intent2 = await intent_extractor.extract_intent("test", timeout_seconds=0.01)

    assert intent2.modifiers["max_words"] == 2000  # clamped to upper bound
    assert "history" not in intent2.modifiers  # non-numeric dropped


@pytest.mark.anyio
async def test_extract_intent_default_timeout_and_multiplier_come_from_settings(caplog):
    """Default timeout (20s) and retry multiplier (x1.5) resolve from system settings, not hardcoded."""
    import asyncio
    import logging

    with (
        patch("config_store.system_settings.get_system_agent_inference_timeout_seconds", return_value=3.0),
        patch("config_store.system_settings.get_system_agent_inference_retry_timeout_multiplier", return_value=2.0),
        patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(side_effect=asyncio.TimeoutError())),
    ):
        with caplog.at_level(logging.WARNING, logger="nlp.intent_extractor"):
            intent = await intent_extractor.extract_intent("test")  # no explicit timeout_seconds

    assert intent.modifiers == {}
    assert any("timed out after 3.0s" in r.message for r in caplog.records)
    assert any("escalation to 6.0s" in r.message for r in caplog.records)


def test_system_agent_inference_timeout_settings_env_override():
    """IZVOR_* env vars override the inference timeout settings (DI rule: no monkeypatching managers)."""
    from config_store.system_settings import (
        get_system_agent_inference_retry_timeout_multiplier,
        get_system_agent_inference_timeout_seconds,
    )

    env_timeout = {"IZVOR_SYSTEM_AGENT_INFERENCE_TIMEOUT_SECONDS": "33"}
    assert get_system_agent_inference_timeout_seconds(env=env_timeout) == 33.0

    env_multiplier = {"IZVOR_SYSTEM_AGENT_INFERENCE_RETRY_MULTIPLIER": "2.5"}
    assert get_system_agent_inference_retry_timeout_multiplier(env=env_multiplier) == 2.5

    empty_env: dict[str, str] = {}
    assert get_system_agent_inference_timeout_seconds(env=empty_env) >= 1.0
    assert get_system_agent_inference_retry_timeout_multiplier(env=empty_env) >= 1.0


@pytest.mark.anyio
async def test_extract_intent_falls_back_when_configured_key_missing():
    """When IntentExtractor's configured model key is missing, it falls back to default_reasoning_model / catalog."""
    from core.model_catalog import configure_env_provider

    configure_env_provider(lambda: {"MISTRAL_API_KEY": "valid-mistral-key"})
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(message=MagicMock(content=json.dumps({"modifiers": {}, "actions": [], "detected_language": "English"})))
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)) as mock_exec:
        await intent_extractor.extract_intent("Evaluate this architecture", timeout_seconds=1.0)

    assert mock_exec.called
    assert mock_exec.call_args.kwargs["kwargs"]["model"] == "mistral/mistral-large-latest"


@pytest.mark.anyio
async def test_intent_extractor_resolves_include_agents_aliases():
    """Plan 201: IntentExtractor resolves include_agents aliases just like exclude_agents."""
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "language": "English",
                        "modifiers": {},
                        "actions": [
                            {
                                "name": "include_agents",
                                "params": {"agents": ["security_architect", "LegalAdvisor", "unknown_ghost"]},
                            }
                        ],
                    }
                )
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        intent = await intent_extractor.extract_intent(
            "Bring in the security architect and legal advisor.",
            timeout_seconds=1.0,
        )

    inc_action = next((a for a in intent.actions if a.name == "include_agents"), None)
    assert inc_action is not None
    assert inc_action.params.get("agents") == ["agent-10008", "agent-10011"]


@pytest.mark.anyio
async def test_directive_parser_drops_inferred_include_agents_for_tagged_speaker_tc07():
    """Plan 201: Reproduces TC-07 where /[Security Architect] must not trigger inferred include_agents."""
    from pipeline.directive_parser import directive_parser

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "language": "English",
                        "modifiers": {},
                        "actions": [
                            {"name": "include_agents", "params": {"agents": ["security_architect"]}},
                        ],
                    }
                )
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        parsed = await directive_parser.parse(
            "/scribe_min_words 30 /[Security Architect] Analyze event sourcing replay guarantees."
        )

    assert parsed.scribe_min_words == 30
    assert parsed.included_agents == []
    assert not any(a.name == "include_agents" for a in parsed.actions)


@pytest.mark.anyio
async def test_directive_parser_keeps_inferred_include_agents_for_untagged_peer():
    """Plan 201: Natural-language inclusion of an untagged peer resolves to canonical agent key."""
    from pipeline.directive_parser import directive_parser

    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "language": "English",
                        "modifiers": {},
                        "actions": [
                            {"name": "include_agents", "params": {"agents": ["security_architect"]}},
                        ],
                    }
                )
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        parsed = await directive_parser.parse(
            "/[Visionary] Also bring in the security architect to review this."
        )

    assert parsed.included_agents == ["agent-10008"]


@pytest.mark.anyio
async def test_intent_extractor_strips_markdown_code_fences():
    """TKT-1219: extract_intent parses JSON wrapped inside ```json markdown fences."""
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content='```json\n{"actions": [{"name": "document_reader", "target": "spec.md"}], "modifiers": {"max_words": 80}}\n```'
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        intent = await intent_extractor.extract_intent("Read spec.md briefly")

    assert intent.modifiers["max_words"] == 80
    assert any(a.name == "document_reader" for a in intent.actions)




@pytest.mark.anyio
async def test_da1_02_llm_inferred_non_modifier_and_non_primitive_modifiers_dropped():
    """DA1-02: LLM-inferred modifiers that are not prompt_modifier skills (web_research is
    scope=agent, forget_thread is admin-gated orchestrator scope) or non-primitive values
    (dict) must ALL be dropped from intent.modifiers."""
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "modifiers": {
                            "language": "English",
                            "web_research": "run",
                            "forget_thread": "1",
                            "max_words": {"nested": "evil" * 50},
                        },
                        "actions": [],
                        "is_pure_skill_task": False,
                    }
                )
            )
        )
    ]
    mock_resp.usage = None

    with patch("nlp.intent_extractor.execute_llm_with_retry", AsyncMock(return_value=mock_resp)):
        intent = await intent_extractor.extract_intent("test", timeout_seconds=0.01)

    assert "web_research" not in intent.modifiers
    assert "forget_thread" not in intent.modifiers
    assert "max_words" not in intent.modifiers
    assert intent.modifiers.get("language") == "English"


# ==============================================================================
# Plan 305: dynamic per-turn language detection (positive / negative / boundary)
# ==============================================================================


def _lang_test_context(channel_id: str, thread_ts: str, raw_text: str, *, is_bot_trigger: bool = False):
    from orchestration.turn_pipeline import TurnContext

    ctx = TurnContext(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text=raw_text,
        user_id="U_USER",
        is_bot_trigger=is_bot_trigger,
    )
    from orchestration.thread_state import thread_state_manager

    ctx.my_generation = thread_state_manager.get_generation(channel_id, thread_ts)
    return ctx


@pytest.mark.anyio
async def test_language_switch_uses_fallback_detector_when_intent_extractor_omits_language():
    """Plan 305 boundary: when the unified IntentExtractor omits detected_language, the
    injected language_detector_fn fallback re-detects and updates the thread language
    (Croatian -> English) on a substantive follow-up prompt."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnPipeline

    channel_id, thread_ts = "C_LANG_FALLBACK", "12345.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_language(channel_id, thread_ts, "Croatian")

    detector_calls: list[str] = []

    async def fake_detector(text, **kwargs):
        detector_calls.append(text)
        return "en"

    # Intent extractor omits language -> fallback detector must fire exactly once.
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
    try:
        pipeline = TurnPipeline(language_detector_fn=fake_detector)
        pipeline.post_system_message_fn = AsyncMock()
        ctx = _lang_test_context(channel_id, thread_ts, "Give me one more example please")
        res = await pipeline.validation_stage.stage_validate_and_parse(ctx)

        assert res is None  # no halt
        assert detector_calls == ["Give me one more example please"]
        assert thread_state_manager.get_language(channel_id, thread_ts) == "English"
        assert ctx.thread_language == "English"
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_promptless_slash_commands_preserve_existing_language():
    """Plan 305 negative: bare slash commands (/next-round, /first [Visionary], /rounds 2)
    leave no substantive cleaned text, so the existing thread language is preserved and
    neither the intent extractor language nor the fallback detector may overwrite it."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnPipeline

    channel_id, thread_ts = "C_LANG_SLASH", "12345.0002"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_language(channel_id, thread_ts, "Croatian")

    detector_calls: list[str] = []

    async def fake_detector(text, **kwargs):
        detector_calls.append(text)
        return "English"

    # Even a guessed 'English' from the extractor must not apply to promptless commands.
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent(detected_language="English")))
    try:
        pipeline = TurnPipeline(language_detector_fn=fake_detector)
        pipeline.post_system_message_fn = AsyncMock()
        for raw in ("/next-round", "/first [Visionary]", "/rounds 2"):
            ctx = _lang_test_context(channel_id, thread_ts, raw)
            await pipeline.validation_stage.stage_validate_and_parse(ctx)
            assert thread_state_manager.get_language(channel_id, thread_ts) == "Croatian", (
                f"bare command {raw!r} must not change the thread language"
            )
            assert ctx.thread_language == "Croatian"
        assert detector_calls == []
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_pure_code_and_numeric_followups_preserve_existing_language():
    """Plan 305 boundary: pure code / numeric follow-ups never trigger re-detection, even
    when the intent extractor guesses 'English'."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnPipeline

    channel_id, thread_ts = "C_LANG_CODE", "12345.0003"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_language(channel_id, thread_ts, "Croatian")

    detector_calls: list[str] = []

    async def fake_detector(text, **kwargs):
        detector_calls.append(text)
        return "English"

    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent(detected_language="English")))
    try:
        pipeline = TurnPipeline(language_detector_fn=fake_detector)
        pipeline.post_system_message_fn = AsyncMock()
        for raw in ("```python\nx = 1\n```", "12345"):
            ctx = _lang_test_context(channel_id, thread_ts, raw)
            await pipeline.validation_stage.stage_validate_and_parse(ctx)
            assert thread_state_manager.get_language(channel_id, thread_ts) == "Croatian", (
                f"pure code/numeric input {raw!r} must not change the thread language"
            )
            assert ctx.thread_language == "Croatian"
        assert detector_calls == []
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_bot_trigger_does_not_redetect_language():
    """Plan 305 negative: bot-triggered turns never invoke language re-detection — they read
    the persisted thread language, which stays untouched."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnPipeline

    channel_id, thread_ts = "C_LANG_BOT", "12345.0004"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_language(channel_id, thread_ts, "German")

    detector_calls: list[str] = []

    async def fake_detector(text, **kwargs):
        detector_calls.append(text)
        return "English"

    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent(detected_language="English")))
    try:
        pipeline = TurnPipeline(language_detector_fn=fake_detector)
        pipeline.post_system_message_fn = AsyncMock()
        ctx = _lang_test_context(
            channel_id, thread_ts, "Agent follow-up reply text", is_bot_trigger=True
        )
        await pipeline.validation_stage.stage_validate_and_parse(ctx)

        assert detector_calls == []
        assert thread_state_manager.get_language(channel_id, thread_ts) == "German"
    finally:
        reset_intent_extractor()
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


def test_collect_available_file_names_guards_none_and_non_string_entries():
    """Guarded edge branch: None/non-string/empty/missing names are skipped before str.join."""
    from nlp.intent_extractor import _collect_available_file_names

    assert _collect_available_file_names(None) == []
    assert _collect_available_file_names([]) == []
    assert _collect_available_file_names([{"name": "a.pdf"}, {"name": "b.txt"}]) == ["a.pdf", "b.txt"]
    # None, non-string, empty, and missing 'name' entries are filtered out instead of crashing str.join
    assert _collect_available_file_names(
        [{"name": None}, {"name": 42}, {"name": ""}, {}, {"name": "keep.md"}, {"name": None}]
    ) == ["keep.md"]


@pytest.mark.anyio
async def test_extract_intent_override_supports_sync_and_awaitable_results():
    """DI override honours both plain and awaitable returns (both isinstance Awaitable guard branches)."""
    from core.models import ExtractedIntent
    from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor

    try:
        configure_intent_extractor(lambda text, **kwargs: ExtractedIntent(modifiers={"max_words": 42}))
        sync_result = await intent_extractor.extract_intent("hello there")
        assert sync_result.modifiers == {"max_words": 42}
        assert sync_result.actions == []

        async def _async_override(text, **kwargs):
            return ExtractedIntent(modifiers={"min_words": 7})

        configure_intent_extractor(_async_override)
        async_result = await intent_extractor.extract_intent("hello there")
        assert async_result.modifiers == {"min_words": 7}
        assert async_result.actions == []
    finally:
        reset_intent_extractor()
