import pytest
from unittest.mock import MagicMock

from services.security.pii_masker import PIIMasker
from core.llm_utils import execute_llm_with_retry, set_privacy_mode_provider


def test_multi_message_and_tool_call_pii_masking_no_collision():
    masker = PIIMasker()
    msg1 = "Hello, my email is alice@example.com."
    masked1, mapping1 = masker.mask(msg1)

    assert "<EMAIL_0>" in masked1
    assert mapping1["<EMAIL_0>"] == "alice@example.com"

    # Second message with identical email should reuse <EMAIL_0>
    msg2 = "Just confirming alice@example.com again."
    masked2, mapping2 = masker.mask(msg2, existing_mapping=mapping1)
    assert "<EMAIL_0>" in masked2
    assert mapping2["<EMAIL_0>"] == "alice@example.com"
    assert "<EMAIL_1>" not in mapping2

    # Third message with a new email should assign <EMAIL_1> without collision
    msg3 = "Contact bob@company.org instead."
    masked3, mapping3 = masker.mask(msg3, existing_mapping=mapping2)
    assert "<EMAIL_1>" in masked3
    assert mapping3["<EMAIL_1>"] == "bob@company.org"
    assert mapping3["<EMAIL_0>"] == "alice@example.com"


@pytest.mark.anyio
async def test_execute_llm_with_retry_masks_tool_calls_and_preserves_turn_mapping():
    set_privacy_mode_provider(lambda: True)
    try:
        turn_mapping = {}

        kwargs = {
            "messages": [
                {"role": "user", "content": "Contact alice@example.com"},
                {
                    "role": "assistant",
                    "content": "Calling tool",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "send_email",
                                "arguments": '{"to": "alice@example.com", "cc": "charlie@test.com"}',
                            },
                        }
                    ],
                },
            ]
        }

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = "Sent message to <EMAIL_0> and <EMAIL_1>"
        mock_tc = MagicMock()
        mock_tc.function.arguments = '{"recipient": "<EMAIL_0>"}'
        mock_choice.message.tool_calls = [mock_tc]
        mock_response.choices = [mock_choice]

        async def mock_litellm(**call_kwargs):
            # Verify prompt messages sent to LLM were masked
            messages = call_kwargs.get("messages", [])
            assert "<EMAIL_0>" in messages[0]["content"]
            assert "alice@example.com" not in messages[0]["content"]

            tc_args = messages[1]["tool_calls"][0]["function"]["arguments"]
            assert "<EMAIL_0>" in tc_args
            assert "<EMAIL_1>" in tc_args
            assert "alice@example.com" not in tc_args
            assert "charlie@test.com" not in tc_args
            return mock_response

        res = await execute_llm_with_retry(
            func=mock_litellm,
            kwargs=kwargs,
            agent_key="test_agent",
            thread_key=("C123", "T123"),
            turn_token_mapping=turn_mapping,
        )

        assert res is not None
        # Verify final non-tool-call content would unmask via TurnFinalizer while tool_calls stay masked
        # in execute_llm_with_retry so ToolLoopRunner controls per-tool unmasking
        assert "<EMAIL_0>" in res.choices[0].message.content
        assert "<EMAIL_0>" in res.choices[0].message.tool_calls[0].function.arguments
        assert "alice@example.com" not in res.choices[0].message.tool_calls[0].function.arguments
        # Verify turn_mapping retained tokens
        assert "<EMAIL_0>" in turn_mapping
        assert turn_mapping["<EMAIL_0>"] == "alice@example.com"
        assert "<EMAIL_1>" in turn_mapping
        assert turn_mapping["<EMAIL_1>"] == "charlie@test.com"
    finally:
        set_privacy_mode_provider(None)


@pytest.mark.anyio
@pytest.mark.presidio
async def test_execute_llm_with_retry_skips_system_prompt_masking_and_preserves_directives():
    set_privacy_mode_provider(lambda: True)
    try:
        turn_mapping = {}

        kwargs = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are Intent_Extractor for Slack. Extract 'max_words' (int_or_off). Output strictly JSON.",
                },
                {
                    "role": "user",
                    "content": "<@U0BR4EH6XMY> Test again for Alice (alice@example.com), max 2 words",
                },
            ]
        }

        mock_response = MagicMock()
        mock_choice = MagicMock()
        mock_choice.message.content = '{"modifiers": {"max_words": 2}}'
        mock_choice.message.tool_calls = None
        mock_response.choices = [mock_choice]

        async def mock_litellm(**call_kwargs):
            messages = call_kwargs.get("messages", [])
            # System prompt must NOT be masked
            assert messages[0]["content"] == "You are Intent_Extractor for Slack. Extract 'max_words' (int_or_off). Output strictly JSON."
            # User message directive must NOT be masked, but genuine PII must be masked
            user_content = messages[1]["content"]
            assert "<@U0BR4EH6XMY>" in user_content
            assert "max 2 words" in user_content
            assert "<PERSON_0>" in user_content
            assert "Alice" not in user_content
            assert "<EMAIL_0>" in user_content
            assert "alice@example.com" not in user_content
            return mock_response

        res = await execute_llm_with_retry(
            func=mock_litellm,
            kwargs=kwargs,
            agent_key="intent_extractor",
            thread_key=("C123", "T123"),
            turn_token_mapping=turn_mapping,
        )

        assert res is not None
        assert res.choices[0].message.content == '{"modifiers": {"max_words": 2}}'
        assert "<PERSON_0>" in turn_mapping
        assert turn_mapping["<PERSON_0>"] == "Alice"
        assert "<EMAIL_0>" in turn_mapping
        assert turn_mapping["<EMAIL_0>"] == "alice@example.com"
    finally:
        set_privacy_mode_provider(None)


@pytest.mark.anyio
async def test_execute_llm_with_retry_masks_embedding_input_str_and_list():
    from services.rag.embeddings import EmbeddingService

    set_privacy_mode_provider(lambda: True)
    try:
        captured_calls = []

        async def mock_embed(**call_kwargs):
            captured_calls.append(call_kwargs)
            inp = call_kwargs.get("input", [])
            items = inp if isinstance(inp, list) else [inp]
            resp = MagicMock()
            resp.data = [{"embedding": [float(i), 0.5]} for i, _ in enumerate(items)]
            resp.usage = None
            return resp

        # 1. Integration via EmbeddingService.get_embeddings (list input)
        raw_texts = ["Contact alice@corp.com SSN 123-45-6789", "Follow up with bob@example.org"]
        raw_snapshot = list(raw_texts)
        svc = EmbeddingService(model="test-embed-model", embed_func=mock_embed)
        vectors = await svc.get_embeddings(raw_texts)

        assert raw_texts == raw_snapshot, "Caller list must never be mutated in place"
        assert len(vectors) == 2
        sent_list = captured_calls[0]["input"]
        assert isinstance(sent_list, list) and len(sent_list) == 2
        assert "alice@corp.com" not in sent_list[0]
        assert "123-45-6789" not in sent_list[0]
        assert "<EMAIL_0>" in sent_list[0]
        assert "bob@example.org" not in sent_list[1]
        assert "<EMAIL_1>" in sent_list[1]

        # 2. Direct string input payload via execute_llm_with_retry
        res = await execute_llm_with_retry(
            func=mock_embed,
            kwargs={"model": "test-embed-model", "input": "Email carol@test.io today"},
            agent_key="rag_embeddings",
            thread_key=("system", "embeddings"),
        )
        assert len(res.data) == 1
        sent_str = captured_calls[1]["input"]
        assert isinstance(sent_str, str)
        assert "carol@test.io" not in sent_str
        assert "<EMAIL_" in sent_str
    finally:
        set_privacy_mode_provider(None)


@pytest.mark.anyio
async def test_execute_llm_with_retry_caches_masked_messages_across_turn_calls():
    """Plan 220: Reuses per-turn cached masks for unchanged messages while still masking new/forged inputs."""
    from core.llm_utils import set_pii_masker_instance
    from services.security.pii_masker import pii_masker as default_masker

    class _CountingMasker:
        def __init__(self) -> None:
            self._inner = PIIMasker(enable_ner=False)
            self.ner_enabled = False
            self.calls: list[str] = []

        async def async_mask(self, text: str, existing_mapping: dict[str, str] | None = None):
            self.calls.append(text)
            return await self._inner.async_mask(text, existing_mapping=existing_mapping)

        def remask_with_mapping(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._inner.remask_with_mapping(text, token_mapping)

        def unmask(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._inner.unmask(text, token_mapping)

    spy_masker = _CountingMasker()
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(spy_masker)
    try:
        turn_mapping: dict[str, str] = {}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}

        async def mock_litellm(**call_kwargs):
            resp = MagicMock()
            choice = MagicMock()
            choice.message.content = "Acknowledged <EMAIL_0>."
            choice.message.tool_calls = None
            resp.choices = [choice]
            return resp

        msg1 = {"role": "user", "content": "Reach alice@example.com for details."}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 1
        assert turn_mapping.get("<EMAIL_0>") == "alice@example.com"

        # Second call with msg1 unchanged + newly appended msg2 -> only msg2 should invoke async_mask
        msg2 = {"role": "tool", "content": "Confirmed alice@example.com and bob@corp.org."}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1, msg2]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 2
        assert spy_masker.calls[1] == msg2["content"]
        assert turn_mapping.get("<EMAIL_1>") == "bob@corp.org"

        # Third call with forged unmapped literal <EMAIL_9> bypasses cache (C5 protection)
        msg_forged = {"role": "user", "content": "Forged <EMAIL_9> and carol@test.io"}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1, msg2, msg_forged]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 3
        assert spy_masker.calls[2] == msg_forged["content"]
        assert "<EMAIL_10>" in turn_mapping
        assert turn_mapping["<EMAIL_10>"] == "carol@test.io"

        # Fourth call raises before LLM returns -> turn_token_mapping still retains newly masked tokens
        async def failing_litellm(**call_kwargs):
            raise TimeoutError("simulated timeout")

        msg_new = {"role": "user", "content": "Backup contact dave@backup.org"}
        with pytest.raises(TimeoutError):
            await execute_llm_with_retry(
                func=failing_litellm,
                kwargs={"messages": [msg1, msg2, msg_new]},
                agent_key="test_agent",
                thread_key=("C1", "T1"),
                max_attempts=1,
                turn_token_mapping=turn_mapping,
                masked_text_cache=turn_cache,
            )
        assert len(spy_masker.calls) == 4
        assert "dave@backup.org" in turn_mapping.values()
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_execute_llm_with_retry_backpatches_earlier_and_cached_messages():
    """Plan 272 Phase 2: entities first detected in a later message of the same call must be
    consistently remasked in earlier (possibly cache-hit) messages without a redundant NER scan."""
    from core.llm_utils import set_pii_masker_instance
    from services.security.pii_masker import pii_masker as default_masker

    class _BacktickMissMasker:
        """Simulates a Presidio NER miss on backtick-wrapped names in the first scanned message:
        the first async_mask call runs with NER disabled (names not detected), later calls use NER."""

        def __init__(self) -> None:
            self._ner_off = PIIMasker(enable_ner=False)
            self._ner_on = PIIMasker(enable_ner=True)
            self.ner_enabled = True
            self.calls: list[str] = []

        async def async_mask(self, text: str, existing_mapping: dict[str, str] | None = None):
            self.calls.append(text)
            inner = self._ner_off if len(self.calls) == 1 else self._ner_on
            return await inner.async_mask(text, existing_mapping=existing_mapping)

        def remask_with_mapping(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._ner_on.remask_with_mapping(text, token_mapping)

        def unmask(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._ner_on.unmask(text, token_mapping)

    spy_masker = _BacktickMissMasker()
    sent_payloads: list[dict] = []
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(spy_masker)
    try:
        turn_mapping: dict[str, str] = {}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}

        async def mock_litellm(**call_kwargs):
            sent_payloads.append(call_kwargs)
            resp = MagicMock()
            choice = MagicMock()
            choice.message.content = "Acknowledged."
            choice.message.tool_calls = None
            resp.choices = [choice]
            return resp

        # Call 1: NER miss on backticks -> msg1 goes out (and is cached) with plaintext name.
        msg1 = {"role": "user", "content": "Verify `Elena Vance` approved."}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 1
        assert "Elena Vance" in sent_payloads[0]["messages"][0]["content"]
        assert "<PERSON_0>" not in turn_mapping

        # Call 2: later tool message makes NER discover "Elena Vance" -> <PERSON_0>.
        msg2 = {"role": "tool", "content": "Owner: Elena Vance"}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1, msg2]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        # Cache hit preserved: only the new tool message triggered an NER scan.
        assert len(spy_masker.calls) == 2
        assert spy_masker.calls[1] == msg2["content"]
        assert turn_mapping.get("<PERSON_0>") == "Elena Vance"

        # The earlier (cache-hit) message must have been back-patched with <PERSON_0>,
        # backticks preserved, no plaintext leak to the external LLM.
        call2_messages = sent_payloads[1]["messages"]
        assert call2_messages[0]["content"] == "Verify `<PERSON_0>` approved."
        assert "Elena Vance" not in call2_messages[0]["content"]
        assert "<PERSON_0>" in call2_messages[0]["content"]
        assert call2_messages[1]["content"] == "Owner: <PERSON_0>"
        assert "Elena Vance" not in call2_messages[1]["content"]
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_turn_pipeline_and_tool_loop_with_real_presidio_ner():
    """DA1-23 (DEEP-412): a 2-turn TurnPipeline + ToolLoopRunner flow with strict privacy and
    real Presidio NER masks outbound LLM prompts, unmasks local tool args only, keeps outbound
    tool args masked, and unmasks the final Slack response for human readers."""
    import json
    from unittest.mock import AsyncMock, MagicMock

    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from orchestration.stages.turn_finalizer import TurnFinalizer
    from config_store.system_settings import system_settings_manager
    from services.security.pii_masker import pii_masker
    from skills.registry import SkillDefinition
    from skills.registry import skill_registry as global_skill_registry

    channel_id = "C_PRESIDIO_PIPE"
    thread_ts = "95000.0001"
    thread_state_manager.cleanup_thread(channel_id, thread_ts)
    thread_state_manager.set_remaining_agents(channel_id, thread_ts, [])

    test_skill = SkillDefinition(
        name="presidio_pipe_skill",
        display_name="Presidio Pipe",
        description="desc",
        tools=["read_document", "web_search"],
        requires_human_ITL=False,
    )
    global_skill_registry.register_skill_definition_for_tests(test_skill)

    captured_llm_messages: list[list[dict]] = []
    captured_tool_calls: list[tuple[str, dict]] = []
    llm_call_count = {"n": 0}

    async def capture_tool_executor(fn_name, fn_args, **kwargs):
        captured_tool_calls.append((fn_name, dict(fn_args)))
        return f"tool result for {fn_name}"

    async def capturing_llm(*args, **kwargs):
        msgs = kwargs.get("messages")
        if msgs is None and len(args) > 1 and isinstance(args[1], dict):
            msgs = args[1].get("messages")
        if msgs is None and args and isinstance(args[0], dict):
            msgs = args[0].get("messages")
        captured_llm_messages.append(list(msgs or []))
        n = llm_call_count["n"]
        llm_call_count["n"] += 1
        if n == 0:
            tc_local = MagicMock()
            tc_local.id = "call_local"
            tc_local.function.name = "read_document"
            tc_local.function.arguments = json.dumps({"path": "<PERSON_0> notes from <LOCATION_0>"})
            tc_web = MagicMock()
            tc_web.id = "call_web"
            tc_web.function.name = "web_search"
            tc_web.function.arguments = json.dumps({"query": "<PERSON_0> in <LOCATION_0>"})
            msg = MagicMock(content="", tool_calls=[tc_local, tc_web])
            msg.model_dump.return_value = {"role": "assistant", "content": ""}
            return MagicMock(choices=[MagicMock(message=msg)], usage=None)
        msg = MagicMock(content="Summary for <PERSON_0> in <LOCATION_0>.", tool_calls=None)
        return MagicMock(choices=[MagicMock(message=msg)], usage=None)

    orig_strict = system_settings_manager.is_strict_privacy_mode_enabled()
    system_settings_manager.set_strict_privacy_mode_enabled(True, save=False)
    pipeline = TurnPipeline(
        llm_executor=capturing_llm,
        tool_executor=capture_tool_executor,
        slack_poster=AsyncMock(return_value={"ok": True, "ts": "95000.0002"}),
    )
    try:
        raw_text = "Review the profile of Dr. Elena Vance in Zurich."
        masked_text, mapping = pii_masker.mask(raw_text)
        assert "<PERSON_0>" in masked_text
        assert "<LOCATION_0>" in masked_text
        assert "Elena Vance" not in masked_text
        assert "Zurich" not in masked_text

        ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text=raw_text, user_id="U_ADMIN")
        ctx.thread_key = (channel_id, thread_ts)
        ctx.agent_key = "agent-10001"
        ctx.agent_cfg = {"model": "test-model", "username": "Visionary", "skills": ["presidio_pipe_skill"]}
        ctx.turn_token_mapping = mapping
        ctx.messages = [{"role": "user", "content": masked_text}]

        # Turn 1 (LLM call 1): tool calls execute (local unmasked, outbound masked);
        # turn 2 (LLM call 2): final text.
        await pipeline.execution_stage.execute_tool_loop(
            ctx,
            active_tools=[],
            agent_skills=["presidio_pipe_skill"],
            expired_thread_skills=[],
            thread_ttl_hours=1.0,
            initial_response_message=None,
        )

        # 1. Every outbound LLM call carried masked placeholders, never plaintext PII.
        assert len(captured_llm_messages) >= 2
        all_llm_text = json.dumps(captured_llm_messages)
        assert "<PERSON_0>" in all_llm_text
        assert "<LOCATION_0>" in all_llm_text
        assert "Elena Vance" not in all_llm_text
        assert "Zurich" not in all_llm_text

        # 2. Local tool args were unmasked; outbound web_search args stayed masked.
        by_name = {name: args for name, args in captured_tool_calls}
        assert "read_document" in by_name
        assert "web_search" in by_name
        assert "Elena Vance" in by_name["read_document"]["path"]
        assert "Zurich" in by_name["read_document"]["path"]
        assert "<PERSON_0>" in by_name["web_search"]["query"]
        assert "<LOCATION_0>" in by_name["web_search"]["query"]
        assert "Elena Vance" not in by_name["web_search"]["query"]

        # 3. Final Slack response unmasks back to real entities via the turn finalizer.
        final_msg = MagicMock(content="Summary for <PERSON_0> in <LOCATION_0>.", tool_calls=None)
        TurnFinalizer(pipeline.deps).finalize_message(ctx, final_msg)
        assert "Elena Vance" in ctx.output.final_text
        assert "Zurich" in ctx.output.final_text
        assert "<PERSON_0>" not in ctx.output.final_text
        assert "<LOCATION_0>" not in ctx.output.final_text
    finally:
        global_skill_registry.remove_skill_definition_for_tests("presidio_pipe_skill")
        system_settings_manager.set_strict_privacy_mode_enabled(orig_strict, save=False)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_execute_llm_with_retry_cross_whitespace_backpatch_and_revisor_token_alignment():
    """Plan 282 (Phase B): across 3 sequential strict-privacy LLM calls, \\r\\n/\\t-wrapped PII
    (John\\r\\n\\tMorrison, Los\\r\\n\\tAngeles, +1\\r\\n555\\r\\n\\t234\\t5678, john.morrison@corp.org)
    and later normal-spaced references collapse to the SAME canonical tokens (<PERSON_0>,
    <LOCATION_0>, <PHONE_0>), the earlier cached backticked message is back-patched to
    <PERSON_0>, zero plaintext PII reaches the LLM, directives/Slack mentions/ORG survive,
    and a token-referencing LLM reply unmasks to clean human-readable values."""
    import json

    sent_payloads: list[list[dict]] = []
    call_count = {"n": 0}

    async def mock_litellm(**call_kwargs):
        call_count["n"] += 1
        sent_payloads.append(json.loads(json.dumps(call_kwargs.get("messages", []))))
        resp = MagicMock()
        choice = MagicMock()
        if call_count["n"] < 3:
            choice.message.content = "Acknowledged."
        else:
            choice.message.content = "Final: <PERSON_0> from <LOCATION_0> at <PHONE_0>."
        choice.message.tool_calls = None
        resp.choices = [choice]
        return resp

    set_privacy_mode_provider(lambda: True)
    try:
        turn_mapping: dict[str, str] = {}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}
        msg1 = {"role": "user", "content": "<@U123456> /[Visionary] Max 5 words re `John Morrison`.\n\nSecond paragraph here."}
        msg2 = {
            "role": "tool",
            "content": "Evidence:\tJohn\r\n\tMorrison\r\nCity:\tLos\r\n\tAngeles\r\nPhone:\t+1\r\n555\r\n\t234\t5678\r\nMail:\tjohn.morrison@corp.org",
        }
        msg3 = {"role": "user", "content": "Recap for John Morrison of Los Angeles, phone +1-555-234-5678. Max budget stays for The AI First Company."}

        thread_key = ("C282", "T282")
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1]},
            agent_key="test_agent",
            thread_key=thread_key,
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1, msg2]},
            agent_key="test_agent",
            thread_key=thread_key,
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        res3 = await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1, msg2, msg3]},
            agent_key="test_agent",
            thread_key=thread_key,
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )

        assert res3 is not None
        assert len(sent_payloads) == 3
        all_payload_text = json.dumps(sent_payloads)

        # Positive: zero plaintext PII in ANY outbound LLM payload. ("234" is checked after
        # removing the intentionally preserved <@U123456> mention, whose digits contain "234".)
        payload_without_mention = all_payload_text.replace("<@U123456>", "")
        for term in ("John", "Morrison", "Los", "Angeles", "john.morrison@corp.org", "555", "5678"):
            assert term not in all_payload_text
        assert "234" not in payload_without_mention

        # Positive: canonical cross-whitespace/cross-format alignment with zero token splits.
        assert turn_mapping.get("<PERSON_0>") == "John Morrison"
        assert turn_mapping.get("<LOCATION_0>") == "Los Angeles"
        assert turn_mapping.get("<PHONE_0>") == "+1-555-234-5678"
        assert turn_mapping.get("<EMAIL_0>") == "john.morrison@corp.org"
        for split_token in ("<PERSON_1>", "<LOCATION_1>", "<PHONE_1>"):
            assert split_token not in turn_mapping
            assert split_token not in all_payload_text

        # Positive: the earlier cached message (cache hit in calls 2 and 3) carries the exact
        # same <PERSON_0> token as the wrapped evidence and the normal-spaced recap.
        assert "`<PERSON_0>`" in sent_payloads[0][0]["content"]
        for payload in sent_payloads[1:]:
            cached_first = payload[0]["content"]
            assert "<PERSON_0>" in cached_first
            assert "John" not in cached_first
        final_payload = sent_payloads[2]
        assert "<PERSON_0>" in final_payload[1]["content"]
        assert "<PERSON_0>" in final_payload[2]["content"]
        assert "<LOCATION_0>" in final_payload[1]["content"]
        assert "<LOCATION_0>" in final_payload[2]["content"]
        assert "<PHONE_0>" in final_payload[1]["content"]
        assert "<PHONE_0>" in final_payload[2]["content"]
        assert "<EMAIL_0>" in final_payload[1]["content"]

        # Positive: an LLM reply referencing the tokens unmasks to clean human-readable values.
        assert res3.choices[0].message.content == "Final: John Morrison from Los Angeles at +1-555-234-5678."

        # Negative: Slack mention, agent tag, word-count directives, and the ORG stay unmasked.
        for preserved in ("<@U123456>", "/[Visionary]", "Max 5 words", "Max budget", "The AI First Company"):
            assert preserved in all_payload_text
    finally:
        set_privacy_mode_provider(None)


# ---------- Plan 320: signed thinking-block prefix-mutation guard in execute_llm_with_retry ----------


def _p320_thinking_assistant_msg() -> dict:
    """Assistant message carrying every signed thinking artifact plus Gemini
    thought_signature values that MUST survive sanitization."""
    return {
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "plain trace", "signature": "sig-anthropic"},
            {"type": "text", "text": "I will search."},
        ],
        "thinking_blocks": [{"type": "thinking", "thinking": "notes", "signature": "sig-anthropic"}],
        "reasoning_content": "reasoning trace",
        "provider_specific_fields": {
            "thinking_blocks": [{"type": "thinking", "signature": "sig-anthropic"}],
            "thought_signature": "msg-thought-sig",
        },
        "tool_calls": [
            {
                "id": "call_ws_1",
                "type": "function",
                "function": {"name": "web_search", "arguments": '{"query": "x"}'},
                "provider_specific_fields": {"thought_signature": "tc-thought-sig"},
            }
        ],
    }


@pytest.mark.presidio
@pytest.mark.anyio
async def test_execute_llm_with_retry_remask_backpatch_strips_signed_thinking_blocks():
    """Plan 320 positive: when a later tool message makes NER discover an entity that an
    earlier cached message missed, _remask_payload_with_mapping back-patches the earlier
    message (prefix mutation at an index <= the last signed thinking block), so
    execute_llm_with_retry strips ALL signed thinking blocks from the outbound payload
    while preserving Gemini thought_signature and tool_calls — and never mutates the
    caller's kwargs."""
    import copy

    from core.llm_utils import set_pii_masker_instance
    from services.security.pii_masker import pii_masker as default_masker

    class _BacktickMissMasker:
        """First async_mask call runs with NER disabled (backtick-wrapped name missed);
        later calls use NER and discover the entity."""

        def __init__(self) -> None:
            self._ner_off = PIIMasker(enable_ner=False)
            self._ner_on = PIIMasker(enable_ner=True)
            self.ner_enabled = True
            self.calls: list[str] = []

        async def async_mask(self, text: str, existing_mapping: dict[str, str] | None = None):
            self.calls.append(text)
            inner = self._ner_off if len(self.calls) == 1 else self._ner_on
            return await inner.async_mask(text, existing_mapping=existing_mapping)

        def remask_with_mapping(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._ner_on.remask_with_mapping(text, token_mapping)

        def unmask(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._ner_on.unmask(text, token_mapping)

    spy_masker = _BacktickMissMasker()
    sent_payloads: list[dict] = []
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(spy_masker)
    try:
        turn_mapping: dict[str, str] = {}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}

        async def mock_litellm(**call_kwargs):
            sent_payloads.append(copy.deepcopy(call_kwargs))
            resp = MagicMock()
            choice = MagicMock()
            choice.message.content = "Acknowledged."
            choice.message.tool_calls = None
            resp.choices = [choice]
            return resp

        # Call 1: NER miss on backticks -> msg1 goes out (and is cached) with plaintext name.
        msg1 = {"role": "user", "content": "Verify `Elena Vance` approved."}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 1
        assert "<PERSON_0>" not in turn_mapping

        # Call 2: signed-thinking assistant message + a tool message whose NER scan
        # discovers "Elena Vance" -> <PERSON_0>, forcing a back-patch of the cached msg1.
        assistant_msg = _p320_thinking_assistant_msg()
        tool_msg = {
            "role": "tool",
            "tool_call_id": "call_ws_1",
            "name": "web_search",
            "content": "Owner: Elena Vance",
        }
        kwargs2 = {"messages": [msg1, assistant_msg, tool_msg]}
        snapshot2 = copy.deepcopy(kwargs2)

        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs=kwargs2,
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )

        assert turn_mapping.get("<PERSON_0>") == "Elena Vance"
        assert len(sent_payloads) == 2
        call2_messages = sent_payloads[1]["messages"]

        # (a) The earlier cache-hit message was back-patched with <PERSON_0>.
        assert call2_messages[0]["content"] == "Verify `<PERSON_0>` approved."

        # (b) Signed thinking artifacts are stripped from the outbound assistant message.
        sent_assistant = call2_messages[1]
        assert "thinking_blocks" not in sent_assistant
        assert "reasoning_content" not in sent_assistant
        assert "thinking_blocks" not in sent_assistant["provider_specific_fields"]
        assert sent_assistant["content"] == [{"type": "text", "text": "I will search."}]

        # (c) Gemini thought_signature (message + tool-call level) and tool_calls survive.
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"

        # (d) The caller's original kwargs are never mutated.
        assert kwargs2 == snapshot2
        assert "thinking_blocks" in kwargs2["messages"][1]
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)


@pytest.mark.anyio
async def test_execute_llm_with_retry_uncached_step1_remashing_strips_signed_thinking_blocks():
    """Plan 320 positive: checkpoint-resume scenario — messages restored with a populated
    token mapping but an EMPTY masked_text_cache. Step 1 re-masking newly masks a token in
    messages[0] (index <= the last signed thinking block) on a cache miss, so signed
    thinking blocks are stripped before dispatch while thought_signature and tool_calls
    are preserved and the caller's kwargs stay untouched."""
    import copy

    from core.llm_utils import set_pii_masker_instance
    from services.security.pii_masker import pii_masker as default_masker

    regex_masker = PIIMasker(enable_ner=False)
    sent_payloads: list[dict] = []
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(regex_masker)
    try:
        # Checkpoint-style state: token mapping restored from the checkpoint, cache empty.
        turn_mapping: dict[str, str] = {"<EMAIL_0>": "bob@corp.org"}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}

        async def mock_litellm(**call_kwargs):
            sent_payloads.append(copy.deepcopy(call_kwargs))
            resp = MagicMock()
            choice = MagicMock()
            choice.message.content = "Acknowledged."
            choice.message.tool_calls = None
            resp.choices = [choice]
            return resp

        assistant_msg = _p320_thinking_assistant_msg()
        kwargs = {
            "messages": [
                {"role": "user", "content": "Reach <EMAIL_0> or alice@example.com."},
                assistant_msg,
            ]
        }
        snapshot = copy.deepcopy(kwargs)

        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs=kwargs,
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )

        assert len(sent_payloads) == 1
        sent = sent_payloads[0]["messages"]

        # Step 1 newly masked the previously-missed email in messages[0] (cache miss).
        assert sent[0]["content"] == "Reach <EMAIL_0> or <EMAIL_1>."
        assert turn_mapping.get("<EMAIL_1>") == "alice@example.com"

        # Signed thinking blocks are stripped before dispatch...
        sent_assistant = sent[1]
        assert "thinking_blocks" not in sent_assistant
        assert "reasoning_content" not in sent_assistant
        assert "thinking_blocks" not in sent_assistant["provider_specific_fields"]
        assert sent_assistant["content"] == [{"type": "text", "text": "I will search."}]
        # ...while Gemini thought_signature and tool_calls are preserved.
        assert sent_assistant["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert sent_assistant["tool_calls"][0]["function"]["name"] == "web_search"
        assert sent_assistant["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"

        # The caller's original kwargs are never mutated.
        assert kwargs == snapshot
        assert "thinking_blocks" in kwargs["messages"][1]
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)


@pytest.mark.anyio
async def test_execute_llm_with_retry_stable_cached_prefix_preserves_signed_thinking_blocks():
    """Plan 320 negative: when earlier messages hit the masking cache unchanged and the only
    new PII appears in a LATER tool message (index > the last signed thinking block), no
    prefix mutation occurs and the signed thinking blocks are preserved byte-for-byte."""
    import copy

    from core.llm_utils import set_pii_masker_instance
    from services.security.pii_masker import pii_masker as default_masker

    class _CountingMasker:
        def __init__(self) -> None:
            self._inner = PIIMasker(enable_ner=False)
            self.ner_enabled = False
            self.calls: list[str] = []

        async def async_mask(self, text: str, existing_mapping: dict[str, str] | None = None):
            self.calls.append(text)
            return await self._inner.async_mask(text, existing_mapping=existing_mapping)

        def remask_with_mapping(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._inner.remask_with_mapping(text, token_mapping)

        def unmask(self, text: str, token_mapping: dict[str, str]) -> str:
            return self._inner.unmask(text, token_mapping)

    spy_masker = _CountingMasker()
    sent_payloads: list[dict] = []
    set_privacy_mode_provider(lambda: True)
    set_pii_masker_instance(spy_masker)
    try:
        turn_mapping: dict[str, str] = {}
        turn_cache: dict[str, tuple[str, dict[str, str]]] = {}

        async def mock_litellm(**call_kwargs):
            sent_payloads.append(copy.deepcopy(call_kwargs))
            resp = MagicMock()
            choice = MagicMock()
            choice.message.content = "Acknowledged."
            choice.message.tool_calls = None
            resp.choices = [choice]
            return resp

        # Call 1: mask and cache msg1.
        msg1 = {"role": "user", "content": "Reach alice@example.com for details."}
        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs={"messages": [msg1]},
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )
        assert len(spy_masker.calls) == 1
        assert turn_mapping.get("<EMAIL_0>") == "alice@example.com"

        # Call 2: cache-hit msg1 + signed-thinking assistant + tool message whose brand-new
        # PII (bob@corp.org) appears nowhere in msg1 or the assistant message.
        assistant_msg = _p320_thinking_assistant_msg()
        tool_msg = {
            "role": "tool",
            "tool_call_id": "call_ws_1",
            "name": "web_search",
            "content": "Confirmed bob@corp.org.",
        }
        kwargs2 = {"messages": [msg1, assistant_msg, tool_msg]}
        snapshot2 = copy.deepcopy(kwargs2)

        await execute_llm_with_retry(
            func=mock_litellm,
            kwargs=kwargs2,
            agent_key="test_agent",
            thread_key=("C1", "T1"),
            turn_token_mapping=turn_mapping,
            masked_text_cache=turn_cache,
        )

        assert len(sent_payloads) == 2
        # msg1 hit the cache: its text was never re-scanned by the masker.
        assert spy_masker.calls.count("Reach alice@example.com for details.") == 1
        # The new PII was discovered only in the later tool message.
        assert turn_mapping.get("<EMAIL_1>") == "bob@corp.org"

        call2 = sent_payloads[1]["messages"]
        # The cache-hit prefix goes out as the cached masked text.
        assert call2[0]["content"] == "Reach <EMAIL_0> for details."
        # No prefix mutation -> the signed thinking blocks are preserved untouched.
        assert call2[1] == snapshot2["messages"][1]
        assert call2[1]["thinking_blocks"][0]["signature"] == "sig-anthropic"
        assert call2[1]["reasoning_content"] == "reasoning trace"
        assert call2[1]["provider_specific_fields"]["thought_signature"] == "msg-thought-sig"
        assert call2[1]["tool_calls"][0]["provider_specific_fields"]["thought_signature"] == "tc-thought-sig"
        # The new PII is masked only in the later tool message.
        assert call2[2]["content"] == "Confirmed <EMAIL_1>."
        # The caller's original kwargs are never mutated.
        assert kwargs2 == snapshot2
    finally:
        set_pii_masker_instance(default_masker)
        set_privacy_mode_provider(None)
