"""
Tests for Prompt File mtime Invalidation and PIIMasker Hardening (TKT-932).
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
import pytest

from prompts.builder import (
    _read_prompt_file,
    get_short_output_agents,
    get_system_agents,
    is_short_output_agent,
    is_system_agent,
)
from services.security.pii_masker import PIIMasker, _STATIC_SENTENCE_START_ALLOWLIST_LOWER


def test_pii_masker_single_pass_unmask_no_recursion():
    """
    Verifies that single-pass regex unmasking avoids token collisions and recursive substitutions.
    Sequential replacement of <A> with <B> would replace <A> -> <B> -> 'resolved',
    whereas single-pass replaces <A> with '<B>' and <B> with 'resolved' without cascaded re-scanning.
    """
    masker = PIIMasker()
    token_mapping = {
        "<TOKEN_A>": "<TOKEN_B>",
        "<TOKEN_B>": "final_secret_value",
    }
    input_text = "Here is <TOKEN_A> and here is <TOKEN_B>."
    unmasked = masker.unmask(input_text, token_mapping)

    # In single-pass replacement, <TOKEN_A> maps directly to '<TOKEN_B>' and <TOKEN_B> maps to 'final_secret_value'
    assert unmasked == "Here is <TOKEN_B> and here is final_secret_value."


def test_pii_masker_preserves_bare_git_commits():
    """
    Verifies that bare 32-64 hex strings (like Git commit SHAs) are not masked into <TOKEN_HASH>,
    while contextual tokens (api_key, hash, token) ARE masked.
    """
    masker = PIIMasker()
    bare_commit = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    text = (
        f"Merged PR in commit {bare_commit} yesterday. "
        f"Server token: {bare_commit}. "
        f"API hash: {bare_commit}."
    )

    masked, mapping = masker.mask(text)

    # Bare commit SHA must be preserved
    assert f"Merged PR in commit {bare_commit}" in masked

    # Contextual occurrences must be masked
    assert "Server token: <TOKEN_HASH_" in masked or "Server token: " in masked
    assert "TOKEN_HASH" in "".join(mapping.keys())


@pytest.mark.anyio
async def test_pii_masker_async_mask():
    """Verifies that async_mask correctly offloads masking and returns identical results."""
    masker = PIIMasker()
    text = "Secret email test@example.com and key: sk_0123456789abcdef0123456789abcdef"

    sync_masked, sync_map = masker.mask(text)
    async_masked, async_map = await masker.async_mask(text)

    assert sync_masked == async_masked
    assert sync_map == async_map


def test_prompt_file_mtime_cache_invalidation():
    """
    Verifies that _read_prompt_file reloads from disk when file mtime changes,
    rather than serving stale cached content.
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        prompt_file = Path(tmp_dir) / "test_persona.md"
        prompt_file.write_text("Version 1 content", encoding="utf-8")

        # Initial read
        res1 = _read_prompt_file(prompt_file)
        assert res1 == "Version 1 content"

        # Update file content and advance mtime
        time.sleep(0.05)
        prompt_file.write_text("Version 2 updated persona", encoding="utf-8")
        current_stat = prompt_file.stat()
        os.utime(prompt_file, (current_stat.st_atime + 2, current_stat.st_mtime + 2))

        # Subsequent read must immediately reflect updated content
        res2 = _read_prompt_file(prompt_file)
        assert res2 == "Version 2 updated persona"


def test_dynamic_agent_sets_and_predicates():
    """Verifies that short output and system agents resolve dynamically without disk reads."""
    assert len(get_short_output_agents()) == 4
    assert is_short_output_agent("agent-10010") is True
    assert is_short_output_agent("agent-10001") is False

    assert "orchestrator" in get_system_agents()
    assert is_system_agent("orchestrator") is True
    assert is_system_agent("agent-10001") is False


@pytest.mark.presidio
def test_pii_masker_preserves_directive_bounds_and_identifiers():
    """
    Verifies that Presidio NER does not falsely mask directive bounds (max 2 words, min 5 words),
    Slack mentions, bracketed agent tags, code identifiers, technical terms, or agent names,
    while still properly masking genuine person names and locations.
    """
    masker = PIIMasker()

    text_clean_directive = "User message: <@U0BR4EH6XMY> Test again, want to see avatars, max 2 words"
    masked_dir, map_dir = masker.mask(text_clean_directive)
    assert masked_dir == text_clean_directive
    assert map_dir == {}

    text_complex = (
        "Hello <@U123456> /[Visionary] and [agent-10001], please format in max 5 words or min 2 words. "
        "Also notify Alice in New York using JSON on Slack via int_or_off."
    )
    masked_complex, map_complex = masker.mask(text_complex)

    assert "<@U123456>" in masked_complex
    assert "/[Visionary]" in masked_complex
    assert "[agent-10001]" in masked_complex
    assert "max 5 words" in masked_complex
    assert "min 2 words" in masked_complex
    assert "JSON" in masked_complex
    assert "Slack" in masked_complex
    assert "int_or_off" in masked_complex

    # Genuine PII must still be masked
    assert masker._presidio_analyzer is not None
    assert "Alice" not in masked_complex
    assert "<PERSON_0>" in masked_complex
    assert map_complex["<PERSON_0>"] == "Alice"
    assert "New York" not in masked_complex
    assert "<LOCATION_0>" in masked_complex
    assert map_complex["<LOCATION_0>"] == "New York"


def test_sync_skill_exclusions_creates_json_and_caps_keywords(tmp_path):
    """
    Verifies that sync_skill_exclusions generates a valid JSON file with
    at most 5 sentence_start_keywords per skill, and respects idempotency.
    """
    masker = PIIMasker()
    test_exclusions_file = tmp_path / "test_skill_exclusions.json"
    masker.configure_paths(exclusions_file=test_exclusions_file)

    try:
        stats1 = masker.sync_skill_exclusions()
        assert test_exclusions_file.exists()
        assert stats1["new"] > 0
        assert stats1["total"] > 0

        # Verify JSON contents and keyword limit
        import json

        with open(test_exclusions_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "skills" in data
        assert "max_words" in data["skills"]
        for s_name, s_info in data["skills"].items():
            assert len(s_info["sentence_start_keywords"]) <= 5
            assert "content_hash" in s_info
            assert "global_terms" in s_info
            # Must only include auto-detect or agent skills
            assert s_info.get("auto_detect") is True or s_info.get("scope") == "agent"

        # Non-auto-detect skills must NEVER be in presidio_skill_exclusions.json
        non_auto_skills = {
            "grant_skill", "grant_skill_for_all", "revoke_skill_for_all",
            "revoke_constraint", "rounds", "stop_discussion", "continue_discussion", "first",
            "open_debate", "list_skills", "list_agents", "control_plane", "usage_summary",
            "create_workflow_fixed", "forget_thread", "list_workflows", "select_workflow",
        }
        for s in non_auto_skills:
            assert s not in data["skills"]

        # Second sync without changes should be a no-op
        stats2 = masker.sync_skill_exclusions()
        assert stats2["new"] == 0
        assert stats2["updated"] == 0
        assert stats2["unchanged"] == stats1["total"]
    finally:
        masker.reset_paths()


def test_manual_include_and_exclude_overrides(tmp_path):
    """
    Verifies that manual_include and manual_exclude in presidio_skill_exclusions.json
    are honored by the allowlists and preserved across automatic syncs.
    """
    masker = PIIMasker()
    test_exclusions_file = tmp_path / "test_skill_exclusions.json"
    masker.configure_paths(exclusions_file=test_exclusions_file)

    try:
        masker.sync_skill_exclusions()

        import json

        with open(test_exclusions_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Add manual overrides to max_words
        data["skills"]["max_words"]["manual_include"] = ["customdirective"]
        data["skills"]["max_words"]["manual_exclude"] = ["maxwords"]

        with open(test_exclusions_file, "w", encoding="utf-8") as f:
            json.dump(data, f)

        masker.refresh_allowlist()

        assert "customdirective" in masker._sentence_start_allowlist
        assert "maxwords" not in masker._sentence_start_allowlist

        # Re-sync must preserve manual overrides
        masker.sync_skill_exclusions()

        with open(test_exclusions_file, "r", encoding="utf-8") as f:
            data_after = json.load(f)

        assert data_after["skills"]["max_words"]["manual_include"] == ["customdirective"]
        assert data_after["skills"]["max_words"]["manual_exclude"] == ["maxwords"]
    finally:
        masker.reset_paths()


def test_static_sentence_start_allowlist_contains_zero_skill_keywords():
    """
    Verifies that _STATIC_SENTENCE_START_ALLOWLIST_LOWER contains only generic syntax tokens
    and zero skill stems, establishing presidio_skill_exclusions.json as the single source of truth.
    """
    forbidden_stems = {
        "grant", "first", "rounds", "round", "stop", "revoke",
        "max", "min", "maximum", "minimum", "words", "word",
        "history", "exclude", "include", "scribe"
    }
    assert _STATIC_SENTENCE_START_ALLOWLIST_LOWER.isdisjoint(forbidden_stems)


@pytest.mark.presidio
def test_sentence_start_boundary_filtering(tmp_path):
    """
    Verifies that capitalized single-word auto-detected skill keywords are skipped by Presidio
    at sentence or clause boundaries, but properly masked as PERSON mid-sentence.
    Also verifies that non-auto-detect words like 'Grant' are NOT exempted and are masked as PERSON.
    """
    masker = PIIMasker()
    # Plan 285: sync into a tmp_path exclusions file — never the canonical repo state file.
    masker.configure_paths(exclusions_file=tmp_path / "presidio_skill_exclusions.json")
    try:
        masker.sync_skill_exclusions()

        # 1. At start of prompt -> Max (auto-detect directive keyword) is not masked
        text_start = "Max 5 words for summary"
        masked_start, map_start = masker.mask(text_start)
        assert "Max" in masked_start
        assert "<PERSON_" not in masked_start

        # 2. After leading Slack mention & agent tag -> Max is not masked
        text_mention = "<@U123456> /[Visionary] Max 5 words"
        masked_mention, _ = masker.mask(text_mention)
        assert "Max" in masked_mention
        assert "<PERSON_" not in masked_mention

        # 3. After sentence boundary (period / exclamation) -> Exclude (auto-detect keyword) is not masked
        text_clause = "Analysis complete. Exclude [agent-10001] immediately!"
        masked_clause, _ = masker.mask(text_clause)
        assert "Exclude" in masked_clause

        # 4. Sentence starting with a person name MUST be masked (not exempted at sentence start)
        assert masker._presidio_analyzer is not None
        text_person = "John Morrison submitted the budget report yesterday."
        masked_person, map_person = masker.mask(text_person)
        assert "John Morrison" not in masked_person
        assert "<PERSON_0>" in masked_person
        assert map_person["<PERSON_0>"] == "John Morrison"

        # 5. Mid-sentence -> Grant and Max as person names ARE masked
        assert masker._presidio_analyzer is not None
        text_mid = "Please ask Grant and Max about the budget in New York."
        masked_mid, map_mid = masker.mask(text_mid)
        assert "Grant" not in masked_mid
        assert "Max" not in masked_mid
        assert "New York" not in masked_mid
        assert any("Grant" in v for v in map_mid.values())
        assert any("Max" in v for v in map_mid.values())
        assert any("New York" in v for v in map_mid.values())
    finally:
        masker.reset_paths()


@pytest.mark.presidio
def test_pii_masker_excludes_organization_entities():
    """
    Verifies that ORGANIZATION entities (such as 'The AI First Company') remain unmasked,
    avoiding synthetic placeholder tokens in business documents, while PERSON entities
    and high-risk PII remain masked. Also asserts labels_to_ignore includes ORGANIZATION and ORG.
    """
    masker = PIIMasker()
    masker._init_presidio_if_available()
    assert masker._presidio_analyzer is not None
    nlp_engine = getattr(masker._presidio_analyzer, "nlp_engine", None)
    if nlp_engine and hasattr(nlp_engine, "ner_model_configuration"):
        ner_cfg = nlp_engine.ner_model_configuration
        ignored = getattr(ner_cfg, "labels_to_ignore", None) or (
            ner_cfg.get("labels_to_ignore", []) if isinstance(ner_cfg, dict) else []
        )
        assert "ORGANIZATION" in ignored
        assert "ORG" in ignored

    text = "The AI First Company by Benjamin Simkin contains 4 foundations. Contact: secret@corp.com"
    masked, mapping = masker.mask(text)

    # Organization remains unmasked
    assert "The AI First Company" in masked
    assert "<ORGANIZATION" not in masked

    # Person name is masked
    assert "Benjamin Simkin" not in masked
    assert any("Benjamin Simkin" in v for v in mapping.values())

    # Email is strictly masked
    assert "secret@corp.com" not in masked
    assert any("secret@corp.com" in v for v in mapping.values())


@pytest.mark.anyio
async def test_execute_llm_with_retry_privacy_provider_exception_fails_closed():
    """
    Verifies that when _privacy_mode_provider() raises an exception, execute_llm_with_retry
    fails CLOSED (strict=True) and still masks PII in both messages and embedding input.
    """
    from unittest.mock import MagicMock

    from core.llm_utils import execute_llm_with_retry, set_privacy_mode_provider

    def _broken_provider() -> bool:
        raise RuntimeError("settings store corrupted")

    set_privacy_mode_provider(_broken_provider)
    try:
        captured = {}

        async def mock_provider(**call_kwargs):
            captured.update(call_kwargs)
            resp = MagicMock()
            resp.choices = []
            resp.data = [{"embedding": [0.1]}]
            return resp

        await execute_llm_with_retry(
            func=mock_provider,
            kwargs={
                "messages": [{"role": "user", "content": "Send report to alice@corp.com"}],
                "input": ["Embed bob@corp.com SSN 123-45-6789"],
            },
            agent_key="test_agent",
            thread_key=("C1", "T1"),
        )

        msg_text = captured["messages"][0]["content"]
        inp_text = captured["input"][0]
        assert "alice@corp.com" not in msg_text
        assert "<EMAIL_0>" in msg_text
        assert "bob@corp.com" not in inp_text
        assert "123-45-6789" not in inp_text
        assert "<EMAIL_" in inp_text
    finally:
        set_privacy_mode_provider(None)


def test_pii_masker_prescans_literal_placeholder_tokens_to_prevent_collision():
    """TKT-1209 (C5): Forged literal <EMAIL_0>/<EMAIL_1> tags in input must not collide with masked PII."""
    from services.security.pii_masker import PIIMasker

    masker = PIIMasker()
    text = "Injected <EMAIL_0> and <EMAIL_2> before real alice@corp.com"
    masked, mapping = masker.mask(text)

    assert "alice@corp.com" not in masked
    assert "<EMAIL_0>" in masked
    assert "<EMAIL_2>" in masked
    assert "<EMAIL_3>" in masked
    assert mapping.get("<EMAIL_3>") == "alice@corp.com"
    assert "<EMAIL_0>" not in mapping
    assert "<EMAIL_2>" not in mapping
    assert masker.unmask(masked, mapping) == text


@pytest.mark.anyio
async def test_outbound_web_tool_args_stay_masked_at_execution_call_site():
    """TKT-1209 (C5): ExecutionStage.execute_tool_loop must keep <EMAIL_N> masked when
    invoking web_search/fetch_web_page while unmasking real PII for local tools."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch

    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from services.security.pii_masker import PIIMasker

    masker = PIIMasker()
    masked, mapping = masker.mask("search for alice@corp.com")
    assert "alice@corp.com" not in masked
    assert "<EMAIL_0>" in masked

    recorded_calls: list[tuple[str, dict]] = []

    async def fake_tool_executor(fn_name: str, fn_args: dict) -> str:
        recorded_calls.append((fn_name, dict(fn_args)))
        return "tool ok"

    async def fake_llm_executor(func, completion_kwargs, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Done.", tool_calls=None))],
            usage=None,
        )

    pipeline = TurnPipeline(llm_executor=fake_llm_executor, tool_executor=fake_tool_executor)
    channel_id = "C_PII_LOOP"
    thread_ts = "1700000100.0001"
    ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="search", user_id="U_TEST")
    ctx.thread_key = (channel_id, thread_ts)
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "gpt-4o", "username": "Architect", "skills": []}
    ctx.turn_token_mapping = dict(mapping)
    ctx.messages = [{"role": "user", "content": masked}]

    initial_response = SimpleNamespace(
        content="",
        tool_calls=[
            SimpleNamespace(
                id="call_web_search",
                function=SimpleNamespace(name="web_search", arguments=json.dumps({"query": masked})),
            ),
            SimpleNamespace(
                id="call_fetch_web",
                function=SimpleNamespace(
                    name="fetch_web_page",
                    arguments=json.dumps({"url": f"https://example.com?q={masked}"}),
                ),
            ),
            SimpleNamespace(
                id="call_read_doc",
                function=SimpleNamespace(name="read_document", arguments=json.dumps({"filename": masked})),
            ),
        ],
    )

    try:
        with patch("services.local_tools.is_agent_authorized_for_tool", return_value=True):
            halt = await pipeline.execution_stage.execute_tool_loop(
                ctx,
                active_tools=[],
                agent_skills=[],
                expired_thread_skills=[],
                thread_ttl_hours=24.0,
                initial_response_message=initial_response,
            )

        assert halt is None
        assert len(recorded_calls) == 3
        calls_by_name = dict(recorded_calls)
        assert "alice@corp.com" not in calls_by_name["web_search"]["query"]
        assert "<EMAIL_0>" in calls_by_name["web_search"]["query"]
        assert "alice@corp.com" not in calls_by_name["fetch_web_page"]["url"]
        assert "<EMAIL_0>" in calls_by_name["fetch_web_page"]["url"]
        assert calls_by_name["read_document"]["filename"] == "search for alice@corp.com"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_execute_llm_with_retry_into_tool_loop_keeps_web_args_and_checkpoints_masked():
    """TKT-1301: End-to-end execute_llm_with_retry -> ToolLoopRunner keeps web_search/fetch_web_page
    and saved SQLite checkpoints masked while unmasking read_document."""
    import json
    from types import SimpleNamespace
    from unittest.mock import patch

    from core.llm_utils import (
        configure_llm_completion_fn,
        execute_llm_with_retry,
        set_privacy_mode_provider,
    )
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from services.turn_checkpoint_store import turn_checkpoint_store

    set_privacy_mode_provider(lambda: True)
    recorded_calls: list[tuple[str, dict]] = []

    async def fake_tool_executor(fn_name: str, fn_args: dict) -> str:
        recorded_calls.append((fn_name, dict(fn_args)))
        return "tool ok"

    step = {"n": 0}

    async def fake_completion(**kw):
        step["n"] += 1
        if step["n"] == 1:
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content="Checking <EMAIL_0>",
                            tool_calls=[
                                SimpleNamespace(
                                    id="c_web",
                                    function=SimpleNamespace(
                                        name="web_search",
                                        arguments=json.dumps({"query": "profile <EMAIL_0>"}),
                                    ),
                                ),
                                SimpleNamespace(
                                    id="c_doc",
                                    function=SimpleNamespace(
                                        name="read_document",
                                        arguments=json.dumps({"filename": "<EMAIL_0>"}),
                                    ),
                                ),
                            ],
                        )
                    )
                ],
                usage=None,
            )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="Finished for <EMAIL_0>", tool_calls=None))],
            usage=None,
        )

    configure_llm_completion_fn(fake_completion)
    pipeline = TurnPipeline(tool_executor=fake_tool_executor)
    channel_id = "C_E2E_PII_CHK"
    thread_ts = "1700000199.0001"
    ctx = TurnContext(channel_id=channel_id, thread_ts=thread_ts, raw_text="Investigate alice@corp.com", user_id="U1")
    ctx.thread_key = (channel_id, thread_ts)
    ctx.agent_key = "agent-10001"
    ctx.agent_cfg = {"model": "gpt-4o", "username": "Architect", "skills": []}
    ctx.prompt = "Investigate alice@corp.com"
    ctx.turn_token_mapping = {}
    ctx.messages = [{"role": "user", "content": "Investigate alice@corp.com"}]

    try:
        resp1 = await execute_llm_with_retry(
            func=fake_completion,
            kwargs={"model": "gpt-4o", "messages": ctx.messages},
            agent_key=ctx.agent_key,
            thread_key=ctx.thread_key,
            turn_token_mapping=ctx.turn_token_mapping,
        )
        with patch("services.local_tools.is_agent_authorized_for_tool", return_value=True):
            halt = await pipeline.execution_stage.execute_tool_loop(
                ctx,
                active_tools=[],
                agent_skills=[],
                expired_thread_skills=[],
                thread_ttl_hours=24.0,
                initial_response_message=resp1.choices[0].message,
            )

        assert halt is None
        calls_by_name = dict(recorded_calls)
        assert calls_by_name["web_search"]["query"] == "profile <EMAIL_0>"
        assert calls_by_name["read_document"]["filename"] == "alice@corp.com"
        assert ctx.output.final_text == "Finished for alice@corp.com"

        chk_id = pipeline.execution_stage.tool_loop_runner.save_execution_checkpoint(
            ctx=ctx, pause_reason="circuit_breaker", active_tools=[]
        )
        saved = turn_checkpoint_store.get_checkpoint(chk_id)
        assert saved is not None
        assert "alice@corp.com" not in saved.prompt
        assert "alice@corp.com" not in json.dumps(saved.messages)
    finally:
        configure_llm_completion_fn(None)
        set_privacy_mode_provider(None)
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.presidio
def test_pii_masker_skips_two_letter_uppercase_acronyms_and_keeps_short_names():
    """Plan 227: 2-letter ALL-CAPS acronyms (JD, HR) are skipped while real short names/cities remain masked with en_core_web_md."""
    masker = PIIMasker()
    masker._init_presidio_if_available()
    assert masker._presidio_analyzer is not None

    text = "Benjamin Simkin in Rome and Ana in Oslo reviewed JD and HR metrics."
    masked, mapping = masker.mask(text)

    assert "JD" in masked
    assert "HR" in masked
    assert "JD" not in mapping.values()
    assert "HR" not in mapping.values()
    assert "Benjamin Simkin" not in masked
    assert "Rome" not in masked
    assert "Ana" not in masked
    assert "Oslo" not in masked


def test_pii_masker_does_not_allowlist_split_displayname_words():
    """Plan 249: Split words from multi-word agent displaynames must not leak into _global_allowlist."""
    masker = PIIMasker(enable_ner=False)
    sample_agents = {
        "agent-10999": {"username": "JohnDoeAdvisor", "displayname": "John Smith"}
    }
    masker.refresh_allowlist(agents_config=sample_agents)

    assert "johndoeadvisor" in masker._global_allowlist
    assert "john smith" in masker._global_allowlist
    assert "john" not in masker._global_allowlist
    assert "smith" not in masker._global_allowlist


@pytest.mark.presidio
def test_pii_masker_splits_multiline_ner_spans_both_directions():
    """Plan 272 (Phase 1): newline-crossing PERSON/LOCATION NER spans are re-analyzed per line,
    so 'Elena Vance\\nNotes' never bleeds into one token in either direction."""
    masker = PIIMasker()

    text1 = "Owner: Elena Vance\nNotes: Verify approval."
    masked1, map1 = masker.mask(text1)
    assert masker._presidio_analyzer is not None
    assert masked1 == "Owner: <PERSON_0>\nNotes: Verify approval."
    assert map1["<PERSON_0>"] == "Elena Vance"
    assert "Notes" in masked1
    assert all("\n" not in v and "\r" not in v for v in map1.values())

    text2 = "Notes:\nElena Vance"
    masked2, map2 = masker.mask(text2)
    assert masked2 == "Notes:\n<PERSON_0>"
    assert map2["<PERSON_0>"] == "Elena Vance"
    assert "Notes:" in masked2


@pytest.mark.presidio
def test_pii_masker_trims_markdown_delimiters_and_remasks_backtick_duplicates():
    """Plan 272 (Phase 1): leading/trailing markdown delimiters are trimmed inward so
    backticked/starred duplicates of a name reuse the same token and unmask round-trips."""
    masker = PIIMasker()
    text = "Owner: Elena Vance\nNotes: Verify `Elena Vance` and *Elena Vance* approval."
    masked, mapping = masker.mask(text)

    assert masker._presidio_analyzer is not None
    assert masked == "Owner: <PERSON_0>\nNotes: Verify `<PERSON_0>` and *<PERSON_0>* approval."
    assert mapping == {"<PERSON_0>": "Elena Vance"}
    assert "<PERSON_1>" not in masked
    assert "`" in masked and "*" in masked
    assert "Elena Vance" not in masked
    assert masker.unmask(masked, mapping) == text

    # Negative: snake_case identifier must not be corrupted when 'Elena Vance' is masked
    text_id = "Owner: Elena Vance\nid: elena_vance_id"
    masked_id, map_id = masker.mask(text_id)
    assert "elena_vance_id" in masked_id
    assert "Elena Vance" not in masked_id
    assert map_id["<PERSON_0>"] == "Elena Vance"


@pytest.mark.presidio
def test_pii_masker_remask_excludes_contextual_secrets_and_preserves_sentence_start_keywords(tmp_path):
    """Plan 272 (Phase 1): remask_with_mapping never remasks <REDACTED_SECRET_*>/<TOKEN_HASH_*>
    values onto bare occurrences, and preserves sentence-start directive keywords."""
    masker = PIIMasker()
    # Plan 285: sync into a tmp_path exclusions file — never the canonical repo state file.
    masker.configure_paths(exclusions_file=tmp_path / "presidio_skill_exclusions.json")
    try:
        masker.sync_skill_exclusions()
        assert "max" in masker._sentence_start_allowlist

        bare_commit = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
        mapping = {
            "<TOKEN_HASH_0>": bare_commit,
            "<REDACTED_SECRET_0>": "supersecret",
            "<PERSON_0>": "Max",
        }
        text = (
            f"commit {bare_commit} and password: supersecret. "
            "Max summary: please ask Max about the budget."
        )
        remasked = masker.remask_with_mapping(text, mapping)

        # Negative: contextual secret tokens are excluded from remasking
        assert bare_commit in remasked
        assert "password: supersecret" in remasked
        assert "<TOKEN_HASH_0>" not in remasked
        assert "<REDACTED_SECRET_0>" not in remasked

        # Negative: sentence-start 'Max' preserved, mid-sentence 'Max' remasked
        assert "Max summary:" in remasked
        assert "please ask <PERSON_0> about the budget." in remasked
    finally:
        masker.reset_paths()


@pytest.mark.presidio
def test_pii_masker_allows_aurora_postgresql_but_masks_bare_aurora():
    """Plan 272 (Phase 1): 'Aurora PostgreSQL' is allowlisted as an unambiguous DB product,
    while bare 'Aurora' (a real person name / city) stays masked."""
    masker = PIIMasker()
    sys_spec_text = (
        "System Architecture Specification\n"
        "==================================\n"
        "Target Environment: AWS EKS / Production Cluster\n"
        "Throughput: 5000 rps\n"
        "Latency: <50ms p99\n"
        "High Availability: Multi-AZ active-active\n"
        "Storage: Aurora PostgreSQL + Redis Enterprise Cluster\n"
    )
    masked_spec, map_spec = masker.mask(sys_spec_text)

    assert masker._presidio_analyzer is not None
    assert "Aurora PostgreSQL" in masked_spec
    assert map_spec == {}

    masked_bare, map_bare = masker.mask("Please contact Aurora in Berlin.")
    assert "Aurora" not in masked_bare
    assert any(v == "Aurora" for v in map_bare.values())
    assert "Berlin" not in masked_bare
    assert any(v == "Berlin" for v in map_bare.values())


@pytest.mark.presidio
def test_pii_masker_existing_mapping_consistency_across_messages():
    """Plan 272 (Phase 1): a later message reusing existing_mapping masks backticked duplicates
    to the same <PERSON_0> token with markdown delimiters intact (no <PERSON_1> split)."""
    masker = PIIMasker()
    msg1 = "Please notify Elena Vance."
    msg2 = "Confirmed `Elena Vance` signed off."

    masked1, map1 = masker.mask(msg1)
    masked2, map2 = masker.mask(msg2, existing_mapping=map1)

    assert masker._presidio_analyzer is not None
    assert masked1 == "Please notify <PERSON_0>."
    assert masked2 == "Confirmed `<PERSON_0>` signed off."
    assert "<PERSON_1>" not in masked2
    assert map2["<PERSON_0>"] == "Elena Vance"
    assert "Elena Vance" not in masked1
    assert "Elena Vance" not in masked2


@pytest.mark.presidio
@pytest.mark.anyio
async def test_outbound_mcp_sanitize_reuses_existing_mapping_for_consistent_tokens():
    """Plan 272 (Phase 4): outbound MCP args reuse the caller's existing_mapping, so an entity
    already tokenized in the turn keeps the same token instead of spawning a new one."""
    from services.mcp.security_bridge import async_sanitize_outbound_mcp_arguments

    existing = {"<PERSON_0>": "Elena Vance"}
    result = await async_sanitize_outbound_mcp_arguments(
        {"owner": "Elena Vance"},
        mask_enabled=True,
        existing_mapping=existing,
    )

    assert result["owner"] == "<PERSON_0>"
    assert "Elena Vance" not in result["owner"]
    # The caller-supplied mapping is not mutated; the bridge works on a local copy.
    assert existing == {"<PERSON_0>": "Elena Vance"}


@pytest.mark.presidio
@pytest.mark.anyio
async def test_outbound_mcp_sanitize_sibling_fields_share_one_token_vocabulary():
    """Plan 272 (Phase 4): sibling fields are masked with one shared outbound mapping plus a
    recursive back-pass, so every nested string uses <PERSON_0> and no <PERSON_1> appears."""
    from services.mcp.security_bridge import async_sanitize_outbound_mcp_arguments

    args = {
        "owner": "Elena Vance",
        "notes": "Owner: Elena Vance",
        "history": ["Ping `Elena Vance` please", {"cc": "Elena Vance"}],
        "count": 7,
    }
    result = await async_sanitize_outbound_mcp_arguments(args, mask_enabled=True)

    assert result["owner"] == "<PERSON_0>"
    assert result["notes"] == "Owner: <PERSON_0>"
    assert result["history"][0] == "Ping `<PERSON_0>` please"
    assert result["history"][1]["cc"] == "<PERSON_0>"
    assert result["count"] == 7
    assert "<PERSON_1>" not in json.dumps(result)
    assert "Elena Vance" not in json.dumps(result)


@pytest.mark.presidio
def test_outbound_mcp_sanitize_sync_reuses_existing_mapping():
    """Plan 272 (Phase 4): the synchronous outbound sanitizer honors existing_mapping so
    sibling fields collapse onto the pre-existing token."""
    from services.mcp.security_bridge import sanitize_outbound_mcp_arguments

    result = sanitize_outbound_mcp_arguments(
        {"owner": "Elena Vance", "notes": "Owner: Elena Vance"},
        mask_enabled=True,
        existing_mapping={"<PERSON_0>": "Elena Vance"},
    )

    assert result["owner"] == "<PERSON_0>"
    assert result["notes"] == "Owner: <PERSON_0>"
    assert "<PERSON_1>" not in json.dumps(result)


def test_outbound_mcp_sanitize_mask_disabled_and_empty_passthrough():
    """Plan 272 (Phase 4) negative: mask_enabled=False returns an unchanged deep copy and
    empty arguments short-circuit to {} without invoking the masker."""
    from services.mcp.security_bridge import sanitize_outbound_mcp_arguments

    args = {"owner": "Elena Vance", "nested": {"note": "Elena Vance"}}
    out = sanitize_outbound_mcp_arguments(args, mask_enabled=False)
    assert out == args
    assert out is not args
    assert out["nested"] is not args["nested"]
    assert "Elena Vance" in out["owner"]

    assert sanitize_outbound_mcp_arguments({}, mask_enabled=True) == {}
    assert sanitize_outbound_mcp_arguments({}, mask_enabled=False) == {}


@pytest.mark.presidio
def test_pii_masker_crlf_tab_structured_profile_wrap_and_allowlist():
    """Plan 282 (Phase B): CRLF/tab-wrapped structured profile fields mask PERSON/LOCATION/EMAIL
    whole, while field labels and the allowlisted 'Aurora\\tPostgreSQL' product stay unmasked,
    with an exact unmask() round-trip."""
    masker = PIIMasker()
    text = (
        "From:\tSarah\r\n\tConnor\r\n"
        "To:\tKyle\tReese\r\n"
        "Location:\tSan\r\n\tFrancisco\r\n"
        "Email:\tsarah.connor@acme.io\r\n"
        "Stack:\tAurora\tPostgreSQL on Slack"
    )
    masked, mapping = masker.mask(text)
    assert masker._presidio_analyzer is not None

    # Positive: every wrapped entity is masked and the mapping round-trips bit-for-bit.
    for term in ("Sarah", "Connor", "Kyle", "Reese", "San", "Francisco", "sarah.connor@acme.io"):
        assert term not in masked
    assert "<PERSON_" in masked
    assert "<LOCATION_" in masked
    assert "<EMAIL_" in masked
    assert masker.unmask(masked, mapping) == text

    # Negative: structural labels and the allowlisted product term stay unmasked and unmapped.
    for label in ("From:", "To:", "Location:", "Email:", "Stack:", "Aurora\tPostgreSQL", "Slack"):
        assert label in masked
        assert all(label not in value for value in mapping.values())


@pytest.mark.presidio
def test_pii_masker_mixed_lf_cr_crlf_tab_prose_split_entities():
    """Plan 282 (Phase B): entities split across mixed \\r\\n / \\r / \\n / \\t boundaries are masked
    whole, while 2-letter acronyms (HR, JD) and prose words survive, with an exact unmask() round-trip."""
    masker = PIIMasker()
    text = "Alice\r\nSmith\tand\tBob\rJones\nin\tNew\r\nYork reviewed\tHR\tand\tJD metrics for\tDr.\tElena\r\nVance."
    masked, mapping = masker.mask(text)
    assert masker._presidio_analyzer is not None

    # Positive: all wrapped/split entities are masked and round-trip exactly.
    for term in ("Alice", "Smith", "Bob", "Jones", "New", "York", "Elena", "Vance"):
        assert term not in masked
    assert "<PERSON_" in masked
    assert "<LOCATION_" in masked
    assert masker.unmask(masked, mapping) == text

    # Negative: 2-letter acronyms and prose words are preserved and never mapped.
    for term in ("HR", "JD", "reviewed", "metrics"):
        assert term in masked
        assert all(term not in value for value in mapping.values())


def test_pii_masker_crlf_tab_financial_telecom_and_secrets_roundtrip():
    """Plan 282 (Phase B): card/Amex/phone/SSN regexes match across single \\r\\n/\\r/\\n/\\t wraps,
    secrets keep exact key-value whitespace (no stray space after \\r\\n), bare commit SHAs and
    blank-line-separated digit groups stay unmasked, and unmask() round-trips exactly."""
    masker = PIIMasker(enable_ner=False)
    text = (
        "Card:\t4532\r\n1234\r\n\t5678\t9012\r\n"
        "Amex:\t3782\r\n822463\r\n10005\r\n"
        "Phone:\t+1\r\n555\r\n\t234\t5678\r\n"
        "SSN:\t123-\r\n45-\t6789\r\n"
        "IP:\t192.168.10.42\r\n"
        "password:\r\nSuperSecretPass99\r\n"
        "api_key=\n\tprod_key_alpha_9988\r\n"
        "commit:\ta1b2c3d4e5f60718293a4b5c6d7e8f90"
    )
    masked, mapping = masker.mask(text)

    # Positive: every financial/telecom/secret value is masked with its token family.
    for prefix in ("<CREDIT_CARD_", "<PHONE_", "<SSN_", "<IP_ADDRESS_", "<REDACTED_SECRET_"):
        assert prefix in masked
    for fragment in (
        "4532\r\n1234\r\n\t5678\t9012",
        "3782\r\n822463\r\n10005",
        "+1\r\n555\r\n\t234\t5678",
        "123-\r\n45-\t6789",
        "192.168.10.42",
        "SuperSecretPass99",
        "prod_key_alpha_9988",
    ):
        assert fragment not in masked
    # Exact key-value whitespace: no stray space is inserted after \r\n / \n\t before the token.
    assert "password:\r\n<REDACTED_SECRET_" in masked
    assert "api_key=\n\t<REDACTED_SECRET_" in masked
    assert masker.unmask(masked, mapping) == text

    # Negative: the bare 32-hex commit SHA is preserved, never turned into a TOKEN_HASH.
    commit_sha = "a1b2c3d4e5f60718293a4b5c6d7e8f90"
    assert f"commit:\t{commit_sha}" in masked
    assert all(commit_sha not in value for value in mapping.values())

    # Negative: blank-line-separated digit groups never false-positive as a credit card.
    masked_digits, map_digits = masker.mask("1234\n\n5678\n\n9012\n\n3456")
    assert masked_digits == "1234\n\n5678\n\n9012\n\n3456"
    assert map_digits == {}


@pytest.mark.presidio
def test_pii_masker_cross_whitespace_markdown_consistency_and_forged_placeholder():
    """Plan 282 (Phase B): every occurrence of a name — tab-joined, CRLF-wrapped, backticked,
    starred, or bulleted — collapses to ONE canonical token (the forged literal <PERSON_0>
    pre-reserves index 0), markdown delimiters survive, and unmask() restores the clean
    single-spaced name."""
    masker = PIIMasker()
    text = (
        "Owner:\tElena\tVance\r\n"
        "Notes:\tVerify `Elena Vance`, `Elena\r\nVance`, and *Elena Vance* approval.\r\n"
        "Approvers:\r\n- Elena Vance\r\n- Marcus Chen\r\n"
        "Ref:\t<PERSON_0> id=elena_vance_id"
    )
    masked, mapping = masker.mask(text)
    assert masker._presidio_analyzer is not None

    elena_token = next(k for k, v in mapping.items() if v == "Elena Vance")
    marcus_token = next(k for k, v in mapping.items() if v == "Marcus Chen")
    assert elena_token.startswith("<PERSON_")
    assert marcus_token.startswith("<PERSON_")
    assert elena_token != marcus_token

    # Positive: all occurrences collapse to the single canonical token (no duplicate split).
    assert masked.count(elena_token) == text.count("Elena")
    assert masked.count(marcus_token) == 1
    for term in ("Elena", "Vance", "Marcus", "Chen"):
        assert term not in masked
    # Markdown delimiters and the bullet are preserved around the shared tokens.
    assert f"`{elena_token}`" in masked
    assert f"*{elena_token}*" in masked
    assert f"\r\n- {elena_token}" in masked
    assert f"\r\n- {marcus_token}" in masked

    # unmask() restores the clean single-spaced name for every occurrence.
    unmasked = masker.unmask(masked, mapping)
    assert unmasked.count("Elena Vance") == text.count("Elena")
    assert "Marcus Chen" in unmasked

    # Negative: the forged literal <PERSON_0> stays verbatim and is never a mapping key.
    assert "<PERSON_0>" in masked
    assert "<PERSON_0>" not in mapping
    assert elena_token != "<PERSON_0>"
    assert marcus_token != "<PERSON_0>"
    for label in ("Owner:", "Notes:", "Approvers:", "elena_vance_id"):
        assert label in masked
        assert all(label not in value for value in mapping.values())
