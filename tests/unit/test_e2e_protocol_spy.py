"""Unit tests for dual-mode MockSlackAsyncClient spy and multi-thread E2E verdict cards."""

from unittest.mock import AsyncMock

import pytest

from tests.e2e.protocol_client import MockSlackResponse, SlackProtocolClient
from tests.e2e.scenarios import _assert_max_words_compliance, _panel_footer_checks


@pytest.mark.anyio
async def test_dual_mode_spy_chat_update_and_no_double_post():
    """In live_mode=True, chat_update updates posted_messages and mock_post_agent_response does not double-record."""
    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(return_value=MockSlackResponse({"ok": True, "ts": "1700.001"}))
    raw_double.chat_update = AsyncMock(return_value=MockSlackResponse({"ok": True, "ts": "1700.001"}))
    raw_double.conversations_replies = AsyncMock(
        return_value=MockSlackResponse({"ok": True, "messages": [], "has_more": False})
    )

    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    import services.slack as _sc

    _sc.configure_post_agent_response(client.mock_post_agent_response)
    _sc.configure_slack_async_client(client.slack_client_double)
    _sc.configure_token("xoxb-fake-live-test-token")
    try:
        posted = await _sc.post_agent_response(
            channel_id="C_LIVE",
            thread_ts="1700.000",
            text="_⏳ *SecurityArchitect* is executing action._",
            username="SecurityArchitect",
        )
        assert posted["ts"] == "1700.001"
        assert len(client.bus.posted_messages) == 1

        await _sc.update_slack_message(
            channel_id="C_LIVE",
            ts="1700.001",
            text="Target throughput is 5000 rps.\n\nSkills used: [document_reader]",
        )
        assert len(client.bus.updated_messages) == 1
        assert "5000 rps" in client.bus.posted_messages[0]["text"]

        replies = await client.slack_client_double.conversations_replies(channel="C_LIVE", ts="1700.000")
        assert replies["ok"] is True
        raw_double.conversations_replies.assert_awaited_once()
    finally:
        _sc.reset_token()
        _sc.reset_post_agent_response()
        _sc.reset_slack_async_client()
        await client.aclose()


@pytest.mark.anyio
async def test_synthetic_user_ids_bypass_live_slack_dm_api():
    """Synthetic E2E user IDs simulate DM/upload/ephemeral on the bus instead of calling Slack with fake IDs."""
    raw_double = AsyncMock()
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    dm = await client.slack_client_double.conversations_open(users="U_TESTER_22")
    assert dm["ok"] is True
    assert dm["channel"]["id"].startswith("D_TEST_DM")
    raw_double.conversations_open.assert_not_called()

    up = await client.slack_client_double.files_upload_v2(
        channel=dm["channel"]["id"], content="notes", filename="scribe_notes.txt"
    )
    assert up["ok"] is True
    assert len(client.bus.uploaded_files) == 1
    raw_double.files_upload_v2.assert_not_called()

    eph = await client.slack_client_double.chat_postEphemeral(
        channel="C_LIVE", user="U_TESTER_22", text="sent to direct message"
    )
    assert eph["ok"] is True
    assert len(client.bus.ephemeral_messages) == 1
    raw_double.chat_postEphemeral.assert_not_called()
    await client.aclose()


@pytest.mark.anyio
async def test_finish_live_scenario_updates_root_first_row_and_posts_verdict_to_all_opened_threads():
    """Root messages must be updated with first-row PASS/FAIL and receive verdict replies on every opened thread."""
    ts_seq = iter(["1700.100", "1700.200", "1700.300"])
    posted_threads: list[str] = []
    updated_roots: list[tuple[str, str]] = []

    async def _fake_post(**kwargs):
        if kwargs.get("thread_ts"):
            posted_threads.append(str(kwargs["thread_ts"]))
            return MockSlackResponse({"ok": True, "ts": f"{kwargs['thread_ts']}_reply"})
        return MockSlackResponse({"ok": True, "ts": next(ts_seq)})

    async def _fake_update(**kwargs):
        updated_roots.append((str(kwargs["ts"]), str(kwargs["text"])))
        return MockSlackResponse({"ok": True, "ts": kwargs["ts"]})

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_fake_post)
    raw_double.chat_update = AsyncMock(side_effect=_fake_update)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    client.set_active_scenario("RUN-[TC-26]", "Multi Thread")
    await client.start_live_scenario("Part A")
    client.current_thread_ts = None
    await client.start_live_scenario("Part B")
    client.current_thread_ts = None
    await client.start_live_scenario("Part C")

    class _DummyRes:
        passed = True
        duration_seconds = 1.25
        details = "All parts ok"

    await client.finish_live_scenario(_DummyRes())
    assert posted_threads == ["1700.100", "1700.200", "1700.300"]
    assert [ts for ts, _ in updated_roots] == ["1700.100", "1700.200", "1700.300"]
    for (_, updated_text), part in zip(updated_roots, ("Part A", "Part B", "Part C")):
        lines = updated_text.splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("🧪 *RUN-[TC-26]: Multi Thread*")
        assert "PASS" in lines[0]
        assert "(1.25s)" in lines[0]
        assert part in lines[1]
    await client.aclose()


@pytest.mark.anyio
async def test_finish_live_scenario_marks_fail_on_root_first_row():
    """Failing scenarios must update the initial root message's first row with FAIL."""
    updated_roots: list[str] = []

    async def _fake_post(**kwargs):
        if kwargs.get("thread_ts"):
            return MockSlackResponse({"ok": True, "ts": "1800.100_reply"})
        return MockSlackResponse({"ok": True, "ts": "1800.100"})

    async def _fake_update(**kwargs):
        updated_roots.append(str(kwargs["text"]))
        return MockSlackResponse({"ok": True, "ts": kwargs["ts"]})

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_fake_post)
    raw_double.chat_update = AsyncMock(side_effect=_fake_update)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    client.set_active_scenario("RUN-[TC-09]", "Agent Exclusion")
    await client.start_live_scenario("/exclude /[Innovator] test")

    class _FailRes:
        passed = False
        duration_seconds = 2.50
        details = "Innovator spoke unexpectedly"

    await client.finish_live_scenario(_FailRes())
    assert len(updated_roots) == 1
    first_row, body_row = updated_roots[0].splitlines()
    assert first_row == "🧪 *RUN-[TC-09]: Agent Exclusion* — ❌ *FAIL* (2.50s)"
    assert "/exclude /[Innovator] test" in body_row
    await client.aclose()


@pytest.mark.anyio
async def test_post_live_run_summary_creates_separate_thread_and_records_bus():
    """Final run summary must post a separate root message + chunked thread replies with tested capabilities."""
    posted_calls: list[dict] = []
    call_counter = 0

    async def _fake_post(**kwargs):
        nonlocal call_counter
        call_counter += 1
        posted_calls.append(dict(kwargs))
        return MockSlackResponse({"ok": True, "ts": f"1900.{call_counter:03d}"})

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_fake_post)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    from tests.e2e.scenarios import ALL_SCENARIOS, ScenarioResult

    results = [
        ScenarioResult(
            id=sc.id,
            name=sc.name,
            passed=(idx != 1),
            details="Mismatch" if idx == 1 else "ok",
            duration_seconds=0.5,
            capability=sc.capability,
        )
        for idx, sc in enumerate(ALL_SCENARIOS)
    ]

    summary_ts = await client.post_live_run_summary(
        run_prefix="TEST_RUN_99",
        mode_desc="LIVE SLACK",
        llm_mode="LIVE ALL LLM",
        results=results,
        total_duration=19.0,
    )

    total = len(ALL_SCENARIOS)
    assert summary_ts == "1900.001"
    assert len(posted_calls) >= 3  # 1 root summary + multiple chunked thread replies for all scenarios
    assert "thread_ts" not in posted_calls[0]
    assert "TEST_RUN_99: E2E Test Suite Summary" in posted_calls[0]["text"]
    assert f"{total - 1}/{total} PASSED" in posted_calls[0]["text"]
    assert "1 FAILED" in posted_calls[0]["text"]

    combined_thread_text = "\n".join(c["text"] for c in posted_calls[1:])
    assert all(c.get("thread_ts") == "1900.001" for c in posted_calls[1:])
    for sc in ALL_SCENARIOS:
        assert sc.capability, f"{sc.id} missing capability description"
        assert sc.id in combined_thread_text
        assert sc.capability in combined_thread_text

    assert len(client.bus.run_summaries) == 1
    assert client.bus.run_summaries[0]["thread_ts"] == "1900.001"
    await client.aclose()


@pytest.mark.anyio
async def test_post_live_run_summary_offline_records_on_bus_without_slack_calls():
    """In offline mode, post_live_run_summary records summary and capabilities on bus without calling Slack."""
    raw_double = AsyncMock()
    client = SlackProtocolClient(live_mode=False, raw_slack_client=raw_double)

    from tests.e2e.scenarios import ScenarioResult

    summary_ts = await client.post_live_run_summary(
        run_prefix="TEST_RUN_OFFLINE",
        mode_desc="OFFLINE SIMULATION",
        llm_mode="MOCK ONLY",
        results=[
            ScenarioResult(
                id="TC-01",
                name="Direct Single Persona Invocation",
                passed=True,
                details="ok",
                duration_seconds=0.1,
                capability="Direct /[Persona] routing",
            )
        ],
        total_duration=0.1,
    )
    assert summary_ts is None
    raw_double.chat_postMessage.assert_not_called()
    assert len(client.bus.run_summaries) == 1
    assert "Direct /[Persona] routing" in client.bus.run_summaries[0]["thread_replies"][0]
    await client.aclose()


@pytest.mark.anyio
async def test_offline_mock_post_agent_response_runs_outbound_dlp_preparation():
    """TKT-1417: Offline mock_post_agent_response executes real _prepare_outbound_payload() DLP filtering."""
    client = SlackProtocolClient(live_mode=False)
    try:
        clean_res = await client.mock_post_agent_response(
            channel_id="C_DLP_E2E",
            thread_ts="1700.111",
            text="Architecture review looks <!here> clean.",
            username="Architect",
        )
        assert clean_res["dlp_blocked"] is False
        assert "<!here>" not in clean_res["delivered_text"]

        fake_openai_key = "-".join(["sk", "proj", "1234567890abcdefghijklmnopqrstuvwxyzABCD"])
        fake_openai_prefix = "-".join(["sk", "proj", "1234567890"])
        blocked_res = await client.mock_post_agent_response(
            channel_id="C_DLP_E2E",
            thread_ts="1700.111",
            text=f"Leaked token {fake_openai_key} inside message",
            username="Architect",
        )
        assert blocked_res["dlp_blocked"] is True
        assert blocked_res["dlp_rule"] is not None
        assert fake_openai_prefix not in blocked_res["delivered_text"]
        assert client.bus.posted_messages[-1]["text"] == blocked_res["delivered_text"]
    finally:
        await client.aclose()


@pytest.mark.anyio
async def test_live_mode_uses_test_runner_username_and_real_slack_timestamps_for_user_prompts():
    """Plan 253: live cards use username='Test Runner' and send_mention records real root/follow-up
    Slack timestamps so _collect_case_transcript orders Tester (user) as Turn 1."""
    from tests.evals.suites.debate_eval import _collect_case_transcript

    posted_usernames: list[str] = []

    async def _fake_post(**kwargs):
        if kwargs.get("username"):
            posted_usernames.append(str(kwargs["username"]))
        if kwargs.get("thread_ts"):
            return MockSlackResponse({"ok": True, "ts": "1700000105.0001"})
        return MockSlackResponse({"ok": True, "ts": "1700000100.0001"})

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_fake_post)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    client.set_active_scenario("RUN-[TC-01]", "Direct Invocation")
    client.send_event = AsyncMock(return_value={"ok": True})  # avoid dispatching real background LLM tasks
    await client.send_mention("Hello bot", channel_id="C_LIVE", wait_for_task=False)
    await client.send_mention("Follow-up question", channel_id="C_LIVE", wait_for_task=False)

    # Live runner cards must use the unified "Test Runner" username; follow-up prompts use "Tester"
    assert posted_usernames
    assert "Test Runner" in posted_usernames
    assert "Tester" in posted_usernames
    assert "E2E Test Runner" not in posted_usernames

    # The bus user records must carry real Slack timestamps (root + follow-up reply ts)
    user_records = [m for m in client.bus.posted_messages if m.get("role") == "user"]
    assert len(user_records) == 2
    assert user_records[0]["ts"] == "1700000100.0001"
    assert user_records[1]["ts"] == "1700000105.0001"

    # Agent reply posted after the root must sort after the user prompt
    client.bus.posted_messages.append({
        "channel_id": "C_LIVE",
        "thread_ts": "1700000100.0001",
        "ts": "1700000102.0001",
        "username": "Visionary",
        "text": "Agent reply text.",
    })
    transcript = _collect_case_transcript(client.bus, "C_LIVE", "1700000100.0001")
    assert transcript[0].role == "user"
    assert transcript[0].speaker == "Tester"
    assert transcript[0].turn == 1
    await client.aclose()


@pytest.mark.anyio
async def test_da1_20_concurrent_scatter_gather_live_spy_routes_without_cross_talk():
    """DA1-20 (DEEP-409): 3 concurrent agent posts + 1 system post through ContextVar bypasses
    land in the correct bus collections with delivered_text and zero cross-routing."""
    import asyncio

    import services.slack as _sc

    async def _slow_post(**kwargs):
        await asyncio.sleep(0.05)
        return MockSlackResponse({"ok": True, "ts": f"1700.{kwargs.get('text', '')[-1]}00"})

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_slow_post)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    _sc.configure_post_agent_response(client.mock_post_agent_response)
    _sc.configure_post_system_message(client.mock_post_system_message)
    _sc.configure_slack_async_client(client.slack_client_double)
    _sc.configure_token("xoxb-fake-live-test-token")
    try:
        await asyncio.gather(
            _sc.post_agent_response(channel_id="C_LIVE", thread_ts="1700.000", text="agent one", username="A1"),
            _sc.post_agent_response(channel_id="C_LIVE", thread_ts="1700.000", text="agent two", username="A2"),
            _sc.post_agent_response(channel_id="C_LIVE", thread_ts="1700.000", text="agent three", username="A3"),
            _sc.post_system_message(channel_id="C_LIVE", thread_ts="1700.000", text="system notice"),
        )
        agent_entries = [m for m in client.bus.posted_messages if m.get("username") in ("A1", "A2", "A3")]
        assert len(agent_entries) == 3
        assert all("delivered_text" in m for m in agent_entries)
        assert {m["username"] for m in agent_entries} == {"A1", "A2", "A3"}
        system_entries = [m for m in client.bus.system_messages if m.get("text") == "system notice"]
        assert len(system_entries) == 1
        assert "delivered_text" in system_entries[0]
        # The system post must NOT also land in posted_messages
        assert all(m.get("text") != "system notice" for m in client.bus.posted_messages)
    finally:
        _sc.reset_token()
        _sc.reset_post_agent_response()
        _sc.reset_post_system_message()
        _sc.reset_slack_async_client()
        await client.aclose()


@pytest.mark.anyio
async def test_da1_20_live_slack_api_error_propagates_instead_of_fake_ok():
    """DA1-20 (DEEP-409): in live mode, SlackApiError from the raw client propagates out of
    mock_post_agent_response and mock_post_system_message — never a fake {"ok": True}."""
    from slack_sdk.errors import SlackApiError

    async def _raising_post(**kwargs):
        raise SlackApiError(
            "Slack API error: invalid_blocks",
            response={"ok": False, "error": "invalid_blocks"},
        )

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(side_effect=_raising_post)
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )
    _sc = __import__("services.slack", fromlist=["configure_post_agent_response"])
    _sc.configure_post_agent_response(client.mock_post_agent_response)
    _sc.configure_post_system_message(client.mock_post_system_message)
    _sc.configure_slack_async_client(client.slack_client_double)
    _sc.configure_token("xoxb-fake-live-test-token")
    try:
        with pytest.raises(SlackApiError, match="invalid_blocks"):
            await client.mock_post_agent_response(
                channel_id="C_LIVE", thread_ts="1700.000", text="boom", username="A1"
            )
        with pytest.raises(SlackApiError, match="invalid_blocks"):
            await client.mock_post_system_message(
                channel_id="C_LIVE", thread_ts="1700.000", text="boom system"
            )
        # Nothing fake was recorded on the bus
        assert client.bus.posted_messages == []
        assert client.bus.system_messages == []
    finally:
        _sc.reset_token()
        _sc.reset_post_agent_response()
        _sc.reset_post_system_message()
        _sc.reset_slack_async_client()
        await client.aclose()


@pytest.mark.anyio
async def test_da1_25_mock_fetch_thread_history_matches_production_shape():
    """DA1-25 (DEEP-414): mock_fetch_thread_history output keys and prefix filtering match the
    real fetch_thread_history in engine/services/slack/messages.py exactly."""
    client = SlackProtocolClient(live_mode=False)
    try:
        client.bus.posted_messages.extend([
            {"channel_id": "C1", "thread_ts": "T1", "ts": "1.0", "text": "🛠️ tool output card", "username": "Panel System"},
            {"channel_id": "C1", "thread_ts": "T1", "ts": "2.0", "text": "⚠️ warning notice", "username": "Bot"},
            {"channel_id": "C1", "thread_ts": "T1", "ts": "3.0", "text": "real answer", "username": "Visionary"},
            {"channel_id": "C1", "thread_ts": "T1", "ts": "4.0", "text": "user question", "role": "user", "username": "Tester"},
        ])
        history = await client.mock_fetch_thread_history("C1", "T1")
        texts = [h["content"] for h in history]
        assert not any("🛠️" in t for t in texts)
        assert not any("⚠️" in t for t in texts)
        assistant = [h for h in history if h["role"] == "assistant"]
        assert len(assistant) == 1
        assert set(assistant[0].keys()) == {"role", "username", "content"}
        assert assistant[0]["username"] == "Visionary"
        assert assistant[0]["content"] == "[Visionary]: real answer"
        user = [h for h in history if h["role"] == "user"]
        assert len(user) == 1
        assert set(user[0].keys()) == {"role", "content"}
        assert user[0]["content"] == "user question"
    finally:
        await client.aclose()


@pytest.mark.anyio
async def test_synthetic_dm_channel_ids_do_not_forward_to_live_slack():
    """Plan 269/270: in live_mode=True with all _sc overrides wired, synthetic DM channel IDs
    (D_TEST_DM_*) must NOT call the raw Slack client (negative), while a real channel ID
    (C_LIVE) DOES forward to the raw client (positive contrast)."""
    import services.slack as _sc

    raw_double = AsyncMock()
    raw_double.chat_postMessage = AsyncMock(return_value=MockSlackResponse({"ok": True, "ts": "1700.001"}))
    raw_double.chat_update = AsyncMock(return_value=MockSlackResponse({"ok": True, "ts": "1700.001"}))
    client = SlackProtocolClient(
        live_mode=True,
        live_channel_id="C_LIVE",
        raw_slack_client=raw_double,
        bot_token="xoxb-fake-live-test-token",
    )

    _sc.configure_post_agent_response(client.mock_post_agent_response)
    _sc.configure_post_system_message(client.mock_post_system_message)
    _sc.configure_slack_async_client(client.slack_client_double)
    _sc.configure_token("xoxb-fake-live-test-token")
    try:
        synthetic_dm = "D_TEST_DM_U_ADMIN_TESTER"

        # --- Negative checks: synthetic DM must NOT hit raw Slack ---
        res = await client.mock_post_agent_response(
            channel_id=synthetic_dm, thread_ts="1700.000", text="admin alert", username="Security Audit Guard"
        )
        assert res["ok"] is True
        assert len(client.bus.posted_messages) == 1
        raw_double.chat_postMessage.assert_not_called()

        await client.mock_update_slack_message(channel_id=synthetic_dm, ts="1700.001", text="updated")
        assert len(client.bus.updated_messages) == 1
        raw_double.chat_update.assert_not_called()

        await client.mock_post_system_message(
            channel_id=synthetic_dm, thread_ts="1700.000", text="system notice"
        )
        assert len(client.bus.system_messages) == 1
        assert raw_double.chat_postMessage.call_count == 0
        assert raw_double.chat_update.call_count == 0

        # --- Positive checks: real channel C_LIVE DOES forward to raw Slack ---
        await client.mock_post_agent_response(
            channel_id="C_LIVE", thread_ts="1700.000", text="live agent post", username="Visionary"
        )
        await client.mock_update_slack_message(channel_id="C_LIVE", ts="1700.001", text="live update")
        await client.mock_post_system_message(
            channel_id="C_LIVE", thread_ts="1700.000", text="live system notice"
        )
        assert raw_double.chat_postMessage.call_count == 2
        assert raw_double.chat_update.call_count == 1
    finally:
        _sc.reset_token()
        _sc.reset_post_agent_response()
        _sc.reset_post_system_message()
        _sc.reset_slack_async_client()
        await client.aclose()


def test_assert_max_words_compliance_strips_footers_and_nominations():
    """Plan 278: footers (Skills used / _Using source / fallback / token card) and trailing
    nomination tags must be stripped before counting prose words; empty msgs -> (False, [])."""
    ten_words = "one two three four five six seven eight nine ten"

    # Positive: full footer stack after a 10-word body + trailing nomination tag
    full_footer = (
        f"{ten_words}\n\n/[ROIStrategist]\n\nSkills used: [document_reader]"
        "\n\n_Using source extracted by Innovator._"
        "\n\n⚠️ _Fallback model used: `m2` (missing API key for `m1`)_"
        "\n\n{m2 : 100/20}"
    )
    ok, counts = _assert_max_words_compliance([{"text": full_footer}], 10)
    assert ok is True
    assert counts == [10]

    # Positive: trailing nomination tag with "next"
    ok, counts = _assert_max_words_compliance(
        [{"text": f"{ten_words}\n\n/[ROIStrategist] next"}], 10
    )
    assert ok is True
    assert counts == [10]

    # Negative: 11 prose words exceeds limit 10 even with a nomination tag
    eleven_words = "one two three four five six seven eight nine ten eleven"
    ok, counts = _assert_max_words_compliance(
        [{"text": f"{eleven_words}\n\n/[ROIStrategist]"}], 10
    )
    assert ok is False
    assert counts == [11]

    # Negative: empty message list
    ok, counts = _assert_max_words_compliance([], 10)
    assert ok is False
    assert counts == []


def test_panel_footer_checks_strict_skills_used_footer():
    """Plan 278: only the `Skills used:` footer line counts as skill use; a prose mention
    does not; a missing authorized speaker fails; unauthorized leak fails."""
    # Positive: authorized has Skills used footer, unauthorized mentions skill only in prose
    ok_auth, ok_unauth = _panel_footer_checks(
        [
            {"username": "Innovator", "text": "Body.\n\nSkills used: [document_reader]\n\n{m : 1/1}"},
            {"username": "Visionary", "text": "I lack document_reader so I cannot read files."},
        ],
        authorized={"Innovator"},
        unauthorized={"Visionary"},
    )
    assert ok_auth is True
    assert ok_unauth is True

    # Negative: authorized speaker missing from panel_msgs entirely
    ok_auth, ok_unauth = _panel_footer_checks(
        [{"username": "Visionary", "text": "no footer"}],
        authorized={"Innovator"},
        unauthorized={"Visionary"},
    )
    assert ok_auth is False
    assert ok_unauth is True

    # Negative: authorized mentions document_reader only in prose, no Skills used line
    ok_auth, ok_unauth = _panel_footer_checks(
        [
            {"username": "Innovator", "text": "I used document_reader to read the file."},
            {"username": "Visionary", "text": "no footer"},
        ],
        authorized={"Innovator"},
        unauthorized={"Visionary"},
    )
    assert ok_auth is False
    assert ok_unauth is True

    # Negative: unauthorized speaker leaked the skill into their Skills used footer
    ok_auth, ok_unauth = _panel_footer_checks(
        [
            {"username": "Innovator", "text": "Body.\n\nSkills used: [document_reader]"},
            {"username": "Visionary", "text": "Body.\n\nSkills used: [document_reader]"},
        ],
        authorized={"Innovator"},
        unauthorized={"Visionary"},
    )
    assert ok_auth is True
    assert ok_unauth is False


# ==============================================================================
# Plan 302 — T-3: Cancelled status placeholder filtering in get_messages_for_thread
# ==============================================================================


def _make_bus_with_messages(texts: list[str]):
    """Builds an OutboundEventBus pre-populated with posted messages for filter testing."""
    from tests.e2e.protocol_client import OutboundEventBus

    bus = OutboundEventBus()
    for i, text in enumerate(texts):
        bus.posted_messages.append(
            {
                "ok": True,
                "ts": f"1700.00{i}",
                "channel_id": "C_FILT",
                "thread_ts": "1700.000",
                "text": text,
                "username": "Visionary",
            }
        )
    return bus


def test_plan302_get_messages_for_thread_excludes_cancelled_placeholders():
    """Cancelled/stopped placeholders are excluded; in-flight placeholders remain visible."""
    bus = _make_bus_with_messages(
        [
            "_⏳ *Visionary* is analyzing data..._",  # in-flight — KEPT for test timing
            "_⏹️ Stopped._",  # cancelled — filtered
            "_:black_square_for_stop: Stopped._",  # cancelled — filtered
            "_:stop_button: Stopped._",  # cancelled — filtered
            "_🔍 Searching online resources..._",  # in-flight — KEPT
            "Final answer: use event sourcing.",
        ]
    )
    msgs = bus.get_messages_for_thread("C_FILT", "1700.000")
    texts = [m["text"] for m in msgs]
    assert texts == [
        "_⏳ *Visionary* is analyzing data..._",
        "_🔍 Searching online resources..._",
        "Final answer: use event sourcing.",
    ]


def test_plan302_get_messages_for_thread_retains_hitl_waiting_message():
    """HITL waiting-for-approval messages are preserved (not cancelled placeholders)."""
    bus = _make_bus_with_messages(
        [
            "_⏳ Waiting for human approval on `write_document`..._",
            "_⏹️ Stopped._",
        ]
    )
    msgs = bus.get_messages_for_thread("C_FILT", "1700.000")
    texts = [m["text"] for m in msgs]
    assert texts == ["_⏳ Waiting for human approval on `write_document`..._"]


def test_plan302_chat_update_to_finalized_text_makes_placeholder_visible():
    """Updating a placeholder in place via chat_update to finalized text causes it to appear."""
    bus = _make_bus_with_messages(["_⏹️ Stopped._"])
    # Simulate chat_update mutating the placeholder in place
    bus.posted_messages[0]["text"] = "Finalized response text."
    msgs = bus.get_messages_for_thread("C_FILT", "1700.000")
    assert len(msgs) == 1
    assert msgs[0]["text"] == "Finalized response text."


def test_plan302_get_messages_for_thread_include_ephemeral_returns_raw_entries():
    """include_ephemeral=True still returns raw placeholder entries."""
    bus = _make_bus_with_messages(
        [
            "_⏳ *Visionary* is analyzing data..._",
            "_⏹️ Stopped._",
            "Final answer.",
        ]
    )
    msgs = bus.get_messages_for_thread("C_FILT", "1700.000", include_ephemeral=True)
    assert len(msgs) == 3
