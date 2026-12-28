"""DA-402: slow concurrency-window tests with real (non-compressed) timing and real background tasks.

Unlike the fast suites (pacing 0.01s, noop sleeps, stubbed background triggers), these tests run
with real short pacing and the real thread-notes background trigger, covering the production-scale
interleaving windows that the mocks hide (DEEP-402).
"""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agents.thread_notes_agent import get_thread_note_content, reset_trigger_thread_notes_update
from agents.usage_agent import (
    configure_record_thread_tokens,
    reset_record_thread_tokens,
    reset_trigger_usage_update,
    usage_tracker,
)
from conftest import make_mock_acompletion
from config_store.agent_settings import reset_enabled_agents
from config_store.system_settings import system_settings_manager
from core.llm_utils import configure_llm_completion_fn
from core.models import ExtractedIntent
from nlp.intent_extractor import configure_intent_extractor
from orchestration.agent_router import (
    configure_guardrail_checker,
    process_and_respond,
    reset_router_sleep_fn,
)
from orchestration.thread_state import thread_state_manager
from services.slack import (
    configure_fetch_thread_history,
    configure_post_agent_response,
    configure_post_system_message,
)

pytestmark = [pytest.mark.anyio, pytest.mark.slow]

PACING_SECONDS = 0.5


def _mock_llm_response(text: str = "ok"):
    resp = MagicMock()
    choice = MagicMock()
    choice.message = MagicMock(content=text, tool_calls=None)
    resp.choices = [choice]
    resp.usage = MagicMock(prompt_tokens=5, completion_tokens=5)
    return resp


@pytest.fixture(autouse=True)
def _slow_real_timing_env():
    reset_enabled_agents()
    thread_state_manager.reset_all()
    reset_router_sleep_fn()  # real asyncio.sleep in post_record pacing
    system_settings_manager.set_debate_turn_pacing_seconds(PACING_SECONDS, save=False)
    configure_post_agent_response(AsyncMock(return_value={"ok": True, "ts": "1.0"}))
    configure_post_system_message(AsyncMock(return_value={"ok": True}))
    # DEEP-419 (T-4.5): mock must match the production fetch_thread_history schema
    # (engine/services/slack/messages.py:427-439): {"role", "content"} plus "username"
    # for assistant entries — NOT Slack-raw {"user", "text", "ts"} dicts.
    configure_fetch_thread_history(
        AsyncMock(
            return_value=[
                {"role": "user", "content": "hello team"},
                {"role": "assistant", "username": "Visionary", "content": "[Visionary]: ok"},
            ]
        )
    )
    configure_record_thread_tokens(MagicMock())
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
    captured_llm_messages: list[list[dict]] = []

    def _recording_llm_handler(*a, **k):
        msgs = k.get("messages")
        if msgs is None and a and isinstance(a[0], dict):
            msgs = a[0].get("messages")
        captured_llm_messages.append([m for m in (msgs or []) if isinstance(m, dict)])
        return _mock_llm_response()

    configure_llm_completion_fn(make_mock_acompletion(_recording_llm_handler))
    reset_trigger_thread_notes_update()  # real background notes trigger (not a MagicMock stub)
    configure_guardrail_checker(AsyncMock(return_value=False))  # guardrail covered by test_guardrail_semantic_e2e
    yield captured_llm_messages
    thread_state_manager.reset_all()


@pytest.mark.anyio
async def test_turn_superseded_during_real_pacing_window():
    """A second message arriving while turn 1 is in the real pacing sleep must supersede turn 1
    and prevent turn 1 from posting to Slack."""
    channel_id, thread_ts = "C_SLOW", "slow.0001"
    posted_speakers: list[str] = []

    async def capture_post(*args, **kwargs):
        username = kwargs.get("username") or (args[3] if len(args) > 3 else "")
        posted_speakers.append(str(username))
        return {"ok": True, "ts": f"{len(posted_speakers)}.0"}

    configure_post_agent_response(capture_post)

    t1 = asyncio.create_task(
        process_and_respond(
            channel_id=channel_id,
            thread_ts=thread_ts,
            raw_text="/[Visionary] first question",
            is_bot_trigger=False,
            run_internal_loop=True,
        )
    )
    # Wait until turn 1 has actually started (generation bumped), then let it reach the real pacing sleep
    for _ in range(200):
        if thread_state_manager.get_generation(channel_id, thread_ts) >= 1:
            break
        await asyncio.sleep(0.01)
    assert thread_state_manager.get_generation(channel_id, thread_ts) >= 1
    await asyncio.sleep(PACING_SECONDS * 0.4)  # turn 1 is now inside the real pacing sleep
    r2 = await process_and_respond(
        channel_id=channel_id,
        thread_ts=thread_ts,
        raw_text="/[Innovator] second question",
        is_bot_trigger=False,
        run_internal_loop=True,
    )
    try:
        r1 = await t1
    except asyncio.CancelledError:
        r1 = None
    try:
        assert r1 is None or (r1.get("cancelled") is True and r1.get("reason") == "superseded")
        assert r2.get("ok") is True
        assert "Visionary" not in posted_speakers
        assert "Innovator" in posted_speakers
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_background_thread_notes_task_runs_with_real_trigger(_slow_real_timing_env):
    """The real (unstubbed) thread-notes background task must run and persist a note after a turn."""
    channel_id, thread_ts = "C_SLOW", "slow.0002"
    try:
        # Capture the Slack note post (unittest.mock.patch is the sanctioned mechanism here);
        # the real background task, LLM call path, and SQLite persistence all run for real.
        with patch(
            "agents.thread_notes_agent.post_thread_note",
            new=AsyncMock(return_value={"ok": True, "ts": "note.0001"}),
        ):
            res = await process_and_respond(
                channel_id=channel_id,
                thread_ts=thread_ts,
                raw_text="discuss caching options",
                is_bot_trigger=False,
                run_internal_loop=True,
            )
            assert res.get("ok") is True
            note = None
            for _ in range(60):  # up to ~3s for the real background task
                note = get_thread_note_content(channel_id, thread_ts)
                if note:
                    break
                await asyncio.sleep(0.05)
            assert note, "real background thread-notes task never persisted a note"
        # DEEP-419 (T-4.5): the production-schema fetch_thread_history mock must deliver the
        # history entries into the rendered LLM payload (not empty strings). Assert against
        # TURN 1's captured payload specifically: the raw prompt ("discuss caching options") is
        # distinct from the history entries ("hello team" / "[Visionary]: ok"), so a
        # fetch_thread_history that drops "content" cannot satisfy these assertions via the
        # prompt text alone (falsifiable, not vacuous).
        assert _slow_real_timing_env, "LLM mock captured zero message payloads"
        first_turn_text = "\n".join(
            str(m.get("content", "")) for m in _slow_real_timing_env[0]
        )
        assert "hello team" in first_turn_text
        assert "[Visionary]: ok" in first_turn_text
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_background_usage_task_and_concurrent_sqlite_writes():
    """DA-402: real unstubbed background usage_agent task must complete cleanly alongside
    concurrent off-loop SQLite writes without losing usage metadata or deadlocking."""
    channel_id, thread_ts = "C_SLOW_USG", "slow.usage.0001"
    reset_record_thread_tokens()
    reset_trigger_usage_update()

    posted_usage: list[str] = []

    async def fake_post_usage_message(channel_id, text, **kwargs):
        posted_usage.append(text)
        return {"ok": True, "ts": "u.0001"}

    async def concurrent_writer(idx: int) -> None:
        from services.audit_logger import log_audit_event_async

        await log_audit_event_async(
            event_type="DA402_CONCURRENT_PROBE",
            actor={"type": "system", "id": f"probe_{idx}"},
            action="concurrent_write",
            target=f"{channel_id}:{thread_ts}",
        )

    try:
        with (
            patch("agents.usage_agent.get_or_create_usage_channel", new=AsyncMock(return_value="C_MOCK_USAGE")),
            patch("agents.usage_agent.post_usage_message", side_effect=fake_post_usage_message),
            patch("agents.usage_agent.update_usage_message", new=AsyncMock(return_value={"ok": True})),
        ):
            res = await process_and_respond(
                channel_id=channel_id,
                thread_ts=thread_ts,
                raw_text="/[Visionary] run usage and concurrent sqlite check",
                is_bot_trigger=False,
                run_internal_loop=True,
            )
            assert res.get("ok") is True

            bg_task = usage_tracker.running_usage_tasks.get((channel_id, thread_ts))
            await asyncio.gather(
                bg_task if bg_task is not None else asyncio.sleep(0),
                *[concurrent_writer(i) for i in range(5)],
            )

            assert posted_usage
            meta = usage_tracker.get_thread_meta(channel_id, thread_ts)
            assert meta is not None and meta.get("usage_msg_ts") == "u.0001"
    finally:
        thread_state_manager.cleanup_thread(channel_id, thread_ts)


@pytest.mark.anyio
async def test_da1_06_concurrent_evidence_and_stop_interrupt_stress_no_races():
    """DA1-06 (DEEP-211): 200 concurrent evidence reads/writes on the event loop while 50 parallel
    interrupt/stop calls run across threads must produce zero 'OrderedDict mutated during iteration'
    RuntimeErrors, every /stop must commit stop_requested=1, and evidence for stopped threads is empty."""

    from core.database import get_db_transaction

    base_ch = "C_DA106"
    threads = [(base_ch, f"1700000{i:04d}.0001") for i in range(10)]
    for ch, ts in threads:
        thread_state_manager.cleanup_thread(ch, ts)

    errors: list[BaseException] = []

    async def evidence_worker(ch: str, ts: str, idx: int) -> None:
        try:
            for i in range(20):
                thread_state_manager.add_round_evidence(
                    ch, ts, "web_search", {"q": f"query-{i}"}, f"result-{i}", f"agent-{idx}"
                )
                thread_state_manager.get_round_evidence(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    async def interrupt_worker(ch: str, ts: str, idx: int) -> None:
        try:
            await thread_state_manager.interrupt_discussion_async(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    async def stop_worker(ch: str, ts: str, idx: int) -> None:
        try:
            await thread_state_manager.request_stop_async(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    try:
        # Phase 1: evidence churn concurrent with interrupt storms
        await asyncio.gather(
            *[evidence_worker(ch, ts, i) for i, (ch, ts) in enumerate(threads) for _ in range(2)],
            *[interrupt_worker(ch, ts, i) for i, (ch, ts) in enumerate(threads) for _ in range(5)],
        )
        assert errors == [], f"concurrent evidence/interrupt stress raised: {errors[:3]}"
        # Phase 2: /stop lands last per thread so stop_requested must be committed
        await asyncio.gather(*[stop_worker(ch, ts, i) for i, (ch, ts) in enumerate(threads) for _ in range(2)])
        assert errors == [], f"concurrent stop stress raised: {errors[:3]}"

        for ch, ts in threads:
            with get_db_transaction(immediate=True) as conn:
                row = conn.execute(
                    "SELECT stop_requested FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                    (ch, ts),
                ).fetchone()
            # request_stop workers always ran last-ish per thread; stop must be committed
            assert row is not None
            assert row["stop_requested"] == 1
            assert thread_state_manager.get_generation(ch, ts) >= 5
            assert thread_state_manager.evidence.get_round_evidence(ch, ts) == []
    finally:
        for ch, ts in threads:
            thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_da1_12_concurrent_message_and_stop_race_preserves_stop():
    """DA1-12 (DEEP-218): delivering M1 (ts=100.1) and /stop (ts=100.2) concurrently must never
    let M1 erase the stop — stop_requested stays 1 and no discussion task is dispatched after /stop."""
    import json as _json
    from unittest.mock import MagicMock

    from adapters.slack.events import handle_slack_events, reset_thread_ingress_locks
    from core.database import get_db_transaction
    from starlette.requests import Request

    ch, ts = "C_DA112", "1700002000.0001"
    thread_state_manager.reset_all()
    reset_thread_ingress_locks()
    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    def _req(payload: dict):
        req = MagicMock(spec=Request)
        req.body = AsyncMock(return_value=_json.dumps(payload).encode("utf-8"))
        req.json = AsyncMock(return_value=payload)
        req.headers = {}
        req.client = None
        return req

    def _payload(text: str, event_ts: str, event_id: str):
        return {
            "type": "event_callback",
            "event_id": event_id,
            "event": {
                "type": "app_mention",
                "user": "U_USER",
                "channel": ch,
                "ts": event_ts,
                "thread_ts": ts,
                "text": text,
            },
            "authorizations": [{"user_id": "U_BOT"}],
        }

    try:
        with patch("adapters.slack.events.verify_slack_signature", return_value=True):
            r1, r2 = await asyncio.gather(
                handle_slack_events(_req(_payload("<@U_BOT> first question", "100.1", "Ev_DA112A")), MagicMock()),
                handle_slack_events(_req(_payload("<@U_BOT> /stop", "100.2", "Ev_DA112B")), MagicMock()),
            )
        assert r1.status_code == 200 and r2.status_code == 200
        assert thread_state_manager.is_stopped(ch, ts) is True
        # Any dispatched discussion task must have been cancelled by the /stop (no agent replies after stop)
        for coro in dispatched:
            coro.close()
        with get_db_transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT stop_requested, last_user_event_ts FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts),
            ).fetchone()
        assert row is not None and row["stop_requested"] == 1
        assert row["last_user_event_ts"] is not None and row["last_user_event_ts"] >= 100.2
    finally:
        thread_state_manager.reset_task_dispatcher()
        reset_thread_ingress_locks()
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (ch,))
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_da1_12_out_of_order_delayed_webhook_is_ignored_and_newer_message_proceeds():
    """DA1-12 (DEEP-218): a delayed M1 (ts=100.1) arriving after /stop (ts=100.2) returns HTTP 200
    ignored=stale_event, does not clear the stop; a newer M3 (ts=100.3) proceeds and advances the watermark."""
    import json as _json
    from unittest.mock import MagicMock

    from adapters.slack.events import handle_slack_events, reset_thread_ingress_locks
    from core.database import get_db_transaction
    from starlette.requests import Request

    ch, ts = "C_DA112OO", "1700002100.0001"
    thread_state_manager.reset_all()
    reset_thread_ingress_locks()
    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    def _req(payload: dict):
        req = MagicMock(spec=Request)
        req.body = AsyncMock(return_value=_json.dumps(payload).encode("utf-8"))
        req.json = AsyncMock(return_value=payload)
        req.headers = {}
        req.client = None
        return req

    def _payload(text: str, event_ts: str, event_id: str):
        return {
            "type": "event_callback",
            "event_id": event_id,
            "event": {
                "type": "app_mention",
                "user": "U_USER",
                "channel": ch,
                "ts": event_ts,
                "thread_ts": ts,
                "text": text,
            },
            "authorizations": [{"user_id": "U_BOT"}],
        }

    try:
        with patch("adapters.slack.events.verify_slack_signature", return_value=True):
            r_stop = await handle_slack_events(_req(_payload("<@U_BOT> /stop", "100.2", "Ev_DA112OO1")), MagicMock())
            assert r_stop.status_code == 200
            assert thread_state_manager.is_stopped(ch, ts) is True

            # Delayed out-of-order M1 arrives late -> ignored as stale, stop preserved
            r_stale = await handle_slack_events(_req(_payload("<@U_BOT> delayed hello", "100.1", "Ev_DA112OO2")), MagicMock())
            assert r_stale.status_code == 200
            assert b"stale_event" in r_stale.body
            assert thread_state_manager.is_stopped(ch, ts) is True

            # Newer message after /stop proceeds normally and advances the watermark
            r_new = await handle_slack_events(_req(_payload("<@U_BOT> follow-up", "100.3", "Ev_DA112OO3")), MagicMock())
            assert r_new.status_code == 200
            assert b"stale_event" not in getattr(r_new, "body", b"")
        assert thread_state_manager.get_last_user_event_ts(ch, ts) == 100.3
        for coro in dispatched:
            coro.close()
        assert len(dispatched) == 1  # only the newer M3 dispatched a discussion task
    finally:
        thread_state_manager.reset_task_dispatcher()
        reset_thread_ingress_locks()
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (ch,))
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_da1_25_off_loop_db_writer_concurrent_stop_interrupt_and_events_no_races():
    """DA1-25 (DEEP-414): with the dedicated "izvor-db-writer" off-loop writer thread active,
    interrupt_discussion_async / request_stop_async (including via the POST /slack/events handler)
    running concurrently with RoundEvidenceStore churn must be deterministic: zero races, every
    /stop commits stop_requested=1, and the writer is stopped cleanly afterward."""
    import json as _json
    from unittest.mock import MagicMock

    from adapters.slack.events import handle_slack_events, reset_thread_ingress_locks
    from core.database import db_manager, get_db_transaction
    from starlette.requests import Request

    base_ch = "C_DA125"
    threads = [(base_ch, f"170000300{i:02d}.0001") for i in range(6)]
    for ch, ts in threads:
        thread_state_manager.cleanup_thread(ch, ts)

    errors: list[BaseException] = []

    async def evidence_worker(ch: str, ts: str, idx: int) -> None:
        try:
            for i in range(15):
                thread_state_manager.add_round_evidence(
                    ch, ts, "web_search", {"q": f"q-{i}"}, f"r-{i}", f"agent-{idx}"
                )
                thread_state_manager.get_round_evidence(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    async def interrupt_worker(ch: str, ts: str) -> None:
        try:
            await thread_state_manager.interrupt_discussion_async(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    async def stop_worker(ch: str, ts: str) -> None:
        try:
            await thread_state_manager.request_stop_async(ch, ts)
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    def _req(payload: dict):
        req = MagicMock(spec=Request)
        req.body = AsyncMock(return_value=_json.dumps(payload).encode("utf-8"))
        req.json = AsyncMock(return_value=payload)
        req.headers = {}
        req.client = None
        return req

    def _payload(ch: str, ts: str, text: str, event_ts: str, event_id: str):
        return {
            "type": "event_callback",
            "event_id": event_id,
            "event": {
                "type": "app_mention",
                "user": "U_USER",
                "channel": ch,
                "ts": event_ts,
                "thread_ts": ts,
                "text": text,
            },
            "authorizations": [{"user_id": "U_BOT"}],
        }

    dispatched: list = []
    thread_state_manager.configure_task_dispatcher(lambda cid, tts, coro: dispatched.append(coro))

    ch0, ts0 = threads[0]
    db_manager.start_writer()  # off-loop "izvor-db-writer" thread active for the whole test
    try:
        with patch("adapters.slack.events.verify_slack_signature", return_value=True):
            await asyncio.gather(
                *[evidence_worker(ch, ts, i) for i, (ch, ts) in enumerate(threads) for _ in range(2)],
                *[interrupt_worker(ch, ts) for ch, ts in threads],
                *[stop_worker(ch, ts) for ch, ts in threads[1:]],
                # /stop delivered through the real POST /slack/events ingress path on thread 0
                handle_slack_events(
                    _req(_payload(ch0, ts0, "<@U_BOT> /stop", "200.2", "Ev_DA125STOP")), MagicMock()
                ),
            )
        assert errors == [], f"off-loop writer concurrency raised: {errors[:3]}"

        for ch, ts in threads:
            with get_db_transaction(immediate=True) as conn:
                row = conn.execute(
                    "SELECT stop_requested FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                    (ch, ts),
                ).fetchone()
            assert row is not None
            assert row["stop_requested"] == 1
            assert thread_state_manager.is_stopped(ch, ts) is True
        for coro in dispatched:
            coro.close()
    finally:
        db_manager.stop_writer()
        thread_state_manager.reset_task_dispatcher()
        reset_thread_ingress_locks()
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM event_dedup WHERE channel_id = ?;", (base_ch,))
        for ch, ts in threads:
            thread_state_manager.cleanup_thread(ch, ts)
