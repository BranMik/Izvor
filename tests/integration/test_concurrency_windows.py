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
    configure_fetch_thread_history(
        AsyncMock(
            return_value=[
                {"role": "user", "user": "U_HUMAN", "text": "hello team", "ts": "slow.0001"},
                {"role": "assistant", "user": "agent-10001", "text": "ok", "ts": "slow.0002"},
            ]
        )
    )
    configure_record_thread_tokens(MagicMock())
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
    configure_llm_completion_fn(make_mock_acompletion(lambda *a, **k: _mock_llm_response()))
    reset_trigger_thread_notes_update()  # real background notes trigger (not a MagicMock stub)
    configure_guardrail_checker(AsyncMock(return_value=False))  # guardrail covered by test_guardrail_semantic_e2e
    yield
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
async def test_background_thread_notes_task_runs_with_real_trigger():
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
                raw_text="hello team",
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
