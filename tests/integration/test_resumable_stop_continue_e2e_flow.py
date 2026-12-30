"""DEEP-417 (T-4.3): real-pipeline /stop -> /continue integration tests.

Unlike tests/unit/test_resumable_stop_and_continue.py (isolated stages), every test here
drives the REAL TurnPipeline.run for the /continue turn plus the REAL DiscussionLoop.run
(initial_turn_res=...) with process_and_respond as the turn executor — covering DEEP-222
(final-speaker resume), DEEP-224 (scatter-gather Gather-phase resume across 2 rounds),
DEEP-228 (mid-Stage-1 download /stop), and DEEP-227 (intervening workflow/rounds directives).
"""

from __future__ import annotations

import asyncio
import re
from unittest.mock import AsyncMock, MagicMock

import pytest

from conftest import async_noop_sleep, make_mock_acompletion
from core.config import set_admin_slack_user_ids_override, set_internal_revisor_enabled_override
from core.database import get_connection
from core.llm_utils import configure_llm_completion_fn
from core.models import ExtractedIntent
from config_store.agent_settings import (
    get_orchestration_mode,
    get_sandwich_config,
    get_workflow_snapshot,
    reset_enabled_agents,
    set_orchestration_mode,
    set_sandwich_config,
)
from nlp.intent_extractor import configure_intent_extractor, reset_intent_extractor
from orchestration.agent_router import configure_guardrail_checker, process_and_respond
from orchestration.discussion_loop import DiscussionLoop
from orchestration.thread_state import thread_state_manager
from orchestration.turn_pipeline import TurnContext, TurnPipeline
from services.slack import (
    configure_fetch_thread_history,
    configure_post_agent_response,
    configure_post_system_message,
)

BOT_MENTION = "<@U0BR4EH6XMY>"


@pytest.fixture(autouse=True)
def _isolate_flow_state():
    from agents import (
        configure_trigger_thread_notes_update,
        configure_trigger_usage_update,
        reset_trigger_thread_notes_update,
        reset_trigger_usage_update,
    )
    from agents.usage_agent import configure_record_thread_tokens, reset_record_thread_tokens

    reset_enabled_agents()
    thread_state_manager.reset_all()
    configure_trigger_thread_notes_update(lambda *a, **_kw: None)
    configure_trigger_usage_update(lambda *a, **_kw: None)
    configure_record_thread_tokens(MagicMock())
    configure_guardrail_checker(AsyncMock(return_value=False))
    set_internal_revisor_enabled_override(False)
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent()))
    yield
    reset_intent_extractor()
    reset_trigger_thread_notes_update()
    reset_trigger_usage_update()
    reset_record_thread_tokens()
    set_internal_revisor_enabled_override(None)
    set_admin_slack_user_ids_override(None)
    thread_state_manager.reset_all()


def _seed_thread(
    ch: str,
    ts: str,
    *,
    remaining: list[str],
    rounds: int,
    in_flight: str | None = None,
    prompt: str = "Discuss event sourcing for the inventory service",
    with_workflow_snapshot: bool = True,
) -> None:
    thread_state_manager.set_remaining_agents(ch, ts, list(remaining))
    thread_state_manager.set_rounds(ch, ts, rounds)
    thread_state_manager.set_round_sequence(ch, ts, list(remaining))
    thread_state_manager.set_active_prompt(ch, ts, prompt)
    thread_state_manager.set_initial_prompt(ch, ts, prompt)
    if with_workflow_snapshot:
        thread_state_manager.set_workflow_snapshot(ch, ts, get_workflow_snapshot())
    if in_flight is not None:
        thread_state_manager.mark_agent_in_flight(ch, ts, in_flight)


class _FlowCapture:
    """Captures posted agent/system messages and every agent-turn LLM payload (no monkeypatch)."""

    def __init__(self) -> None:
        self.agent_posts: list[dict] = []
        self.system_posts: list[str] = []
        self.llm_calls: list[list[dict]] = []

    def install(self, speak_texts: dict[str, str] | None = None, probe=None) -> None:
        async def _post_agent(channel_id, thread_ts, text, username, icon_url=None, blocks=None):
            self.agent_posts.append({"username": username, "text": text})
            return {"ok": True, "ts": f"9000.{len(self.agent_posts)}"}

        async def _post_system(channel_id, thread_ts, text, **kw):
            self.system_posts.append(str(text))
            return {"ok": True}

        configure_post_agent_response(_post_agent)
        configure_post_system_message(_post_system)
        configure_fetch_thread_history(AsyncMock(return_value=[]))

        def handler(*args, **kwargs):
            messages = kwargs.get("messages")
            if messages is None and args and isinstance(args[0], dict):
                messages = args[0].get("messages")
            msgs = [m for m in (messages or []) if isinstance(m, dict)]
            self.llm_calls.append(msgs)
            if probe is not None:
                probe()
            sys_content = "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
            am = re.search(r'id="(agent-\d+)"', sys_content)
            agent_id = am.group(1) if am else None
            text = (speak_texts or {}).get(agent_id, "Reply.")
            return MagicMock(
                choices=[MagicMock(message=MagicMock(content=text, tool_calls=None))],
                usage=MagicMock(prompt_tokens=10, completion_tokens=5),
            )

        configure_llm_completion_fn(make_mock_acompletion(handler))

    def agent_ids(self) -> list[str]:
        ids: list[str] = []
        for msgs in self.llm_calls:
            sys_content = "".join(str(m.get("content", "")) for m in msgs if m.get("role") == "system")
            am = re.search(r'id="(agent-\d+)"', sys_content)
            if am:
                ids.append(am.group(1))
        return ids

    def all_message_text(self) -> str:
        return "\n".join(str(m.get("content", "")) for msgs in self.llm_calls for m in msgs)


async def _run_continue_turn(ch: str, ts: str, *, user_id: str = "U_USER", raw_text: str | None = None) -> dict:
    """Runs a REAL TurnPipeline.run for a /continue turn (validation restores the stop snapshot)."""
    pipeline = TurnPipeline(files_fetcher=AsyncMock(return_value=[]), history_fetcher=AsyncMock(return_value=[]))
    ctx = TurnContext(
        channel_id=ch,
        thread_ts=ts,
        raw_text=raw_text if raw_text is not None else f"{BOT_MENTION} /continue",
        user_id=user_id,
    )
    ctx.my_generation = thread_state_manager.get_generation(ch, ts)
    return await pipeline.run(ctx)


async def _run_loop_after(ch: str, ts: str, turn_res: dict, spoken: list) -> dict:
    """Continues the discussion with a REAL DiscussionLoop whose turn executor is the real
    process_and_respond (real TurnPipeline per turn); records each executed speaker from the
    turn result."""

    async def _exec(**kwargs):
        res = await process_and_respond(**kwargs)
        spoken.append(res.get("agent_key") if isinstance(res, dict) else kwargs.get("target_agent_override"))
        return res

    loop = DiscussionLoop(turn_executor=_exec, sleep_fn=async_noop_sleep)
    return await loop.run(
        channel_id=ch,
        thread_ts=ts,
        initial_turn_res=turn_res,
        user_id="U_USER",
        accumulated_history=[{"role": "user", "content": "Topic"}],
        max_turns=20,
    )


@pytest.mark.anyio
async def test_t43_final_speaker_stop_continue_runs_only_remaining_speaker() -> None:
    """DEEP-222 positive: /stop at the final speaker, then /continue through the real pipeline
    persists remaining_agents == "[]" (key present, NOT NULL), posts the resume notice, executes
    ONLY the final speaker, and the real DiscussionLoop terminates without re-running the panel."""
    ch, ts = "C_T43_FINAL", "4100.0001"
    _seed_thread(ch, ts, remaining=["agent-10007"], rounds=1, in_flight="agent-10007")

    thread_state_manager.request_stop(ch, ts)
    snap = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snap is not None and snap["remaining_agents"] == ["agent-10007"]

    cap = _FlowCapture()
    # DEEP-222 core invariant is observed MID-TURN (post-record clears the key after the turn):
    # the probe runs inside the real LLM call, after validation restored the stop snapshot.
    db_probe: list[tuple[bool, str | None, list]] = []

    def _probe() -> None:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT remaining_agents FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        db_probe.append(
            (
                thread_state_manager.has_remaining_agents_key(ch, ts),
                row["remaining_agents"] if row else None,
                thread_state_manager.get_remaining_agents(ch, ts, default=["agent-10001", "agent-10003"]),
            )
        )

    cap.install({"agent-10007": "Final word from the last speaker."}, probe=_probe)

    turn_res = await _run_continue_turn(ch, ts)
    assert turn_res.get("agent_key") == "agent-10007"
    assert any("Resuming Discussion" in t for t in cap.system_posts)

    # DEEP-222 core invariant: the empty queue is persisted as "[]" with the key present (NOT NULL).
    assert db_probe, "no LLM call ran during the resumed turn — probe never fired"
    for has_key, raw, remaining in db_probe:
        assert has_key is True
        assert raw == "[]"
        assert remaining == []

    spoken: list = []
    await _run_loop_after(ch, ts, turn_res, spoken)
    assert spoken == []  # zero additional speakers — the panel is NOT re-run
    assert cap.agent_ids() == ["agent-10007"]  # exactly one agent turn: the final speaker
    assert any("Final word from the last speaker." in p["text"] for p in cap.agent_posts)
    thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t43_scatter_gather_gather_phase_stop_continue_across_two_rounds() -> None:
    """DEEP-224 positive: /stop while the Gather speaker is in flight in a 2-round SCATTER_GATHER,
    then /continue through the real pipeline resumes the Gather speaker with the synthesis
    prompt; the real DiscussionLoop then starts Round 2 sequentially with start_chain[0],
    scatters the middle specialists, and re-runs the Gather speaker last."""
    ch, ts = "C_T43_SG", "4200.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        _seed_thread(ch, ts, remaining=["agent-10006"], rounds=2, in_flight="agent-10006")
        thread_state_manager.set_round_sequence(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )

        thread_state_manager.request_stop(ch, ts)
        snap = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snap is not None
        assert snap["remaining_agents"] == ["agent-10006"]
        assert snap["rounds"] == 2

        cap = _FlowCapture()
        cap.install(
            {
                "agent-10006": "Synthesis of the round.",
                "agent-10001": "Round 2 opener.",
                "agent-10002": "Spec B output.",
                "agent-10003": "Spec C output.",
            }
        )

        turn_res = await _run_continue_turn(ch, ts)
        assert turn_res.get("agent_key") == "agent-10006"
        assert cap.agent_ids() == ["agent-10006"]
        # The resumed Gather turn carries the scatter_gather_synthesis_prompt into the LLM payload.
        assert "Synthesize the parallel specialist perspectives" in cap.all_message_text()

        spoken: list = []
        await _run_loop_after(ch, ts, turn_res, spoken)
        assert spoken[0] == "agent-10001"  # Round 2 start_chain[0] opener runs sequential FIRST
        assert set(spoken[1:3]) == {"agent-10002", "agent-10003"}  # middle specialists scattered
        assert "agent-10001" not in spoken[1:3]
        assert spoken[-1] == "agent-10006"  # Gather speaker re-runs last
        assert thread_state_manager.get_rounds(ch, ts) == 0  # single-authority decrement 2 -> 1 -> 0
        assert cap.agent_ids()[-1] == "agent-10006"
        # Plan 299 (T-4.3): assert against the LAST LLM call (the Round-2 Gather turn), not
        # the cumulative capture — a cumulative check could false-pass on the Round-1 call
        # even if the Round-2 Gather prompt were wrong.
        last_call_text = "\n".join(str(m.get("content", "")) for m in cap.llm_calls[-1])
        assert "Synthesize the parallel specialist perspectives" in last_call_text
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(
                orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False
            )
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t21_one_round_final_gather_stop_continue_cleans_up() -> None:
    """Plan 299 (T-2.1) positive: /stop at the FINAL end_chain Gather speaker of a 1-round
    SCATTER_GATHER workflow, then /continue through the real pipeline must NOT defer the round
    decrement (no turns remain: remaining_after == [] and restored_rounds == 1). PostRecordStage
    therefore runs its terminal cleanup and the thread ends fully drained:
    status == 'completed', rounds == 0, remaining_agents == [], and ephemeral round state
    (custom_flow, open_debate, file_context, stop_snapshot) cleared — while round_sequence and
    active_prompt are PRESERVED for /next_round (Plan 299 T-2.1 Option 1)."""
    ch, ts = "C_T21_1R", "4500.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        _seed_thread(ch, ts, remaining=["agent-10006"], rounds=1, in_flight="agent-10006")
        thread_state_manager.set_round_sequence(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )
        # Seed live ephemeral file context so the terminal-cleanup assertions below are
        # regression-sensitive: pre-fix the unconditional defer skipped clear_round_execution_state
        # and this context (restored from the stop snapshot on /continue) persisted forever.
        thread_state_manager.set_file_context(
            ch,
            ts,
            {"file_name": "seeded.txt", "content": "seeded ephemeral context", "authorized_agents": None},
        )
        round_seq_before = thread_state_manager.get_round_sequence(ch, ts)
        active_prompt_before = thread_state_manager.get_active_prompt(ch, ts)

        thread_state_manager.request_stop(ch, ts)
        snap = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snap is not None
        assert snap["remaining_agents"] == ["agent-10006"]
        assert snap["rounds"] == 1
        assert snap.get("file_context") is not None  # captured for restore on /continue

        cap = _FlowCapture()
        cap.install({"agent-10006": "Final synthesis of the single round."})

        turn_res = await _run_continue_turn(ch, ts)
        assert turn_res.get("agent_key") == "agent-10006"
        assert turn_res.get("is_completed") is True
        # The resumed Gather turn still runs with the synthesis prompt.
        assert "Synthesize the parallel specialist perspectives" in cap.all_message_text()
        assert cap.agent_ids() == ["agent-10006"]

        spoken: list = []
        await _run_loop_after(ch, ts, turn_res, spoken)
        assert spoken == []  # zero additional speakers — the 1-round discussion is complete

        with get_connection() as conn:
            row = conn.execute(
                "SELECT status, rounds FROM thread_sessions "
                "WHERE channel_id = ? AND thread_ts = ?",
                (ch, ts),
            ).fetchone()
        assert row is not None
        # T-2.1: with no turns remaining and rounds == 1 the defer is NOT applied, so the
        # terminal cleanup ran and the thread is fully drained.
        assert row["status"] == "completed"
        assert row["rounds"] == 0
        assert thread_state_manager.get_remaining_agents(ch, ts) == []
        # Ephemeral round state is cleared by clear_round_execution_state ...
        assert thread_state_manager.is_custom_flow(ch, ts) is False
        assert thread_state_manager.is_open_debate(ch, ts) is False
        assert thread_state_manager.get_stop_snapshot(ch, ts) is None
        assert thread_state_manager.get_file_context(ch, ts) is None
        # ... while round_sequence and active_prompt are PRESERVED for /next_round (Option 1).
        assert thread_state_manager.get_round_sequence(ch, ts) == round_seq_before
        assert thread_state_manager.get_active_prompt(ch, ts) == active_prompt_before
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(
                orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False
            )
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t21_gather_continue_preserves_user_guidance() -> None:
    """Plan 299 (T-2.1) positive: `/continue focus on latency` on a stopped Gather (end_chain)
    speaker delivers BOTH the scatter_gather_synthesis_prompt AND the
    [User Continuation Guidance]: focus on latency block in the resumed turn's LLM payload —
    the synthesis prompt must not overwrite the user's appended guidance."""
    ch, ts = "C_T21_GUIDE", "4600.0001"
    orig_mode = get_orchestration_mode()
    orig_sandwich = get_sandwich_config()
    try:
        set_orchestration_mode("scatter_gather", save=False)
        set_sandwich_config(["agent-10001"], ["agent-10006"], save=False)
        _seed_thread(ch, ts, remaining=["agent-10006"], rounds=2, in_flight="agent-10006")
        thread_state_manager.set_round_sequence(
            ch, ts, ["agent-10001", "agent-10002", "agent-10003", "agent-10006"]
        )

        thread_state_manager.request_stop(ch, ts)
        snap = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snap is not None and snap["remaining_agents"] == ["agent-10006"]

        cap = _FlowCapture()
        cap.install({"agent-10006": "Synthesis focused on latency."})

        turn_res = await _run_continue_turn(
            ch, ts, raw_text=f"{BOT_MENTION} /continue focus on latency"
        )
        assert turn_res.get("agent_key") == "agent-10006"
        payload = cap.all_message_text()
        assert "Synthesize the parallel specialist perspectives" in payload
        assert "[User Continuation Guidance]: focus on latency" in payload
    finally:
        set_orchestration_mode(orig_mode, save=False)
        if orig_sandwich:
            set_sandwich_config(
                orig_sandwich.get("start_chain", []), orig_sandwich.get("end_chain", []), save=False
            )
        thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t43_mid_download_stop_continue_preserves_interrupted_speaker() -> None:
    """DEEP-228 positive: a /stop arriving while Stage 1 is blocked downloading an attached file
    captures the active speaker first in the stop snapshot; /continue then resumes that speaker
    first and finishes the remaining queue IN ORDER through the real pipeline + loop.

    Plan 299 (T-4.3): the mention is multi-agent (/[Visionary] /[Sceptic]) so the remaining
    speaker is genuinely queued — a single-agent mention overwrites remaining_agents to empty
    and made the previous 'spoken == []' assertion vacuous."""
    ch, ts = "C_T43_DL", "4300.0001"
    thread_state_manager.set_language(ch, ts, "English")
    _seed_thread(
        ch, ts, remaining=["agent-10001", "agent-10003"], rounds=1, with_workflow_snapshot=False
    )

    download_started = asyncio.Event()
    release_download = asyncio.Event()

    async def files_fetcher(c, t):
        return [{"name": "report.pdf", "id": "F1", "file_ts": "1", "size": 10, "is_resource_file": False}]

    async def blocking_download(f):
        download_started.set()
        await release_download.wait()
        return {"ok": True, "content": "pdf text", "file_name": "report.pdf", "size": 10}

    cap = _FlowCapture()
    cap.install({"agent-10001": "Analyzed the report.", "agent-10003": "Third speaker."})
    # Plan 305: per-turn language evaluation runs on the substantive prompt — pin
    # detected_language via the intent extractor stub so no fallback LLM call is attempted.
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent(detected_language="English")))

    pipeline = TurnPipeline(files_fetcher=files_fetcher, download_file_fn=blocking_download)
    ctx = TurnContext(
        channel_id=ch, thread_ts=ts, raw_text="/[Visionary] /[Sceptic] /read-file report.pdf summarize", user_id="U_USER"
    )
    ctx.my_generation = thread_state_manager.get_generation(ch, ts)
    stage_task = asyncio.create_task(pipeline.run(ctx))
    await asyncio.wait_for(download_started.wait(), timeout=5.0)
    await thread_state_manager.request_stop_async(ch, ts)  # /stop arrives mid-download
    snap = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snap is not None
    # Interrupted speaker captured FIRST, then the genuinely queued remaining speaker.
    assert snap["remaining_agents"] == ["agent-10001", "agent-10003"]
    release_download.set()
    # The /stop cancels the in-flight turn task (by design); gather with return_exceptions
    # captures that CancelledError instead of failing the test coroutine.
    results = await asyncio.wait_for(asyncio.gather(stage_task, return_exceptions=True), timeout=10.0)
    assert stage_task.done()
    turn_outcome = results[0]
    assert isinstance(turn_outcome, asyncio.CancelledError) or (
        isinstance(turn_outcome, dict) and turn_outcome.get("halted")
    )

    turn_res = await _run_continue_turn(ch, ts)
    assert turn_res.get("agent_key") == "agent-10001"  # resumed speaker is the interrupted one
    assert turn_res.get("resumed_from_stop") is True

    spoken: list = []
    loop_out = await _run_loop_after(ch, ts, turn_res, spoken)
    # After resuming the interrupted speaker, the real loop executes the remaining queued
    # speaker IN ORDER — non-vacuous because the multi-agent mention genuinely queued him.
    assert spoken == ["agent-10003"]
    assert loop_out.get("is_completed") is True
    assert thread_state_manager.get_remaining_agents(ch, ts) == []
    # Exactly two agent turns: the resumed interrupted speaker, then the remaining speaker.
    assert cap.agent_ids() == ["agent-10001", "agent-10003"]
    thread_state_manager.cleanup_thread(ch, ts)


@pytest.mark.anyio
async def test_t43_intervening_directives_between_stop_and_continue() -> None:
    """DEEP-227: /select_workflow off and /revoke_constraint workflow between /stop and
    /continue clear the stop snapshot (later /continue halts with nothing-to-resume), while a
    standalone /rounds 3 preserves the snapshot and the /continue resume honors rounds == 3."""
    set_admin_slack_user_ids_override({"U_ADMIN"})
    cap = _FlowCapture()
    cap.install()

    async def _stop_and_snapshot(ch: str, ts: str) -> dict:
        _seed_thread(ch, ts, remaining=["agent-10003", "agent-10007"], rounds=2, in_flight="agent-10001")
        thread_state_manager.request_stop(ch, ts)
        snap = thread_state_manager.get_stop_snapshot(ch, ts)
        assert snap is not None
        return snap

    # (a) /select_workflow off clears the snapshot -> /continue halts with nothing to resume.
    ch_a, ts_a = "C_T43_SEL", "4401.0001"
    await _stop_and_snapshot(ch_a, ts_a)
    res_a = await process_and_respond(
        channel_id=ch_a, thread_ts=ts_a, raw_text="/select_workflow off", user_id="U_ADMIN"
    )
    assert res_a.get("ok") is True
    assert thread_state_manager.get_stop_snapshot(ch_a, ts_a) is None
    posts_before = len(cap.system_posts)
    turn_a = await _run_continue_turn(ch_a, ts_a)
    assert turn_a.get("halted") is True
    assert turn_a.get("reason") == "no_stop_snapshot"
    assert any("Nothing to Resume" in t for t in cap.system_posts[posts_before:])
    thread_state_manager.cleanup_thread(ch_a, ts_a)

    # (b) /revoke_constraint workflow clears the snapshot -> /continue halts as well.
    ch_b, ts_b = "C_T43_REV", "4402.0001"
    await _stop_and_snapshot(ch_b, ts_b)
    res_b = await process_and_respond(
        channel_id=ch_b, thread_ts=ts_b, raw_text="/revoke_constraint workflow", user_id="U_ADMIN"
    )
    assert res_b.get("ok") is True
    assert thread_state_manager.get_stop_snapshot(ch_b, ts_b) is None
    turn_b = await _run_continue_turn(ch_b, ts_b)
    assert turn_b.get("halted") is True
    assert turn_b.get("reason") == "no_stop_snapshot"
    thread_state_manager.cleanup_thread(ch_b, ts_b)

    # (c) standalone /rounds 3 on the stopped thread halts but PRESERVES the snapshot;
    # the later /continue resumes the interrupted speaker and honors the newer rounds == 3.
    ch_c, ts_c = "C_T43_RND", "4403.0001"
    await _stop_and_snapshot(ch_c, ts_c)
    res_c = await process_and_respond(
        channel_id=ch_c, thread_ts=ts_c, raw_text="/rounds 3", user_id="U_ADMIN"
    )
    assert res_c.get("halted") is True
    assert thread_state_manager.get_stop_snapshot(ch_c, ts_c) is not None
    assert thread_state_manager.get_rounds(ch_c, ts_c) == 3
    turn_c = await _run_continue_turn(ch_c, ts_c)
    assert turn_c.get("agent_key") == "agent-10001"
    assert thread_state_manager.get_rounds(ch_c, ts_c) == 3  # newer /rounds wins over snapshot's 2
    thread_state_manager.cleanup_thread(ch_c, ts_c)


@pytest.mark.anyio
async def test_plan303_stop_during_post_send_pause_does_not_requeue_or_clobber_posted_speaker() -> None:
    """Plan 303 (R-1) regression: /stop landing inside post_record's post-send pause
    (slack_post_pause_seconds) AFTER Turn 1's final reply was delivered in place must
    (a) NOT re-queue the already-posted speaker in the stop snapshot (in_flight cleared
    immediately after final delivery) and (b) NOT overwrite the finalized Slack message
    with "_⏹️ Stopped._" / "_⏹️ Superseded by a newer message._" (intermediate_msg_ts
    cleared). /continue then runs each of the 3 panel speakers exactly once."""
    ch, ts = "C_P303_PAUSE", "4700.0001"
    thread_state_manager.set_language(ch, ts, "English")
    _seed_thread(
        ch,
        ts,
        remaining=["agent-10001", "agent-10002", "agent-10008"],
        rounds=1,
        with_workflow_snapshot=False,
    )

    cap = _FlowCapture()
    cap.install(
        {
            "agent-10001": "Visionary final word.",
            "agent-10002": "Innovator reply.",
            "agent-10008": "Security Architect reply.",
        }
    )
    # Plan 305: per-turn language evaluation runs on the substantive prompt — pin
    # detected_language via the intent extractor stub so no fallback LLM call is attempted.
    configure_intent_extractor(AsyncMock(return_value=ExtractedIntent(detected_language="English")))

    update_calls: list[dict] = []
    final_delivered = asyncio.Event()

    async def _update_msg(channel_id, ts, text, blocks=None):
        # Signature matches the workspace adapter call: fn(channel_id=..., ts=..., text=...).
        # (Local `ts` shadows the outer thread_ts inside this closure only.)
        update_calls.append({"ts": ts, "text": text})
        final_delivered.set()
        return {"ok": True, "ts": ts}

    # DI overrides (no monkeypatch): real post-send pause + captured in-place updates.
    pipeline = TurnPipeline(
        files_fetcher=AsyncMock(return_value=[]),
        history_fetcher=AsyncMock(return_value=[]),
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.3,
        update_message_fn=_update_msg,
    )
    ctx = TurnContext(
        channel_id=ch,
        thread_ts=ts,
        raw_text="/[Visionary] /[Innovator] /[Security Architect] Debate whether to adopt event sourcing.",
        user_id="U_USER",
        intermediate_msg_ts="5555.0001",  # Turn 1 finalizes an in-flight placeholder in place
    )
    ctx.my_generation = thread_state_manager.get_generation(ch, ts)

    stage_task = asyncio.create_task(pipeline.run(ctx))
    # Wait until Turn 1's final text has been delivered in place; post_record then enters
    # await self._sleep(0.3) — the /stop below lands inside that post-send pause window.
    await asyncio.wait_for(final_delivered.wait(), timeout=10.0)
    await thread_state_manager.request_stop_async(ch, ts)

    snap = thread_state_manager.get_stop_snapshot(ch, ts)
    assert snap is not None
    # (a) The already-posted speaker is NOT re-queued: in_flight was cleared the moment
    # the final reply was delivered, before the post-send pause began.
    assert snap["remaining_agents"] == ["agent-10002", "agent-10008"]

    results = await asyncio.wait_for(asyncio.gather(stage_task, return_exceptions=True), timeout=10.0)
    assert stage_task.done()
    turn_outcome = results[0]
    assert isinstance(turn_outcome, asyncio.CancelledError) or (
        isinstance(turn_outcome, dict) and turn_outcome.get("halted")
    )

    # (b) The finalized message was NOT clobbered with a stopped/superseded placeholder.
    clobber_texts = [u["text"] for u in update_calls if "⏹️" in str(u["text"])]
    assert clobber_texts == []
    final_updates = [u for u in update_calls if "Visionary final word." in str(u["text"])]
    assert len(final_updates) == 1
    assert final_updates[0]["ts"] == "5555.0001"

    # /continue resumes the snapshot's first speaker, then the loop finishes the panel.
    turn_res = await _run_continue_turn(ch, ts)
    assert turn_res.get("agent_key") == "agent-10002"

    spoken: list = []
    await _run_loop_after(ch, ts, turn_res, spoken)
    assert spoken == ["agent-10008"]

    # All 3 speakers posted exactly once: Visionary via the single in-place update,
    # Innovator + SecurityArchitect via exactly one post each, zero duplicates.
    # (Turn 1's LLM call is captured too — each agent appears exactly once overall.)
    assert cap.agent_ids() == ["agent-10001", "agent-10002", "agent-10008"]
    post_usernames = [p["username"] for p in cap.agent_posts]
    assert post_usernames.count("Innovator") == 1
    assert post_usernames.count("SecurityArchitect") == 1
    assert "Visionary" not in post_usernames
    thread_state_manager.cleanup_thread(ch, ts)
