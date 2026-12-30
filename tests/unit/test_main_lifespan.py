from __future__ import annotations

import asyncio
import os
import tomllib
from unittest.mock import AsyncMock, MagicMock

import pytest

import main
from core.config import get_app_version
from core.database import db_manager
from core.paths import PYPROJECT_FILE
from core.task_utils import _ACTIVE_TASKS, safe_create_task
from orchestration.protocols import PipelineDeps, resolve_pipeline_deps
from orchestration.turn_pipeline import TurnPipeline


def test_fastapi_app_version_aligned_with_pyproject():
    """TKT-1227: FastAPI version must match pyproject.toml [project].version (SSOT)."""
    with open(PYPROJECT_FILE, "rb") as f:
        expected_version = tomllib.load(f)["project"]["version"].strip()
    assert main.app.version == expected_version
    assert main.app.version == get_app_version()


def test_get_app_version_reads_stripped_version_from_custom_pyproject(tmp_path):
    """get_app_version returns stripped [project].version from an injected pyproject.toml path."""
    custom_pyproject = tmp_path / "pyproject.toml"
    custom_pyproject.write_text('[project]\nname = "izvor"\nversion = "  1.2.3  "\n', encoding="utf-8")
    assert get_app_version(pyproject_path=custom_pyproject) == "1.2.3"


def test_get_app_version_raises_when_pyproject_missing(tmp_path):
    """get_app_version fails fast with FileNotFoundError when pyproject.toml is missing."""
    missing = tmp_path / "nonexistent.toml"
    with pytest.raises(FileNotFoundError, match="Missing pyproject.toml"):
        get_app_version(pyproject_path=missing)


@pytest.mark.parametrize(
    "toml_content",
    [
        '[tool.ruff]\nline-length = 120\n',
        '[project]\nname = "izvor"\n',
        '[project]\nname = "izvor"\nversion = "   "\n',
        '[project]\nname = "izvor"\nversion = 10\n',
    ],
)
def test_get_app_version_raises_value_error_on_invalid_schema(tmp_path, toml_content):
    """get_app_version fails fast with ValueError when [project] or [project].version is invalid."""
    bad_pyproject = tmp_path / "pyproject.toml"
    bad_pyproject.write_text(toml_content, encoding="utf-8")
    with pytest.raises(ValueError):
        get_app_version(pyproject_path=bad_pyproject)


@pytest.mark.anyio
async def test_lifespan_rejects_web_concurrency_gt_1():
    """TKT-1227: WEB_CONCURRENCY > 1 raises RuntimeError fail-fast on startup."""
    prev = os.environ.get("WEB_CONCURRENCY")
    os.environ["WEB_CONCURRENCY"] = "2"
    try:
        with pytest.raises(RuntimeError, match="single worker is required"):
            async with main.lifespan(main.app):
                pass
    finally:
        if prev is None:
            os.environ.pop("WEB_CONCURRENCY", None)
        else:
            os.environ["WEB_CONCURRENCY"] = prev


@pytest.mark.anyio
async def test_drain_active_tasks_and_close_db_shuts_down_cleanly(tmp_path):
    """TKT-1227: Shutdown cancels/drains tracked active tasks and closes SQLite connections."""
    prev_db_path = db_manager.db_path
    db_path = tmp_path / "lifespan_test.db"
    db_manager.configure_paths(db_path=db_path)
    try:
        with db_manager.get_connection() as conn:
            conn.execute("SELECT 1")
        assert len(db_manager._thread_conns) >= 1

        started = asyncio.Event()
        cancelled_flag = False

        async def _background_worker():
            nonlocal cancelled_flag
            started.set()
            try:
                await asyncio.sleep(60)
            except asyncio.CancelledError:
                cancelled_flag = True
                raise

        task = safe_create_task(_background_worker(), name="test_drain_worker")
        await started.wait()
        assert task in _ACTIVE_TASKS

        await main._drain_active_tasks_and_close_db(timeout=2.0)

        assert cancelled_flag is True
        assert task.done()
        assert task not in _ACTIVE_TASKS
        assert len(db_manager._thread_conns) == 0
    finally:
        db_manager.close_all_connections()
        db_manager.configure_paths(db_path=prev_db_path)


def test_pipeline_deps_preserves_falsy_zero_overrides():
    """TKT-1225: resolve_pipeline_deps preserves explicit 0.0 / 0 numeric overrides via _first_not_none."""
    deps = PipelineDeps(
        debate_turn_pacing_seconds=0.0,
        slack_post_pause_seconds=0.0,
        max_tool_iterations=0,
        timeout_secs=0.0,
        intermediate_delay_secs=0.0,
    )
    resolved = resolve_pipeline_deps(
        deps,
        llm_executor=AsyncMock(),
        slack_poster=AsyncMock(),
        history_fetcher=AsyncMock(),
        files_fetcher=AsyncMock(),
    )
    assert resolved.debate_turn_pacing_seconds == 0.0
    assert resolved.slack_post_pause_seconds == 0.0
    assert resolved.max_tool_iterations == 0
    assert resolved.timeout_secs == 0.0
    assert resolved.intermediate_delay_secs == 0.0


def test_turn_pipeline_setters_propagate_deps_to_all_stages():
    """TKT-1225: Updating TurnPipeline DI setters propagates updated deps to all 5 stages."""
    pipeline = TurnPipeline()
    stages = (
        pipeline.validation_stage,
        pipeline.resolution_stage,
        pipeline.context_prep_stage,
        pipeline.execution_stage,
        pipeline.post_record_stage,
    )

    custom_sys_poster = AsyncMock()
    pipeline.post_system_message_fn = custom_sys_poster
    for stage in stages:
        assert stage.deps.post_system_message_fn is custom_sys_poster

    custom_slack_poster = AsyncMock()
    pipeline.slack_poster = custom_slack_poster
    for stage in stages:
        assert stage.deps.slack_poster is custom_slack_poster

    custom_adapter = MagicMock()
    pipeline.workspace_adapter = custom_adapter
    for stage in stages:
        assert stage.deps.workspace_adapter is custom_adapter


@pytest.mark.anyio
async def test_close_all_connections_spares_live_worker_thread_and_drains_telemetry(tmp_path):
    """TKT-1410: Telemetry futures drain cleanly and close_all_connections does not close foreign live connections."""
    import threading
    from core.database import db_manager
    from services import telemetry

    done_evt = threading.Event()
    release_evt = threading.Event()

    def _worker():
        with db_manager.get_connection() as conn:
            conn.execute("SELECT 1").fetchone()
        done_evt.set()
        release_evt.wait(timeout=2.0)

    prev_db_path = db_manager.db_path
    db_manager.configure_paths(db_path=tmp_path / "lifespan_foreign.db")
    db_manager.init_db()
    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    try:
        assert done_evt.wait(timeout=2.0)
        telemetry.record_turn_trace(
            session_id="sess_drain",
            channel_id="C_DRAIN",
            thread_ts="100.1",
            agent_key="agent-10001",
            stage_name="stage4",
            duration_ms=12.5,
            status="SUCCESS",
        )
        await telemetry.drain_turn_traces(timeout=2.0)
        traces = telemetry.get_turn_traces(session_id="sess_drain")
        assert len(traces) == 1
        with db_manager._conns_lock:
            assert t.ident in db_manager._thread_conns
        db_manager.close_all_connections()
        with db_manager._conns_lock:
            assert t.ident in db_manager._thread_conns
    finally:
        release_evt.set()
        t.join(timeout=2.0)
        db_manager.close_all_connections()
        db_manager.configure_paths(db_path=prev_db_path)


@pytest.mark.anyio
async def test_lifespan_fails_fast_when_system_settings_missing(tmp_path):
    """Startup fails fast with FileNotFoundError when system_settings.json and backup are missing."""
    from config_store.system_settings import system_settings_manager

    missing_file = tmp_path / "missing_system_settings.json"
    missing_backup = tmp_path / "missing_system_settings_backup.json"
    prev_paths = system_settings_manager.snapshot_paths()
    system_settings_manager.configure_paths(
        settings_file=missing_file,
        backup_file=missing_backup,
    )
    try:
        with pytest.raises(FileNotFoundError, match="Required system settings file not found"):
            async with main.lifespan(main.app):
                pass
    finally:
        system_settings_manager.restore_paths(prev_paths)


# ---------- DEEP-231 (T-3.8): drain_background_audit_tasks on shutdown ----------


@pytest.mark.anyio
async def test_t38_shutdown_drains_both_task_and_future_audit_alerts():
    """DEEP-231 (T-3.8) + R3-5 + Plan 315 (T-1.1): main shutdown drains both an asyncio.Task and a
    concurrent.futures.Future security alert. Deterministic asyncio.Event gates replace the former
    wall-clock sleeps: both delivery hooks must ENTER suspending_post (both_in_flight) and stay
    blocked there (delivered == []) until allow_delivery fires mid-drain, proving the alerts were
    genuinely in flight when _drain_active_tasks_and_close_db ran (a token-less run would complete
    synchronously and pass hollow). All waits are timeout-bounded so a broken path fails fast
    instead of hanging."""
    from types import SimpleNamespace

    from core.config import configure_token, reset_token, set_admin_slack_user_ids_override
    from core.database import db_manager
    from services.audit_logger import (
        drain_background_audit_tasks,
        get_audit_trail,
        log_audit_event,
        log_audit_event_async,
        set_main_event_loop,
    )
    from services.slack.client_core import configure_slack_async_client, reset_slack_async_client
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    delivered: list[str] = []
    allow_delivery = asyncio.Event()
    both_in_flight = asyncio.Event()
    entered_post_count = 0

    class _MockSlack:
        async def conversations_open(self, users):
            return SimpleNamespace(data={"channel": {"id": "D_MOCK_ALERT"}})

    async def suspending_post(channel_id, thread_ts, text, username, **kwargs):
        nonlocal entered_post_count
        entered_post_count += 1
        if entered_post_count >= 2:
            both_in_flight.set()
        await allow_delivery.wait()  # deterministic gate: alert is genuinely in flight
        delivered.append(str(text))

    set_main_event_loop(asyncio.get_running_loop())
    configure_token("xoxb-real-token-1234567890")  # real token -> send_admin_audit_alert awaits
    set_admin_slack_user_ids_override("U_ADMIN")
    configure_slack_async_client(_MockSlack())
    configure_post_agent_response(suspending_post)
    prev_db_path = db_manager.db_path
    try:
        # asyncio.Task path: dispatched on the running loop by a sync CRITICAL log.
        log_audit_event(
            event_type="SECURITY_POLICY_VIOLATION",
            actor={"type": "agent", "id": "agent-10001"},
            action="execute_tool",
            target="tool:task",
            severity="CRITICAL",
            status="BLOCKED",
        )
        # concurrent.futures.Future path: log_audit_event_async offloads to a worker
        # thread, which dispatches via run_coroutine_threadsafe on the main loop.
        await log_audit_event_async(
            event_type="SECURITY_POLICY_VIOLATION",
            actor={"type": "agent", "id": "agent-10002"},
            action="execute_tool",
            target="tool:future",
            severity="CRITICAL",
            status="BLOCKED",
        )

        # Both alerts have entered the delivery hook and are blocked on the gate — none delivered yet.
        await asyncio.wait_for(both_in_flight.wait(), timeout=2.0)
        assert delivered == []

        # main.py shutdown path must drain both alert kinds without raising.
        drain_task = asyncio.create_task(main._drain_active_tasks_and_close_db(timeout=2.0))
        await asyncio.sleep(0)
        assert not drain_task.done()  # drain genuinely waits on the in-flight alerts
        allow_delivery.set()
        await asyncio.wait_for(drain_task, timeout=2.0)

        # Both alerts completed during the drain -> both delivery hooks fired.
        assert len(delivered) == 2
        assert any("tool:task" in t for t in delivered)
        assert any("tool:future" in t for t in delivered)

        # Nothing remains pending afterwards.
        remaining = await drain_background_audit_tasks(timeout=0.5)
        assert remaining == 0
        # The events were actually recorded in the audit trail (non-hollow signal).
        targets = {e.get("target") for e in get_audit_trail()}
        assert {"tool:task", "tool:future"} <= targets
    finally:
        allow_delivery.set()  # release the gate first so an early failure never leaves a hanging task
        set_main_event_loop(None)
        db_manager.close_all_connections()
        db_manager.configure_paths(db_path=prev_db_path)
        reset_post_agent_response()
        reset_slack_async_client()
        set_admin_slack_user_ids_override(None)
        reset_token()


@pytest.mark.anyio
async def test_t38_drain_background_audit_tasks_timeout_bounded_on_hung_alert():
    """A hung background alert respects the drain timeout and never hangs shutdown."""
    import time as _time
    from types import SimpleNamespace

    from core.config import configure_token, set_admin_slack_user_ids_override
    from services.audit_logger import drain_background_audit_tasks, log_audit_event, set_main_event_loop
    from services.slack.client_core import configure_slack_async_client, reset_slack_async_client
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    class _MockSlack:
        async def conversations_open(self, users):
            return SimpleNamespace(data={"channel": {"id": "D_MOCK_1"}})

    release = asyncio.Event()

    async def hung_post(**kwargs):
        await release.wait()  # stuck Slack post until cleanup releases it

    configure_token("xoxb-real-token-1234567890")
    set_admin_slack_user_ids_override("U_ADMIN")
    configure_slack_async_client(_MockSlack())
    configure_post_agent_response(hung_post)
    set_main_event_loop(asyncio.get_running_loop())
    try:
        log_audit_event(
            event_type="SECURITY_POLICY_VIOLATION",
            actor={"type": "agent", "id": "agent-10001"},
            action="execute_tool",
            target="tool:hung",
            severity="CRITICAL",
            status="BLOCKED",
        )
        start = _time.monotonic()
        drained = await drain_background_audit_tasks(timeout=0.2)
        elapsed = _time.monotonic() - start
        assert drained == 1  # the one hung alert was awaited
        assert elapsed < 1.0  # bounded by timeout; shutdown did not hang
    finally:
        release.set()
        await drain_background_audit_tasks(timeout=2.0)
        set_main_event_loop(None)
        reset_post_agent_response()
        reset_slack_async_client()
        set_admin_slack_user_ids_override(None)
        configure_token(None)


# ---------- Plan 299 (T-3.4): thread-safe _background_audit_tasks + foreign-loop drain ----------


@pytest.mark.anyio
async def test_t34_concurrent_worker_thread_alerts_drain_without_runtime_error():
    """Plan 299 (T-3.4) positive: worker threads calling _dispatch_security_alert concurrently
    while drain_background_audit_tasks snapshots the task registry must not raise
    'RuntimeError: Set changed size during iteration' (pre-fix the set was mutated
    cross-thread without a lock). Phase 1 spins zero-timeout drains — post-fix the deadline
    check returns BEFORE gathering (no task cancellation); pre-fix wait_for(timeout=0)
    cancelled every in-flight alert, so alerts never drained cleanly (and the unlocked
    snapshot could additionally raise 'Set changed size during iteration'). Phase 2 proves
    spawned alerts genuinely flow through the Slack delivery hook."""
    import threading
    import time
    from types import SimpleNamespace

    from core.config import configure_token, reset_token, set_admin_slack_user_ids_override
    from services import audit_logger as audit_logger_mod
    from services.audit_logger import drain_background_audit_tasks, set_main_event_loop
    from services.slack.client_core import configure_slack_async_client, reset_slack_async_client
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    delivered: list[str] = []

    class _MockSlack:
        async def conversations_open(self, users):
            return SimpleNamespace(data={"channel": {"id": "D_MOCK_T34"}})

    async def suspending_post(channel_id, thread_ts, text, username, **kwargs):
        await asyncio.sleep(0.01)  # real suspension: alerts genuinely in flight
        delivered.append(str(text))

    set_main_event_loop(asyncio.get_running_loop())
    configure_token("xoxb-real-token-1234567890")
    set_admin_slack_user_ids_override("U_ADMIN")
    configure_slack_async_client(_MockSlack())
    configure_post_agent_response(suspending_post)

    worker_errors: list[BaseException] = []
    WORKERS = 4
    PER_WORKER = 50

    def _worker(idx: int) -> None:
        try:
            for i in range(PER_WORKER):
                # Worker thread: no running loop here, so the alert is dispatched via
                # run_coroutine_threadsafe onto the main loop and the future is added to
                # the shared registry FROM THIS THREAD (the pre-fix race).
                audit_logger_mod._dispatch_security_alert(
                    {
                        "event_type": "SECURITY_POLICY_VIOLATION",
                        "actor": {"type": "agent", "id": f"agent-1000{idx}"},
                        "action": "execute_tool",
                        "target": f"tool:w{idx}_{i}",
                        "severity": "CRITICAL",
                        "status": "BLOCKED",
                        "details": {},
                    }
                )
        except BaseException as e:  # noqa: BLE001
            worker_errors.append(e)

    workers = [threading.Thread(target=_worker, args=(n,), daemon=True) for n in range(WORKERS)]
    try:
        for w in workers:
            w.start()
        # Phase 1 — race window: zero-timeout drains take the registry snapshot (under the
        # lock post-fix) and return BEFORE awaiting anything, so in-flight alert tasks are
        # never cancelled here. Pre-fix the unlocked snapshot raced the workers' .add().
        while any(w.is_alive() for w in workers):
            await drain_background_audit_tasks(timeout=0.0)
        for w in workers:
            w.join(timeout=10.0)

        # Phase 2 — non-hollow proof: spawned alerts genuinely flow through the Slack
        # delivery hook on their own (token-bucket burst + refill), no drain involved.
        deadline = time.monotonic() + 10.0
        while len(delivered) < 15 and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert len(delivered) >= 15  # burst-capacity worth of alerts really delivered
        assert any("tool:w0_0" in t for t in delivered)
    finally:
        for w in workers:
            w.join(timeout=10.0)
        # Cancel any stragglers still sleeping in the Slack rate limiter so no alert
        # tasks leak past this test (drain timeout cancels the gathered batch).
        await drain_background_audit_tasks(timeout=0.5)
        await drain_background_audit_tasks(timeout=0.5)
        set_main_event_loop(None)
        reset_post_agent_response()
        reset_slack_async_client()
        set_admin_slack_user_ids_override(None)
        reset_token()

    assert worker_errors == []  # no cross-thread mutation failure inside workers


@pytest.mark.anyio
async def test_t34_drain_skips_foreign_loop_task_safely():
    """Plan 299 (T-3.4) boundary: a background audit task bound to a DIFFERENT event loop must
    be skipped safely by drain_background_audit_tasks (debug log) instead of raising
    'RuntimeError: Task ... attached to a different loop' (pre-fix behavior). The task stays
    registered and remains drainable from its own loop."""
    import threading
    import time
    from types import SimpleNamespace

    from core.config import configure_token, reset_token, set_admin_slack_user_ids_override
    from services.audit_logger import (
        drain_background_audit_tasks,
        log_audit_event,
        set_main_event_loop,
    )
    from services.slack.client_core import configure_slack_async_client, reset_slack_async_client
    from services.slack.messages import configure_post_agent_response, reset_post_agent_response

    delivered: list[str] = []

    class _MockSlack:
        async def conversations_open(self, users):
            return SimpleNamespace(data={"channel": {"id": "D_MOCK_T34B"}})

    async def slow_post(channel_id, thread_ts, text, username, **kwargs):
        await asyncio.sleep(30.0)  # hangs until the foreign loop is torn down
        delivered.append(str(text))

    # Clear any same-loop leftovers from earlier tests before measuring.
    await drain_background_audit_tasks(timeout=2.0)

    loop_b = asyncio.new_event_loop()
    loop_b_ready = threading.Event()

    def _run_loop_b() -> None:
        asyncio.set_event_loop(loop_b)
        loop_b_ready.set()
        loop_b.run_forever()

    thread_b = threading.Thread(target=_run_loop_b, daemon=True)
    configure_token("xoxb-real-token-1234567890")
    set_admin_slack_user_ids_override("U_ADMIN")
    configure_slack_async_client(_MockSlack())
    configure_post_agent_response(slow_post)
    try:
        thread_b.start()
        assert loop_b_ready.wait(timeout=5.0)

        # Dispatch a CRITICAL alert FROM loop B: the alert task is created on loop B and
        # registered in the shared background-task set.
        async def _dispatch_on_b() -> None:
            log_audit_event(
                event_type="SECURITY_POLICY_VIOLATION",
                actor={"type": "agent", "id": "agent-10009"},
                action="execute_tool",
                target="tool:foreign",
                severity="CRITICAL",
                status="BLOCKED",
            )
            await asyncio.sleep(0)  # yield so the created alert task gets its first step

        asyncio.run_coroutine_threadsafe(_dispatch_on_b(), loop_b).result(timeout=5.0)
        # Round-trip so loop B has started the alert task (now hanging in slow_post).
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0.05), loop_b).result(timeout=5.0)

        # Drain from THIS loop: the foreign-loop task must be skipped, not awaited.
        start = time.monotonic()
        drained_here = await drain_background_audit_tasks(timeout=0.5)
        elapsed = time.monotonic() - start
        assert drained_here == 0  # foreign task skipped; nothing awaited on this loop
        assert elapsed < 5.0  # no hang and no RuntimeError

        # Proof the task is still registered and drainable from its OWN loop.
        drain_fut = asyncio.run_coroutine_threadsafe(
            drain_background_audit_tasks(timeout=0.3), loop_b
        )
        drained_on_b = drain_fut.result(timeout=5.0)
        assert drained_on_b >= 1  # awaited from loop B (times out on the hung post)
    finally:
        async def _cancel_all_on_b() -> None:
            current = asyncio.current_task()
            for t in asyncio.all_tasks():
                if t is not current:
                    t.cancel()

        try:
            asyncio.run_coroutine_threadsafe(_cancel_all_on_b(), loop_b).result(timeout=5.0)
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0.1), loop_b).result(timeout=5.0)
        except Exception:  # noqa: BLE001
            pass
        loop_b.call_soon_threadsafe(loop_b.stop)
        thread_b.join(timeout=5.0)
        loop_b.close()
        set_main_event_loop(None)
        reset_post_agent_response()
        reset_slack_async_client()
        set_admin_slack_user_ids_override(None)
        reset_token()
