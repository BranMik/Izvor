"""Unit tests for TKT-1233: channel-scoped GDPR forget_thread, HTTP DELETE endpoint, and /forget_thread skill."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
import pytest

from core.paths import set_downloads_dir_override
from services import flat_history_recorder, thread_notes_writer
from services.retention_service import forget_thread
from services.security.guardrail import _EMBEDDING_LRU_CACHE
from services.slack.files import cleanup_old_downloads, get_thread_downloads_subdir


def test_forget_thread_strict_channel_isolation_and_downloads_and_guardrail_purge(tmp_path: Path):
    """Same thread_ts in two different channels must stay isolated; forgetting C_ONE never deletes C_TWO."""
    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes"
    dl_dir = tmp_path / "downloads"
    flat_history_recorder.configure_paths(flat_dir)
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    set_downloads_dir_override(dl_dir)

    shared_ts = "1712345678.00100"
    try:
        # Write flat history, thread notes, and downloads for BOTH C_ONE and C_TWO sharing the same thread_ts
        p1_flat = flat_history_recorder.record_flat_history(
            channel_id="C_ONE",
            thread_ts=shared_ts,
            initial_prompt="Shared discussion topic",
            messages=[{"role": "user", "content": "Channel one secret"}],
        )
        p2_flat = flat_history_recorder.record_flat_history(
            channel_id="C_TWO",
            thread_ts=shared_ts,
            initial_prompt="Shared discussion topic",
            messages=[{"role": "user", "content": "Channel two secret"}],
        )
        assert p1_flat is not None and p2_flat is not None
        assert p1_flat != p2_flat
        assert "C_ONE" in p1_flat.name and "C_TWO" in p2_flat.name

        notes1 = thread_notes_writer.save_thread_notes_to_disk(
            channel_id="C_ONE",
            thread_ts=shared_ts,
            initial_prompt="Shared discussion topic",
            live_notes_text="Channel one live notes",
            conclusion_text="Channel one conclusion",
            force=True,
        )
        notes2 = thread_notes_writer.save_thread_notes_to_disk(
            channel_id="C_TWO",
            thread_ts=shared_ts,
            initial_prompt="Shared discussion topic",
            live_notes_text="Channel two live notes",
            conclusion_text="Channel two conclusion",
            force=True,
        )
        assert Path(notes1["live_notes_path"]) != Path(notes2["live_notes_path"])

        dl1_sub = get_thread_downloads_subdir("C_ONE", shared_ts, downloads_dir=dl_dir)
        dl2_sub = get_thread_downloads_subdir("C_TWO", shared_ts, downloads_dir=dl_dir)
        dl1_sub.mkdir(parents=True, exist_ok=True)
        dl2_sub.mkdir(parents=True, exist_ok=True)
        dl1_file = dl1_sub / "abc_doc1.txt"
        dl2_file = dl2_sub / "def_doc2.txt"
        dl1_file.write_text("file one", encoding="utf-8")
        dl2_file.write_text("file two", encoding="utf-8")

        _EMBEDDING_LRU_CACHE["gdpr_probe"] = [0.5, 0.5]
        assert len(_EMBEDDING_LRU_CACHE) >= 1

        # Forget ONLY C_ONE
        purged = forget_thread("C_ONE", shared_ts)
        assert purged.is_complete is True
        assert purged.status == "forgotten"
        assert purged.errors == {}
        assert purged.deleted["flat_histories"] == 1
        assert purged.deleted["thread_notes"] == 2
        assert purged.deleted["downloads"] == 1
        assert not p1_flat.exists()
        assert not Path(notes1["live_notes_path"]).exists()
        assert not Path(notes1["conclusion_path"]).exists()
        assert not dl1_sub.exists()
        assert len(_EMBEDDING_LRU_CACHE) == 0

        # C_TWO artifacts must remain completely untouched
        assert p2_flat.exists()
        assert Path(notes2["live_notes_path"]).exists()
        assert Path(notes2["conclusion_path"]).exists()
        assert dl2_file.exists()
    finally:
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


def test_cleanup_old_downloads_recurses_thread_subdirs_and_prunes_empty_dirs(tmp_path: Path):
    """cleanup_old_downloads recurses into thread-scoped subdirectories and removes empty ones."""
    dl_root = tmp_path / "downloads"
    sub_old = get_thread_downloads_subdir("C_CLEAN", "1700000000.1", downloads_dir=dl_root)
    sub_keep = get_thread_downloads_subdir("C_KEEP", "1700000000.2", downloads_dir=dl_root)
    sub_old.mkdir(parents=True, exist_ok=True)
    sub_keep.mkdir(parents=True, exist_ok=True)

    f_old = sub_old / "old.txt"
    f_keep = sub_keep / "fresh.txt"
    f_old.write_text("expired", encoding="utf-8")
    f_keep.write_text("active", encoding="utf-8")
    stale_time = f_old.stat().st_mtime - 90000.0
    os.utime(f_old, (stale_time, stale_time))

    evicted = cleanup_old_downloads(max_age_seconds=3600.0, downloads_dir=dl_root)
    assert evicted == 1
    assert not f_old.exists()
    assert not sub_old.exists()
    assert f_keep.exists()
    assert sub_keep.exists()


def test_http_delete_thread_requires_admin_auth_and_emits_audit(tmp_path: Path):
    """DELETE /api/threads/{channel_id}/{thread_ts} requires Basic Auth and emits GDPR_THREAD_FORGOTTEN."""
    from api.dependencies import verify_admin_basic_auth
    from main import app

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    target_ts = "1712345699.00555"
    hist_path = flat_history_recorder.record_flat_history(
        channel_id="C_HTTP",
        thread_ts=target_ts,
        initial_prompt="API GDPR test",
        messages=[{"role": "user", "content": "Delete via HTTP"}],
    )
    assert hist_path is not None and hist_path.exists()

    client = TestClient(app)
    try:
        # 1. Unauthenticated request must fail with 401
        unauth_resp = client.delete(f"/api/threads/C_HTTP/{target_ts}")
        assert unauth_resp.status_code == 401
        assert hist_path.exists()

        # 2. Authenticated admin request deletes thread data and emits GDPR_THREAD_FORGOTTEN
        app.dependency_overrides[verify_admin_basic_auth] = lambda: "sec_admin"
        with patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock) as mock_audit:
            resp = client.delete(f"/api/threads/C_HTTP/{target_ts}")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "forgotten"
        assert body["channel_id"] == "C_HTTP"
        assert body["thread_ts"] == target_ts
        assert body["deleted"]["flat_histories"] == 1
        assert body["errors"] == {}
        assert not hist_path.exists()

        mock_audit.assert_awaited_once()
        assert mock_audit.call_args.kwargs["event_type"] == "GDPR_THREAD_FORGOTTEN"
        assert mock_audit.call_args.kwargs["actor"] == {"type": "admin_user", "id": "sec_admin"}
        assert mock_audit.call_args.kwargs["target"] == f"C_HTTP:{target_ts}"
        assert mock_audit.call_args.kwargs["status"] == "SUCCESS"
        assert mock_audit.call_args.kwargs["severity"] == "WARNING"
    finally:
        app.dependency_overrides.clear()
        flat_history_recorder.reset_paths()


@pytest.mark.anyio
async def test_slash_forget_thread_skill_admin_and_origin_enforcement(tmp_path: Path):
    """H20: /forget_thread skill requires admin AND origin=='slash', emits GDPR_THREAD_FORGOTTEN, and halts."""
    from core.models import ActionDirective
    from core.registry import get_skill_registry
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.turn_pipeline import TurnContext, TurnInput
    from pipeline.directive_parser import DirectiveParser

    skill_registry = get_skill_registry()
    skill_registry.reload()
    skill_def = skill_registry.get("forget_thread")
    assert skill_def is not None
    assert skill_def.requires_admin is True

    # Parser parses /forget_thread cleanly without setting is_stop
    parsed = await DirectiveParser().parse("/forget_thread")
    assert not parsed.is_stop
    assert any(a.name == "forget_thread" and getattr(a, "origin", "slash") == "slash" for a in parsed.actions)

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    tts = "1712345700.00999"
    hist_path = flat_history_recorder.record_flat_history(
        channel_id="C_SLASH",
        thread_ts=tts,
        initial_prompt="Slash GDPR test",
        messages=[{"role": "user", "content": "Sensitive data"}],
    )
    assert hist_path is not None and hist_path.exists()

    post_sys_mock = AsyncMock()
    try:
        # 1. Non-admin user blocked even on origin='slash'
        ctx_non_admin = TurnContext(
            input=TurnInput(channel_id="C_SLASH", thread_ts=tts, raw_text="/forget_thread", user_id="U_REGULAR")
        )
        ctx_non_admin.actions = [ActionDirective(name="forget_thread", origin="slash")]
        with patch("core.config.is_slack_admin", return_value=False):
            res_denied = await handle_slash_directives(ctx_non_admin, SimpleNamespace(is_stop=False, actions=ctx_non_admin.actions), post_sys_mock)
        assert res_denied is not None and res_denied.get("halted") is True
        assert hist_path.exists()

        # 2. Inferred action rejected even when user IS admin
        ctx_inferred = TurnContext(
            input=TurnInput(channel_id="C_SLASH", thread_ts=tts, raw_text="please forget", user_id="U_ADMIN")
        )
        ctx_inferred.actions = [ActionDirective(name="forget_thread", origin="inferred")]
        with patch("core.config.is_slack_admin", return_value=True):
            res_inferred = await handle_slash_directives(ctx_inferred, SimpleNamespace(is_stop=False, actions=ctx_inferred.actions), post_sys_mock)
        assert res_inferred is None
        assert hist_path.exists()

        # 3. Authorized admin with origin='slash' executes GDPR purge, emits audit, and halts turn
        ctx_admin = TurnContext(
            input=TurnInput(channel_id="C_SLASH", thread_ts=tts, raw_text="/forget_thread", user_id="U_ADMIN")
        )
        ctx_admin.actions = [ActionDirective(name="forget_thread", origin="slash")]
        with (
            patch("core.config.is_slack_admin", return_value=True),
            patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock) as mock_audit,
        ):
            res_ok = await handle_slash_directives(ctx_admin, SimpleNamespace(is_stop=False, actions=ctx_admin.actions), post_sys_mock)

        assert res_ok is not None
        assert res_ok["ok"] is True
        assert res_ok["halted"] is True
        assert res_ok["action"] == "forget_thread"
        assert res_ok["status"] == "forgotten"
        assert res_ok["errors"] == {}
        assert res_ok["deleted"]["flat_histories"] == 1
        assert not hist_path.exists()
        mock_audit.assert_awaited_once()
        assert mock_audit.call_args.kwargs["event_type"] == "GDPR_THREAD_FORGOTTEN"
        assert mock_audit.call_args.kwargs["target"] == f"C_SLASH:{tts}"
        assert mock_audit.call_args.kwargs["status"] == "SUCCESS"
        assert mock_audit.call_args.kwargs["severity"] == "WARNING"
        post_sys_mock.assert_awaited()
    finally:
        flat_history_recorder.reset_paths()


@pytest.mark.anyio
async def test_forget_thread_through_pipeline_with_active_task_and_trace_buffer_suppression(tmp_path: Path):
    """
    TKT-1408 (CB-08, TF-02):
    Running /forget_thread inside TurnPipeline.run() while an active asyncio.Task, RoundEvidenceStore items,
    and _TRACE_BUFFER spans exist must not raise RuntimeError on worker threads, must cancel foreign tasks via
    safe_cancel_task, must purge RAM evidence + trace buffer, and must NOT write a post-forget turn_traces row.
    """
    import asyncio
    from core.database import get_connection
    from core.task_utils import safe_cancel_task
    from orchestration.thread_state import thread_state_manager
    from orchestration.turn_pipeline import TurnContext, TurnPipeline
    from services.telemetry import record_turn_trace, get_turn_traces

    ch = "C_GDPR_E2E"
    tts = "1712345888.00123"
    flat_dir = tmp_path / "flat_e2e"
    flat_history_recorder.configure_paths(flat_dir)
    thread_state_manager.cleanup_thread(ch, tts)

    try:
        # Populate RAM RoundEvidenceStore + buffered turn trace before purge
        thread_state_manager.add_round_evidence(
            channel_id=ch,
            thread_ts=tts,
            tool_name="web_search",
            arguments={"query": "sensitive"},
            result="Private evidence",
            agent_key="agent-10001",
        )
        record_turn_trace(
            session_id=f"{ch}:{tts}",
            channel_id=ch,
            thread_ts=tts,
            agent_key="agent-10001",
            stage_name="execution",
            duration_ms=10.0,
        )

        # Verify safe_cancel_task works from a worker thread with NO running event loop
        worker_cancelled = asyncio.Event()

        async def _foreign_task():
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                worker_cancelled.set()
                raise

        t_foreign = asyncio.create_task(_foreign_task())
        await asyncio.sleep(0)
        cancelled = await asyncio.to_thread(safe_cancel_task, t_foreign)
        assert cancelled is True
        await worker_cancelled.wait()

        # Execute real TurnPipeline.run("/forget_thread") as admin
        pipeline = TurnPipeline(
            post_system_message_fn=AsyncMock(return_value={"ok": True}),
        )
        ctx = TurnContext(
            channel_id=ch,
            thread_ts=tts,
            raw_text="/forget_thread",
            user_id="U_GDPR_ADMIN",
        )
        with (
            patch("core.config.is_slack_admin", return_value=True),
            patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock),
        ):
            res = await pipeline.run(ctx)

        assert res.get("ok") is True
        assert res.get("halted") is True
        assert res.get("action") == "forget_thread"

        # RAM RoundEvidenceStore must be empty
        assert thread_state_manager.evidence.get_round_evidence(ch, tts) == []
        # Neither buffered nor persisted turn_traces may resurrect for this session
        assert get_turn_traces(session_id=f"{ch}:{tts}") == []
        with get_connection() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM turn_traces WHERE channel_id = ? AND thread_ts = ?;",
                (ch, tts),
            ).fetchone()[0]
            assert cnt == 0
    finally:
        flat_history_recorder.reset_paths()


def test_single_audit_event_no_thread_data_purged(tmp_path: Path):
    """DELETE /api/threads emits exactly one GDPR_THREAD_FORGOTTEN event and zero THREAD_DATA_PURGED."""
    from api.dependencies import verify_admin_basic_auth
    from main import app
    from services.audit_logger import audit_logger

    audit_dir = tmp_path / "audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit_logger.configure_paths(audit_dir=audit_dir)

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    target_ts = "1712345999.00777"
    flat_history_recorder.record_flat_history(
        channel_id="C_AUDIT",
        thread_ts=target_ts,
        initial_prompt="Audit event count test",
        messages=[{"role": "user", "content": "test"}],
    )

    client = TestClient(app)
    try:
        app.dependency_overrides[verify_admin_basic_auth] = lambda: "sec_admin"
        resp = client.delete(f"/api/threads/C_AUDIT/{target_ts}")
        assert resp.status_code == 200

        # Read the real audit log and verify single event
        from services.audit_logger import get_audit_trail

        events = [e for e in get_audit_trail(audit_dir=audit_dir) if e.get("event_type") == "GDPR_THREAD_FORGOTTEN"]
        assert len(events) == 1
        assert events[0]["target"] == f"C_AUDIT:{target_ts}"
        assert events[0]["status"] == "SUCCESS"
        assert events[0]["severity"] == "WARNING"
        purged_events = [e for e in get_audit_trail(audit_dir=audit_dir) if e.get("event_type") == "THREAD_DATA_PURGED"]
        assert len(purged_events) == 0
    finally:
        app.dependency_overrides.clear()
        flat_history_recorder.reset_paths()
        audit_logger.reset_paths()


def test_partial_erasure_continues_cleanup_and_aggregates_errors(tmp_path: Path):
    """Partial erasure: a failing hook + PermissionError on downloads must not abort remaining cleanup."""
    from core.paths import set_downloads_dir_override
    from services.retention_service import forget_thread, register_thread_purge_hook, unregister_thread_purge_hook

    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes"
    dl_dir = tmp_path / "downloads"
    flat_history_recorder.configure_paths(flat_dir)
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    set_downloads_dir_override(dl_dir)

    cid = "C_PARTIAL"
    tts = "1712346000.00111"
    try:
        # Set up flat history, notes, and downloads
        flat_history_recorder.record_flat_history(
            channel_id=cid, thread_ts=tts,
            initial_prompt="partial test",
            messages=[{"role": "user", "content": "data"}],
        )
        thread_notes_writer.save_thread_notes_to_disk(
            channel_id=cid, thread_ts=tts,
            initial_prompt="partial test",
            live_notes_text="notes",
            conclusion_text="conclusion",
            force=True,
        )
        dl_sub = get_thread_downloads_subdir(cid, tts, downloads_dir=dl_dir)
        dl_sub.mkdir(parents=True, exist_ok=True)
        (dl_sub / "file.txt").write_text("dl", encoding="utf-8")

        # Register a failing hook
        def failing_hook(cid_: str, tts_: str) -> None:
            raise RuntimeError("hook boom")

        register_thread_purge_hook("failing_hook", failing_hook)

        # Patch shutil.rmtree to fail for the downloads subdir
        import shutil as _shutil

        orig_rmtree = _shutil.rmtree

        def _failing_rmtree(path, *args, **kwargs):
            if "downloads" in str(path):
                raise PermissionError("simulated permission denied")
            return orig_rmtree(path, *args, **kwargs)

        with patch("services.retention_service.shutil.rmtree", side_effect=_failing_rmtree):
            result = forget_thread(cid, tts)

        assert result.is_complete is False
        assert result.status == "partial"
        assert result.deleted["downloads"] == 0
        assert "downloads" in result.errors
        assert "hook:failing_hook" in result.errors
        # flat_histories and thread_notes should still have been purged
        assert result.deleted["flat_histories"] == 1
        assert result.deleted["thread_notes"] == 2
    finally:
        unregister_thread_purge_hook("failing_hook")
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


def test_flat_history_unlink_failure_recorded_in_errors(tmp_path: Path):
    """An OSError on Path.unlink for a matched flat history file must produce a partial result."""
    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    cid = "C_UNLINK"
    tts = "1712346100.00222"
    try:
        hist_path = flat_history_recorder.record_flat_history(
            channel_id=cid, thread_ts=tts,
            initial_prompt="unlink fail test",
            messages=[{"role": "user", "content": "secret content here"}],
        )
        assert hist_path is not None

        orig_unlink = Path.unlink

        def _failing_unlink(self, *args, **kwargs):
            if self == hist_path:
                raise OSError("simulated unlink failure")
            return orig_unlink(self, *args, **kwargs)

        with patch("pathlib.Path.unlink", _failing_unlink):
            result = forget_thread(cid, tts)

        assert result.is_complete is False
        assert result.status == "partial"
        assert "flat_histories" in result.errors
        err_str = result.errors["flat_histories"]
        assert hist_path.name in err_str
        assert "secret content here" not in err_str
    finally:
        flat_history_recorder.reset_paths()


def test_rest_api_partial_erasure_returns_500_and_partial_failure_audit(tmp_path: Path):
    """REST API partial erasure returns HTTP 500 with status=partial and PARTIAL_FAILURE/CRITICAL audit."""
    from api.dependencies import verify_admin_basic_auth
    from main import app
    from services.retention_service import register_thread_purge_hook, unregister_thread_purge_hook

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    cid = "C_REST_PARTIAL"
    tts = "1712346200.00333"

    flat_history_recorder.record_flat_history(
        channel_id=cid, thread_ts=tts,
        initial_prompt="REST partial test",
        messages=[{"role": "user", "content": "data"}],
    )

    def failing_hook(cid_: str, tts_: str) -> None:
        raise RuntimeError("hook failure for REST partial")

    register_thread_purge_hook("rest_fail_hook", failing_hook)

    client = TestClient(app)
    try:
        app.dependency_overrides[verify_admin_basic_auth] = lambda: "sec_admin"
        with patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock) as mock_audit:
            resp = client.delete(f"/api/threads/{cid}/{tts}")

        assert resp.status_code == 500
        body = resp.json()
        assert body["status"] == "partial"
        assert body["channel_id"] == cid
        assert body["thread_ts"] == tts
        assert "hook:rest_fail_hook" in body["errors"]
        assert body["deleted"]["flat_histories"] == 1

        mock_audit.assert_awaited_once()
        assert mock_audit.call_args.kwargs["event_type"] == "GDPR_THREAD_FORGOTTEN"
        assert mock_audit.call_args.kwargs["status"] == "PARTIAL_FAILURE"
        assert mock_audit.call_args.kwargs["severity"] == "CRITICAL"
        assert mock_audit.call_args.kwargs["target"] == f"{cid}:{tts}"
    finally:
        unregister_thread_purge_hook("rest_fail_hook")
        app.dependency_overrides.clear()
        flat_history_recorder.reset_paths()


@pytest.mark.anyio
async def test_slash_forget_thread_partial_erasure(tmp_path: Path):
    """Slack /forget_thread partial erasure returns ok=False, status=partial, and posts warning."""
    from core.models import ActionDirective
    from orchestration.stages.directive_handlers import handle_slash_directives
    from orchestration.turn_pipeline import TurnContext, TurnInput
    from services.retention_service import register_thread_purge_hook, unregister_thread_purge_hook

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    cid = "C_SLASH_PARTIAL"
    tts = "1712346300.00444"

    flat_history_recorder.record_flat_history(
        channel_id=cid, thread_ts=tts,
        initial_prompt="slash partial test",
        messages=[{"role": "user", "content": "data"}],
    )

    def failing_hook(cid_: str, tts_: str) -> None:
        raise RuntimeError("slash hook failure")

    register_thread_purge_hook("slash_fail_hook", failing_hook)

    post_sys_mock = AsyncMock()
    try:
        ctx = TurnContext(
            input=TurnInput(channel_id=cid, thread_ts=tts, raw_text="/forget_thread", user_id="U_ADMIN")
        )
        ctx.actions = [ActionDirective(name="forget_thread", origin="slash")]
        with (
            patch("core.config.is_slack_admin", return_value=True),
            patch("services.audit_logger.log_audit_event_async", new_callable=AsyncMock) as mock_audit,
        ):
            res = await handle_slash_directives(
                ctx, SimpleNamespace(is_stop=False, actions=ctx.actions), post_sys_mock
            )

        assert res is not None
        assert res["ok"] is False
        assert res["halted"] is True
        assert res["action"] == "forget_thread"
        assert res["status"] == "partial"
        assert "hook:slash_fail_hook" in res["errors"]

        mock_audit.assert_awaited_once()
        assert mock_audit.call_args.kwargs["status"] == "PARTIAL_FAILURE"
        assert mock_audit.call_args.kwargs["severity"] == "CRITICAL"

        # Verify the partial warning was posted (not the "all permanently deleted" message)
        post_sys_mock.assert_awaited()
        posted_text = post_sys_mock.call_args.kwargs.get("text", "")
        assert "Partial Thread Data Erasure" in posted_text
        assert "slash_fail_hook" in posted_text
    finally:
        unregister_thread_purge_hook("slash_fail_hook")
        flat_history_recorder.reset_paths()


def test_dead_action_py_removed_skill_registry_intact():
    """The forget_thread skill has no action_handler after action.py removal, but registry stays intact."""
    from core.registry import get_skill_registry

    skill_registry = get_skill_registry()
    skill_registry.reload()
    skill_def = skill_registry.get("forget_thread")
    assert skill_def is not None
    assert skill_def.action_handler is None
    assert skill_def.requires_admin is True
    assert len(skill_registry.list_skills()) >= 28


# ---------------------------------------------------------------------------
# DA1-15 (DEEP-219) required tests: event-loop drain hooks cancel/await live
# tasks before the DB/file purge; drain errors surface as PARTIAL_FAILURE.
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_da1_15_drain_hook_cancels_live_task_before_purge(tmp_path: Path):
    """Positive: a live task is cancelled and finished before deletion completes; zero re-population."""
    import asyncio

    from services.retention_service import (
        execute_gdpr_thread_erasure,
        register_thread_drain_hook,
        unregister_thread_drain_hook,
    )

    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes"
    dl_dir = tmp_path / "downloads"
    flat_history_recorder.configure_paths(flat_dir)
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    set_downloads_dir_override(dl_dir)

    cid = "C_DRAIN_POS"
    tts = "1712346200.00333"
    cancelled: list[bool] = []
    repopulated: list[bool] = []

    async def live_task() -> None:
        try:
            await asyncio.sleep(5)
            repopulated.append(True)  # would re-populate state after deletion if not cancelled
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    task = asyncio.create_task(live_task())

    async def drain(c: str, t: str, caller_task) -> None:
        if task is not caller_task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    register_thread_drain_hook("test_drain_pos", drain)
    try:
        result = await execute_gdpr_thread_erasure(
            cid, tts, actor={"type": "admin_user", "id": "U_ADMIN"}
        )
        assert result.is_complete is True
        assert result.status == "forgotten"
        assert result.errors == {}
        assert task.done() is True
        assert cancelled == [True]  # cancelled before it could re-populate
        assert repopulated == []  # zero re-population after cancellation
    finally:
        unregister_thread_drain_hook("test_drain_pos")
        if not task.done():
            task.cancel()
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


@pytest.mark.anyio
async def test_da1_15_failing_drain_hook_surfaces_partial_failure(tmp_path: Path):
    """Negative: a failing drain hook still allows DB/file purge but reports PARTIAL_FAILURE."""
    from services.retention_service import (
        execute_gdpr_thread_erasure,
        register_thread_drain_hook,
        unregister_thread_drain_hook,
    )

    flat_dir = tmp_path / "flat"
    flat_history_recorder.configure_paths(flat_dir)
    set_downloads_dir_override(tmp_path / "downloads")
    cid = "C_DRAIN_NEG"
    tts = "1712346300.00444"

    async def bad_drain(c: str, t: str, caller_task) -> None:
        raise RuntimeError("drain boom")

    register_thread_drain_hook("bad_drain", bad_drain)
    try:
        result = await execute_gdpr_thread_erasure(
            cid, tts, actor={"type": "admin_user", "id": "U_ADMIN"}, drain_timeout=2.0
        )
        # DB/file purge still executed...
        assert result.deleted.get("thread_sessions") is not None
        # ...but the drain error surfaces as partial failure.
        assert result.is_complete is False
        assert result.status == "partial"
        assert "drain:bad_drain" in result.errors
        assert "RuntimeError" in result.errors["drain:bad_drain"]
    finally:
        unregister_thread_drain_hook("bad_drain")
        flat_history_recorder.reset_paths()
        set_downloads_dir_override(None)


@pytest.mark.anyio
async def test_da1_15_drain_timeout_surfaces_partial_failure(tmp_path: Path):
    """Negative: a slow drain hook exceeding drain_timeout surfaces as drain:timeout PARTIAL_FAILURE."""
    import asyncio

    from services.retention_service import (
        execute_gdpr_thread_erasure,
        register_thread_drain_hook,
        unregister_thread_drain_hook,
    )

    flat_history_recorder.configure_paths(tmp_path / "flat")
    set_downloads_dir_override(tmp_path / "downloads")
    cid = "C_DRAIN_TIMEOUT"
    tts = "1712346400.00555"

    async def slow_drain(c: str, t: str, caller_task) -> None:
        await asyncio.sleep(5)

    register_thread_drain_hook("slow_drain", slow_drain)
    try:
        result = await execute_gdpr_thread_erasure(
            cid, tts, actor={"type": "admin_user", "id": "U_ADMIN"}, drain_timeout=0.05
        )
        assert result.is_complete is False
        assert result.status == "partial"
        assert "drain:timeout" in result.errors
        assert "TimeoutError" in result.errors["drain:timeout"]
    finally:
        unregister_thread_drain_hook("slow_drain")
        flat_history_recorder.reset_paths()
        set_downloads_dir_override(None)


def test_deep230_delayed_disk_writers_blocked_after_erasure_epoch_bump(tmp_path: Path):
    """Negative (DEEP-230 / T-2.6): forget_thread bumps the thread erasure epoch; afterwards
    save_thread_notes_to_disk / record_flat_history called with the STALE captured epoch abort
    and write zero bytes (no resurrected .md files). Positive control: the current epoch writes."""
    from core.thread_locks import get_thread_erasure_epoch, reset_thread_io_locks

    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes"
    dl_dir = tmp_path / "downloads"
    flat_history_recorder.configure_paths(flat_dir)
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    set_downloads_dir_override(dl_dir)

    cid = "C_DEEP230_EPOCH"
    tts = "1712346600.00777"
    try:
        reset_thread_io_locks()
        # Seed real on-disk artifacts for the thread
        out = thread_notes_writer.save_thread_notes_to_disk(cid, tts, initial_prompt="Topic", live_notes_text="notes")
        assert out
        written = flat_history_recorder.record_flat_history(
            cid, tts, initial_prompt="Topic", messages=[{"role": "user", "content": "hi"}]
        )
        assert written is not None
        assert list(notes_dir.glob("*.md"))
        assert list(flat_dir.glob("*.md"))

        epoch_before = get_thread_erasure_epoch(cid, tts)
        assert epoch_before == 0
        result = forget_thread(cid, tts)
        assert result.is_complete is True
        epoch_after = get_thread_erasure_epoch(cid, tts)
        assert epoch_after == epoch_before + 1
        # Erasure deleted the files
        assert list(notes_dir.glob("*.md")) == []
        assert list(flat_dir.glob("*.md")) == []

        # Delayed writers holding the STALE epoch abort with zero bytes written
        out_stale = thread_notes_writer.save_thread_notes_to_disk(
            cid, tts, initial_prompt="Topic", live_notes_text="resurrected",
            expected_erasure_epoch=epoch_before,
        )
        assert out_stale == {}
        assert list(notes_dir.glob("*.md")) == []
        res_stale = flat_history_recorder.record_flat_history(
            cid, tts, initial_prompt="Topic",
            messages=[{"role": "user", "content": "resurrected"}],
            expected_erasure_epoch=epoch_before,
        )
        assert res_stale is None
        assert list(flat_dir.glob("*.md")) == []

        # Positive control: a writer capturing the CURRENT epoch writes normally
        out_fresh = thread_notes_writer.save_thread_notes_to_disk(
            cid, tts, initial_prompt="Topic", live_notes_text="fresh",
            expected_erasure_epoch=epoch_after,
        )
        assert out_fresh
        assert list(notes_dir.glob("*.md"))
    finally:
        reset_thread_io_locks()
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)



@pytest.mark.anyio
async def test_r4_async_flat_history_write_aborted_by_concurrent_erasure(tmp_path: Path):
    """Positive (R-4 / DEEP-230 follow-up): async_record_flat_history with NO explicit
    expected_erasure_epoch must capture get_thread_erasure_epoch BEFORE asyncio.to_thread,
    so a concurrent forget_thread bumping the epoch makes the worker abort — zero .md files
    are re-created on disk after erasure."""
    import asyncio

    from core.thread_locks import get_thread_io_lock, get_thread_erasure_epoch, reset_thread_io_locks

    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes"
    dl_dir = tmp_path / "downloads"
    flat_history_recorder.configure_paths(flat_dir)
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    set_downloads_dir_override(dl_dir)

    cid = "C_R4_RACE"
    tts = "1712346600.00999"
    try:
        reset_thread_io_locks()
        # Seed an on-disk artifact so the erasure has something to delete
        written = flat_history_recorder.record_flat_history(
            cid, tts, initial_prompt="Topic", messages=[{"role": "user", "content": "hi"}]
        )
        assert written is not None
        assert list(flat_dir.glob("*.md"))
        assert get_thread_erasure_epoch(cid, tts) == 0

        # Hold the per-thread I/O lock in THIS thread so the async writer's worker blocks
        # inside record_flat_history after the epoch was captured.
        lock = get_thread_io_lock(cid, tts)
        lock.acquire()
        try:
            task = asyncio.create_task(
                flat_history_recorder.async_record_flat_history(
                    cid,
                    tts,
                    initial_prompt="Topic",
                    messages=[{"role": "assistant", "content": "resurrected"}],
                )
            )
            # Let the coroutine capture epoch 0 and the worker block on the I/O lock
            await asyncio.sleep(0.2)
            assert list(flat_dir.glob("*.md"))  # still only the original file

            # Concurrent GDPR erasure bumps the epoch (same-thread RLock re-entry lets
            # forget_thread proceed and delete the files despite the held lock)
            result = forget_thread(cid, tts)
            assert result.is_complete is True
            assert get_thread_erasure_epoch(cid, tts) == 1
            assert list(flat_dir.glob("*.md")) == []
        finally:
            lock.release()

        out = await task
        assert out is None  # captured epoch 0 != current epoch 1 -> write aborted
        assert list(flat_dir.glob("*.md")) == []  # zero .md re-created on disk
    finally:
        reset_thread_io_locks()
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


def test_r4_erasure_epoch_read_is_zero_allocation_on_miss():
    """Boundary (R-4): get_thread_erasure_epoch on a cache miss returns 0 WITHOUT inserting
    into the bounded _THREAD_ERASURE_EPOCHS registry — 3,000 misses leave the registry holding
    only the real bumped entry and never evict it."""
    from core.thread_locks import (
        _THREAD_ERASURE_EPOCHS,
        bump_thread_erasure_epoch,
        get_thread_erasure_epoch,
        reset_thread_io_locks,
    )

    reset_thread_io_locks()
    try:
        assert bump_thread_erasure_epoch("C_BUMP", "1.0") == 1
        for i in range(3000):
            assert get_thread_erasure_epoch("C_NEW", f"{i}") == 0
        # No zero-insertion on miss: the registry holds ONLY the bumped entry
        assert len(_THREAD_ERASURE_EPOCHS) == 1
        assert ("C_NEW", "0") not in _THREAD_ERASURE_EPOCHS
        # The real bumped epoch was not evicted by the 3,000 reads
        assert get_thread_erasure_epoch("C_BUMP", "1.0") == 1
    finally:
        reset_thread_io_locks()


def test_r4_io_lock_never_evicts_cross_thread_held_lock():
    """Boundary (R-4): get_thread_io_lock must never evict an RLock held by ANOTHER thread
    (RLock._is_owned() only reports the calling thread). Flood the registry past capacity
    while a worker thread holds one thread's lock — the held lock object survives and is
    still returned for that thread."""
    import threading

    from core.thread_locks import (
        _THREAD_IO_LOCKS,
        _THREAD_IO_LOCKS_MAX,
        get_thread_io_lock,
        reset_thread_io_locks,
    )

    reset_thread_io_locks()
    held = get_thread_io_lock("C_HELD", "1.0")
    acquired = threading.Event()
    release = threading.Event()

    def _worker() -> None:
        held.acquire()
        acquired.set()
        release.wait(10.0)
        held.release()

    worker = threading.Thread(target=_worker)
    worker.start()
    try:
        assert acquired.wait(10.0)
        for i in range(_THREAD_IO_LOCKS_MAX + 10):
            get_thread_io_lock("C_FLOOD", f"{i}.0")
        assert len(_THREAD_IO_LOCKS) <= _THREAD_IO_LOCKS_MAX  # registry stays bounded
        assert ("C_HELD", "1.0") in _THREAD_IO_LOCKS  # cross-thread held lock NOT evicted
        assert get_thread_io_lock("C_HELD", "1.0") is held  # same RLock object still returned
    finally:
        release.set()
        worker.join(10.0)
        reset_thread_io_locks()


@pytest.mark.anyio
async def test_t24_erasure_mid_llm_aborts_thread_notes_update(tmp_path: Path):
    """Plan 299 (T-2.4) negative: a GDPR erasure landing while generate_thread_notes is in
    flight (epoch bumped inside the mocked LLM call) must abort update_notes_for_thread
    before any Slack note post, DB note-state update, or disk persist — zero Slack posts
    and zero .md files after the erasure."""
    from agents.thread_notes_agent import (
        get_thread_note_content,
        reset_thread_notes,
        update_notes_for_thread,
    )
    from core.thread_locks import bump_thread_erasure_epoch, reset_thread_io_locks

    notes_dir = tmp_path / "notes"
    thread_notes_writer.configure_paths(thread_notes_dir=notes_dir)
    cid, tts = "C_T24_NOTES_ERASE", "1712346600.00888"
    reset_thread_notes()
    reset_thread_io_locks()
    posts: list[dict] = []

    async def _fake_post_thread_note(**kwargs):
        posts.append(kwargs)
        return {"ok": True, "ts": "1.1"}

    async def _erasing_generate_thread_notes(*args, **kwargs):
        # GDPR erasure lands while the scribe LLM call is in flight
        bump_thread_erasure_epoch(cid, tts)
        return (
            "Synthesis notes that must never be posted",
            {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        )

    try:
        with (
            patch(
                "agents.thread_notes_agent.fetch_thread_history",
                new_callable=AsyncMock,
                return_value=[{"role": "user", "content": "hi"}],
            ),
            patch(
                "agents.thread_notes_agent.generate_thread_notes",
                new=AsyncMock(side_effect=_erasing_generate_thread_notes),
            ),
            patch(
                "agents.thread_notes_agent.post_thread_note",
                new=AsyncMock(side_effect=_fake_post_thread_note),
            ),
            patch("agents.thread_notes_agent.update_thread_note", new_callable=AsyncMock) as mock_update,
        ):
            res = await update_notes_for_thread(cid, tts, is_completed=False)

        assert res.get("ok") is False
        assert res.get("reason") == "thread_erased_mid_update"
        assert posts == [], "no Slack note post may follow an erasure"
        mock_update.assert_not_awaited()
        assert get_thread_note_content(cid, tts) is None, "DB note state must stay untouched"
        assert list(notes_dir.glob("*.md")) == [], "no .md file may be persisted after erasure"
    finally:
        reset_thread_notes()
        reset_thread_io_locks()
        thread_notes_writer.reset_paths()
