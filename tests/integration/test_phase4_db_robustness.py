"""Phase 4 regression tests: DA-205 (RAG manifest consistency), DA-206 (off-loop serialized
writer), DA-207 (tombstone, no orphaned thread_context), DA-208 (BaseException rollback)."""

import asyncio
import os
import time

import pytest

from core.database import db_manager, get_connection, get_db_transaction, run_db_write
from orchestration.thread_state import thread_state_manager


# ---------- DA-208 ----------


def test_da208_base_exception_rolls_back_and_connection_stays_usable():
    class Boom(BaseException):
        pass

    with pytest.raises(Boom):
        with get_db_transaction(immediate=True) as conn:
            conn.execute("INSERT INTO event_dedup (event_id, received_at) VALUES ('da208_a', 1.0)")
            raise Boom()

    # The outer connection must not be stuck in an open transaction; next write works
    with get_db_transaction(immediate=True) as conn:
        assert conn.in_transaction is True  # we are inside the new transaction
        conn.execute("INSERT INTO event_dedup (event_id, received_at) VALUES ('da208_b', 1.0)")
    with get_connection() as conn:
        assert conn.in_transaction is False
        rows = conn.execute(
            "SELECT event_id FROM event_dedup WHERE event_id LIKE 'da208%' ORDER BY event_id"
        ).fetchall()
    assert [r[0] for r in rows] == ["da208_b"]  # the Boom write was rolled back


def test_da208_nested_savepoint_base_exception_rolls_back_to_savepoint():
    class Boom(BaseException):
        pass

    with get_db_transaction(immediate=True) as conn:
        conn.execute("INSERT INTO event_dedup (event_id, received_at) VALUES ('da208_outer', 1.0)")
        with pytest.raises(Boom):
            with get_db_transaction(immediate=True) as inner:
                inner.execute("INSERT INTO event_dedup (event_id, received_at) VALUES ('da208_inner', 1.0)")
                raise Boom()
        # outer transaction still usable after inner BaseException
        conn.execute("INSERT INTO event_dedup (event_id, received_at) VALUES ('da208_after', 1.0)")

    with get_connection() as conn:
        rows = conn.execute(
            "SELECT event_id FROM event_dedup WHERE event_id LIKE 'da208_%' ORDER BY event_id"
        ).fetchall()
    assert [r[0] for r in rows] == ["da208_after", "da208_outer"]


# ---------- DA-207 ----------


def test_da207_empty_session_becomes_tombstone_and_pruner_removes_context_too():
    from orchestration.state.context_store import ThreadContextStore
    from orchestration.state.discussion_store import DiscussionStateStore
    from services.retention_service import prune_expired_records

    ch, ts = "C_DA207", "1700006000.0001"
    ds = DiscussionStateStore()
    cs = ThreadContextStore()
    ds.set_remaining_agents(ch, ts, ["agent-10001"])
    cs.set_language(ch, ts, "hr")

    # Round completion clears all discussion fields -> must tombstone, not DELETE
    ds.clear_remaining_agents(ch, ts)
    with get_connection() as conn:
        row = conn.execute(
            "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
        ).fetchone()
    assert row is not None and row[0] == "completed"

    # Plan 305: the TTL cleanup is RAM-only — the tombstoned thread_sessions row and its
    # thread_context row SURVIVE cleanup_expired_threads (no SQLite DELETE on the 1h cutoff).
    thread_state_manager.cleanup_expired_threads(ttl_seconds=0)
    with get_connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
            ).fetchone()
            is not None
        )
        assert (
            conn.execute(
                "SELECT 1 FROM thread_context WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
            ).fetchone()
            is not None
        )

    # Multi-day retention removes tombstoned thread_sessions and thread_context together once
    # last_activity is aged past retention_thread_sessions_days.
    aged = time.time() - (2 * 86400.0)
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
            (aged, ch, ts),
        )
    counts = prune_expired_records(retention_thread_sessions_days=1)
    with get_connection() as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
            ).fetchone()
            is None
        )
        assert (
            conn.execute(
                "SELECT 1 FROM thread_context WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
            ).fetchone()
            is None
        )
    assert counts.get("thread_sessions", 0) >= 1


# ---------- DA-206 ----------


@pytest.mark.anyio
async def test_da206_run_db_write_serializes_off_loop_and_event_loop_stays_responsive():
    db_manager.start_writer()
    try:
        def slow_write(conn):
            time.sleep(0.4)  # hold the writer thread's write transaction
            conn.execute("INSERT OR IGNORE INTO event_dedup (event_id, received_at) VALUES ('da206_slow', 1.0)")
            return True

        write_task = asyncio.create_task(run_db_write(slow_write))
        await asyncio.sleep(0)  # let the writer pick up the slow write

        # While the writer is busy, the event loop must remain responsive (not blocked on SQLite)
        t0 = time.monotonic()
        await asyncio.sleep(0.05)
        loop_stall_ms = (time.monotonic() - t0) * 1000.0
        assert loop_stall_ms < 200.0

        # An async dedup claim goes through the same serialized writer and succeeds exactly once
        from adapters.slack.events import PROCESSED_EVENTS

        assert await PROCESSED_EVENTS.claim_event_async(("C_DA206", "1700007000.0001")) is True
        assert await PROCESSED_EVENTS.claim_event_async(("C_DA206", "1700007000.0001")) is False

        assert await write_task is True
    finally:
        db_manager.stop_writer()
    with get_connection() as conn:
        row = conn.execute(
            "SELECT 1 FROM event_dedup WHERE event_id = ?", ("C_DA206:1700007000.0001",)
        ).fetchone()
    assert row is not None


@pytest.mark.anyio
async def test_dar03_cancelled_writer_caller_does_not_kill_writer_thread():
    """DAR-03: cancelling an awaited run_db_write call must not raise InvalidStateError in
    _writer_loop or kill the writer thread for subsequent queued callers."""
    db_manager.start_writer()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    try:
        def slow_first(conn):
            loop.call_soon_threadsafe(started.set)
            time.sleep(0.25)
            return "first"

        def second_write(conn):
            conn.execute("INSERT OR IGNORE INTO event_dedup (event_id, received_at) VALUES ('dar03_ok', 1.0)")
            return "second"

        t1 = asyncio.create_task(run_db_write(slow_first))
        await started.wait()
        t2 = asyncio.create_task(run_db_write(second_write))
        await asyncio.sleep(0)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1

        # Wait for t2: writer thread must still be alive and complete t2 cleanly
        assert await asyncio.wait_for(t2, timeout=3.0) == "second"
        assert db_manager._writer_thread is not None and db_manager._writer_thread.is_alive()
    finally:
        db_manager.stop_writer()
    with get_connection() as conn:
        row = conn.execute("SELECT 1 FROM event_dedup WHERE event_id = 'dar03_ok'").fetchone()
    assert row is not None


@pytest.mark.anyio
async def test_dar12_hitl_and_thread_stop_write_paths_stay_off_event_loop():
    """DAR-12: approve_hitl_request_async and request_stop_async run through the serialized
    off-loop DB writer so the event loop remains responsive even during write contention."""
    from services.hitl import approve_hitl_request_async, register_hitl_request

    db_manager.start_writer()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()
    try:
        req = register_hitl_request(
            channel_id="C_DAR12",
            thread_ts="1700007100.0001",
            agent_name="agent-10001",
            skill_name="mcp_mock_db",
            fn_name="drop_table",
            fn_args={"table": "tmp"},
            initiator_user_id="U_INIT",
        )

        def hold_writer(conn):
            loop.call_soon_threadsafe(started.set)
            time.sleep(0.25)
            return True

        blocker = asyncio.create_task(run_db_write(hold_writer))
        await started.wait()

        t0 = time.monotonic()
        approve_task = asyncio.create_task(approve_hitl_request_async(req.request_id))
        stop_task = asyncio.create_task(thread_state_manager.request_stop_async("C_DAR12", "1700007100.0001"))
        # Calling/creating async off-loop writes must return to the event loop immediately (< 50 ms)
        await asyncio.sleep(0.01)
        dispatch_elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert dispatch_elapsed_ms < 50.0

        assert await blocker is True
        approved = await approve_task
        assert approved is not None and approved.status == "APPROVED"
        await stop_task
        assert thread_state_manager.is_stopped("C_DAR12", "1700007100.0001") is True
    finally:
        db_manager.stop_writer()
        thread_state_manager.cleanup_thread("C_DAR12", "1700007100.0001")


# ---------- DA-205 ----------


@pytest.mark.anyio
async def test_da205_manifest_consistency_check_invalidates_missing_chunks(tmp_path):
    from services.rag.manifest_manager import ManifestManager
    from services.rag.sync_engine import SyncReconciliationEngine
    from services.rag.vector_store import VectorStore

    manifest_mgr = ManifestManager(manifest_path=tmp_path / "manifest.json")
    manifest_mgr.record_document(
        rel_doc_id="shared/overview.md",
        agent_id="",
        sha256="abc",
        mtime=1.0,
        chunk_ids=["overview_c001", "overview_c002"],
    )
    manifest_mgr.save()
    store = VectorStore(db_dir=tmp_path / "lancedb")  # empty: no chunks exist

    engine = SyncReconciliationEngine(
        knowledge_dir=tmp_path / "knowledge",
        manifest_manager=manifest_mgr,
        store=store,
    )
    stats = await engine.verify_manifest_consistency()
    assert stats["checked"] == 1
    assert stats["invalidated"] == 1
    assert manifest_mgr.get_record("shared/overview.md") is None  # invalidated for re-index


@pytest.mark.anyio
async def test_da205_mid_swap_failure_invalidates_manifest_and_reindexes(tmp_path):
    """DA-205: if the modified-doc swap fails AFTER old chunks were deleted, the manifest
    entry is invalidated so the next reconcile re-indexes the doc as new."""
    from services.rag.config import EMBEDDING_DIM
    from services.rag.document_parser import DocumentParser
    from services.rag.manifest_manager import ManifestManager
    from services.rag.sync_engine import SyncReconciliationEngine
    from services.rag.vector_store import VectorStore

    knowledge_dir = tmp_path / "knowledge" / "shared"
    knowledge_dir.mkdir(parents=True)
    doc = knowledge_dir / "overview.md"
    v1_text = (
        "# Overview\n\n"
        "Original content for indexing. " * 8
    )
    doc.write_text(v1_text, encoding="utf-8")

    manifest_mgr = ManifestManager(manifest_path=tmp_path / "manifest.json")
    VectorStore(db_dir=tmp_path / "lancedb")

    class _FakeEmbedder:
        async def get_embeddings(self, texts):
            return [[0.02] * EMBEDDING_DIM for _ in texts]

    embedder = _FakeEmbedder()

    class _FlakyStore(VectorStore):
        """Fails insert_chunks once, after old chunks were already deleted."""

        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.fail_insert = False

        def insert_chunks(self, chunks, vectors, rebuild_index=True):
            if self.fail_insert:
                raise RuntimeError("vector store write failed mid-swap")
            return super().insert_chunks(chunks, vectors, rebuild_index=rebuild_index)

    flaky_store = _FlakyStore(db_dir=tmp_path / "lancedb2")
    engine = SyncReconciliationEngine(
        knowledge_dir=tmp_path / "knowledge",
        manifest_manager=manifest_mgr,
        store=flaky_store,
        parser=DocumentParser(),
        embedder=embedder,
    )

    stats1 = await engine.reconcile()
    assert stats1["new"] == 1
    assert manifest_mgr.get_record("shared/overview.md") is not None

    # Modify the doc; make the post-delete insert fail
    doc.write_text("# Overview v2\n\n" + "Completely new replacement content. " * 8, encoding="utf-8")
    os.utime(doc, (time.time() + 5, time.time() + 5))  # ensure mtime fastpath notices the change
    flaky_store.fail_insert = True
    stats2 = await engine.reconcile()
    assert stats2["modified"] == 0  # swap failed
    assert stats2["errors"], "expected a recorded modify error"
    # Mid-swap failure after old-chunk deletion -> manifest invalidated in memory AND on disk (DAR-11)
    assert manifest_mgr.get_record("shared/overview.md") is None
    fresh_disk_mgr = ManifestManager(manifest_path=tmp_path / "manifest.json")
    assert fresh_disk_mgr.get_record("shared/overview.md") is None

    # Next reconcile treats the doc as new and re-indexes it
    flaky_store.fail_insert = False
    stats3 = await engine.reconcile()
    assert stats3["new"] == 1
    rec = manifest_mgr.get_record("shared/overview.md")
    assert rec is not None and rec["sha256"] != "abc"
