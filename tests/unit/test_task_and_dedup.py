import asyncio
import time
from unittest.mock import patch
import pytest

from adapters.slack.events import EventDeduplicationCache
from core.task_utils import safe_create_task, _ACTIVE_TASKS


def test_dedup_cache_partial_eviction_when_maxsize_exceeded():
    # Cache with maxsize=10
    cache = EventDeduplicationCache(ttl_seconds=3600.0, maxsize=10)

    # Insert 10 events with increasing timestamps
    base_time = time.time()
    for i in range(10):
        cache[f"event_{i}"] = base_time + i

    assert len(cache) == 10

    # Insert 11th item: this exceeds maxsize (11 > 10)
    # Old behavior would wipe entire dict (len -> 1).
    # New behavior evicts oldest 20% (max(1, int(11 * 0.2)) = 2 items).
    cache["event_10"] = base_time + 10

    # 11 - 2 = 9 items remain
    assert len(cache) == 9
    # Oldest items (event_0, event_1) were evicted
    assert "event_0" not in cache
    assert "event_1" not in cache
    # Recent items are safely retained
    assert "event_2" in cache
    assert "event_9" in cache
    assert "event_10" in cache


@pytest.mark.anyio
async def test_safe_create_task_lifecycle_normal():
    initial_count = len(_ACTIVE_TASKS)

    async def normal_task():
        await asyncio.sleep(0.01)
        return "done"

    task = safe_create_task(normal_task(), name="test_normal")
    assert task in _ACTIVE_TASKS
    assert len(_ACTIVE_TASKS) == initial_count + 1

    await task
    # Allow callback to run
    await asyncio.sleep(0.01)

    assert task not in _ACTIVE_TASKS
    assert len(_ACTIVE_TASKS) == initial_count


@pytest.mark.anyio
async def test_safe_create_task_exception_logged():
    initial_count = len(_ACTIVE_TASKS)

    async def failing_task():
        await asyncio.sleep(0.01)
        raise RuntimeError("Controlled test exception in background task")

    with patch("core.task_utils.logger.error") as mock_logger_error:
        task = safe_create_task(failing_task(), name="test_failing")
        assert task in _ACTIVE_TASKS

        # Await with gather/suppress or try/except
        try:
            await task
        except RuntimeError:
            pass

        await asyncio.sleep(0.01)

        # Verified strong reference cleaned up
        assert task not in _ACTIVE_TASKS
        assert len(_ACTIVE_TASKS) == initial_count

        # Verified logger intercepted and logged the error
        mock_logger_error.assert_called_once()
        assert "Controlled test exception" in str(mock_logger_error.call_args)
        assert "test_failing" in str(mock_logger_error.call_args)


def test_da1_12_thread_ingress_locks_bounded_and_resettable():
    """DA1-12 (DEEP-218): the per-thread ingress lock registry is bounded (evicts oldest entries at
    the cap) and reset_thread_ingress_locks() clears it for test isolation."""
    from core.thread_locks import (
        _THREAD_INGRESS_LOCKS,
        _THREAD_INGRESS_LOCKS_MAX,
        get_thread_ingress_lock,
        reset_thread_ingress_locks,
    )

    reset_thread_ingress_locks()
    try:
        first = get_thread_ingress_lock("C_A", "1.1")
        assert get_thread_ingress_lock("C_A", "1.1") is first  # same lock returned
        for i in range(_THREAD_INGRESS_LOCKS_MAX + 10):
            get_thread_ingress_lock("C_X", f"{i}.0")
        assert len(_THREAD_INGRESS_LOCKS) <= _THREAD_INGRESS_LOCKS_MAX
        # The original entry may have been evicted under pressure, but the registry stays bounded
        get_thread_ingress_lock("C_B", "2.2")
        assert len(_THREAD_INGRESS_LOCKS) <= _THREAD_INGRESS_LOCKS_MAX
    finally:
        reset_thread_ingress_locks()
    assert len(_THREAD_INGRESS_LOCKS) == 0


@pytest.mark.anyio
async def test_da1_12_thread_ingress_lock_serializes_concurrent_holders():
    """DA1-12: two coroutines acquiring the same thread's ingress lock never overlap."""
    from core.thread_locks import get_thread_ingress_lock, reset_thread_ingress_locks

    reset_thread_ingress_locks()
    lock = get_thread_ingress_lock("C_SER", "3.3")
    order: list[str] = []

    async def holder(name: str, delay: float) -> None:
        async with lock:
            order.append(f"{name}-in")
            await asyncio.sleep(delay)
            order.append(f"{name}-out")

    try:
        await asyncio.gather(holder("a", 0.05), holder("b", 0.0))
        # Strict serialization: one holder fully inside before the other enters
        assert order in (["a-in", "a-out", "b-in", "b-out"], ["b-in", "b-out", "a-in", "a-out"])
    finally:
        reset_thread_ingress_locks()


@pytest.mark.anyio
async def test_deep230_erased_event_tombstone_blocks_retry_replay_and_pii(tmp_path):
    """Negative (DEEP-230 / T-2.6): after forget_thread, the raw PII-bearing event_id is gone
    from event_dedup, an opaque SHA-256 tombstone row remains (channel/thread NULLed), and a
    Slack X-Slack-Retry-Num replay of the same event still dedups (claim returns False)."""
    from adapters.slack.events import PROCESSED_EVENTS
    from core.database import get_connection
    from core.paths import set_downloads_dir_override
    from core.thread_locks import make_erased_event_tombstone_id
    from services import flat_history_recorder, thread_notes_writer
    from services.retention_service import forget_thread

    cid, tts = "C1", "1700.001"
    event_id = "C1:1700.001"
    tombstone = make_erased_event_tombstone_id(event_id)

    flat_history_recorder.configure_paths(tmp_path / "flat")
    thread_notes_writer.configure_paths(thread_notes_dir=tmp_path / "notes")
    set_downloads_dir_override(tmp_path / "downloads")
    try:
        claimed = await PROCESSED_EVENTS.claim_event_async(event_id, thread_ts=tts)
        assert claimed is True
        # Sanity: an immediate duplicate claim is rejected
        assert await PROCESSED_EVENTS.claim_event_async(event_id, thread_ts=tts) is False

        result = forget_thread(cid, tts)
        assert result.is_complete is True

        with get_connection() as conn:
            scoped = conn.execute(
                "SELECT COUNT(*) AS n FROM event_dedup WHERE channel_id = ? AND thread_ts = ?",
                (cid, tts),
            ).fetchone()
            assert scoped["n"] == 0  # zero thread-scoped rows remain
            raw = conn.execute(
                "SELECT COUNT(*) AS n FROM event_dedup WHERE event_id = ?", (event_id,)
            ).fetchone()
            assert raw["n"] == 0  # raw PII-bearing event_id hard-gone
            tomb = conn.execute(
                "SELECT event_id, channel_id, thread_ts FROM event_dedup WHERE event_id = ?",
                (tombstone,),
            ).fetchone()
            assert tomb is not None  # opaque tombstone remains for dedup
            assert tomb["channel_id"] is None and tomb["thread_ts"] is None
            assert event_id not in tomb["event_id"]  # raw id not recoverable from the hash

        # Slack retry replay of the erased event is still a duplicate (tombstone hit)
        assert await PROCESSED_EVENTS.claim_event_async(event_id, thread_ts=tts) is False
        assert event_id in PROCESSED_EVENTS  # __contains__ honors the tombstone too
    finally:
        PROCESSED_EVENTS.pop(event_id)
        PROCESSED_EVENTS.pop(tombstone)
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


@pytest.mark.anyio
async def test_r4_event_dedup_fallback_row_tombstoned_with_received_at(tmp_path):
    """Positive (R-4 / DEEP-230 follow-up): a fallback event_dedup row keyed by
    event_id = "channel:thread" (channel_id/thread_ts NULL, written via __setitem__) is
    tombstoned uniformly by forget_thread instead of hard-deleted: result.deleted["event_dedup"]
    counts it and the opaque tombstone row retains the original received_at."""
    from adapters.slack.events import PROCESSED_EVENTS
    from core.database import get_connection
    from core.paths import set_downloads_dir_override
    from core.thread_locks import make_erased_event_tombstone_id
    from services import flat_history_recorder, thread_notes_writer
    from services.retention_service import forget_thread

    cid, tts = "C9", "1700.999"
    event_id = "C9:1700.999"  # fallback key == thread identifier
    tombstone = make_erased_event_tombstone_id(event_id)
    original_received_at = time.time() - 5.0

    flat_history_recorder.configure_paths(tmp_path / "flat")
    thread_notes_writer.configure_paths(thread_notes_dir=tmp_path / "notes")
    set_downloads_dir_override(tmp_path / "downloads")
    try:
        PROCESSED_EVENTS[event_id] = original_received_at  # __setitem__ fallback row
        with get_connection() as conn:
            row = conn.execute(
                "SELECT event_id, received_at, channel_id, thread_ts FROM event_dedup WHERE event_id = ?",
                (event_id,),
            ).fetchone()
            assert row is not None
            assert row["channel_id"] is None and row["thread_ts"] is None  # fallback row shape

        result = forget_thread(cid, tts)
        assert result.is_complete is True
        assert result.deleted["event_dedup"] >= 1  # fallback row tombstoned, not just deleted

        with get_connection() as conn:
            raw = conn.execute(
                "SELECT COUNT(*) AS n FROM event_dedup WHERE event_id = ?", (event_id,)
            ).fetchone()
            assert raw["n"] == 0  # raw PII-bearing event_id hard-gone
            tomb = conn.execute(
                "SELECT event_id, received_at, channel_id, thread_ts FROM event_dedup WHERE event_id = ?",
                (tombstone,),
            ).fetchone()
            assert tomb is not None  # opaque tombstone present
            assert tomb["channel_id"] is None and tomb["thread_ts"] is None
            assert float(tomb["received_at"]) == original_received_at  # original received_at retained
            assert event_id not in tomb["event_id"]  # raw id not recoverable

        # A Slack retry replay of the erased event still dedups via the tombstone
        assert await PROCESSED_EVENTS.claim_event_async(event_id, thread_ts=tts) is False
    finally:
        PROCESSED_EVENTS.pop(event_id)
        PROCESSED_EVENTS.pop(tombstone)
        flat_history_recorder.reset_paths()
        thread_notes_writer.reset_paths()
        set_downloads_dir_override(None)


def test_t24_no_legacy_ingress_lock_alias_anywhere():
    """Plan 299 (T-2.4) hygiene: the removed private ingress-lock alias must not survive
    anywhere in the repo's Python sources (engine/, tests/, scripts/) — all call sites use
    get_thread_ingress_lock from core.thread_locks directly."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    # Built dynamically so this guard does not flag its own source file.
    token = "_" + "get_thread_ingress" + "_lock"
    offenders = []
    for sub in ("engine", "tests", "scripts"):
        base = root / sub
        if not base.exists():
            continue
        for py_file in base.rglob("*.py"):
            if "__pycache__" in py_file.parts:
                continue
            try:
                text = py_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            if token in text:
                offenders.append(str(py_file.relative_to(root)))
    assert not offenders, f"legacy ingress-lock alias still present in: {offenders}"
