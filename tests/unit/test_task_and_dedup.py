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
    from adapters.slack.events import (
        _THREAD_INGRESS_LOCKS,
        _THREAD_INGRESS_LOCKS_MAX,
        _get_thread_ingress_lock,
        reset_thread_ingress_locks,
    )

    reset_thread_ingress_locks()
    try:
        first = _get_thread_ingress_lock("C_A", "1.1")
        assert _get_thread_ingress_lock("C_A", "1.1") is first  # same lock returned
        for i in range(_THREAD_INGRESS_LOCKS_MAX + 10):
            _get_thread_ingress_lock("C_X", f"{i}.0")
        assert len(_THREAD_INGRESS_LOCKS) <= _THREAD_INGRESS_LOCKS_MAX
        # The original entry may have been evicted under pressure, but the registry stays bounded
        _get_thread_ingress_lock("C_B", "2.2")
        assert len(_THREAD_INGRESS_LOCKS) <= _THREAD_INGRESS_LOCKS_MAX
    finally:
        reset_thread_ingress_locks()
    assert len(_THREAD_INGRESS_LOCKS) == 0


@pytest.mark.anyio
async def test_da1_12_thread_ingress_lock_serializes_concurrent_holders():
    """DA1-12: two coroutines acquiring the same thread's ingress lock never overlap."""
    from adapters.slack.events import _get_thread_ingress_lock, reset_thread_ingress_locks

    reset_thread_ingress_locks()
    lock = _get_thread_ingress_lock("C_SER", "3.3")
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
