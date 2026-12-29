"""
L1 per-thread concurrency primitives for Izvor (DEEP-230 / plan 295 T-2.6).

Bounded, LRU-evicted registries of:
- asyncio ingress locks   — serialize stop/normal dispatch per (channel_id, thread_ts)
- asyncio sibling-resume locks — serialize scatter-gather sibling checkpoint resumptions
- threading I/O locks + erasure epochs — guard disk writers against GDPR thread erasure

Strictly stdlib (asyncio, threading, collections.OrderedDict, hashlib); zero upward imports,
so core stays at the bottom of the 5-tier DAG.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
import hashlib
import threading

# --- Per-thread asyncio ingress locks (stop vs normal dispatch serialization) ---------
_THREAD_INGRESS_LOCKS: "OrderedDict[tuple[str, str], asyncio.Lock]" = OrderedDict()
_THREAD_INGRESS_LOCKS_MAX = 2048
_ingress_locks_guard = threading.Lock()


def get_thread_ingress_lock(channel_id: str, thread_ts: str) -> asyncio.Lock:
    """Returns the bounded per-thread ingress lock, evicting the oldest unlocked entry at the cap."""
    key = (channel_id, thread_ts)
    with _ingress_locks_guard:
        lock = _THREAD_INGRESS_LOCKS.get(key)
        if lock is not None:
            _THREAD_INGRESS_LOCKS.move_to_end(key)
            return lock
        while len(_THREAD_INGRESS_LOCKS) >= _THREAD_INGRESS_LOCKS_MAX:
            # Prefer evicting the oldest UNLOCKED entry; only if every entry is currently held,
            # fall back to the oldest overall (the holder still finishes safely because the lock
            # object itself remains alive even after registry eviction).
            oldest_unlocked = next((k for k, lk in _THREAD_INGRESS_LOCKS.items() if not lk.locked()), None)
            evict_key = oldest_unlocked if oldest_unlocked is not None else next(iter(_THREAD_INGRESS_LOCKS))
            _THREAD_INGRESS_LOCKS.pop(evict_key, None)
        lock = asyncio.Lock()
        _THREAD_INGRESS_LOCKS[key] = lock
        return lock


def reset_thread_ingress_locks() -> None:
    """Clears the per-thread ingress lock registry for test isolation."""
    with _ingress_locks_guard:
        _THREAD_INGRESS_LOCKS.clear()


# --- Per-thread asyncio sibling-resume locks (scatter-gather checkpoint resumes) ---
_SIBLING_RESUME_LOCKS: "OrderedDict[tuple[str, str], asyncio.Lock]" = OrderedDict()
_SIBLING_RESUME_LOCKS_MAX = 1024
_sibling_locks_guard = threading.Lock()


def get_sibling_resume_lock(channel_id: str, thread_ts: str) -> asyncio.Lock:
    """Returns the bounded per-thread sibling-resume lock, evicting the oldest unlocked entry at the cap."""
    key = (channel_id, thread_ts)
    with _sibling_locks_guard:
        lock = _SIBLING_RESUME_LOCKS.get(key)
        if lock is not None:
            _SIBLING_RESUME_LOCKS.move_to_end(key)
            return lock
        while len(_SIBLING_RESUME_LOCKS) >= _SIBLING_RESUME_LOCKS_MAX:
            oldest_unlocked = next((k for k, lk in _SIBLING_RESUME_LOCKS.items() if not lk.locked()), None)
            evict_key = oldest_unlocked if oldest_unlocked is not None else next(iter(_SIBLING_RESUME_LOCKS))
            _SIBLING_RESUME_LOCKS.pop(evict_key, None)
        lock = asyncio.Lock()
        _SIBLING_RESUME_LOCKS[key] = lock
        return lock


def reset_sibling_resume_locks() -> None:
    """Clears the per-thread sibling-resume lock registry for test isolation."""
    with _sibling_locks_guard:
        _SIBLING_RESUME_LOCKS.clear()


# --- Per-thread disk I/O locks + erasure epochs (epoch-guarded writers) --------------
_THREAD_IO_LOCKS: "OrderedDict[tuple[str, str], threading.RLock]" = OrderedDict()
_THREAD_IO_LOCKS_MAX = 2048
_THREAD_ERASURE_EPOCHS: "OrderedDict[tuple[str, str], int]" = OrderedDict()
_THREAD_ERASURE_EPOCHS_MAX = 2048
_io_locks_guard = threading.Lock()


def _is_rlock_unheld(lk: threading.RLock) -> bool:
    """Safe non-blocking probe: True only when the RLock is held by NO thread.

    RLock._is_owned() reports just the CALLING thread, so it returns False when another
    worker thread holds the lock — using it as an eviction probe could evict an actively held
    lock at capacity. acquire(blocking=False) detects cross-thread holders: it fails when
    another thread holds the lock and succeeds otherwise (releasing immediately)."""
    is_owned = getattr(lk, "_is_owned", None)
    if callable(is_owned) and bool(is_owned()):
        return False
    acquired = lk.acquire(blocking=False)
    if not acquired:
        return False
    lk.release()
    return True


def get_thread_io_lock(channel_id: str, thread_ts: str) -> threading.RLock:
    """Returns the bounded per-thread disk I/O lock (serializes thread file writes/unlinks)."""
    key = (channel_id, thread_ts)
    with _io_locks_guard:
        lock = _THREAD_IO_LOCKS.get(key)
        if lock is not None:
            _THREAD_IO_LOCKS.move_to_end(key)
            return lock
        while len(_THREAD_IO_LOCKS) >= _THREAD_IO_LOCKS_MAX:
            # Evict the oldest entry whose RLock is held by NO thread; only if every entry
            # is currently held fall back to the oldest overall (the holder still finishes
            # safely because the lock object itself remains alive after registry eviction).
            oldest_unheld = next((k for k, lk in _THREAD_IO_LOCKS.items() if _is_rlock_unheld(lk)), None)
            evict_key = oldest_unheld if oldest_unheld is not None else next(iter(_THREAD_IO_LOCKS))
            _THREAD_IO_LOCKS.pop(evict_key, None)
        lock = threading.RLock()
        _THREAD_IO_LOCKS[key] = lock
        return lock


def get_thread_erasure_epoch(channel_id: str, thread_ts: str) -> int:
    """Returns the current erasure epoch for the thread (0 until the first GDPR erasure).

    Pure read: a cache miss returns 0 WITHOUT inserting into the bounded registry (only
    bump_thread_erasure_epoch mutates it), so reads can neither grow memory nor evict a
    real bumped epoch at capacity."""
    key = (channel_id, thread_ts)
    with _io_locks_guard:
        return _THREAD_ERASURE_EPOCHS.get(key, 0)


def bump_thread_erasure_epoch(channel_id: str, thread_ts: str) -> int:
    """Atomically increments and returns the thread's erasure epoch (invalidates in-flight disk writes)."""
    key = (channel_id, thread_ts)
    with _io_locks_guard:
        epoch = _THREAD_ERASURE_EPOCHS.get(key, 0) + 1
        _THREAD_ERASURE_EPOCHS[key] = epoch
        _THREAD_ERASURE_EPOCHS.move_to_end(key)
        while len(_THREAD_ERASURE_EPOCHS) > _THREAD_ERASURE_EPOCHS_MAX:
            _THREAD_ERASURE_EPOCHS.popitem(last=False)
        return epoch


def reset_thread_io_locks() -> None:
    """Clears the per-thread I/O lock and erasure-epoch registries for test isolation."""
    with _io_locks_guard:
        _THREAD_IO_LOCKS.clear()
        _THREAD_ERASURE_EPOCHS.clear()


# --- Opaque SHA-256 event_dedup tombstones -------------------------------------------
def make_erased_event_tombstone_id(event_id: str) -> str:
    """Returns the opaque tombstone id for an erased Slack event: the raw event_id must
    never be recoverable from the tombstone (SHA-256), but retries of the SAME event still
    hit it because the id is deterministic."""
    return f"erased:{hashlib.sha256(event_id.encode('utf-8')).hexdigest()}"
