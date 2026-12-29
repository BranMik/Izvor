"""DA-203 / DA-210: durability of retry/generation state and stale RESUMING recovery across restarts.

The retry store is DB-backed, so a "restart" is simulated by constructing a fresh store instance
against the same database file: all state must remain visible. Checkpoints claimed (RESUMING)
by a crashed process must be recoverable via recover_stale_resuming once the claim is stale.
"""

import time

import pytest

from core.database import get_db_transaction
from core.domain import TurnCheckpoint
from orchestration.state.retry_store import TurnRetryStateStore
from services.turn_checkpoint_store import turn_checkpoint_store

CHANNEL = "C_PERSIST"
THREAD = "1700000100.0001"


def _make_checkpoint(status: str = "PENDING", claimed_at: float | None = None) -> TurnCheckpoint:
    chk = TurnCheckpoint(
        checkpoint_id="",
        session_id=f"{CHANNEL}:{THREAD}",
        channel_id=CHANNEL,
        thread_ts=THREAD,
        agent_key="agent-10011",
        pause_reason="hitl",
        status=status,
    )
    turn_checkpoint_store.save_checkpoint(chk)
    if claimed_at is not None:
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE turn_checkpoints SET claimed_at = ? WHERE checkpoint_id = ?;",
                (claimed_at, chk.checkpoint_id),
            )
    return chk


def test_retry_state_survives_fresh_store_instance():
    """A fresh store instance (simulated restart on the same DB file) sees all prior state."""
    store_a = TurnRetryStateStore()
    store_a.add_to_retry_queue(CHANNEL, THREAD, "agent-10011")
    store_a.add_to_retry_queue(CHANNEL, THREAD, "agent-10002")
    store_a.mark_already_retried(CHANNEL, THREAD, "agent-10011")
    store_a.mark_agent_503_errored(CHANNEL, THREAD, "agent-10001")
    assert store_a.increment_generation(CHANNEL, THREAD) == 1
    assert store_a.increment_generation(CHANNEL, THREAD) == 2

    # Simulated restart: brand-new instance, same database file
    store_b = TurnRetryStateStore()
    assert store_b.get_retry_queue(CHANNEL, THREAD) == ["agent-10011", "agent-10002"]
    assert store_b.has_pending_retries(CHANNEL, THREAD) is True
    assert store_b.is_already_retried(CHANNEL, THREAD, "agent-10011") is True
    assert store_b.get_already_retried(CHANNEL, THREAD) == {"agent-10011"}
    assert store_b.has_agent_503_errored(CHANNEL, THREAD, "agent-10001") is True
    assert store_b.get_503_errored_agents(CHANNEL, THREAD) == {"agent-10001"}
    assert store_b.get_generation(CHANNEL, THREAD) == 2
    assert store_b.increment_generation(CHANNEL, THREAD) == 3

    # Writes through the "restarted" instance are visible to the original one
    assert store_a.get_generation(CHANNEL, THREAD) == 3
    assert store_b.pop_retry_agent(CHANNEL, THREAD) == "agent-10011"
    assert store_a.get_retry_queue(CHANNEL, THREAD) == ["agent-10002"]

    # clear_thread through either instance purges everywhere
    store_b.clear_thread(CHANNEL, THREAD)
    assert store_a.has_pending_retries(CHANNEL, THREAD) is False
    assert store_a.get_already_retried(CHANNEL, THREAD) == set()
    assert store_a.get_503_errored_agents(CHANNEL, THREAD) == set()
    assert store_a.get_generation(CHANNEL, THREAD) == 0


def test_stale_resuming_checkpoint_recovered_to_active():
    """A RESUMING checkpoint with an old claimed_at is reclaimed; a fresh claim is not."""
    stale = _make_checkpoint(status="RESUMING", claimed_at=time.time() - 600.0)
    fresh = _make_checkpoint(status="RESUMING", claimed_at=time.time())

    recovered = turn_checkpoint_store.recover_stale_resuming(older_than_seconds=300.0)
    assert recovered == 1

    stale_after = turn_checkpoint_store.get_checkpoint(stale.checkpoint_id)
    fresh_after = turn_checkpoint_store.get_checkpoint(fresh.checkpoint_id)
    assert stale_after is not None and stale_after.status == "ACTIVE"
    assert fresh_after is not None and fresh_after.status == "RESUMING"

    # The recovered checkpoint is claimable again
    assert turn_checkpoint_store.claim_for_resume(stale.checkpoint_id) is True
    claimed = turn_checkpoint_store.get_checkpoint(stale.checkpoint_id)
    assert claimed is not None and claimed.status == "RESUMING"
    # ... and a fresh claim sets claimed_at so a later recovery pass can judge staleness
    with get_db_transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT claimed_at FROM turn_checkpoints WHERE checkpoint_id = ?;",
            (stale.checkpoint_id,),
        ).fetchone()
    assert row is not None and row[0] is not None

    # release_claim clears the claim timestamp
    assert turn_checkpoint_store.release_claim(stale.checkpoint_id) is True
    with get_db_transaction(immediate=True) as conn:
        row = conn.execute(
            "SELECT status, claimed_at FROM turn_checkpoints WHERE checkpoint_id = ?;",
            (stale.checkpoint_id,),
        ).fetchone()
    assert row is not None and row[0] == "ACTIVE" and row[1] is None


def test_abandon_thread_checkpoints_preserves_retry_state():
    """Superseding a thread abandons its checkpoints but must not wipe durable retry state."""
    store = TurnRetryStateStore()
    store.add_to_retry_queue(CHANNEL, THREAD, "agent-10011")
    store.increment_generation(CHANNEL, THREAD)
    chk = _make_checkpoint(status="PENDING")

    abandoned = turn_checkpoint_store.abandon_thread_checkpoints(CHANNEL, THREAD)
    assert abandoned == 1
    after = turn_checkpoint_store.get_checkpoint(chk.checkpoint_id)
    assert after is not None and after.status == "ABANDONED"

    # Retry queue and generation survive in the DB (same file, would survive restart too)
    fresh = TurnRetryStateStore()
    assert fresh.get_retry_queue(CHANNEL, THREAD) == ["agent-10011"]
    assert fresh.get_generation(CHANNEL, THREAD) == 1


@pytest.mark.anyio
async def test_concurrent_generation_increments_are_serialized():
    """Parallel increments in one immediate-transaction window never lose an update."""
    import asyncio

    store = TurnRetryStateStore()

    def _bump():
        return store.increment_generation(CHANNEL, THREAD)

    loop = asyncio.get_running_loop()
    results = await asyncio.gather(*[loop.run_in_executor(None, _bump) for _ in range(10)])
    assert sorted(results) == list(range(1, 11))
    assert store.get_generation(CHANNEL, THREAD) == 10


def test_dar06_startup_recovery_reclaims_fast_crash_and_null_claimed_at():
    """DAR-06: older_than_seconds=0.0 + include_null_claimed_at=True recovers both a 5s-old
    RESUMING claim (fast crash-restart < 300s) and a legacy RESUMING row with claimed_at=NULL."""
    recent_claim = _make_checkpoint(status="RESUMING", claimed_at=time.time() - 5.0)
    null_claim = _make_checkpoint(status="RESUMING", claimed_at=None)

    assert turn_checkpoint_store.recover_stale_resuming(older_than_seconds=300.0) == 0
    recovered = turn_checkpoint_store.recover_stale_resuming(
        older_than_seconds=0.0, include_null_claimed_at=True
    )
    assert recovered == 2
    assert turn_checkpoint_store.get_checkpoint(recent_claim.checkpoint_id).status == "ACTIVE"
    assert turn_checkpoint_store.get_checkpoint(null_claim.checkpoint_id).status == "ACTIVE"


def test_dar07_migration_12_seeds_thread_generations_from_checkpoints():
    """DAR-07: upgrading from checkpoints with my_generation seeds thread_generations."""
    from core.database import SEED_THREAD_GENERATIONS_STATEMENTS

    ch, ts = "C_SEED", "1700000199.0001"
    chk = TurnCheckpoint(
        checkpoint_id="",
        session_id=f"{ch}:{ts}",
        channel_id=ch,
        thread_ts=ts,
        agent_key="agent-10001",
        pause_reason="hitl",
        status="ACTIVE",
        my_generation=4,
    )
    turn_checkpoint_store.save_checkpoint(chk)

    with get_db_transaction(immediate=True) as conn:
        conn.execute("DELETE FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;", (ch, ts))
        for stmt in SEED_THREAD_GENERATIONS_STATEMENTS:
            conn.execute(stmt)

    store = TurnRetryStateStore()
    assert store.get_generation(ch, ts) == 4
    assert store.increment_generation(ch, ts) == 5


def test_da1_09_paused_checkpoint_survives_ttl_and_capacity_eviction():
    """DA1-09 (DEEP-213): a thread with an unexpired paused checkpoint is never evicted by
    TTL cleanup or capacity pressure — thread_sessions, thread_context, and thread_generations
    all survive so the checkpoint can still resume."""
    from core.database import get_db_transaction
    from orchestration.thread_state import thread_state_manager

    ch, ts = "C_DA109", "1700000500.0001"
    thread_state_manager.cleanup_thread(ch, ts)
    try:
        gen = thread_state_manager.increment_generation(ch, ts)
        assert gen == 1
        # Create the session row first (a remaining-agents write establishes it), then persist the
        # initiator principal — a bare principal write on a nonexistent row is tombstoned away.
        thread_state_manager.set_remaining_agents(ch, ts, ["agent-10011"])
        thread_state_manager.set_language(ch, ts, "English")
        thread_state_manager.set_max_words(ch, ts, 50)
        thread_state_manager.set_initiator_user_id(ch, ts, "U_USER")
        assert thread_state_manager.get_initiator_user_id(ch, ts) == "U_USER"
        thread_state_manager.discussion.set_paused(ch, ts, True)
        chk = TurnCheckpoint(
            checkpoint_id="chk_da109_pause",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="agent-10011",
            pause_reason="circuit_breaker",
            status="ACTIVE",
            my_generation=gen,
            initiator_user_id="U_USER",
            expires_at=time.time() + 86400.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        # Force every thread over TTL and over capacity
        thread_state_manager.configure_capacity(max_tracked_threads=0, ttl_seconds=0.0)
        evicted = thread_state_manager.cleanup_expired_threads(ttl_seconds=0)
        assert evicted == 0  # the only tracked thread is paused/checkpointed and must be skipped
        # The active/paused/checkpointed thread itself must NOT be among the evicted
        with get_db_transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT status, initiator_user_id FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts),
            ).fetchone()
            ctx_row = conn.execute(
                "SELECT max_words, language FROM thread_context WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts),
            ).fetchone()
            gen_row = conn.execute(
                "SELECT generation FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts),
            ).fetchone()
        assert row is not None, "paused thread_sessions row was evicted"
        assert row["status"] == "paused"
        assert row["initiator_user_id"] == "U_USER"
        assert ctx_row is not None and ctx_row["max_words"] == 50 and ctx_row["language"] == "English"
        assert gen_row is not None and gen_row["generation"] == gen

        # Capacity eviction via touch() must skip the active/paused thread too
        thread_state_manager.touch("C_DA109_OTHER", "1700000500.9999")
        with get_db_transaction(immediate=True) as conn:
            row2 = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch, ts),
            ).fetchone()
        assert row2 is not None and row2["status"] == "paused"
        assert thread_state_manager.is_discussion_active(ch, ts) is True

        # The checkpoint is still resumable
        assert turn_checkpoint_store.get_checkpoint("chk_da109_pause").status == "ACTIVE"
        assert turn_checkpoint_store.claim_for_resume("chk_da109_pause") is True
    finally:
        thread_state_manager.reset_capacity()
        thread_state_manager.cleanup_thread(ch, ts)
        thread_state_manager.cleanup_thread("C_DA109_OTHER", "1700000500.9999")


def test_da1_11_live_claim_and_exclude_threads_protect_stale_recovery():
    """DA1-11 (DEEP-217): a RESUMING checkpoint inside live_claim_scope (or whose thread is in
    exclude_threads) is not reclaimed by the periodic 300s sweep, but is reclaimed outside it."""
    live = _make_checkpoint(status="RESUMING", claimed_at=time.time() - 600.0)
    excluded = TurnCheckpoint(
        checkpoint_id="",
        session_id="C_EXCL2:1700000600.0001",
        channel_id="C_EXCL2",
        thread_ts="1700000600.0001",
        agent_key="agent-10011",
        pause_reason="hitl",
        status="RESUMING",
    )
    turn_checkpoint_store.save_checkpoint(excluded)
    import time as _t
    from core.database import get_db_transaction as _gdt
    with _gdt(immediate=True) as conn:
        conn.execute(
            "UPDATE turn_checkpoints SET claimed_at = ? WHERE checkpoint_id = ?;",
            (_t.time() - 600.0, excluded.checkpoint_id),
        )
    plain = _make_checkpoint(status="RESUMING", claimed_at=time.time() - 600.0)

    with turn_checkpoint_store.live_claim_scope(live.checkpoint_id):
        n = turn_checkpoint_store.recover_stale_resuming(300.0, exclude_threads={("C_EXCL2", "1700000600.0001")})
    assert n == 1  # only the unprotected one
    assert turn_checkpoint_store.get_checkpoint(live.checkpoint_id).status == "RESUMING"
    assert turn_checkpoint_store.get_checkpoint(excluded.checkpoint_id).status == "RESUMING"
    assert turn_checkpoint_store.get_checkpoint(plain.checkpoint_id).status == "ACTIVE"

    n2 = turn_checkpoint_store.recover_stale_resuming(300.0)
    assert n2 == 2
    assert turn_checkpoint_store.get_checkpoint(live.checkpoint_id).status == "ACTIVE"
    assert turn_checkpoint_store.get_checkpoint(excluded.checkpoint_id).status == "ACTIVE"


def test_da1_09_stale_remaining_agents_thread_is_evicted():
    """DA1-09 (DEEP-213) negative counterpart, Plan 305 edition: an expired NON-paused thread
    with stale remaining_agents but no live task, active checkpoint, or pending HITL IS evicted
    from RAM by both cleanup_expired_threads (TTL) and _check_capacity (LRU), while a
    paused/checkpointed thread survives both. Plan 305: RAM eviction never deletes SQLite rows —
    multi-day retention (prune_expired_records) is the sole SQLite pruner."""
    from core.database import get_db_transaction
    from orchestration.thread_state import thread_state_manager
    from services.retention_service import prune_expired_records

    ch_stale, ts_stale = "C_DA109_STALE", "1700000700.0001"
    ch_live, ts_live = "C_DA109_LIVE", "1700000700.0002"
    ch_lru, ts_lru = "C_DA109_LRU", "1700000700.0003"
    for c, t in [(ch_stale, ts_stale), (ch_live, ts_live), (ch_lru, ts_lru)]:
        thread_state_manager.cleanup_thread(c, t)
    try:
        old = time.time() - 7200.0

        # Stale thread: leftover remaining_agents, not paused, no task/checkpoint/HITL.
        thread_state_manager.set_remaining_agents(ch_stale, ts_stale, ["agent-10011"])
        thread_state_manager.set_max_words(ch_stale, ts_stale, 42)
        thread_state_manager.thread_last_activity[(ch_stale, ts_stale)] = old
        # is_discussion_active still reports True (remaining_agents non-empty) — that is the
        # root cause being fixed; eviction protection must NOT follow it.
        assert thread_state_manager.is_discussion_active(ch_stale, ts_stale) is True
        assert thread_state_manager.is_eviction_protected(ch_stale, ts_stale) is False

        # Protected thread: paused status plus an unexpired ACTIVE checkpoint.
        gen = thread_state_manager.increment_generation(ch_live, ts_live)
        thread_state_manager.set_remaining_agents(ch_live, ts_live, ["agent-10011"])
        thread_state_manager.discussion.set_paused(ch_live, ts_live, True)
        chk = TurnCheckpoint(
            checkpoint_id="chk_da109_live",
            session_id=f"{ch_live}:{ts_live}",
            channel_id=ch_live,
            thread_ts=ts_live,
            agent_key="agent-10011",
            pause_reason="hitl",
            status="ACTIVE",
            my_generation=gen,
            expires_at=time.time() + 86400.0,
        )
        turn_checkpoint_store.save_checkpoint(chk)
        thread_state_manager.thread_last_activity[(ch_live, ts_live)] = old
        assert thread_state_manager.is_eviction_protected(ch_live, ts_live) is True

        # TTL eviction: exactly the stale thread is evicted from RAM; SQLite rows survive.
        evicted = thread_state_manager.cleanup_expired_threads(ttl_seconds=3600.0)
        assert evicted == 1
        assert (ch_stale, ts_stale) not in thread_state_manager.thread_last_activity
        assert (ch_live, ts_live) in thread_state_manager.thread_last_activity
        with get_db_transaction(immediate=True) as conn:
            stale_row = conn.execute(
                "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_stale, ts_stale),
            ).fetchone()
            stale_ctx = conn.execute(
                "SELECT max_words FROM thread_context WHERE channel_id = ? AND thread_ts = ?;",
                (ch_stale, ts_stale),
            ).fetchone()
            live_row = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_live, ts_live),
            ).fetchone()
        assert stale_row is not None, "Plan 305: RAM eviction must not delete SQLite thread_sessions"
        assert stale_ctx is not None and stale_ctx["max_words"] == 42, (
            "Plan 305: RAM eviction must not delete SQLite thread_context constraints"
        )
        assert live_row is not None and live_row["status"] == "paused"

        # LRU capacity eviction: a stale remaining_agents thread is evicted from RAM under
        # capacity pressure while the paused/checkpointed thread survives.
        thread_state_manager.set_remaining_agents(ch_lru, ts_lru, ["agent-10011"])
        assert thread_state_manager.is_eviction_protected(ch_lru, ts_lru) is False
        thread_state_manager.configure_capacity(max_tracked_threads=1, ttl_seconds=86400.0)
        thread_state_manager._check_capacity()
        assert (ch_lru, ts_lru) not in thread_state_manager.thread_last_activity
        assert (ch_live, ts_live) in thread_state_manager.thread_last_activity
        assert len(thread_state_manager.thread_last_activity) <= 1
        with get_db_transaction(immediate=True) as conn:
            live_row2 = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_live, ts_live),
            ).fetchone()
        assert live_row2 is not None and live_row2["status"] == "paused"

        # Plan 305: multi-day retention is the sole SQLite pruner — aged stale rows are
        # cascade-deleted while the paused/checkpointed thread is preserved.
        aged = time.time() - (2 * 86400.0)
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?;",
                (aged, ch_stale, ts_stale),
            )
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?;",
                (aged, ch_lru, ts_lru),
            )
        counts = prune_expired_records(retention_thread_sessions_days=1)
        assert counts.get("thread_sessions", 0) >= 2
        with get_db_transaction(immediate=True) as conn:
            stale_row2 = conn.execute(
                "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_stale, ts_stale),
            ).fetchone()
            stale_ctx2 = conn.execute(
                "SELECT 1 FROM thread_context WHERE channel_id = ? AND thread_ts = ?;",
                (ch_stale, ts_stale),
            ).fetchone()
            lru_row = conn.execute(
                "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_lru, ts_lru),
            ).fetchone()
            live_row3 = conn.execute(
                "SELECT status FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?;",
                (ch_live, ts_live),
            ).fetchone()
        assert stale_row2 is None, "retention must prune the aged stale thread_sessions row"
        assert stale_ctx2 is None, "retention must cascade-prune the aged stale thread_context row"
        assert lru_row is None, "retention must prune the aged LRU thread_sessions row"
        assert live_row3 is not None and live_row3["status"] == "paused", (
            "retention must preserve the paused/checkpointed thread"
        )
    finally:
        thread_state_manager.reset_capacity()
        turn_checkpoint_store.abandon_thread_checkpoints(ch_live, ts_live)
        for c, t in [(ch_stale, ts_stale), (ch_live, ts_live), (ch_lru, ts_lru)]:
            thread_state_manager.cleanup_thread(c, t)
