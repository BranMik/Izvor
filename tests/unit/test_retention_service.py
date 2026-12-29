"""
Tests for Data Retention Service (prune_expired_records & forget_thread) and Checkpoint Redaction.
"""

from __future__ import annotations

import time
import pytest
from core.database import get_connection, get_db_transaction
from core.domain import TurnCheckpoint
from orchestration.thread_state import thread_state_manager
from services.retention_service import forget_thread, prune_expired_records
from services.turn_checkpoint_store import TurnCheckpointStore


@pytest.fixture(autouse=True)
def clean_db():
    from core.database import init_db

    init_db()
    yield


def test_checkpoint_redaction():
    store = TurnCheckpointStore()
    chk = TurnCheckpoint(
        checkpoint_id="chk_redact_01",
        session_id="C_TEST:100.1",
        channel_id="C_TEST",
        thread_ts="100.1",
        agent_key="agent-10001",
        pause_reason="HITL",
        messages=[{"role": "user", "content": "secret data"}],
        accumulated_history=[{"role": "assistant", "content": "prior turn"}],
        status="PENDING",
        created_at=time.time(),
        expires_at=time.time() + 3600,
    )
    store.save_checkpoint(chk)

    # Initial state verification
    loaded = store.get_checkpoint("chk_redact_01")
    assert loaded is not None
    assert len(loaded.messages) == 1
    assert loaded.messages[0]["content"] == "secret data"

    # 1. Test mark_resumed redaction
    assert store.mark_resumed("chk_redact_01") is True
    resumed = store.get_checkpoint("chk_redact_01")
    assert resumed.status == "RESUMED"
    assert resumed.messages == []
    assert resumed.accumulated_history == []

    # 2. Test mark_resolved redaction
    chk2 = TurnCheckpoint(
        checkpoint_id="chk_redact_02",
        session_id="C_TEST:100.2",
        channel_id="C_TEST",
        thread_ts="100.2",
        agent_key="agent-10001",
        pause_reason="HITL",
        messages=[{"role": "user", "content": "confidential"}],
        accumulated_history=[{"role": "assistant", "content": "prior"}],
        status="PENDING",
        created_at=time.time(),
        expires_at=time.time() + 3600,
    )
    store.save_checkpoint(chk2)
    assert store.mark_resolved("chk_redact_02") is True
    resolved = store.get_checkpoint("chk_redact_02")
    assert resolved.status == "RESOLVED"
    assert resolved.messages == []
    assert resolved.accumulated_history == []

    # 3. Test mark_abandoned redaction
    chk3 = TurnCheckpoint(
        checkpoint_id="chk_redact_03",
        session_id="C_TEST:100.3",
        channel_id="C_TEST",
        thread_ts="100.3",
        agent_key="agent-10001",
        pause_reason="HITL",
        messages=[{"role": "user", "content": "confidential"}],
        accumulated_history=[{"role": "assistant", "content": "prior"}],
        status="PENDING",
        created_at=time.time(),
        expires_at=time.time() + 3600,
    )
    store.save_checkpoint(chk3)
    assert store.mark_abandoned("chk_redact_03") is True
    abandoned = store.get_checkpoint("chk_redact_03")
    assert abandoned.status == "ABANDONED"
    assert abandoned.messages == []
    assert abandoned.accumulated_history == []


def test_prune_expired_records():
    now = time.time()
    day = 86400.0

    with get_db_transaction(immediate=True) as conn:
        # Checkpoints: 1 expired by expires_at, 1 expired by age (>7 days), 1 active
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_checkpoints (
                checkpoint_id, session_id, channel_id, thread_ts, agent_key,
                pause_reason, messages_json, status, created_at, expires_at
            ) VALUES
                ('chk_exp_time', 'S:1', 'C_1', 'T_1', 'A1', 'HITL', '[]', 'EXPIRED', ?, ?),
                ('chk_old_age', 'S:2', 'C_2', 'T_2', 'A1', 'HITL', '[]', 'RESOLVED', ?, ?),
                ('chk_keep', 'S:3', 'C_3', 'T_3', 'A1', 'HITL', '[]', 'ACTIVE', ?, ?);
            """,
            (now - 100, now - 10, now - (8 * day), now + 1000, now, now + 1000),
        )

        # Traces: 1 old (>30 days), 1 recent
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_traces (
                trace_id, session_id, channel_id, thread_ts, agent_key,
                stage_name, duration_ms, status, created_at
            ) VALUES
                ('tr_old', 'S:1', 'C_1', 'T_1', 'A1', 'exec', 10.0, 'OK', ?),
                ('tr_recent', 'S:2', 'C_2', 'T_2', 'A1', 'exec', 10.0, 'OK', ?);
            """,
            (now - (35 * day), now - (2 * day)),
        )

        # Event dedup: 1 old (>1 day), 1 recent
        conn.execute(
            """
            INSERT OR REPLACE INTO event_dedup (event_id, received_at) VALUES
                ('ev_old', ?),
                ('ev_recent', ?);
            """,
            (now - (2 * day), now - 60),
        )

        # HITL: 1 old past expiry (>7 days past expiry), 1 recent
        conn.execute(
            """
            INSERT OR REPLACE INTO hitl_approvals (
                request_id, channel_id, thread_ts, agent_name, skill_name,
                fn_name, fn_args, args_hash, status, created_at, expires_at
            ) VALUES
                ('req_old', 'C_1', 'T_1', 'A1', 's', 'fn', '{}', 'h1', 'DENIED', ?, ?),
                ('req_recent', 'C_2', 'T_2', 'A1', 's', 'fn', '{}', 'h2', 'PENDING', ?, ?);
            """,
            (now - (10 * day), now - (8 * day), now - 100, now + 1000),
        )

        # Thread skills: 1 old past expiry (>7 days past expiry), 1 active
        conn.execute(
            """
            INSERT OR REPLACE INTO thread_skills (
                channel_id, thread_ts, agent_id, skill_name, granted_at, expires_at
            ) VALUES
                ('C_1', 'T_1', 'A1', 'sk_old', ?, ?),
                ('C_2', 'T_2', 'A1', 'sk_active', ?, ?);
            """,
            (now - (10 * day), now - (8 * day), now, now + 1000),
        )

    res = prune_expired_records(
        retention_checkpoints_days=7,
        retention_traces_days=30,
        retention_event_dedup_days=1,
    )

    assert res["turn_checkpoints"] == 2
    assert res["turn_traces"] == 1
    assert res["event_dedup"] == 1
    assert res["hitl_approvals"] == 1
    assert res["thread_skills"] == 1

    with get_connection() as conn:
        assert conn.execute("SELECT COUNT(*) FROM turn_checkpoints WHERE checkpoint_id = 'chk_keep'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM turn_traces WHERE trace_id = 'tr_recent'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM event_dedup WHERE event_id = 'ev_recent'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM hitl_approvals WHERE request_id = 'req_recent'").fetchone()[0] == 1
        assert conn.execute("SELECT COUNT(*) FROM thread_skills WHERE skill_name = 'sk_active'").fetchone()[0] == 1


def test_forget_thread():
    cid = "C_FORGET"
    tts = "1799999999.123456"
    now = time.time()

    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            "INSERT INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES (?, ?, 'completed', ?, ?)",
            (cid, tts, now, now),
        )
        conn.execute(
            "INSERT INTO thread_context (channel_id, thread_ts, max_words) VALUES (?, ?, 200)",
            (cid, tts),
        )
        conn.execute(
            "INSERT INTO spend_ledger (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp) VALUES (?, ?, 'm', 10, 20, 0.01, ?)",
            (cid, tts, now),
        )
        conn.execute(
            "INSERT INTO hitl_approvals (request_id, channel_id, thread_ts, agent_name, skill_name, fn_name, fn_args, args_hash, status, created_at, expires_at) VALUES ('req_f', ?, ?, 'a', 's', 'f', '{}', 'h', 'APPROVED', ?, ?)",
            (cid, tts, now, now + 100),
        )
        conn.execute(
            "INSERT INTO thread_skills (channel_id, thread_ts, agent_id, skill_name, granted_at, expires_at) VALUES (?, ?, 'a', 's', ?, ?)",
            (cid, tts, now, now + 100),
        )
        conn.execute(
            "INSERT INTO thread_usage_meta (channel_id, thread_ts, channel_name, created_at_str, last_updated) VALUES (?, ?, 'general', '2026', ?)",
            (cid, tts, now),
        )
        conn.execute(
            "INSERT INTO thread_notes_state (channel_id, thread_ts, live_note_content, updated_at) VALUES (?, ?, 'Notes content', ?)",
            (cid, tts, now),
        )
        conn.execute(
            "INSERT INTO turn_checkpoints (checkpoint_id, session_id, channel_id, thread_ts, agent_key, pause_reason, messages_json, status, created_at, expires_at) VALUES ('chk_f', 's', ?, ?, 'a', 'p', '[]', 'ACTIVE', ?, ?)",
            (cid, tts, now, now + 100),
        )
        conn.execute(
            "INSERT INTO turn_traces (trace_id, session_id, channel_id, thread_ts, agent_key, stage_name, duration_ms, status, created_at) VALUES ('tr_f', 's', ?, ?, 'a', 'stg', 5.0, 'OK', ?)",
            (cid, tts, now),
        )
        conn.execute(
            "INSERT INTO thread_retry_state (channel_id, thread_ts, retry_queue_json, already_retried_json, errored_503_json, updated_at) VALUES (?, ?, '[\"agent-10001\"]', '[]', '[]', ?)",
            (cid, tts, now),
        )
        conn.execute(
            "INSERT INTO thread_generations (channel_id, thread_ts, generation, updated_at) VALUES (?, ?, 2, ?)",
            (cid, tts, now),
        )

    # In-memory thread state setup
    thread_state_manager.set_remaining_agents(cid, tts, ["agent-10001"])
    thread_state_manager.touch(cid, tts)
    assert len(thread_state_manager.get_remaining_agents(cid, tts)) == 1

    # Flat history file setup
    from services.flat_history_recorder import get_flat_histories_dir

    flat_dir = get_flat_histories_dir()
    flat_dir.mkdir(parents=True, exist_ok=True)
    flat_file = flat_dir / f"test_forget_{tts}.md"
    flat_file.write_text(f"# History\n- **Thread TS:** `{tts}`\n- **Channel ID:** `{cid}`\n", encoding="utf-8")
    assert flat_file.exists()

    # Call forget_thread
    result = forget_thread(cid, tts)

    # Assert ThreadPurgeResult structure
    assert result.is_complete is True
    assert result.status == "forgotten"
    assert result.errors == {}
    assert result.channel_id == cid
    assert result.thread_ts == tts

    # Assert all tables purged
    assert result.deleted["thread_sessions"] == 1
    assert result.deleted["thread_context"] == 1
    assert result.deleted["spend_ledger"] == 1
    assert result.deleted["hitl_approvals"] == 1
    assert result.deleted["thread_skills"] == 1
    assert result.deleted["thread_usage_meta"] == 1
    assert result.deleted["thread_notes_state"] == 1
    assert result.deleted["turn_checkpoints"] == 1
    assert result.deleted["turn_traces"] == 1
    assert result.deleted["flat_histories"] == 1

    # Verify database state
    with get_connection() as conn:
        for tbl in [
            "thread_sessions",
            "thread_context",
            "thread_retry_state",
            "thread_generations",
            "spend_ledger",
            "hitl_approvals",
            "thread_skills",
            "thread_usage_meta",
            "thread_notes_state",
            "turn_checkpoints",
            "turn_traces",
        ]:
            c = conn.execute(f"SELECT COUNT(*) FROM {tbl} WHERE channel_id = ? AND thread_ts = ?", (cid, tts)).fetchone()[0]
            assert c == 0, f"Table {tbl} still has rows for purged thread"

    # Verify flat file deleted
    assert not flat_file.exists()

    # Verify in-memory thread state purged
    assert thread_state_manager.get_remaining_agents(cid, tts) == []
    assert (cid, tts) not in thread_state_manager.thread_last_activity


def test_forget_thread_purges_thread_notes_via_configured_dir(tmp_path):
    """TKT-1209 (H2): retention_service.forget_thread uses get_thread_notes_dir()."""
    from services.retention_service import forget_thread
    from services.thread_notes_writer import configure_paths, reset_paths

    notes_dir = tmp_path / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    target_ts = "1799888777.00123"
    note_file = notes_dir / "topic_C_NOTES_RET_00123_live_notes.md"
    note_file.write_text(
        f"- **Channel ID**: `C_NOTES_RET`\n- **Thread Timestamp**: `{target_ts}`\n",
        encoding="utf-8",
    )

    configure_paths(thread_notes_dir=notes_dir)
    try:
        result = forget_thread("C_NOTES_RET", target_ts)
        assert result.is_complete is True
        assert result.status == "forgotten"
        assert result.errors == {}
        assert result.deleted["thread_notes"] == 1
        assert not note_file.exists()
    finally:
        reset_paths()


def test_prune_extended_sessions_spend_archives_and_audit_anchors(tmp_path):
    """TKT-1243: Tests inactive thread_sessions cascade, opt-in spend/archive pruning, downloads, and safe audit_anchors compaction."""
    import os
    from unittest.mock import MagicMock

    from services.audit_logger import audit_logger, log_audit_event, verify_audit_log_integrity
    from services.flat_history_recorder import configure_paths as cfg_flat, reset_paths as rst_flat
    from services.slack.files import cleanup_old_downloads
    from services.thread_notes_writer import configure_paths as cfg_notes, reset_paths as rst_notes

    now = time.time()
    day = 86400.0
    current_month = time.strftime("%Y_%m", time.gmtime(now))

    with get_db_transaction(immediate=True) as conn:
        # 1. Inactive stale session (should cascade) vs active stale session WITH a live
        #    in-process task (must stay — Plan 305: abandoned 'active' rows without a live
        #    task are now reclaimed by multi-day retention).
        conn.execute(
            """
            INSERT INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES
                ('C_STALE', '10.1', 'completed', ?, ?),
                ('C_ACTIVE', '20.2', 'active', ?, ?);
            """,
            (now - 100 * day, now - 95 * day, now - 100 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT INTO thread_context (channel_id, thread_ts, max_words) VALUES ('C_STALE', '10.1', 100), ('C_ACTIVE', '20.2', 100);"
        )
        conn.execute(
            "INSERT INTO thread_usage_meta (channel_id, thread_ts, channel_name, created_at_str, last_updated) VALUES ('C_STALE', '10.1', 'c', 'd', ?), ('C_ACTIVE', '20.2', 'c', 'd', ?);",
            (now - 95 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT INTO thread_notes_state (channel_id, thread_ts, live_note_content, updated_at) VALUES ('C_STALE', '10.1', 'old', ?), ('C_ACTIVE', '20.2', 'keep', ?);",
            (now - 95 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT INTO thread_retry_state (channel_id, thread_ts, retry_queue_json, already_retried_json, errored_503_json, updated_at) VALUES ('C_STALE', '10.1', '[]', '[]', '[]', ?), ('C_ACTIVE', '20.2', '[]', '[]', '[]', ?);",
            (now - 95 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT INTO thread_generations (channel_id, thread_ts, generation, updated_at) VALUES ('C_STALE', '10.1', 3, ?), ('C_ACTIVE', '20.2', 1, ?);",
            (now - 95 * day, now - 95 * day),
        )

        # 2. Spend ledger: 1 old (>200d), 1 recent
        conn.execute(
            """
            INSERT INTO spend_ledger (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp) VALUES
                ('C_SP', '1.1', 'm', 10, 5, 0.01, ?),
                ('C_SP', '1.2', 'm', 10, 5, 0.02, ?);
            """,
            (now - 200 * day, now - 5 * day),
        )

        # 3. Expired HITL with custom grace days
        conn.execute(
            """
            INSERT INTO hitl_approvals (
                request_id, channel_id, thread_ts, agent_name, skill_name,
                fn_name, fn_args, args_hash, status, created_at, expires_at
            ) VALUES ('req_grace', 'C_G', '1.1', 'A', 's', 'f', '{}', 'h', 'DENIED', ?, ?);
            """,
            (now - 10 * day, now - 4 * day),
        )

    # 4. Audit anchors: create real current-month log + closed on-disk month + orphaned month
    log_audit_event("TEST_EV", {"type": "test", "id": "1"}, "act", "tgt", severity="CRITICAL")
    closed_month = "2020_01"
    orphan_month = "2019_12"
    closed_file = audit_logger.audit_dir / f"audit_{closed_month}.jsonl"
    closed_file.write_text("", encoding="utf-8")

    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO audit_anchors (month, seq, entry_hash, anchored_at) VALUES
                (?, 10, 'h10', '2020-01-01'),
                (?, 20, 'h20', '2020-01-15'),
                (?, 5, 'ho5', '2019-12-01'),
                (?, 999, 'hcur', '2026-01-01');
            """,
            (closed_month, closed_month, orphan_month, current_month),
        )

    # 5. Filesystem archives & downloads
    flat_dir = tmp_path / "flat"
    notes_dir = tmp_path / "notes_arch"
    dl_dir = tmp_path / "downloads"
    flat_dir.mkdir()
    notes_dir.mkdir()
    dl_dir.mkdir()

    old_flat = flat_dir / "old_hist.md"
    old_flat.write_text("old", encoding="utf-8")
    os.utime(old_flat, (now - 100 * day, now - 100 * day))

    old_note = notes_dir / "old_note.md"
    old_note.write_text("old", encoding="utf-8")
    os.utime(old_note, (now - 100 * day, now - 100 * day))

    old_dl = dl_dir / "C1_1" / "file.txt"
    old_dl.parent.mkdir(parents=True)
    old_dl.write_text("dl", encoding="utf-8")
    os.utime(old_dl, (now - 48 * 3600.0, now - 48 * 3600.0))

    cfg_flat(flat_dir)
    cfg_notes(notes_dir)
    # Plan 305: register a live (not-done) in-process task for the 'active' session so the
    # retention sweep must preserve it via the live-task filter.
    live_task = MagicMock()
    live_task.done.return_value = False
    thread_state_manager.set_active_task("C_ACTIVE", "20.2", live_task)
    try:
        # First pass: opt-in defaults (0) preserve spend_ledger and flat/notes archives
        res_opt_in = prune_expired_records(
            retention_expired_grace_days=3,
            retention_thread_sessions_days=90,
            retention_spend_ledger_days=0,
            retention_downloads_hours=24,
            retention_flat_histories_days=0,
            compact_audit_anchors=True,
        )
        assert res_opt_in["thread_sessions"] == 1
        assert res_opt_in["hitl_approvals"] == 1
        assert res_opt_in["spend_ledger"] == 0
        assert res_opt_in["flat_histories"] == 0
        assert res_opt_in["thread_notes"] == 0
        assert res_opt_in["audit_anchors"] == 2  # closed seq=10 + orphan seq=5 removed; closed seq=20 + current kept
        assert old_flat.exists() and old_note.exists()

        # Verify cleanup_old_downloads honors injected dir and TTL
        assert cleanup_old_downloads(max_age_seconds=24 * 3600.0, downloads_dir=dl_dir) == 1
        assert not old_dl.exists()

        # Verify closed month retains MAX(seq)=20 and current month retains both anchors
        with get_connection() as conn:
            assert conn.execute("SELECT COUNT(*) FROM thread_sessions").fetchone()[0] == 1
            assert conn.execute("SELECT COUNT(*) FROM thread_context WHERE channel_id = 'C_STALE'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM thread_usage_meta WHERE channel_id = 'C_STALE'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM thread_notes_state WHERE channel_id = 'C_STALE'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM thread_retry_state WHERE channel_id = 'C_STALE'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM thread_generations WHERE channel_id = 'C_STALE'").fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM thread_generations WHERE channel_id = 'C_ACTIVE'").fetchone()[0] == 1
            closed_seqs = [r[0] for r in conn.execute("SELECT seq FROM audit_anchors WHERE month = ?", (closed_month,)).fetchall()]
            assert closed_seqs == [20]
            assert conn.execute("SELECT COUNT(*) FROM audit_anchors WHERE month = ?", (orphan_month,)).fetchone()[0] == 0
            assert conn.execute("SELECT COUNT(*) FROM audit_anchors WHERE month = ?", (current_month,)).fetchone()[0] >= 1

        # Remove synthetic empty closed file and dummy current seq=999 anchor, then verify real audit integrity still passes
        closed_file.unlink(missing_ok=True)
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM audit_anchors WHERE month = ? OR (month = ? AND seq = 999);", (closed_month, current_month))
        assert verify_audit_log_integrity().valid is True

        # Second pass: explicit positive spend/archive retention windows prune old items
        res_enabled = prune_expired_records(
            retention_spend_ledger_days=180,
            retention_flat_histories_days=90,
        )
        assert res_enabled["spend_ledger"] == 1
        assert res_enabled["flat_histories"] == 1
        assert res_enabled["thread_notes"] == 1
        assert not old_flat.exists() and not old_note.exists()
    finally:
        thread_state_manager.pop_active_task("C_ACTIVE", "20.2")
        thread_state_manager.evict_in_memory_thread("C_ACTIVE", "20.2")
        rst_flat()
        rst_notes()


def test_da1_09_retention_prune_preserves_paused_and_checkpointed_threads():
    """DA1-09 (DEEP-213): the retention sweep must never delete a paused session or a thread with an
    unexpired active checkpoint / pending HITL request — including their thread_generations rows."""
    from core.database import get_db_transaction
    from services.retention_service import prune_expired_records

    now = time.time()
    day = 86400.0

    with get_db_transaction(immediate=True) as conn:
        # Paused stale session WITH an unexpired ACTIVE checkpoint -> fully preserved
        conn.execute(
            "INSERT OR REPLACE INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_PAUSED', '1.1', 'paused', ?, ?);",
            (now - 100 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT OR REPLACE INTO thread_generations (channel_id, thread_ts, generation, updated_at) VALUES ('C_PAUSED', '1.1', 7, ?);",
            (now - 95 * day,),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_checkpoints (
                checkpoint_id, session_id, channel_id, thread_ts, agent_key,
                pause_reason, messages_json, status, created_at, expires_at
            ) VALUES ('chk_da109_keep', 'S', 'C_PAUSED', '1.1', 'A1', 'circuit_breaker', '[]', 'ACTIVE', ?, ?);
            """,
            (now - 95 * day, now + 1000),
        )
        # Completed stale session with an unexpired ACTIVE checkpoint -> also preserved (checkpoint guard)
        conn.execute(
            "INSERT OR REPLACE INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_CHK', '2.2', 'completed', ?, ?);",
            (now - 100 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT OR REPLACE INTO thread_generations (channel_id, thread_ts, generation, updated_at) VALUES ('C_CHK', '2.2', 3, ?);",
            (now - 95 * day,),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_checkpoints (
                checkpoint_id, session_id, channel_id, thread_ts, agent_key,
                pause_reason, messages_json, status, created_at, expires_at
            ) VALUES ('chk_da109_keep2', 'S', 'C_CHK', '2.2', 'A1', 'hitl', '[]', 'PENDING', ?, ?);
            """,
            (now - 95 * day, now + 1000),
        )
        # Completed stale session with a PENDING HITL request -> preserved
        conn.execute(
            "INSERT OR REPLACE INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_HITL', '3.3', 'completed', ?, ?);",
            (now - 100 * day, now - 95 * day),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO hitl_approvals (
                request_id, channel_id, thread_ts, agent_name, skill_name,
                fn_name, fn_args, args_hash, status, created_at, expires_at
            ) VALUES ('req_da109', 'C_HITL', '3.3', 'A', 's', 'f', '{}', 'h', 'PENDING', ?, ?);
            """,
            (now - 95 * day, now + 1000),
        )
        # Plain completed stale session with NO checkpoint/hitl -> must be cascaded away
        conn.execute(
            "INSERT OR REPLACE INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_GONE', '4.4', 'completed', ?, ?);",
            (now - 100 * day, now - 95 * day),
        )
        conn.execute(
            "INSERT OR REPLACE INTO thread_generations (channel_id, thread_ts, generation, updated_at) VALUES ('C_GONE', '4.4', 9, ?);",
            (now - 95 * day,),
        )

    prune_expired_records(retention_thread_sessions_days=30, retention_checkpoints_days=3650)

    with get_db_transaction(immediate=True) as conn:
        def has(table, ch, ts):
            return conn.execute(
                f"SELECT 1 FROM {table} WHERE channel_id = ? AND thread_ts = ?;", (ch, ts)
            ).fetchone() is not None

        assert has("thread_sessions", "C_PAUSED", "1.1") is True
        assert has("thread_generations", "C_PAUSED", "1.1") is True
        assert conn.execute(
            "SELECT generation FROM thread_generations WHERE channel_id = 'C_PAUSED' AND thread_ts = '1.1';"
        ).fetchone()[0] == 7
        assert has("turn_checkpoints", "C_PAUSED", "1.1") is True
        assert has("thread_sessions", "C_CHK", "2.2") is True
        assert has("thread_generations", "C_CHK", "2.2") is True
        assert has("thread_sessions", "C_HITL", "3.3") is True
        assert has("thread_sessions", "C_GONE", "4.4") is False
        assert has("thread_generations", "C_GONE", "4.4") is False


# ---------------------------------------------------------------------------
# DA1-17 (DEEP-317) required tests: TTL pruning of data/invalid_settings/ archives.
# ---------------------------------------------------------------------------


def test_da1_17_retention_prunes_old_invalid_settings_archives(tmp_path):
    """Old archives (>retention_invalid_settings_days) are pruned; fresh ones preserved; 0 disables."""
    import os

    from config_store.startup_diagnostics import startup_diagnostics
    from services.retention_service import prune_expired_records

    invalid_dir = tmp_path / "invalid_settings"
    invalid_dir.mkdir(parents=True, exist_ok=True)
    startup_diagnostics.configure_paths(invalid_settings_dir=invalid_dir)

    now = time.time()
    day = 86400.0
    old_file = invalid_dir / "system_settings_20200101_000000_abcdef123456.json"
    fresh_file = invalid_dir / "system_settings_20990101_000000_abcdef654321.json"
    old_file.write_text('{"old": true}', encoding="utf-8")
    fresh_file.write_text('{"fresh": true}', encoding="utf-8")
    os.utime(old_file, (now - 45 * day, now - 45 * day))
    os.utime(fresh_file, (now - 1 * day, now - 1 * day))

    try:
        # Default 30-day TTL: old (45d) pruned, fresh (1d) kept.
        res = prune_expired_records(retention_invalid_settings_days=30)
        assert res["invalid_settings"] == 1
        assert not old_file.exists()
        assert fresh_file.exists()

        # TTL = 0 disables pruning entirely.
        res_disabled = prune_expired_records(retention_invalid_settings_days=0)
        assert res_disabled["invalid_settings"] == 0
        assert fresh_file.exists()
    finally:
        startup_diagnostics.reset_paths()


@pytest.mark.anyio
async def test_deep230_causal_drain_hooks_run_sequentially_in_order(tmp_path):
    """Positive (DEEP-230 / T-2.6): drain hooks run SEQUENTIALLY sorted by
    (order, registration_index) — thread_state (10) completes before thread_notes (20)
    starts, and thread_notes completes before usage_tracker (30) starts."""
    import asyncio

    from services import flat_history_recorder
    from core.paths import set_downloads_dir_override
    from services.retention_service import (
        execute_gdpr_thread_erasure,
        register_thread_drain_hook,
        unregister_thread_drain_hook,
    )

    flat_history_recorder.configure_paths(tmp_path / "flat")
    set_downloads_dir_override(tmp_path / "downloads")
    cid, tts = "C_DEEP230_DRAIN", "1712346500.00666"
    events: list[tuple[str, str]] = []

    def _make_hook(name: str):
        async def _hook(c: str, t: str, caller_task) -> None:
            events.append(("start", name))
            await asyncio.sleep(0.02)
            events.append(("end", name))

        return _hook

    # Register in scrambled order; the (order, registration_index) sort must fix the sequence
    register_thread_drain_hook("usage_tracker", _make_hook("usage_tracker"), order=30)
    register_thread_drain_hook("thread_state", _make_hook("thread_state"), order=10)
    register_thread_drain_hook("thread_notes", _make_hook("thread_notes"), order=20)
    try:
        result = await execute_gdpr_thread_erasure(cid, tts, actor={"type": "admin_user", "id": "U_ADMIN"})
        assert result.is_complete is True
        # Strict interleave proves sequential execution (asyncio.gather would interleave all starts first)
        assert events == [
            ("start", "thread_state"),
            ("end", "thread_state"),
            ("start", "thread_notes"),
            ("end", "thread_notes"),
            ("start", "usage_tracker"),
            ("end", "usage_tracker"),
        ]
    finally:
        unregister_thread_drain_hook("usage_tracker")
        unregister_thread_drain_hook("thread_state")
        unregister_thread_drain_hook("thread_notes")
        flat_history_recorder.reset_paths()
        set_downloads_dir_override(None)


@pytest.mark.anyio
async def test_t24_gdpr_erasure_not_blocked_by_hitl_continuation():
    """Plan 299 (T-2.4) positive: while a HITL-resumed multi-turn continuation is running
    (continue_discussion_from_turn_result in flight), execute_gdpr_thread_erasure must
    acquire the ingress + sibling-resume locks promptly and complete without hanging —
    the continuation holds the sibling-resume lock only across resume_from_checkpoint
    (pre-fix it held the lock across the whole multi-turn discussion and blocked erasure)."""
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from adapters.slack.actions.hitl_actions import _execute_and_resume_hitl_approval
    from core.thread_locks import (
        reset_sibling_resume_locks,
        reset_thread_ingress_locks,
        reset_thread_io_locks,
    )
    from services.retention_service import execute_gdpr_thread_erasure
    from services.turn_checkpoint_store import turn_checkpoint_store

    ch, ts = "C_T24_ERASE_BLOCK", "1712346600.01010"
    thread_state_manager.reset_all()
    reset_thread_io_locks()
    reset_sibling_resume_locks()
    reset_thread_ingress_locks()

    req = SimpleNamespace(
        request_id="req_t24_erasure",
        channel_id=ch,
        thread_ts=ts,
        agent_name="Arbitrator",
        fn_name="safe_lookup",
        fn_args={"q": "x"},
    )
    turn_checkpoint_store.save_checkpoint(
        TurnCheckpoint(
            checkpoint_id="chk_t24_erasure",
            session_id=f"{ch}:{ts}",
            channel_id=ch,
            thread_ts=ts,
            agent_key="Arbitrator",
            pause_reason="hitl",
            hitl_request_id="req_t24_erasure",
            status="ACTIVE",
            my_generation=0,
        )
    )

    continuation_started = asyncio.Event()
    release_continuation = asyncio.Event()

    async def _slow_continuation(**kwargs):
        """Simulates the multi-turn discussion that continue_discussion_from_turn_result runs."""
        continuation_started.set()
        try:
            await asyncio.wait_for(release_continuation.wait(), timeout=30.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            pass

    resume_mock = AsyncMock(
        return_value={"ok": True, "agent_key": "Arbitrator", "final_text": "Resumed turn done."}
    )
    try:
        with (
            patch("adapters.slack.actions.hitl_actions.is_slack_admin", return_value=True),
            patch("services.hitl.consume_tool_approval", return_value=True),
            patch("services.hitl.consume_tool_approval_async", new=AsyncMock(return_value=True)),
            patch("skills.registry.skill_registry.execute_tool_async", AsyncMock(return_value="tool_ok")),
            patch(
                "adapters.slack.actions.hitl_actions.post_message_to_slack",
                AsyncMock(return_value={"ok": True}),
            ),
            patch("orchestration.turn_pipeline.TurnPipeline.resume_from_checkpoint", resume_mock),
            patch(
                "orchestration.agent_router.continue_discussion_from_turn_result",
                new=AsyncMock(side_effect=_slow_continuation),
            ),
        ):
            await _execute_and_resume_hitl_approval(req, user_id="U_ADMIN")
            # The resumed turn dispatched its continuation; wait until it is in flight.
            await asyncio.wait_for(continuation_started.wait(), timeout=10.0)

            # GDPR erasure must acquire both locks and complete promptly despite the
            # running multi-turn continuation (pre-fix this blocked unboundedly).
            result = await asyncio.wait_for(
                execute_gdpr_thread_erasure(ch, ts, actor={"type": "slack_user", "id": "U_ADMIN"}),
                timeout=15.0,
            )
            assert result.is_complete is True
    finally:
        release_continuation.set()
        # Let the dispatched continuation task finish cleanly before resetting state.
        active = thread_state_manager.get_active_task(ch, ts)
        if active is not None and not active.done():
            try:
                await asyncio.wait_for(active, timeout=5.0)
            except (asyncio.TimeoutError, asyncio.CancelledError, Exception):
                pass
        thread_state_manager.reset_all()
        reset_thread_io_locks()
        reset_sibling_resume_locks()
        reset_thread_ingress_locks()
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM turn_checkpoints WHERE channel_id = ?;", (ch,))


def test_multi_day_retention_prunes_aged_context_and_abandoned_active_sessions():
    """Plan 305 positive/boundary: multi-day retention prunes aged completed rows AND abandoned
    crashed 'active' rows (no live task) from thread_sessions + thread_context, while threads
    with a live in-process task, paused status, an unexpired active checkpoint, or a pending
    HITL request are all preserved."""
    from unittest.mock import MagicMock

    from core.database import get_db_transaction
    from services.retention_service import prune_expired_records

    now = time.time()
    day = 86400.0
    aged = now - 2 * day

    ch_done, ts_done = "C_RET_DONE", "1.1"
    ch_abandoned, ts_abandoned = "C_RET_ABANDONED", "2.2"
    ch_live, ts_live = "C_RET_LIVE", "3.3"
    ch_paused, ts_paused = "C_RET_PAUSED", "4.4"
    ch_chk, ts_chk = "C_RET_CHK", "5.5"
    ch_hitl, ts_hitl = "C_RET_HITL", "6.6"
    all_keys = [
        (ch_done, ts_done),
        (ch_abandoned, ts_abandoned),
        (ch_live, ts_live),
        (ch_paused, ts_paused),
        (ch_chk, ts_chk),
        (ch_hitl, ts_hitl),
    ]

    with get_db_transaction(immediate=True) as conn:
        for ch, ts, status in [
            (ch_done, ts_done, "completed"),
            (ch_abandoned, ts_abandoned, "active"),  # abandoned crash: no live task
            (ch_live, ts_live, "active"),  # protected by live task below
            (ch_paused, ts_paused, "paused"),
            (ch_chk, ts_chk, "completed"),
            (ch_hitl, ts_hitl, "completed"),
        ]:
            conn.execute(
                "INSERT OR REPLACE INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES (?, ?, ?, ?, ?);",
                (ch, ts, status, aged, aged),
            )
            conn.execute(
                "INSERT OR REPLACE INTO thread_context (channel_id, thread_ts, max_words) VALUES (?, ?, 7);",
                (ch, ts),
            )
        # Unexpired ACTIVE checkpoint protects ch_chk
        conn.execute(
            """
            INSERT OR REPLACE INTO turn_checkpoints (
                checkpoint_id, session_id, channel_id, thread_ts, agent_key,
                pause_reason, messages_json, status, created_at, expires_at
            ) VALUES ('chk_ret_keep', 'S', ?, ?, 'A1', 'hitl', '[]', 'ACTIVE', ?, ?);
            """,
            (ch_chk, ts_chk, aged, now + 1000),
        )
        # Pending HITL request protects ch_hitl
        conn.execute(
            """
            INSERT OR REPLACE INTO hitl_approvals (
                request_id, channel_id, thread_ts, agent_name, skill_name,
                fn_name, fn_args, args_hash, status, created_at, expires_at
            ) VALUES ('req_ret_keep', ?, ?, 'A', 's', 'f', '{}', 'h', 'PENDING', ?, ?);
            """,
            (ch_hitl, ts_hitl, aged, now + 1000),
        )

    # Live in-process (not-done) task protects ch_live
    live_task = MagicMock()
    live_task.done.return_value = False
    thread_state_manager.set_active_task(ch_live, ts_live, live_task)
    try:
        counts = prune_expired_records(retention_thread_sessions_days=1)
        assert counts.get("thread_sessions", 0) >= 2
        with get_connection() as conn:
            # Aged completed + abandoned 'active' rows are pruned from both tables
            for ch, ts in [(ch_done, ts_done), (ch_abandoned, ts_abandoned)]:
                assert (
                    conn.execute(
                        "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
                    ).fetchone()
                    is None
                ), f"{ch}:{ts} should have been pruned from thread_sessions"
                assert (
                    conn.execute(
                        "SELECT 1 FROM thread_context WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
                    ).fetchone()
                    is None
                ), f"{ch}:{ts} should have been cascade-pruned from thread_context"
            # Live task / paused / checkpointed / HITL-pending threads are preserved
            for ch, ts in [(ch_live, ts_live), (ch_paused, ts_paused), (ch_chk, ts_chk), (ch_hitl, ts_hitl)]:
                assert (
                    conn.execute(
                        "SELECT 1 FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
                    ).fetchone()
                    is not None
                ), f"{ch}:{ts} must be preserved in thread_sessions"
                assert (
                    conn.execute(
                        "SELECT 1 FROM thread_context WHERE channel_id = ? AND thread_ts = ?", (ch, ts)
                    ).fetchone()
                    is not None
                ), f"{ch}:{ts} must be preserved in thread_context"
    finally:
        thread_state_manager.pop_active_task(ch_live, ts_live)
        thread_state_manager.evict_in_memory_thread(ch_live, ts_live)
        with get_db_transaction(immediate=True) as conn:
            for ch, ts in all_keys:
                conn.execute("DELETE FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?", (ch, ts))
                conn.execute("DELETE FROM thread_context WHERE channel_id = ? AND thread_ts = ?", (ch, ts))
            conn.execute("DELETE FROM turn_checkpoints WHERE checkpoint_id = 'chk_ret_keep'")
            conn.execute("DELETE FROM hitl_approvals WHERE request_id = 'req_ret_keep'")
