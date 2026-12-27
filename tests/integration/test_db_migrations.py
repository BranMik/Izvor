import concurrent.futures
from pathlib import Path

from core.database import DatabaseManager, MIGRATIONS


def test_pragma_user_version_advancement(tmp_path: Path):
    db_file = tmp_path / "test_migrations.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()

    with mgr.get_connection() as conn:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == MIGRATIONS[-1][0]
        assert ver >= 2


def test_nested_savepoint_transaction_commit_and_partial_rollback(tmp_path: Path):
    db_file = tmp_path / "test_nested.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()

    with mgr.get_connection() as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS test_savepoints (k TEXT PRIMARY KEY, v TEXT)")
        conn.commit()

    with mgr.transaction(immediate=True) as outer_conn:
        outer_conn.execute(
            "INSERT INTO test_savepoints (k, v) VALUES (?, ?)",
            ("outer_key", "outer_val"),
        )
        # Inner savepoint rolls back cleanly without aborting outer transaction
        try:
            with mgr.transaction(immediate=True) as inner_conn:
                inner_conn.execute(
                    "INSERT INTO test_savepoints (k, v) VALUES (?, ?)",
                    ("inner_rollback_key", "should_not_persist"),
                )
                raise ValueError("abort inner savepoint")
        except ValueError:
            pass

        # Inner savepoint commits atomically into outer transaction
        with mgr.transaction(immediate=True) as inner_ok:
            inner_ok.execute(
                "INSERT INTO test_savepoints (k, v) VALUES (?, ?)",
                ("inner_commit_key", "persisted"),
            )

    with mgr.get_connection() as conn:
        rows = dict(conn.execute("SELECT k, v FROM test_savepoints").fetchall())
    assert rows["outer_key"] == "outer_val"
    assert rows["inner_commit_key"] == "persisted"
    assert "inner_rollback_key" not in rows


def test_dead_thread_connection_cleanup(tmp_path: Path):
    db_file = tmp_path / "test_threads.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()

    def thread_worker():
        with mgr.get_connection() as conn:
            conn.execute("SELECT 1;").fetchone()

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(thread_worker) for _ in range(3)]
        for f in futures:
            f.result()

    # Trigger eviction pass
    mgr._evict_dead_thread_connections()
    with mgr._conns_lock:
        # After worker threads die, no dead thread connections remain
        active_ids = {t.ident for t in __import__("threading").enumerate()}
        assert all(tid in active_ids for tid in mgr._thread_conns.keys())


def test_migration_v4_legacy_not_null_remaining_agents_to_v5(tmp_path: Path):
    """Verifies Migration 5 rebuilds legacy thread_sessions with NOT NULL remaining_agents to nullable DEFAULT NULL."""
    import sqlite3
    from core.database import db_manager
    from orchestration.state.discussion_store import DiscussionStateStore

    db_file = tmp_path / "legacy_v4.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute(
        """
        CREATE TABLE thread_sessions (
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('active', 'paused', 'completed')),
            remaining_agents TEXT NOT NULL DEFAULT '[]',
            current_turn INTEGER NOT NULL DEFAULT 0,
            custom_flow INTEGER NOT NULL DEFAULT 0,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            rounds INTEGER NOT NULL DEFAULT 0,
            round_sequence TEXT NOT NULL DEFAULT '[]',
            initial_prompt TEXT,
            created_at REAL NOT NULL,
            last_activity REAL NOT NULL,
            workflow_snapshot TEXT DEFAULT NULL,
            open_debate BOOLEAN NOT NULL DEFAULT 0,
            consensus_reached BOOLEAN NOT NULL DEFAULT 0,
            convergence_speakers TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY (channel_id, thread_ts)
        );
        """
    )
    conn.execute(
        """
        INSERT INTO thread_sessions (
            channel_id, thread_ts, status, remaining_agents, current_turn,
            round_sequence, initial_prompt, created_at, last_activity, workflow_snapshot
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            "C_LEGACY",
            "1794841510.427189",
            "completed",
            "[]",
            0,
            '["agent-10001", "agent-10002"]',
            "Initial prompt",
            1000.0,
            1005.0,
            '{"mode": "fixed"}',
        ),
    )
    conn.execute("PRAGMA user_version = 4;")
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)

        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            assert ver >= 6

            cols = {
                row["name"]: row
                for row in migrated_conn.execute("PRAGMA table_info(thread_sessions)").fetchall()
            }
            assert cols["remaining_agents"]["notnull"] == 0
            assert "current_turn" not in cols
            assert "active_prompt" in cols
            assert "is_pure_skill_task" in cols

            row = migrated_conn.execute(
                "SELECT status, remaining_agents, round_sequence, initial_prompt, workflow_snapshot "
                "FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                ("C_LEGACY", "1794841510.427189"),
            ).fetchone()
            assert row["status"] == "completed"
            assert row["remaining_agents"] is None
            assert row["round_sequence"] == '["agent-10001", "agent-10002"]'
            assert row["initial_prompt"] == "Initial prompt"
            assert row["workflow_snapshot"] == '{"mode": "fixed"}'

        store = DiscussionStateStore()
        assert store.has_remaining_agents_key("C_LEGACY", "1794841510.427189") is False

        # Inserting a brand-new thread with remaining_agents=None and clearing an empty queue must succeed
        store.set_workflow_snapshot("C_NEW", "1794999999.0001", {"mode": "fixed"})
        store.set_initial_prompt("C_NEW", "1794999999.0001", "Fresh prompt")
        assert store.get_initial_prompt("C_NEW", "1794999999.0001") == "Fresh prompt"

        store.set_remaining_agents("C_NEW", "1794999999.0001", [])
        assert store.has_remaining_agents_key("C_NEW", "1794999999.0001") is True
        store.clear_remaining_agents("C_NEW", "1794999999.0001")
        assert store.has_remaining_agents_key("C_NEW", "1794999999.0001") is False

        store.set_active_prompt("C_NEW", "1794999999.0001", "Round 2 prompt")
        assert store.get_active_prompt("C_NEW", "1794999999.0001") == "Round 2 prompt"
        assert store.get_initial_prompt("C_NEW", "1794999999.0001") == "Fresh prompt"

        store.set_is_pure_skill_task("C_NEW", "1794999999.0001", True)
        assert store.get_is_pure_skill_task("C_NEW", "1794999999.0001") is True
        store.clear_is_pure_skill_task("C_NEW", "1794999999.0001")
        assert store.get_is_pure_skill_task("C_NEW", "1794999999.0001") is False
    finally:
        db_manager.configure_paths(orig_db_path)


def test_migration_v6_to_v7_adds_turn_checkpoints_prompt(tmp_path):
    """TKT-1210 (C7): Migration 7 adds prompt TEXT NOT NULL DEFAULT '' to pre-existing v6 turn_checkpoints tables."""
    import sqlite3
    from core.database import db_manager

    db_file = tmp_path / "v6_checkpoints.db"
    conn = sqlite3.connect(db_file)
    conn.execute("PRAGMA user_version = 6;")
    # v5's table rebuild reads FROM thread_sessions, so a v6 fixture must include it
    conn.execute(
        """
        CREATE TABLE thread_sessions (
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            status TEXT NOT NULL,
            remaining_agents TEXT DEFAULT NULL,
            custom_flow INTEGER NOT NULL DEFAULT 0,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            rounds INTEGER NOT NULL DEFAULT 0,
            round_sequence TEXT NOT NULL DEFAULT '[]',
            initial_prompt TEXT,
            created_at REAL NOT NULL,
            last_activity REAL NOT NULL,
            PRIMARY KEY (channel_id, thread_ts)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE turn_checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            agent_key TEXT NOT NULL,
            pause_reason TEXT NOT NULL,
            hitl_request_id TEXT,
            messages_json TEXT NOT NULL,
            pending_tool_call_json TEXT,
            active_tools_json TEXT,
            skills_used_json TEXT,
            token_mapping_json TEXT,
            accumulated_history_json TEXT,
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO turn_checkpoints (
            checkpoint_id, session_id, channel_id, thread_ts, agent_key,
            pause_reason, messages_json, status, created_at, expires_at
        ) VALUES ('chk_v6', 'C1:T1', 'C1', 'T1', 'agent-10001', 'circuit_breaker', '[]', 'ACTIVE', 100.0, 9999999999.0);
        """
    )
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)
        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            cols = {
                row["name"]: row
                for row in migrated_conn.execute("PRAGMA table_info(turn_checkpoints)").fetchall()
            }
            assert "prompt" in cols
            assert cols["prompt"]["dflt_value"] == "''"
            assert "my_generation" in cols
            assert cols["my_generation"]["dflt_value"] == "NULL"
            row = migrated_conn.execute(
                "SELECT prompt, my_generation FROM turn_checkpoints WHERE checkpoint_id = 'chk_v6'"
            ).fetchone()
            assert row["prompt"] == ""
            assert row["my_generation"] is None

            dedup_cols = {
                row["name"]
                for row in migrated_conn.execute("PRAGMA table_info(event_dedup)").fetchall()
            }
            assert "channel_id" in dedup_cols
            assert "thread_ts" in dedup_cols
    finally:
        db_manager.configure_paths(orig_db_path)



def test_migration_v14_to_v15_adds_principal_event_ts_and_intermediate_msg_columns(tmp_path: Path):
    """DA1-07/DA1-12/DA1-13: Migration 15 (v14 -> v15) adds last_user_event_ts + initiator_user_id
    to thread_sessions and initiator_user_id + intermediate_msg_ts to turn_checkpoints, idempotently."""
    import sqlite3
    from core.database import db_manager

    db_file = tmp_path / "v14_principal.db"
    conn = sqlite3.connect(db_file)
    conn.execute("PRAGMA user_version = 14;")
    conn.execute(
        """
        CREATE TABLE thread_sessions (
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            status TEXT NOT NULL,
            remaining_agents TEXT DEFAULT NULL,
            custom_flow INTEGER NOT NULL DEFAULT 0,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            rounds INTEGER NOT NULL DEFAULT 0,
            round_sequence TEXT NOT NULL DEFAULT '[]',
            initial_prompt TEXT,
            created_at REAL NOT NULL,
            last_activity REAL NOT NULL,
            workflow_snapshot TEXT DEFAULT NULL,
            open_debate BOOLEAN NOT NULL DEFAULT 0,
            consensus_reached BOOLEAN NOT NULL DEFAULT 0,
            convergence_speakers TEXT NOT NULL DEFAULT '[]',
            active_prompt TEXT DEFAULT NULL,
            is_pure_skill_task INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (channel_id, thread_ts)
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE turn_checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            agent_key TEXT NOT NULL,
            pause_reason TEXT NOT NULL,
            hitl_request_id TEXT,
            messages_json TEXT NOT NULL,
            pending_tool_call_json TEXT,
            active_tools_json TEXT,
            skills_used_json TEXT,
            token_mapping_json TEXT,
            accumulated_history_json TEXT,
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            prompt TEXT NOT NULL DEFAULT '',
            my_generation INTEGER DEFAULT NULL,
            claimed_at REAL DEFAULT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_V14', 't.1', 'active', 1.0, 2.0);"
    )
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)
        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            assert ver >= 15

            session_cols = {
                row["name"] for row in migrated_conn.execute("PRAGMA table_info(thread_sessions)").fetchall()
            }
            chk_cols = {
                row["name"] for row in migrated_conn.execute("PRAGMA table_info(turn_checkpoints)").fetchall()
            }
            assert "last_user_event_ts" in session_cols
            assert "initiator_user_id" in session_cols
            assert "initiator_user_id" in chk_cols
            assert "intermediate_msg_ts" in chk_cols

            # Pre-existing rows survive with NULL defaults
            row = migrated_conn.execute(
                "SELECT last_user_event_ts, initiator_user_id FROM thread_sessions WHERE channel_id = 'C_V14';"
            ).fetchone()
            assert row["last_user_event_ts"] is None
            assert row["initiator_user_id"] is None

        # Idempotent: a brand-new manager over the same file is a no-op at the current version
        mgr2 = DatabaseManager(db_path=db_file)
        mgr2.init_db()
        with mgr2.get_connection() as again:
            ver2 = again.execute("PRAGMA user_version;").fetchone()[0]
            assert ver2 == MIGRATIONS[-1][0]
    finally:
        db_manager.configure_paths(orig_db_path)


def test_fresh_baseline_schema_includes_v15_columns(tmp_path: Path):
    """Fresh DBs (baseline CREATE TABLE) must expose the same v15 columns as migrated DBs."""
    db_file = tmp_path / "fresh_v15.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()
    with mgr.get_connection() as conn:
        session_cols = {row["name"] for row in conn.execute("PRAGMA table_info(thread_sessions)").fetchall()}
        chk_cols = {row["name"] for row in conn.execute("PRAGMA table_info(turn_checkpoints)").fetchall()}
    assert {"last_user_event_ts", "initiator_user_id"} <= session_cols
    assert {"initiator_user_id", "intermediate_msg_ts"} <= chk_cols


def test_migration_v15_to_v16_adds_skill_priority_tiers_column(tmp_path: Path):
    """Plan 274: Migration 16 (v15 -> v16) adds skill_priority_tiers TEXT NOT NULL DEFAULT '[]'
    to thread_sessions; DiscussionStateStore set/get/clear round-trips and tombstones cleanly."""
    import sqlite3
    from core.database import db_manager
    from orchestration.state.discussion_store import DiscussionStateStore

    db_file = tmp_path / "v15_skill_tiers.db"
    conn = sqlite3.connect(db_file)
    conn.execute("PRAGMA user_version = 15;")
    conn.execute(
        """
        CREATE TABLE thread_sessions (
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('active', 'paused', 'completed')),
            remaining_agents TEXT DEFAULT NULL,
            custom_flow INTEGER NOT NULL DEFAULT 0,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            rounds INTEGER NOT NULL DEFAULT 0,
            round_sequence TEXT NOT NULL DEFAULT '[]',
            initial_prompt TEXT,
            created_at REAL NOT NULL,
            last_activity REAL NOT NULL,
            workflow_snapshot TEXT DEFAULT NULL,
            open_debate BOOLEAN NOT NULL DEFAULT 0,
            consensus_reached BOOLEAN NOT NULL DEFAULT 0,
            convergence_speakers TEXT NOT NULL DEFAULT '[]',
            active_prompt TEXT DEFAULT NULL,
            is_pure_skill_task INTEGER NOT NULL DEFAULT 0,
            last_user_event_ts REAL DEFAULT NULL,
            initiator_user_id TEXT DEFAULT NULL,
            PRIMARY KEY (channel_id, thread_ts)
        );
        """
    )
    conn.execute(
        "INSERT INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_V15', 't.1', 'active', 1.0, 2.0);"
    )
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)
        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            assert ver >= 16
            cols = {
                row["name"]: row
                for row in migrated_conn.execute("PRAGMA table_info(thread_sessions)").fetchall()
            }
            assert "skill_priority_tiers" in cols
            assert cols["skill_priority_tiers"]["dflt_value"] == "'[]'"
            # Pre-existing rows survive with the '[]' default
            row = migrated_conn.execute(
                "SELECT skill_priority_tiers FROM thread_sessions WHERE channel_id = 'C_V15';"
            ).fetchone()
            assert row["skill_priority_tiers"] == "[]"

        store = DiscussionStateStore()
        assert store.get_skill_priority_tiers("C_V15", "t.1") == []
        # set normalizes (dedups within tier, drops empty tiers/non-strings) and round-trips
        store.set_skill_priority_tiers("C_V15", "t.1", [["agent-10009", "agent-10009", ""], [], ["agent-10010"]])
        assert store.get_skill_priority_tiers("C_V15", "t.1") == [["agent-10009"], ["agent-10010"]]
        store.clear_skill_priority_tiers("C_V15", "t.1")
        assert store.get_skill_priority_tiers("C_V15", "t.1") == []

        # Malformed JSON reads back as []
        with db_manager.get_connection() as c:
            c.execute(
                "UPDATE thread_sessions SET skill_priority_tiers = 'not-json' WHERE channel_id = 'C_V15' AND thread_ts = 't.1';"
            )
        assert store.get_skill_priority_tiers("C_V15", "t.1") == []

        # Tombstone: a row whose only data is skill_priority_tiers is tombstoned to '[]' on clear
        store.set_skill_priority_tiers("C_TOMB", "t.2", [["agent-10009"]])
        assert store.get_skill_priority_tiers("C_TOMB", "t.2") == [["agent-10009"]]
        store.clear_skill_priority_tiers("C_TOMB", "t.2")
        assert store.get_skill_priority_tiers("C_TOMB", "t.2") == []
        with db_manager.get_connection() as c:
            tomb = c.execute(
                "SELECT status, skill_priority_tiers FROM thread_sessions WHERE channel_id = 'C_TOMB' AND thread_ts = 't.2';"
            ).fetchone()
            assert tomb["status"] == "completed"
            assert tomb["skill_priority_tiers"] == "[]"

        # Idempotent: a brand-new manager over the same file is a no-op at the current version
        mgr2 = DatabaseManager(db_path=db_file)
        mgr2.init_db()
        with mgr2.get_connection() as again:
            assert again.execute("PRAGMA user_version;").fetchone()[0] == MIGRATIONS[-1][0]
    finally:
        db_manager.configure_paths(orig_db_path)


def test_fresh_baseline_schema_includes_skill_priority_tiers(tmp_path: Path):
    """Fresh DBs (baseline CREATE TABLE) must expose skill_priority_tiers like migrated DBs."""
    db_file = tmp_path / "fresh_v16.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()
    with mgr.get_connection() as conn:
        cols = {row["name"]: row for row in conn.execute("PRAGMA table_info(thread_sessions)").fetchall()}
    assert "skill_priority_tiers" in cols
    assert cols["skill_priority_tiers"]["dflt_value"] == "'[]'"


def test_migration_v16_to_v17_adds_stop_snapshot_column(tmp_path: Path):
    """Plan 293: Migration 17 (v16 -> v17) adds nullable stop_snapshot TEXT DEFAULT NULL to
    thread_sessions. Existing rows keep NULL; DiscussionStateStore snapshot accessors
    round-trip (with authorized_agents set->list->set) and tombstone cleanly."""
    import sqlite3
    from core.database import db_manager
    from orchestration.state.discussion_store import DiscussionStateStore

    db_file = tmp_path / "v16_stop_snapshot.db"
    conn = sqlite3.connect(db_file)
    conn.execute("PRAGMA user_version = 16;")
    conn.execute(
        """
        CREATE TABLE thread_sessions (
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            status TEXT NOT NULL CHECK(status IN ('active', 'paused', 'completed')),
            remaining_agents TEXT DEFAULT NULL,
            custom_flow INTEGER NOT NULL DEFAULT 0,
            stop_requested INTEGER NOT NULL DEFAULT 0,
            rounds INTEGER NOT NULL DEFAULT 0,
            round_sequence TEXT NOT NULL DEFAULT '[]',
            initial_prompt TEXT,
            created_at REAL NOT NULL,
            last_activity REAL NOT NULL,
            workflow_snapshot TEXT DEFAULT NULL,
            open_debate BOOLEAN NOT NULL DEFAULT 0,
            consensus_reached BOOLEAN NOT NULL DEFAULT 0,
            convergence_speakers TEXT NOT NULL DEFAULT '[]',
            active_prompt TEXT DEFAULT NULL,
            is_pure_skill_task INTEGER NOT NULL DEFAULT 0,
            last_user_event_ts REAL DEFAULT NULL,
            initiator_user_id TEXT DEFAULT NULL,
            skill_priority_tiers TEXT NOT NULL DEFAULT '[]',
            PRIMARY KEY (channel_id, thread_ts)
        );
        """
    )
    conn.execute(
        "INSERT INTO thread_sessions (channel_id, thread_ts, status, created_at, last_activity) VALUES ('C_V16', 't.1', 'active', 1.0, 2.0);"
    )
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)
        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            assert ver == 18  # plan 295 T-2.3 adds migration 18 (turn_checkpoints.isolated_branch)
            cols = {
                row["name"]: row
                for row in migrated_conn.execute("PRAGMA table_info(thread_sessions)").fetchall()
            }
            assert "stop_snapshot" in cols
            assert cols["stop_snapshot"]["notnull"] == 0
            assert cols["stop_snapshot"]["type"] == "TEXT"
            # Pre-existing rows survive with NULL stop_snapshot
            row = migrated_conn.execute(
                "SELECT stop_snapshot FROM thread_sessions WHERE channel_id = 'C_V16';"
            ).fetchone()
            assert row["stop_snapshot"] is None

        store = DiscussionStateStore()
        assert store.get_stop_snapshot("C_V16", "t.1") is None
        store.set_stop_snapshot(
            "C_V16",
            "t.1",
            {
                "version": 1,
                "stopped_at": 10.0,
                "remaining_agents": ["agent-10001", "agent-10003"],
                "file_context": {"file_name": "a.pdf", "authorized_agents": {"agent-10001"}},
            },
        )
        snapshot = store.get_stop_snapshot("C_V16", "t.1")
        assert snapshot is not None
        assert snapshot["version"] == 1
        assert snapshot["remaining_agents"] == ["agent-10001", "agent-10003"]
        # authorized_agents serialized as list by _safe_json, restored as set on read
        assert snapshot["file_context"]["authorized_agents"] == {"agent-10001"}
        with db_manager.get_connection() as c:
            raw = c.execute(
                "SELECT stop_snapshot FROM thread_sessions WHERE channel_id = 'C_V16' AND thread_ts = 't.1';"
            ).fetchone()["stop_snapshot"]
        assert isinstance(raw, str)
        import json as _json

        assert _json.loads(raw)["file_context"]["authorized_agents"] == ["agent-10001"]  # list in storage

        store.clear_stop_snapshot("C_V16", "t.1")
        assert store.get_stop_snapshot("C_V16", "t.1") is None

        # Tombstone: a row whose only data is stop_snapshot survives while set, and is
        # tombstoned back to NULL once cleared (has_data includes stop_snapshot).
        store.set_stop_snapshot("C_TOMB17", "t.2", {"version": 1, "remaining_agents": ["agent-10001"]})
        assert store.get_stop_snapshot("C_TOMB17", "t.2") is not None
        with db_manager.get_connection() as c:
            tomb = c.execute(
                "SELECT status, stop_snapshot FROM thread_sessions WHERE channel_id = 'C_TOMB17' AND thread_ts = 't.2';"
            ).fetchone()
            assert tomb["stop_snapshot"] is not None
            assert tomb["status"] == "completed"
        store.clear_stop_snapshot("C_TOMB17", "t.2")
        assert store.get_stop_snapshot("C_TOMB17", "t.2") is None
        with db_manager.get_connection() as c:
            tomb = c.execute(
                "SELECT stop_snapshot FROM thread_sessions WHERE channel_id = 'C_TOMB17' AND thread_ts = 't.2';"
            ).fetchone()
            assert tomb["stop_snapshot"] is None

        # Idempotent: a brand-new manager over the same file is a no-op at the current version
        mgr2 = DatabaseManager(db_path=db_file)
        mgr2.init_db()
        with mgr2.get_connection() as again:
            assert again.execute("PRAGMA user_version;").fetchone()[0] == MIGRATIONS[-1][0]
    finally:
        db_manager.configure_paths(orig_db_path)


def test_fresh_baseline_schema_includes_stop_snapshot(tmp_path: Path):
    """Fresh DBs (baseline CREATE TABLE + migration 17) must expose stop_snapshot like migrated DBs."""
    db_file = tmp_path / "fresh_v17.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()
    with mgr.get_connection() as conn:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == MIGRATIONS[-1][0]
        cols = {row["name"]: row for row in conn.execute("PRAGMA table_info(thread_sessions)").fetchall()}
    assert "stop_snapshot" in cols
    assert cols["stop_snapshot"]["notnull"] == 0
    assert cols["stop_snapshot"]["type"] == "TEXT"


def test_migration_v17_to_v18_adds_turn_checkpoints_isolated_branch(tmp_path: Path):
    """Plan 295 T-2.3 (DEEP-224): migration 18 (v17 -> v18) adds
    `isolated_branch INTEGER NOT NULL DEFAULT 0` to turn_checkpoints. Existing rows keep 0;
    the migration is additive and non-destructive (zero rows dropped/rewritten)."""
    import sqlite3
    from core.database import db_manager

    db_file = tmp_path / "v17_isolated_branch.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("PRAGMA user_version = 17;")
    conn.execute(
        """
        CREATE TABLE turn_checkpoints (
            checkpoint_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            channel_id TEXT NOT NULL,
            thread_ts TEXT NOT NULL,
            agent_key TEXT NOT NULL,
            pause_reason TEXT NOT NULL,
            hitl_request_id TEXT,
            messages_json TEXT NOT NULL,
            pending_tool_call_json TEXT,
            active_tools_json TEXT,
            skills_used_json TEXT,
            token_mapping_json TEXT,
            accumulated_history_json TEXT,
            prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            prompt TEXT NOT NULL DEFAULT '',
            my_generation INTEGER DEFAULT NULL,
            initiator_user_id TEXT DEFAULT NULL,
            intermediate_msg_ts TEXT DEFAULT NULL,
            created_at REAL NOT NULL,
            expires_at REAL NOT NULL
        );
        """
    )
    conn.execute(
        """
        INSERT INTO turn_checkpoints (
            checkpoint_id, session_id, channel_id, thread_ts, agent_key, pause_reason,
            messages_json, status, created_at, expires_at
        ) VALUES ('chk_v17', 'C_V17:t.1', 'C_V17', 't.1', 'agent-10002', 'hitl', '[]', 'ACTIVE', 1.0, 9999999999.0);
        """
    )
    conn.commit()
    conn.close()

    orig_db_path = db_manager.db_path
    try:
        db_manager.configure_paths(db_file)
        with db_manager.get_connection() as migrated_conn:
            ver = migrated_conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0]
            assert ver == 18
            cols = {
                row["name"]: row
                for row in migrated_conn.execute("PRAGMA table_info(turn_checkpoints)").fetchall()
            }
            assert "isolated_branch" in cols
            assert cols["isolated_branch"]["notnull"] == 1
            assert cols["isolated_branch"]["dflt_value"] == "0"
            # Pre-existing row survives with the default 0 (additive, non-destructive)
            row = migrated_conn.execute(
                "SELECT agent_key, isolated_branch FROM turn_checkpoints WHERE checkpoint_id = 'chk_v17';"
            ).fetchone()
            assert row["agent_key"] == "agent-10002"
            assert row["isolated_branch"] == 0

        # Idempotent: a brand-new manager over the same file is a no-op at the current version
        mgr2 = DatabaseManager(db_path=db_file)
        mgr2.init_db()
        with mgr2.get_connection() as again:
            assert again.execute("PRAGMA user_version;").fetchone()[0] == 18
    finally:
        db_manager.configure_paths(orig_db_path)


def test_fresh_baseline_schema_includes_turn_checkpoints_isolated_branch(tmp_path: Path):
    """Fresh DBs (baseline CREATE TABLE) must expose turn_checkpoints.isolated_branch like migrated DBs."""
    db_file = tmp_path / "fresh_v18.db"
    mgr = DatabaseManager(db_path=db_file)
    mgr.init_db()
    with mgr.get_connection() as conn:
        ver = conn.execute("PRAGMA user_version;").fetchone()[0]
        assert ver == MIGRATIONS[-1][0]
        assert ver == 18
        cols = {row["name"]: row for row in conn.execute("PRAGMA table_info(turn_checkpoints)").fetchall()}
    assert "isolated_branch" in cols
    assert cols["isolated_branch"]["notnull"] == 1
    assert cols["isolated_branch"]["dflt_value"] == "0"
