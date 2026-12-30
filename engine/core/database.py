"""
Embedded SQLite State Engine for Izvor.
Provides zero-infrastructure ACID state storage using standard library sqlite3 in WAL mode.
"""

from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager
import asyncio
import concurrent.futures
import logging
from pathlib import Path
import queue
import sqlite3
import threading
from typing import Any, TypeVar

from core.paths import DB_PATH

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

BASELINE_SCHEMA_STATEMENTS = [
    # 1. Thread Sessions (Discussion state, scheduling, remaining agents, turns)
    """
    CREATE TABLE IF NOT EXISTS thread_sessions (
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
        last_user_event_ts REAL DEFAULT NULL,
        initiator_user_id TEXT DEFAULT NULL,
        skill_priority_tiers TEXT NOT NULL DEFAULT '[]',
        stop_snapshot TEXT DEFAULT NULL,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_thread_sessions_activity ON thread_sessions(last_activity);",

    # 2. Thread Context (Constraints, word limits, language locks, attached files)
    """
    CREATE TABLE IF NOT EXISTS thread_context (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        history_limit_config TEXT,
        max_words INTEGER,
        min_words INTEGER,
        scribe_max_words INTEGER,
        scribe_min_words INTEGER,
        language TEXT,
        excluded_agents TEXT NOT NULL DEFAULT '[]',
        included_agents TEXT NOT NULL DEFAULT '[]',
        format_modifiers TEXT NOT NULL DEFAULT '{}',
        file_context TEXT,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,

    # 3. Spend Ledger (Transactional append-only ledger for token and USD accounting)
    """
    CREATE TABLE IF NOT EXISTS spend_ledger (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        model_name TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        cost_usd REAL NOT NULL,
        timestamp REAL NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_spend_thread ON spend_ledger(channel_id, thread_ts);",
    "CREATE INDEX IF NOT EXISTS idx_spend_timestamp ON spend_ledger(timestamp);",

    # 4. Human-In-The-Loop Approvals
    """
    CREATE TABLE IF NOT EXISTS hitl_approvals (
        request_id TEXT PRIMARY KEY,
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        agent_name TEXT NOT NULL,
        skill_name TEXT NOT NULL,
        fn_name TEXT NOT NULL,
        fn_args TEXT NOT NULL,
        args_hash TEXT NOT NULL,
        initiator_user_id TEXT,
        status TEXT NOT NULL CHECK(status IN ('PENDING', 'APPROVED', 'DENIED', 'CONSUMED')),
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_hitl_lookup ON hitl_approvals(channel_id, thread_ts, fn_name, args_hash);",
    "CREATE INDEX IF NOT EXISTS idx_hitl_expiry ON hitl_approvals(expires_at);",

    # 5. Thread-Scoped Skill Grants
    """
    CREATE TABLE IF NOT EXISTS thread_skills (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        agent_id TEXT NOT NULL,
        skill_name TEXT NOT NULL,
        granted_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        PRIMARY KEY (channel_id, thread_ts, agent_id, skill_name)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_skills_expiry ON thread_skills(expires_at);",

    # 6. Event Deduplication
    """
    CREATE TABLE IF NOT EXISTS event_dedup (
        event_id TEXT PRIMARY KEY,
        received_at REAL NOT NULL,
        channel_id TEXT DEFAULT NULL,
        thread_ts TEXT DEFAULT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_event_dedup_time ON event_dedup(received_at);",
    "CREATE INDEX IF NOT EXISTS idx_event_dedup_thread ON event_dedup(channel_id, thread_ts);",

    # 7. Thread Usage Metadata (Replaces per-turn thread_usage_data.json fsync writes)
    """
    CREATE TABLE IF NOT EXISTS thread_usage_meta (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        channel_name TEXT NOT NULL,
        created_at_str TEXT NOT NULL,
        usage_msg_ts TEXT,
        is_completed INTEGER NOT NULL DEFAULT 0,
        last_updated REAL NOT NULL,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_usage_meta_updated ON thread_usage_meta(last_updated);",

    # 8. Thread Notes & Conclusion State (Persists Scribe note pointers across server restarts)
    """
    CREATE TABLE IF NOT EXISTS thread_notes_state (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        live_note_ts TEXT,
        live_note_content TEXT,
        conclusion_note_ts TEXT,
        conclusion_note_content TEXT,
        is_live_pinned INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_notes_state_updated ON thread_notes_state(updated_at);",

    # 9. Turn Checkpoints (Durable Checkpointing for HITL & Circuit Breaker)
    """
    CREATE TABLE IF NOT EXISTS turn_checkpoints (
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
        isolated_branch INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_session ON turn_checkpoints(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_hitl ON turn_checkpoints(hitl_request_id);",
    "CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_thread ON turn_checkpoints(channel_id, thread_ts);",
    "CREATE INDEX IF NOT EXISTS idx_turn_checkpoints_expiry ON turn_checkpoints(expires_at);",

    # 10. Turn Traces (Execution observability spans across stages)
    """
    CREATE TABLE IF NOT EXISTS turn_traces (
        trace_id TEXT PRIMARY KEY,
        session_id TEXT NOT NULL,
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        agent_key TEXT NOT NULL,
        stage_name TEXT NOT NULL,
        duration_ms REAL NOT NULL,
        prompt_tokens INTEGER DEFAULT 0,
        completion_tokens INTEGER DEFAULT 0,
        tools_called TEXT DEFAULT '[]',
        status TEXT NOT NULL,
        error_message TEXT,
        created_at REAL NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_session ON turn_traces(session_id);",
    "CREATE INDEX IF NOT EXISTS idx_turn_traces_created ON turn_traces(created_at);",
]

AUDIT_ANCHORS_STATEMENTS = [
    # 11. Audit Anchors (Head-hash anchors for detecting JSONL log truncation)
    """
    CREATE TABLE IF NOT EXISTS audit_anchors (
        month TEXT NOT NULL,
        seq INTEGER NOT NULL,
        entry_hash TEXT NOT NULL,
        anchored_at TEXT NOT NULL,
        PRIMARY KEY (month, seq)
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_audit_anchors_month_seq ON audit_anchors(month, seq);",
]

AUDIT_ANCHORS_FILE_SIZE_STATEMENTS = [
    # DA-303: file-size anchors so tail truncation of the last <=9 INFO records is detectable.
    # CREATE IF NOT EXISTS first so synthetic/legacy DBs lacking audit_anchors don't break the
    # subsequent ALTER (duplicate-column errors are tolerated by the migration runner).
    """
    CREATE TABLE IF NOT EXISTS audit_anchors (
        month TEXT NOT NULL,
        seq INTEGER NOT NULL,
        entry_hash TEXT NOT NULL,
        anchored_at TEXT NOT NULL,
        file_size INTEGER DEFAULT NULL,
        PRIMARY KEY (month, seq)
    );
    """,
    "ALTER TABLE audit_anchors ADD COLUMN file_size INTEGER DEFAULT NULL;",
]

SESSION_DURABILITY_STATEMENTS = [
    # 12. Thread Session Durability (Workflow snapshot, open debate, consensus reached)
    "ALTER TABLE thread_sessions ADD COLUMN workflow_snapshot TEXT DEFAULT NULL;",
    "ALTER TABLE thread_sessions ADD COLUMN open_debate BOOLEAN NOT NULL DEFAULT 0;",
    "ALTER TABLE thread_sessions ADD COLUMN consensus_reached BOOLEAN NOT NULL DEFAULT 0;",
]

SESSION_CONVERGENCE_STATEMENTS = [
    # 13. Thread Session Convergence Durability (Speaker streak across restarts)
    "ALTER TABLE thread_sessions ADD COLUMN convergence_speakers TEXT NOT NULL DEFAULT '[]';",
]

SESSION_NULLABLE_REMAINING_STATEMENTS = [
    # 14. Rebuild legacy thread_sessions tables where remaining_agents had NOT NULL DEFAULT '[]'
    "DROP TABLE IF EXISTS thread_sessions_new;",
    """
    CREATE TABLE thread_sessions_new (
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
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
    """
    INSERT INTO thread_sessions_new (
        channel_id, thread_ts, status, remaining_agents, custom_flow,
        stop_requested, rounds, round_sequence, initial_prompt,
        created_at, last_activity, workflow_snapshot, open_debate,
        consensus_reached, convergence_speakers
    )
    SELECT
        channel_id,
        thread_ts,
        status,
        CASE WHEN status = 'completed' AND remaining_agents = '[]' THEN NULL ELSE remaining_agents END,
        custom_flow,
        stop_requested,
        rounds,
        round_sequence,
        initial_prompt,
        created_at,
        last_activity,
        workflow_snapshot,
        open_debate,
        consensus_reached,
        convergence_speakers
    FROM thread_sessions;
    """,
    "DROP TABLE thread_sessions;",
    "ALTER TABLE thread_sessions_new RENAME TO thread_sessions;",
    "CREATE INDEX IF NOT EXISTS idx_thread_sessions_activity ON thread_sessions(last_activity);",
]

SESSION_ACTIVE_PROMPT_STATEMENTS = [
    # 15. Active human prompt per round and pure-skill flag durability across bot-triggered turns
    "ALTER TABLE thread_sessions ADD COLUMN active_prompt TEXT DEFAULT NULL;",
    "ALTER TABLE thread_sessions ADD COLUMN is_pure_skill_task INTEGER NOT NULL DEFAULT 0;",
]

TURN_CHECKPOINTS_PROMPT_STATEMENTS = [
    # Ensure turn_checkpoints exists on partial legacy schemas (e.g. v4 upgrades without baseline step 9)
    """
    CREATE TABLE IF NOT EXISTS turn_checkpoints (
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
        isolated_branch INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    );
    """,
    "ALTER TABLE turn_checkpoints ADD COLUMN prompt TEXT NOT NULL DEFAULT '';",
]

TURN_CHECKPOINTS_GENERATION_STATEMENTS = [
    "ALTER TABLE turn_checkpoints ADD COLUMN my_generation INTEGER DEFAULT NULL;",
]

TURN_CHECKPOINTS_CLAIMED_AT_STATEMENTS = [
    "ALTER TABLE turn_checkpoints ADD COLUMN claimed_at REAL DEFAULT NULL;",
]

THREAD_RETRY_STATE_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS thread_retry_state (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        retry_queue_json TEXT NOT NULL DEFAULT '[]',
        already_retried_json TEXT NOT NULL DEFAULT '[]',
        errored_503_json TEXT NOT NULL DEFAULT '[]',
        updated_at REAL NOT NULL,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS thread_generations (
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        generation INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL,
        PRIMARY KEY (channel_id, thread_ts)
    );
    """,
]

SEED_THREAD_GENERATIONS_STATEMENTS = [
    """
    INSERT INTO thread_generations (channel_id, thread_ts, generation, updated_at)
    SELECT channel_id, thread_ts, MAX(my_generation), strftime('%s', 'now')
    FROM turn_checkpoints
    WHERE my_generation IS NOT NULL
    GROUP BY channel_id, thread_ts
    ON CONFLICT(channel_id, thread_ts) DO UPDATE SET
        generation = MAX(thread_generations.generation, excluded.generation),
        updated_at = excluded.updated_at;
    """,
]

EVENT_DEDUP_THREAD_SCOPE_STATEMENTS = [
    "CREATE TABLE IF NOT EXISTS event_dedup (event_id TEXT PRIMARY KEY, received_at REAL NOT NULL);",
    "ALTER TABLE event_dedup ADD COLUMN channel_id TEXT DEFAULT NULL;",
    "ALTER TABLE event_dedup ADD COLUMN thread_ts TEXT DEFAULT NULL;",
    "CREATE INDEX IF NOT EXISTS idx_event_dedup_thread ON event_dedup(channel_id, thread_ts);",
]

TEST_SPEND_LEDGER_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS test_spend_ledger (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT NOT NULL DEFAULT 'e2e',
        run_id TEXT DEFAULT NULL,
        channel_id TEXT NOT NULL,
        thread_ts TEXT NOT NULL,
        model_name TEXT NOT NULL,
        prompt_tokens INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        cost_usd REAL NOT NULL,
        timestamp REAL NOT NULL
    );
    """,
    "CREATE INDEX IF NOT EXISTS idx_test_spend_timestamp ON test_spend_ledger(timestamp);",
]

PRINCIPAL_EVENT_TS_AND_INTERMEDIATE_MSG_STATEMENTS = [
    # 16. DA1-07/DA1-12/DA1-13 (DEEP-311, DEEP-316, DEEP-218, DEEP-221): initiator principal on
    # sessions + checkpoints, monotonic last_user_event_ts watermark, and persisted intermediate
    # status-message ts for HITL pause/resume reconciliation.
    "ALTER TABLE thread_sessions ADD COLUMN last_user_event_ts REAL DEFAULT NULL;",
    "ALTER TABLE thread_sessions ADD COLUMN initiator_user_id TEXT DEFAULT NULL;",
    "ALTER TABLE turn_checkpoints ADD COLUMN initiator_user_id TEXT DEFAULT NULL;",
    "ALTER TABLE turn_checkpoints ADD COLUMN intermediate_msg_ts TEXT DEFAULT NULL;",
]

SESSION_SKILL_PRIORITY_STATEMENTS = [
    # 17. Skill-authorized priority tiers per round (decouples skill prioritization from workflow queue order)
    "ALTER TABLE thread_sessions ADD COLUMN skill_priority_tiers TEXT NOT NULL DEFAULT '[]';",
]

SESSION_STOP_SNAPSHOT_STATEMENTS = [
    # 17. Resumable /stop snapshot for /continue and /resume
    "ALTER TABLE thread_sessions ADD COLUMN stop_snapshot TEXT DEFAULT NULL;",
]

TURN_CHECKPOINTS_ISOLATED_BRANCH_STATEMENTS = [
    # 18. DEEP-224 (plan 295 T-2.3): persist isolated_branch on durable mid-turn checkpoints
    # so scatter branches resume with isolated_branch=True (additive, non-destructive).
    # CREATE IF NOT EXISTS first so partial legacy schemas (e.g. v4-v6 upgrades without
    # baseline step 9) don't break the subsequent ALTER; the duplicate-column error from
    # the ALTER is tolerated by the migration runner.
    """
    CREATE TABLE IF NOT EXISTS turn_checkpoints (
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
        isolated_branch INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    );
    """,
    "ALTER TABLE turn_checkpoints ADD COLUMN isolated_branch INTEGER NOT NULL DEFAULT 0;",
]

MIGRATIONS: list[tuple[int, str, list[str]]] = [
    (1, "baseline_schema", BASELINE_SCHEMA_STATEMENTS),
    (2, "audit_anchors_and_indices", AUDIT_ANCHORS_STATEMENTS),
    (3, "thread_session_durability", SESSION_DURABILITY_STATEMENTS),
    (4, "thread_session_convergence_speakers", SESSION_CONVERGENCE_STATEMENTS),
    (5, "thread_sessions_nullable_remaining_agents", SESSION_NULLABLE_REMAINING_STATEMENTS),
    (6, "thread_sessions_active_prompt_and_pure_skill", SESSION_ACTIVE_PROMPT_STATEMENTS),
    (7, "turn_checkpoints_prompt_column", TURN_CHECKPOINTS_PROMPT_STATEMENTS),
    (8, "turn_checkpoints_generation_column", TURN_CHECKPOINTS_GENERATION_STATEMENTS),
    (9, "thread_retry_state_and_generations", THREAD_RETRY_STATE_STATEMENTS),
    (10, "turn_checkpoints_claimed_at_column", TURN_CHECKPOINTS_CLAIMED_AT_STATEMENTS),
    (11, "audit_anchors_file_size_column", AUDIT_ANCHORS_FILE_SIZE_STATEMENTS),
    (12, "seed_thread_generations_from_checkpoints", SEED_THREAD_GENERATIONS_STATEMENTS),
    (13, "event_dedup_thread_scope", EVENT_DEDUP_THREAD_SCOPE_STATEMENTS),
    (14, "test_spend_ledger", TEST_SPEND_LEDGER_STATEMENTS),
    (15, "add_principal_event_ts_and_intermediate_msg_columns", PRINCIPAL_EVENT_TS_AND_INTERMEDIATE_MSG_STATEMENTS),
    (16, "thread_sessions_skill_priority_tiers", SESSION_SKILL_PRIORITY_STATEMENTS),
    (17, "thread_sessions_stop_snapshot", SESSION_STOP_SNAPSHOT_STATEMENTS),
    (18, "turn_checkpoints_isolated_branch_column", TURN_CHECKPOINTS_ISOLATED_BRANCH_STATEMENTS),
]


_db_busy_timeout_provider: Callable[[], float] | None = None


def set_db_busy_timeout_provider(provider: Callable[[], float] | None) -> None:
    """Injectable provider for dynamic busy timeout, decoupling core/database from orchestration."""
    global _db_busy_timeout_provider
    _db_busy_timeout_provider = provider


def _get_db_busy_timeout() -> float:
    if _db_busy_timeout_provider is not None:
        try:
            return float(_db_busy_timeout_provider())
        except (AttributeError, ImportError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug(f"[DATABASE] Busy timeout provider fallback: {exc}")
    try:
        import os

        return float(os.getenv("IZVOR_DB_BUSY_TIMEOUT", "5.0"))
    except (TypeError, ValueError):
        return 5.0


_WriterTask = tuple[Callable[[sqlite3.Connection], Any], concurrent.futures.Future[Any]]


class DatabaseManager:
    """
    Manages connections and schema for Izvor's embedded SQLite database.
    Operates in WAL mode with busy timeouts to support concurrent reads and serialized writes.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        self._custom_db_path = db_path
        self._init_lock = threading.RLock()
        self._initialized_paths: set[Path] = set()
        self._local = threading.local()
        self._conns_lock = threading.Lock()
        self._thread_conns: dict[int, dict[Path, sqlite3.Connection]] = {}
        # DA-206: dedicated serialized off-loop writer (single thread + queue) so write
        # transactions never run on the event-loop thread.
        self._writer_lock = threading.Lock()
        self._writer_queue: queue.Queue[_WriterTask | None] | None = None
        self._writer_thread: threading.Thread | None = None

    @property
    def db_path(self) -> Path:
        if self._custom_db_path is not None:
            return self._custom_db_path
        return DB_PATH

    def configure_paths(self, db_path: Path | None = None) -> None:
        """Configures or resets the database path for test isolation without global monkeypatching."""
        self.close_all_connections()
        self._custom_db_path = db_path
        if db_path is not None:
            self.init_db(db_path)

    def reset_paths(self) -> None:
        """Resets the custom database path back to the canonical default."""
        self.configure_paths(None)

    def _evict_dead_thread_connections(self) -> None:
        """Evicts and closes SQLite connections belonging to terminated threads."""
        active_thread_ids = {t.ident for t in threading.enumerate()}
        dead_ids = [tid for tid in self._thread_conns if tid not in active_thread_ids]
        for tid in dead_ids:
            dead_conns = self._thread_conns.pop(tid, {})
            for c in dead_conns.values():
                try:
                    c.close()
                except Exception as e:  # noqa: BLE001
                    logger.debug("Error closing dead thread connection: %s", e)

    def _ensure_schema_initialized(self, conn: sqlite3.Connection, target_path: Path) -> None:
        """Idempotently executes MIGRATIONS once per database file path using PRAGMA user_version."""
        resolved = target_path.resolve()
        if resolved in self._initialized_paths:
            return

        with self._init_lock:
            if resolved in self._initialized_paths:
                return
            cursor = conn.execute("PRAGMA user_version;")
            row = cursor.fetchone()
            current_version = int(row[0]) if row else 0
            if current_version >= MIGRATIONS[-1][0]:
                self._initialized_paths.add(resolved)
                return
            for version, description, statements in MIGRATIONS:
                if version > current_version:
                    conn.execute("BEGIN IMMEDIATE;")
                    try:
                        for stmt in statements:
                            stmt_clean = stmt.strip()
                            if stmt_clean:
                                try:
                                    conn.execute(stmt_clean)
                                except sqlite3.OperationalError as op_err:
                                    if "duplicate column name" in str(op_err).lower():
                                        pass
                                    else:
                                        raise
                        conn.execute(f"PRAGMA user_version = {version};")
                        conn.execute("COMMIT;")
                        logger.info(
                            f"[DATABASE] Applied migration {version} ({description}) to {resolved}."
                        )
                    except Exception:
                        try:
                            conn.execute("ROLLBACK;")
                        except (sqlite3.Error, RuntimeError, OSError) as rb_err:
                            logger.debug(f"[DATABASE] Migration rollback ignored: {rb_err}")
                        raise
            self._initialized_paths.add(resolved)
            logger.info(f"[DATABASE] SQLite schema at {resolved} initialized up to version {MIGRATIONS[-1][0]} (WAL mode).")

    def create_connection(self) -> sqlite3.Connection:
        """Creates a new sqlite3 connection configured with WAL and performance pragmas."""
        target_path = self.db_path
        target_path.parent.mkdir(parents=True, exist_ok=True)

        busy_timeout = _get_db_busy_timeout()
        conn = sqlite3.connect(
            str(target_path),
            timeout=busy_timeout,
            check_same_thread=False,
            isolation_level=None,  # Autocommit mode by default; manual transactions with BEGIN
        )
        conn.row_factory = sqlite3.Row

        # Concurrency & Durability Pragmas
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout * 1000)};")
        conn.execute("PRAGMA foreign_keys = ON;")
        self._ensure_schema_initialized(conn, target_path)
        return conn

    def _get_cached_connection(self) -> sqlite3.Connection:
        target_path = self.db_path.resolve()
        tid = threading.get_ident()
        with self._conns_lock:
            self._evict_dead_thread_connections()
            if tid not in self._thread_conns:
                self._thread_conns[tid] = {}
            thread_conns = self._thread_conns[tid]

        conn = thread_conns.get(target_path)
        if conn is not None:
            try:
                conn.execute("SELECT 1;")
                # DA-208: a cached connection left inside a transaction that THIS thread did
                # not open via transaction() (e.g. a BaseException escaped a block and the
                # rollback failed) must never be reused — roll it back defensively instead of
                # leaking an open write transaction. When this thread IS inside transaction()
                # (in_transaction flag set), the open transaction is legitimate — leave it alone.
                if conn.in_transaction and not getattr(self._local, "in_transaction", False):
                    logger.warning("[DATABASE] Cached connection found in open transaction; rolling back defensively.")
                    try:
                        conn.execute("ROLLBACK;")
                    except Exception as rb_err:  # noqa: BLE001
                        logger.debug(f"[DATABASE] Defensive rollback of cached connection failed: {rb_err}")
                return conn
            except Exception:  # noqa: BLE001
                with self._conns_lock:
                    thread_conns.pop(target_path, None)

        conn = self.create_connection()
        with self._conns_lock:
            thread_conns[target_path] = conn
        return conn

    def close_all_connections(self) -> None:
        """
        Closes cached SQLite connections owned by the current thread or dead threads.
        Avoids closing connections belonging to still-live foreign worker threads across thread boundaries.
        """
        current_tid = threading.get_ident()
        alive_tids = {t.ident for t in threading.enumerate() if t.ident is not None}
        with self._conns_lock:
            remaining_tids: dict[int, dict[Path, sqlite3.Connection]] = {}
            for tid, thread_conns in list(self._thread_conns.items()):
                if tid == current_tid or tid not in alive_tids:
                    for conn in thread_conns.values():
                        try:
                            conn.close()
                        except Exception as e:  # noqa: BLE001
                            logger.debug("Error closing connection during close_all: %s", e)
                else:
                    remaining_tids[tid] = thread_conns
            self._thread_conns = remaining_tids
        with self._init_lock:
            self._initialized_paths.clear()

    # --- DA-206: serialized off-loop writer -------------------------------------

    def _writer_loop(self) -> None:
        """Writer thread body: executes queued write functions one at a time, each inside
        its own BEGIN IMMEDIATE transaction on this thread's cached connection."""
        q = self._writer_queue
        while q is not None:
            item = q.get()
            try:
                if item is None:
                    return
                fn, cfut = item
                if cfut.cancelled():
                    continue
                try:
                    with self.transaction(immediate=True) as conn:
                        result = fn(conn)
                    if not cfut.done():
                        try:
                            cfut.set_result(result)
                        except concurrent.futures.InvalidStateError:
                            pass
                except BaseException as e:  # noqa: BLE001 - propagate everything to the awaiter
                    if not cfut.done():
                        try:
                            cfut.set_exception(e)
                        except concurrent.futures.InvalidStateError:
                            pass
            finally:
                q.task_done()

    def start_writer(self) -> None:
        """Starts the dedicated DB writer thread (idempotent)."""
        with self._writer_lock:
            if self._writer_thread is not None and self._writer_thread.is_alive():
                return
            self._writer_queue = queue.Queue()
            self._writer_thread = threading.Thread(
                target=self._writer_loop, name="izvor-db-writer", daemon=True
            )
            self._writer_thread.start()
            logger.info("[DATABASE] Dedicated off-loop SQLite writer thread started.")

    def stop_writer(self) -> None:
        """Stops the dedicated DB writer thread (idempotent)."""
        with self._writer_lock:
            q = self._writer_queue
            thread = self._writer_thread
            self._writer_queue = None
            self._writer_thread = None
        if q is not None:
            q.put(None)
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

    async def run_write(self, fn: Callable[[sqlite3.Connection], _T]) -> _T:
        """
        DA-206: runs fn(conn) inside a serialized BEGIN IMMEDIATE transaction on the
        dedicated writer thread, keeping blocking SQLite writes off the event loop.
        Nested get_db_transaction()/get_connection() calls inside fn run on the same
        writer thread and nest as savepoints on the same connection.
        """
        if self._writer_thread is None or not self._writer_thread.is_alive():
            self.start_writer()
        q = self._writer_queue
        assert q is not None
        cfut: concurrent.futures.Future[_T] = concurrent.futures.Future()
        q.put((fn, cfut))
        return await asyncio.wrap_future(cfut)

    @contextmanager
    def get_connection(self) -> Generator[sqlite3.Connection, None, None]:
        """Context manager yielding a thread-safe cached connection."""
        conn = self._get_cached_connection()
        yield conn

    @contextmanager
    def transaction(self, immediate: bool = True) -> Generator[sqlite3.Connection, None, None]:
        """
        Re-entrant context manager for atomic write transactions on the cached connection.
        Uses BEGIN IMMEDIATE for the outermost transaction and SAVEPOINTs for nested calls.
        """
        tx_depth = getattr(self._local, "tx_depth", 0)
        conn = self._get_cached_connection()
        if tx_depth == 0:
            self._local.tx_depth = 1
            self._local.in_transaction = True
            try:
                if immediate:
                    conn.execute("BEGIN IMMEDIATE;")
                else:
                    conn.execute("BEGIN;")
                yield conn
                conn.execute("COMMIT;")
            except BaseException:
                # DA-208: roll back on BaseException too (CancelledError, KeyboardInterrupt,
                # SystemExit) so an open write transaction never leaks from a cancelled block.
                try:
                    conn.execute("ROLLBACK;")
                except Exception as rollback_err:  # noqa: BLE001
                    logger.debug(f"[DATABASE] Rollback failed or unneeded: {rollback_err}")
                raise
            finally:
                self._local.tx_depth = 0
                self._local.in_transaction = False
        else:
            sp_name = f"sp_{tx_depth}"
            self._local.tx_depth = tx_depth + 1
            conn.execute(f"SAVEPOINT {sp_name};")
            try:
                yield conn
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
            except BaseException:
                # DA-208: BaseException (e.g. CancelledError) must also roll back the savepoint.
                try:
                    conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                    conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                except Exception as rollback_err:  # noqa: BLE001
                    logger.debug(f"[DATABASE] Savepoint rollback failed: {rollback_err}")
                raise
            finally:
                self._local.tx_depth = tx_depth

    def init_db(self, db_path: Path | None = None) -> None:
        """Initializes all database tables and indices idempotently."""
        if db_path is not None:
            self._custom_db_path = db_path

        with self.transaction(immediate=True) as conn:
            cursor = conn.execute("PRAGMA user_version;")
            row = cursor.fetchone()
            current_version = int(row[0]) if row else 0
            if current_version >= MIGRATIONS[-1][0]:
                with self._init_lock:
                    self._initialized_paths.add(self.db_path.resolve())
                return
            for version, description, statements in MIGRATIONS:
                if version > current_version:
                    for stmt in statements:
                        stmt_clean = stmt.strip()
                        if stmt_clean:
                            try:
                                conn.execute(stmt_clean)
                            except sqlite3.OperationalError as op_err:
                                if "duplicate column name" in str(op_err).lower():
                                    pass
                                else:
                                    raise
                    conn.execute(f"PRAGMA user_version = {version};")
                    logger.info(
                        f"[DATABASE] Applied migration {version} ({description}) to {self.db_path}."
                    )
        with self._init_lock:
            self._initialized_paths.add(self.db_path.resolve())
        logger.info(f"[DATABASE] SQLite database initialized at {self.db_path} up to version {MIGRATIONS[-1][0]} (WAL mode).")


# Global singleton database manager
db_manager = DatabaseManager()


def get_connection() -> AbstractContextManager[sqlite3.Connection]:
    return db_manager.get_connection()


def get_db_transaction(immediate: bool = True) -> AbstractContextManager[sqlite3.Connection]:
    return db_manager.transaction(immediate=immediate)


async def run_db_write(fn: Callable[[sqlite3.Connection], _T]) -> _T:
    """DA-206: async entry point — runs fn(conn) in a serialized BEGIN IMMEDIATE transaction
    on the dedicated off-loop writer thread, so the event loop never blocks on SQLite writes."""
    return await db_manager.run_write(fn)


def init_db(db_path: Path | None = None) -> None:
    db_manager.init_db(db_path=db_path)
