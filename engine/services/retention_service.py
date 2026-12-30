"""
Data Retention Service for Izvor.
Provides lifecycle pruning of expired records and GDPR-compliant thread data erasure (forget_thread).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import logging
import shutil
import threading
import time
from typing import Any, Literal

from config_store.system_settings import (
    get_retention_audit_anchors_compact_enabled,
    get_retention_checkpoints_days,
    get_retention_downloads_hours,
    get_retention_event_dedup_days,
    get_retention_expired_grace_days,
    get_retention_flat_histories_days,
    get_retention_invalid_settings_days,
    get_retention_spend_ledger_days,
    get_retention_thread_sessions_days,
    get_retention_traces_days,
)
from core.database import get_db_transaction

logger = logging.getLogger(__name__)

_purge_hooks_lock = threading.RLock()
_thread_purge_hooks: dict[str, Callable[..., None]] = {}


def register_thread_purge_hook(name: str, hook: Callable[..., None]) -> None:
    """Registers an in-memory purge callback invoked by forget_thread(channel_id, thread_ts).

    Hooks may optionally accept a ``skip_task`` keyword (detected via signature inspection
    at call time), so the callable type is intentionally broad."""
    with _purge_hooks_lock:
        _thread_purge_hooks[name] = hook


def unregister_thread_purge_hook(name: str) -> None:
    """Unregisters a previously registered thread purge hook."""
    with _purge_hooks_lock:
        _thread_purge_hooks.pop(name, None)


# DA1-15 (DEEP-219): async drain hooks run on the event loop BEFORE the worker-thread
# DB/file purge so live satellite/owner tasks are cancelled and awaited before deletion.
# DEEP-230 (T-2.6): hooks carry a causal ``order`` (lower runs first) plus a registration
# index as tie-breaker, and run SEQUENTIALLY (not via asyncio.gather) so each drain
# stage completes before the next starts.
_drain_hooks_lock = threading.Lock()
_thread_drain_hooks: dict[str, tuple[int, int, Callable[[str, str, Any | None], Awaitable[None]]]] = {}
_drain_hook_registration_counter = 0


def register_thread_drain_hook(
    name: str,
    hook: Callable[[str, str, Any | None], Awaitable[None]],
    *,
    order: int = 50,
) -> None:
    """Registers an async drain callback invoked on the event loop inside execute_gdpr_thread_erasure.

    DEEP-230 (T-2.6): drain hooks run sequentially sorted by ``(order, registration_index)``
    so causal dependencies hold (e.g. thread_state order=10 before thread_notes order=20
    before usage_tracker order=30).
    """
    global _drain_hook_registration_counter
    with _drain_hooks_lock:
        _drain_hook_registration_counter += 1
        _thread_drain_hooks[name] = (int(order), _drain_hook_registration_counter, hook)


def unregister_thread_drain_hook(name: str) -> None:
    """Unregisters a previously registered thread drain hook."""
    with _drain_hooks_lock:
        _thread_drain_hooks.pop(name, None)


def _prune_old_markdown_files(directory: Any, cutoff_ts: float) -> int:
    """Deletes *.md files in `directory` older than `cutoff_ts` based on file mtime."""
    if not directory.exists() or not directory.is_dir():
        return 0
    deleted = 0
    for md_file in list(directory.glob("*.md")):
        try:
            if md_file.is_file() and md_file.stat().st_mtime < cutoff_ts:
                md_file.unlink(missing_ok=True)
                deleted += 1
        except OSError as exc:
            logger.debug(f"[RETENTION] Failed pruning archive file {md_file}: {exc}")
    return deleted


def _get_on_disk_audit_months() -> set[str]:
    """Scans audit_logger.audit_dir for existing audit_YYYY_MM.jsonl files and returns normalized month keys."""
    from services.audit_logger import audit_logger

    base_dir = audit_logger.audit_dir
    months: set[str] = set()
    if not base_dir.exists() or not base_dir.is_dir():
        return months
    for path in base_dir.glob("audit_*.jsonl"):
        stem = path.stem  # e.g. audit_2026_11
        if stem.startswith("audit_"):
            raw_month = stem[len("audit_") :]
            if raw_month:
                months.add(raw_month.replace("-", "_"))
    return months


def prune_expired_records(
    retention_checkpoints_days: int | None = None,
    retention_traces_days: int | None = None,
    retention_event_dedup_days: int | None = None,
    retention_expired_grace_days: int | None = None,
    retention_thread_sessions_days: int | None = None,
    retention_spend_ledger_days: int | None = None,
    retention_downloads_hours: int | None = None,
    retention_flat_histories_days: int | None = None,
    retention_invalid_settings_days: int | None = None,
    compact_audit_anchors: bool | None = None,
) -> dict[str, int]:
    """
    Deletes expired records across SQLite tables and filesystem caches using centralized system_settings:
    - turn_checkpoints older than retention_checkpoints_days or where expires_at < now
    - turn_traces older than retention_traces_days
    - event_dedup older than retention_event_dedup_days
    - hitl_approvals and thread_skills older than retention_expired_grace_days past expiration
    - inactive thread_sessions (cascading to thread_context, thread_usage_meta, thread_notes_state)
    - spend_ledger older than retention_spend_ledger_days (opt-in; 0 = disabled)
    - safe audit_anchors compaction on closed past months (keeping terminal MAX(seq) per on-disk JSONL month)
    - downloaded Slack attachments older than retention_downloads_hours
    - flat-histories and thread_notes markdown archives older than retention_flat_histories_days (opt-in; 0 = disabled)
    """
    chk_days = (
        retention_checkpoints_days if retention_checkpoints_days is not None else get_retention_checkpoints_days()
    )
    trace_days = retention_traces_days if retention_traces_days is not None else get_retention_traces_days()
    event_days = (
        retention_event_dedup_days if retention_event_dedup_days is not None else get_retention_event_dedup_days()
    )
    grace_days = (
        retention_expired_grace_days if retention_expired_grace_days is not None else get_retention_expired_grace_days()
    )
    sessions_days = (
        retention_thread_sessions_days
        if retention_thread_sessions_days is not None
        else get_retention_thread_sessions_days()
    )
    spend_days = (
        retention_spend_ledger_days if retention_spend_ledger_days is not None else get_retention_spend_ledger_days()
    )
    downloads_hours = (
        retention_downloads_hours if retention_downloads_hours is not None else get_retention_downloads_hours()
    )
    flat_days = (
        retention_flat_histories_days
        if retention_flat_histories_days is not None
        else get_retention_flat_histories_days()
    )
    invalid_settings_days = (
        retention_invalid_settings_days
        if retention_invalid_settings_days is not None
        else get_retention_invalid_settings_days()
    )
    compact_anchors = (
        compact_audit_anchors
        if compact_audit_anchors is not None
        else get_retention_audit_anchors_compact_enabled()
    )

    now = time.time()
    chk_cutoff = now - (chk_days * 86400.0)
    trace_cutoff = now - (trace_days * 86400.0)
    event_cutoff = now - (event_days * 86400.0)
    expired_grace_cutoff = now - (grace_days * 86400.0)

    pruned_counts: dict[str, int] = {
        "turn_checkpoints": 0,
        "turn_traces": 0,
        "event_dedup": 0,
        "hitl_approvals": 0,
        "thread_skills": 0,
        "thread_sessions": 0,
        "spend_ledger": 0,
        "test_spend_ledger": 0,
        "audit_anchors": 0,
        "downloads": 0,
        "flat_histories": 0,
        "thread_notes": 0,
        "invalid_settings": 0,
    }

    try:
        with get_db_transaction(immediate=True) as conn:
            # 1. Turn Checkpoints
            c_chk = conn.execute(
                "DELETE FROM turn_checkpoints WHERE expires_at < ? OR created_at < ?;",
                (now, chk_cutoff),
            )
            pruned_counts["turn_checkpoints"] = c_chk.rowcount

            # 2. Turn Traces
            c_traces = conn.execute(
                "DELETE FROM turn_traces WHERE created_at < ?;",
                (trace_cutoff,),
            )
            pruned_counts["turn_traces"] = c_traces.rowcount

            # 3. Event Deduplication
            c_events = conn.execute(
                "DELETE FROM event_dedup WHERE received_at < ?;",
                (event_cutoff,),
            )
            pruned_counts["event_dedup"] = c_events.rowcount

            # 4. Expired HITL approvals
            c_hitl = conn.execute(
                "DELETE FROM hitl_approvals WHERE expires_at < ?;",
                (expired_grace_cutoff,),
            )
            pruned_counts["hitl_approvals"] = c_hitl.rowcount

            # 5. Expired thread skills
            c_skills = conn.execute(
                "DELETE FROM thread_skills WHERE expires_at < ?;",
                (expired_grace_cutoff,),
            )
            pruned_counts["thread_skills"] = c_skills.rowcount

            # 6. Inactive thread_sessions cascade (when sessions_days > 0)
            # DA1-09 (DEEP-213): retention sweeps never delete paused sessions or threads with
            # unexpired active checkpoints / pending HITL requests (protects thread_generations).
            # Plan 305: abandoned crashed 'active' rows are reclaimed here too — the legacy 1h
            # TTL cleanup no longer deletes SQLite rows, so multi-day retention is the sole
            # SQLite pruner for thread state.
            if sessions_days > 0:
                sessions_cutoff = now - (sessions_days * 86400.0)
                stale_sessions = conn.execute(
                    """
                    SELECT ts.channel_id, ts.thread_ts
                    FROM thread_sessions ts
                    WHERE ts.last_activity < ?
                      AND ts.status != 'paused'
                      AND NOT EXISTS (
                          SELECT 1 FROM turn_checkpoints tc
                          WHERE tc.channel_id = ts.channel_id AND tc.thread_ts = ts.thread_ts
                            AND tc.status IN ('PENDING', 'ACTIVE', 'RESUMING') AND tc.expires_at > ?
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM hitl_approvals ha
                          WHERE ha.channel_id = ts.channel_id AND ha.thread_ts = ts.thread_ts
                            AND ha.status = 'PENDING' AND ha.expires_at > ?
                      )
                    """,
                    (sessions_cutoff, now, now),
                ).fetchall()
                if stale_sessions:
                    # Plan 305: never prune a thread that currently has a live in-process task.
                    live_task_keys: set[tuple[str, str]] = set()
                    try:
                        from core.registry import get_thread_state_manager

                        _tsm = get_thread_state_manager()
                        _tasks = getattr(getattr(_tsm, "discussion", None), "active_thread_tasks", None)
                        if isinstance(_tasks, dict):
                            live_task_keys = {
                                key
                                for key, task in list(_tasks.items())
                                if task is not None and not task.done()
                            }
                    except Exception as e:  # noqa: BLE001
                        logger.debug(f"[RETENTION] Could not inspect live thread tasks: {e}")
                    stale_keys = [
                        (row["channel_id"], row["thread_ts"])
                        for row in stale_sessions
                        if (row["channel_id"], row["thread_ts"]) not in live_task_keys
                    ]
                    for tbl in (
                        "thread_context",
                        "thread_usage_meta",
                        "thread_notes_state",
                        "thread_retry_state",
                        "thread_generations",
                        "thread_sessions",
                    ):
                        cur = conn.executemany(
                            f"DELETE FROM {tbl} WHERE channel_id = ? AND thread_ts = ?;",
                            stale_keys,
                        )
                        if tbl == "thread_sessions":
                            pruned_counts["thread_sessions"] = cur.rowcount

            # 7. Opt-in spend_ledger & test_spend_ledger pruning (0 = disabled)
            if spend_days > 0:
                spend_cutoff = now - (spend_days * 86400.0)
                c_spend = conn.execute(
                    "DELETE FROM spend_ledger WHERE timestamp < ?;",
                    (spend_cutoff,),
                )
                pruned_counts["spend_ledger"] = c_spend.rowcount
                c_test_spend = conn.execute(
                    "DELETE FROM test_spend_ledger WHERE timestamp < ?;",
                    (spend_cutoff,),
                )
                pruned_counts["test_spend_ledger"] = c_test_spend.rowcount

            # 8. Safe audit_anchors compaction & orphan pruning
            if compact_anchors:
                current_month_underscore = time.strftime("%Y_%m", time.gmtime(now))
                on_disk_months = _get_on_disk_audit_months()
                anchor_months = [
                    row["month"]
                    for row in conn.execute("SELECT DISTINCT month FROM audit_anchors;").fetchall()
                    if row["month"]
                ]
                anchors_pruned = 0
                for raw_month in anchor_months:
                    normalized_month = str(raw_month).replace("-", "_")
                    if normalized_month == current_month_underscore:
                        continue
                    if normalized_month in on_disk_months:
                        c_anc = conn.execute(
                            "DELETE FROM audit_anchors WHERE month = ? AND seq < (SELECT MAX(seq) FROM audit_anchors WHERE month = ?);",
                            (raw_month, raw_month),
                        )
                    else:
                        c_anc = conn.execute(
                            "DELETE FROM audit_anchors WHERE month = ?;",
                            (raw_month,),
                        )
                    anchors_pruned += max(0, int(c_anc.rowcount))
                pruned_counts["audit_anchors"] = anchors_pruned

        logger.info(
            "[RETENTION] Pruned expired records: "
            + ", ".join(f"{k}={v}" for k, v in pruned_counts.items() if k in {
                "turn_checkpoints", "turn_traces", "event_dedup", "hitl_approvals",
                "thread_skills", "thread_sessions", "spend_ledger", "test_spend_ledger", "audit_anchors",
                "invalid_settings",
            })
        )
    except Exception as e:  # noqa: BLE001
        logger.error(f"[RETENTION] Error pruning expired records: {e}")

    # 9. Filesystem cleanup (outside DB transaction)
    if downloads_hours > 0:
        try:
            from services.slack.files import cleanup_old_downloads

            pruned_counts["downloads"] = cleanup_old_downloads(max_age_seconds=float(downloads_hours) * 3600.0)
        except Exception as dl_err:  # noqa: BLE001
            logger.debug(f"[RETENTION] Error pruning downloads: {dl_err}")

    if flat_days > 0:
        flat_cutoff = now - (flat_days * 86400.0)
        try:
            from services.flat_history_recorder import get_flat_histories_dir

            pruned_counts["flat_histories"] = _prune_old_markdown_files(get_flat_histories_dir(), flat_cutoff)
        except Exception as fh_err:  # noqa: BLE001
            logger.debug(f"[RETENTION] Error pruning flat histories: {fh_err}")
        try:
            from services.thread_notes_writer import get_thread_notes_dir

            pruned_counts["thread_notes"] = _prune_old_markdown_files(get_thread_notes_dir(), flat_cutoff)
        except Exception as tn_err:  # noqa: BLE001
            logger.debug(f"[RETENTION] Error pruning thread notes: {tn_err}")

    # DA1-17 (DEEP-317): prune redacted invalid_settings archives older than retention_invalid_settings_days.
    if invalid_settings_days > 0:
        invalid_cutoff = now - (invalid_settings_days * 86400.0)
        try:
            from config_store.startup_diagnostics import startup_diagnostics

            invalid_dir = startup_diagnostics.invalid_settings_dir
            if invalid_dir.exists() and invalid_dir.is_dir():
                for p in list(invalid_dir.iterdir()):
                    try:
                        if p.is_file() and not p.name.endswith(".tmp_") and p.stat().st_mtime < invalid_cutoff:
                            p.unlink(missing_ok=True)
                            pruned_counts["invalid_settings"] += 1
                    except OSError as exc:
                        logger.debug(f"[RETENTION] Failed pruning invalid_settings archive {p}: {exc}")
        except Exception as is_err:  # noqa: BLE001
            logger.debug(f"[RETENTION] Error pruning invalid_settings archives: {is_err}")

    return pruned_counts


@dataclass
class ThreadPurgeResult:
    """Structured outcome of channel-scoped GDPR thread erasure."""

    channel_id: str
    thread_ts: str
    deleted: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """True only when every database, filesystem, and in-memory cleanup step succeeded."""
        return not self.errors

    @property
    def status(self) -> Literal["forgotten", "partial"]:
        return "forgotten" if self.is_complete else "partial"

    @property
    def total_deleted(self) -> int:
        return sum(self.deleted.values())


def _format_purge_error(exc: Exception, *, max_len: int = 200) -> str:
    """Formats an exception into a sanitized error string without leaking file contents or message text."""
    return f"{type(exc).__name__}: {str(exc)[:max_len]}"


def forget_thread(channel_id: str, thread_ts: str, *, caller_task: Any | None = None) -> ThreadPurgeResult:
    """
    Atomically purges all rows for (channel_id, thread_ts) across SQLite tables,
    deletes flat history files, cleans in-memory thread state, and returns a
    structured ThreadPurgeResult capturing per-step outcomes and errors.
    """
    cid = str(channel_id).strip()
    tts = str(thread_ts).strip()
    thread_identifier = f"{cid}:{tts}"

    purged_counts: dict[str, int] = {}
    errors: dict[str, str] = {}
    tables = [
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
    ]

    # DEEP-230 (T-2.6): bump the erasure epoch FIRST so any in-flight disk writer that
    # captured the old epoch aborts (writes zero bytes) instead of re-creating files
    # after the purge. The epoch lives in L1 core.thread_locks.
    from core.thread_locks import bump_thread_erasure_epoch, get_thread_io_lock

    bump_thread_erasure_epoch(cid, tts)

    try:
        with get_db_transaction(immediate=True) as conn:
            for tbl in tables:
                cur = conn.execute(
                    f"DELETE FROM {tbl} WHERE channel_id = ? AND thread_ts = ?;",
                    (cid, tts),
                )
                purged_counts[tbl] = cur.rowcount
            # DEEP-230 (T-2.6): replace PII-bearing event_dedup rows with opaque SHA-256
            # tombstones (channel_id/thread_ts NULLed) instead of hard-deleting them, so
            # Slack X-Slack-Retry-Num retries still dedup but the raw event_id is gone.
            from core.thread_locks import make_erased_event_tombstone_id

            # R-4 (DEEP-230 follow-up): fallback rows keyed by event_id = "channel:thread"
            # (channel_id/thread_ts NULL) are tombstoned uniformly with the scoped rows
            # instead of being hard-deleted, so no PII-bearing raw event_id survives.
            event_rows = conn.execute(
                "SELECT event_id, received_at FROM event_dedup WHERE (channel_id = ? AND thread_ts = ?) OR event_id = ?;",
                (cid, tts, thread_identifier),
            ).fetchall()
            # A scoped row and a fallback row can share event_id == "channel:thread"; collapse
            # them so each raw event_id is tombstoned exactly once, keeping the earliest received_at.
            by_event: dict[str, float] = {}
            for ev_row in event_rows:
                ev_id = str(ev_row["event_id"])
                received_at = float(ev_row["received_at"])
                if ev_id not in by_event or received_at < by_event[ev_id]:
                    by_event[ev_id] = received_at
            tombstoned = 0
            for ev_id, received_at in by_event.items():
                conn.execute(
                    "DELETE FROM event_dedup WHERE event_id = ?;",
                    (ev_id,),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO event_dedup (event_id, received_at, channel_id, thread_ts) VALUES (?, ?, NULL, NULL);",
                    (make_erased_event_tombstone_id(ev_id), received_at),
                )
                tombstoned += 1
            purged_counts["event_dedup"] = tombstoned
    except Exception as e:
        logger.error(f"[RETENTION] Database error during forget_thread for {thread_identifier}: {e}")
        raise

    # Remove flat history file(s) (strictly channel-scoped) — under the per-thread I/O lock so
    # a concurrent epoch-guarded writer cannot interleave with the erasure (DEEP-230 / T-2.6).
    flat_history_deleted = 0
    try:
        from services.flat_history_recorder import get_flat_histories_dir

        with get_thread_io_lock(cid, tts):
            flat_dir = get_flat_histories_dir()
            if flat_dir.exists():
                expected_cid_hdr = f"**Channel ID:** `{cid}`"
                expected_ts_hdr = f"**Thread TS:** `{tts}`"
                file_errors: list[str] = []
                for p in list(flat_dir.glob("*.md")):
                    try:
                        content = p.read_text(encoding="utf-8", errors="ignore")
                        if expected_cid_hdr in content and expected_ts_hdr in content:
                            p.unlink(missing_ok=True)
                            flat_history_deleted += 1
                    except OSError as fe:
                        logger.warning(f"[RETENTION] Error processing flat history file {p.name} for {thread_identifier}: {fe}")
                        file_errors.append(f"{p.name}: {_format_purge_error(fe, max_len=120)}")
                if file_errors:
                    errors["flat_histories"] = "; ".join(file_errors)[:500]
    except OSError as fe:
        logger.warning(f"[RETENTION] Error scanning flat histories dir for {thread_identifier}: {fe}")
        errors["flat_histories"] = _format_purge_error(fe)
    purged_counts["flat_histories"] = flat_history_deleted

    # Remove thread notes file(s) (strictly channel-scoped) — under the per-thread I/O lock
    # (DEEP-230 / T-2.6).
    thread_notes_deleted = 0
    try:
        from services.thread_notes_writer import get_thread_notes_dir

        with get_thread_io_lock(cid, tts):
            notes_dir = get_thread_notes_dir()
            if notes_dir.exists():
                cid_hdrs = (f"**Channel ID**: `{cid}`", f"**Channel ID:** `{cid}`")
                ts_hdrs = (f"**Thread Timestamp**: `{tts}`", f"**Thread Timestamp:** `{tts}`")
                file_errors = []
                for p in list(notes_dir.glob("*.md")):
                    try:
                        content = p.read_text(encoding="utf-8", errors="ignore")
                        if any(h in content for h in cid_hdrs) and any(h in content for h in ts_hdrs):
                            p.unlink(missing_ok=True)
                            thread_notes_deleted += 1
                    except OSError as ne:
                        logger.warning(f"[RETENTION] Error processing thread notes file {p.name} for {thread_identifier}: {ne}")
                        file_errors.append(f"{p.name}: {_format_purge_error(ne, max_len=120)}")
                if file_errors:
                    errors["thread_notes"] = "; ".join(file_errors)[:500]
    except OSError as ne:
        logger.warning(f"[RETENTION] Error scanning thread notes dir for {thread_identifier}: {ne}")
        errors["thread_notes"] = _format_purge_error(ne)
    purged_counts["thread_notes"] = thread_notes_deleted

    # Remove thread-scoped downloaded attachments subdirectory — under the per-thread I/O
    # lock (DEEP-230 / T-2.6).
    downloads_deleted = 0
    try:
        from core.paths import get_downloads_dir
        from services.slack.files import get_thread_downloads_subdir

        with get_thread_io_lock(cid, tts):
            downloads_dir = get_downloads_dir().resolve()
            subdir = get_thread_downloads_subdir(cid, tts, downloads_dir=downloads_dir)
            if subdir.exists() and subdir.is_dir():
                candidate_count = sum(1 for f in subdir.rglob("*") if f.is_file())
                shutil.rmtree(subdir)
                downloads_deleted = candidate_count
    except (OSError, PermissionError, ValueError) as de:
        logger.warning(f"[RETENTION] Error removing downloads subdir for {thread_identifier}: {de}")
        errors["downloads"] = _format_purge_error(de)
    purged_counts["downloads"] = downloads_deleted

    # Evict buffered and persisted telemetry traces for this thread session (CB-08 / TF-02)
    try:
        from services.telemetry import clear_turn_traces

        clear_turn_traces(session_id=thread_identifier)
    except Exception as te:  # noqa: BLE001
        logger.warning(f"[RETENTION] Error clearing telemetry traces for {thread_identifier}: {te}")
        errors["telemetry"] = _format_purge_error(te)

    # Clear guardrail LRU embedding cache
    try:
        from services.security.guardrail import guardrail_service

        guardrail_service.clear_cache()
    except Exception as ge:  # noqa: BLE001
        logger.warning(f"[RETENTION] Error clearing guardrail cache for {thread_identifier}: {ge}")
        errors["guardrail_cache"] = _format_purge_error(ge)

    # Clear in-memory thread state and tracking via registered purge hooks (decouples L2 from L3)
    import inspect

    with _purge_hooks_lock:
        hooks_snapshot = list(_thread_purge_hooks.items())
    for hook_name, hook_fn in hooks_snapshot:
        try:
            sig = inspect.signature(hook_fn)
            if "skip_task" in sig.parameters:
                hook_fn(cid, tts, skip_task=caller_task)
            else:
                hook_fn(cid, tts)
        except Exception as he:  # noqa: BLE001
            logger.warning(f"[RETENTION] Error executing thread purge hook '{hook_name}' for {thread_identifier}: {he}")
            errors[f"hook:{hook_name}"] = _format_purge_error(he)

    try:
        from pipeline.spend_governance import spend_governance

        spend_governance.clear_session(f"{cid}:{tts}")
    except Exception as sge:  # noqa: BLE001
        logger.warning(f"[RETENTION] Error clearing spend_governance for {thread_identifier}: {sge}")
        errors["spend_governance"] = _format_purge_error(sge)

    result = ThreadPurgeResult(channel_id=cid, thread_ts=tts, deleted=purged_counts, errors=errors)
    if result.is_complete:
        logger.info(
            f"[RETENTION] Successfully forgot thread {cid}:{tts} "
            f"({result.total_deleted} records removed)"
        )
    else:
        logger.error(
            f"[RETENTION] Partial forget_thread for {cid}:{tts} — failed steps: {sorted(errors.keys())}"
        )
    return result


async def execute_gdpr_thread_erasure(
    channel_id: str,
    thread_ts: str,
    *,
    actor: dict[str, Any],
    caller_task: Any | None = None,
    drain_timeout: float = 10.0,
) -> ThreadPurgeResult:
    """
    DA1-15 (DEEP-219): cancels and awaits live thread/satellite tasks on the event loop,
    then executes forget_thread in a worker thread, and emits a single canonical
    GDPR_THREAD_FORGOTTEN audit event (SUCCESS / PARTIAL_FAILURE / FAILED). Drain
    failures surface as PARTIAL_FAILURE without blocking DB/file erasure.
    """
    cid = str(channel_id).strip()
    tts = str(thread_ts).strip()
    target = f"{cid}:{tts}"

    # DEEP-230 (T-2.6): serialize the whole erasure against ingress (new events / /stop)
    # and sibling-resume locks so a concurrent dispatch or checkpoint resume cannot
    # interleave with the purge. Locks come from L1 core.thread_locks.
    from core.thread_locks import get_sibling_resume_lock, get_thread_ingress_lock

    async with get_thread_ingress_lock(cid, tts):
        async with get_sibling_resume_lock(cid, tts):
            return await _execute_gdpr_thread_erasure_locked(
                cid,
                tts,
                target=target,
                actor=actor,
                caller_task=caller_task,
                drain_timeout=drain_timeout,
            )


async def _execute_gdpr_thread_erasure_locked(
    cid: str,
    tts: str,
    *,
    target: str,
    actor: dict[str, Any],
    caller_task: Any | None,
    drain_timeout: float,
) -> ThreadPurgeResult:
    """Inner body of execute_gdpr_thread_erasure, run while holding the thread ingress and
    sibling-resume locks (DEEP-230 / T-2.6)."""
    # 1. Pre-purge event-loop drain of live owner/satellite tasks (continue-on-error).
    #    DEEP-230 (T-2.6): hooks run SEQUENTIALLY in causal (order, registration_index)
    #    order, sharing one monotonic deadline, instead of asyncio.gather in parallel.
    drain_errors: dict[str, str] = {}
    with _drain_hooks_lock:
        hooks_snapshot = sorted(
            _thread_drain_hooks.items(),
            key=lambda item: (item[1][0], item[1][1]),
        )
    if hooks_snapshot:
        deadline = time.monotonic() + drain_timeout

        async def _run_one(hook_name: str, hook_fn: Callable[[str, str, Any | None], Awaitable[None]]) -> None:
            try:
                await hook_fn(cid, tts, caller_task)
            except Exception as exc:  # noqa: BLE001
                drain_errors[f"drain:{hook_name}"] = _format_purge_error(exc)

        try:
            for name, (_order, _index, fn) in hooks_snapshot:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Drain exceeded {drain_timeout}s")
                # ensure_future: the hook runs as its own Task so awaiting it suspends this
                # coroutine and lets already-scheduled live tasks start before we drain them
                # (a bare wait_for(coro) would run the hook inline without ever yielding).
                hook_task = asyncio.ensure_future(_run_one(name, fn))
                await asyncio.wait_for(hook_task, timeout=remaining)
        except (asyncio.TimeoutError, TimeoutError):
            drain_errors["drain:timeout"] = f"TimeoutError: Drain exceeded {drain_timeout}s"
        except Exception as exc:  # noqa: BLE001
            drain_errors["drain:timeout"] = _format_purge_error(exc)

    # 2. Worker-thread DB/file purge (preserves Plan 265 FAILED-audit + re-raise semantics).
    try:
        result = await asyncio.to_thread(forget_thread, cid, tts, caller_task=caller_task)
    except Exception as e:
        from services.audit_logger import log_audit_event_async

        try:
            await log_audit_event_async(
                event_type="GDPR_THREAD_FORGOTTEN",
                actor=actor,
                action="forget_thread",
                target=target,
                details={"error": _format_purge_error(e)},
                severity="CRITICAL",
                status="FAILED",
            )
        except Exception as ae:  # noqa: BLE001
            logger.warning(f"[RETENTION] Failed emitting GDPR failure audit for {target}: {ae}")
        raise

    # 3. Post-drain telemetry sweep + merge drain errors before the canonical audit.
    try:
        from services.telemetry import clear_turn_traces

        clear_turn_traces(session_id=target)
    except Exception as te:  # noqa: BLE001
        result.errors.setdefault("telemetry", _format_purge_error(te))
    result.errors.update(drain_errors)

    from services.audit_logger import log_audit_event_async

    try:
        if result.is_complete:
            await log_audit_event_async(
                event_type="GDPR_THREAD_FORGOTTEN",
                actor=actor,
                action="forget_thread",
                target=target,
                details={"deleted": result.deleted, "total_deleted": result.total_deleted},
                severity="WARNING",
                status="SUCCESS",
            )
        else:
            await log_audit_event_async(
                event_type="GDPR_THREAD_FORGOTTEN",
                actor=actor,
                action="forget_thread",
                target=target,
                details={
                    "deleted": result.deleted,
                    "total_deleted": result.total_deleted,
                    "errors": result.errors,
                },
                severity="CRITICAL",
                status="PARTIAL_FAILURE",
            )
    except Exception as ae:  # noqa: BLE001
        logger.error(f"[RETENTION] Failed emitting GDPR audit for {target}: {ae}")

    return result
