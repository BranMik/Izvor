"""
Durable Turn Checkpoint Store.
Persists in-flight agent turn state across HITL approval and circuit-breaker pauses.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import logging
import threading
import time
import uuid
from typing import Any, Iterator

from core.database import get_connection, get_db_transaction
from core.domain import TurnCheckpoint

logger = logging.getLogger(__name__)


class TurnCheckpointStore:
    """ACID SQLite store for in-flight turn execution checkpoints."""

    def __init__(self) -> None:
        # DA1-11 (DEEP-217): checkpoint_ids currently claimed by a LIVE event-loop task.
        # recover_stale_resuming must never reclaim these, no matter how old claimed_at is.
        self._live_claims_lock = threading.Lock()
        self._live_claim_ids: set[str] = set()

    def mark_claim_live(self, checkpoint_id: str) -> None:
        with self._live_claims_lock:
            self._live_claim_ids.add(checkpoint_id)

    def unmark_claim_live(self, checkpoint_id: str) -> None:
        with self._live_claims_lock:
            self._live_claim_ids.discard(checkpoint_id)

    def has_live_claim(self, checkpoint_id: str) -> bool:
        """Read-only check whether a checkpoint_id is currently claimed by a live task."""
        with self._live_claims_lock:
            return checkpoint_id in self._live_claim_ids

    def reset_live_claims(self) -> None:
        """Clears all live claim markers (test isolation between tests)."""
        with self._live_claims_lock:
            self._live_claim_ids.clear()

    @contextmanager
    def live_claim_scope(self, checkpoint_id: str) -> Iterator[None]:
        """Marks a checkpoint claim as live for the duration of the block (L2-clean DI)."""
        self.mark_claim_live(checkpoint_id)
        try:
            yield
        finally:
            self.unmark_claim_live(checkpoint_id)

    def save_checkpoint(self, checkpoint: TurnCheckpoint) -> str:
        """Persists a TurnCheckpoint to SQLite."""
        if not checkpoint.checkpoint_id:
            checkpoint.checkpoint_id = f"chk_{uuid.uuid4().hex[:12]}"

        messages_json = json.dumps(checkpoint.messages, default=str)
        pending_tool_call_json = (
            json.dumps(checkpoint.pending_tool_call, default=str) if checkpoint.pending_tool_call is not None else None
        )
        active_tools_json = json.dumps(checkpoint.active_tools, default=str)
        skills_used_json = json.dumps(checkpoint.skills_used, default=str)
        token_mapping_json = json.dumps(checkpoint.token_mapping, default=str)
        accumulated_history_json = json.dumps(checkpoint.accumulated_history, default=str)

        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO turn_checkpoints (
                        checkpoint_id, session_id, channel_id, thread_ts, agent_key,
                        pause_reason, hitl_request_id, messages_json, pending_tool_call_json,
                        active_tools_json, skills_used_json, token_mapping_json,
                        accumulated_history_json, prompt_tokens, completion_tokens,
                        status, prompt, my_generation, created_at, expires_at,
                        initiator_user_id, intermediate_msg_ts, isolated_branch
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(checkpoint_id) DO UPDATE SET
                        session_id = excluded.session_id,
                        channel_id = excluded.channel_id,
                        thread_ts = excluded.thread_ts,
                        agent_key = excluded.agent_key,
                        pause_reason = excluded.pause_reason,
                        hitl_request_id = excluded.hitl_request_id,
                        messages_json = excluded.messages_json,
                        pending_tool_call_json = excluded.pending_tool_call_json,
                        active_tools_json = excluded.active_tools_json,
                        skills_used_json = excluded.skills_used_json,
                        token_mapping_json = excluded.token_mapping_json,
                        accumulated_history_json = excluded.accumulated_history_json,
                        prompt_tokens = excluded.prompt_tokens,
                        completion_tokens = excluded.completion_tokens,
                        status = excluded.status,
                        prompt = excluded.prompt,
                        my_generation = excluded.my_generation,
                        created_at = excluded.created_at,
                        expires_at = excluded.expires_at,
                        initiator_user_id = excluded.initiator_user_id,
                        intermediate_msg_ts = excluded.intermediate_msg_ts,
                        isolated_branch = excluded.isolated_branch;
                    """,
                    (
                        checkpoint.checkpoint_id,
                        checkpoint.session_id,
                        checkpoint.channel_id,
                        checkpoint.thread_ts,
                        checkpoint.agent_key,
                        checkpoint.pause_reason,
                        checkpoint.hitl_request_id,
                        messages_json,
                        pending_tool_call_json,
                        active_tools_json,
                        skills_used_json,
                        token_mapping_json,
                        accumulated_history_json,
                        checkpoint.prompt_tokens,
                        checkpoint.completion_tokens,
                        checkpoint.status,
                        checkpoint.prompt or "",
                        checkpoint.my_generation,
                        checkpoint.created_at,
                        checkpoint.expires_at,
                        checkpoint.initiator_user_id,
                        checkpoint.intermediate_msg_ts,
                        1 if checkpoint.isolated_branch else 0,
                    ),
                )
            logger.info(
                f"[CHECKPOINT] Saved checkpoint {checkpoint.checkpoint_id} for "
                f"thread {checkpoint.thread_ts} (reason={checkpoint.pause_reason}, status={checkpoint.status})"
            )
            return checkpoint.checkpoint_id
        except Exception as e:
            logger.exception(f"[CHECKPOINT] Failed saving checkpoint {checkpoint.checkpoint_id}: {e}")
            raise

    def _row_to_checkpoint(self, row: Any) -> TurnCheckpoint:
        row_keys = row.keys() if hasattr(row, "keys") else ()
        raw_gen = row["my_generation"] if "my_generation" in row_keys else None
        raw_init = row["initiator_user_id"] if "initiator_user_id" in row_keys else None
        raw_mid = row["intermediate_msg_ts"] if "intermediate_msg_ts" in row_keys else None
        raw_iso = row["isolated_branch"] if "isolated_branch" in row_keys else 0
        return TurnCheckpoint(
            checkpoint_id=row["checkpoint_id"],
            session_id=row["session_id"],
            channel_id=row["channel_id"],
            thread_ts=row["thread_ts"],
            agent_key=row["agent_key"],
            pause_reason=row["pause_reason"],
            hitl_request_id=row["hitl_request_id"],
            messages=json.loads(row["messages_json"]) if row["messages_json"] else [],
            pending_tool_call=json.loads(row["pending_tool_call_json"]) if row["pending_tool_call_json"] else None,
            active_tools=json.loads(row["active_tools_json"]) if row["active_tools_json"] else [],
            skills_used=json.loads(row["skills_used_json"]) if row["skills_used_json"] else [],
            token_mapping=json.loads(row["token_mapping_json"]) if row["token_mapping_json"] else {},
            accumulated_history=json.loads(row["accumulated_history_json"]) if row["accumulated_history_json"] else [],
            prompt_tokens=int(row["prompt_tokens"] or 0),
            completion_tokens=int(row["completion_tokens"] or 0),
            status=row["status"],
            prompt=str(row["prompt"] or "") if "prompt" in row_keys else "",
            my_generation=int(raw_gen) if raw_gen is not None else None,
            initiator_user_id=str(raw_init) if raw_init else None,
            intermediate_msg_ts=str(raw_mid) if raw_mid else None,
            isolated_branch=bool(raw_iso),
            created_at=float(row["created_at"]),
            expires_at=float(row["expires_at"]),
        )

    def get_checkpoint(self, checkpoint_id: str) -> TurnCheckpoint | None:
        """Retrieves a checkpoint by its unique ID."""
        try:
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT * FROM turn_checkpoints WHERE checkpoint_id = ?;",
                    (checkpoint_id,),
                ).fetchone()
                if row:
                    return self._row_to_checkpoint(row)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed reading checkpoint {checkpoint_id}: {e}")
        return None

    def get_checkpoint_by_hitl_request(
        self,
        hitl_request_id: str,
        *,
        include_expired: bool = False,
        include_abandoned: bool = False,
        include_resuming: bool = False,
    ) -> TurnCheckpoint | None:
        """Retrieves an active checkpoint associated with a specific HITL approval request.

        DEEP-225 (T-2.4): with ``include_expired=True`` the expiry filter is dropped so
        callers can still find (and abandon) a paired checkpoint whose hitl_approvals
        row already expired. R-2: with ``include_abandoned=True`` the status filter also
        matches ABANDONED rows, so an expired-button handler can still find the
        just-pruned checkpoint's intermediate_msg_ts to clean up its Slack status text.
        Plan 299 (T-2.2): with ``include_resuming=True`` the status filter also matches
        RESUMING rows, so a losing duplicate-click handler can see the live winner's
        claim before deciding whether to expire the APPROVED row."""
        now = time.time()
        status_list = ["PENDING", "ACTIVE"]
        if include_abandoned:
            status_list.append("ABANDONED")
        if include_resuming:
            status_list.append("RESUMING")
        statuses = "(" + ", ".join(f"'{s}'" for s in status_list) + ")"
        try:
            with get_connection() as conn:
                if include_expired:
                    row = conn.execute(
                        f"""
                        SELECT * FROM turn_checkpoints
                        WHERE hitl_request_id = ? AND status IN {statuses}
                        ORDER BY created_at DESC LIMIT 1;
                        """,
                        (hitl_request_id,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        f"""
                        SELECT * FROM turn_checkpoints
                        WHERE hitl_request_id = ? AND status IN {statuses} AND expires_at > ?
                        ORDER BY created_at DESC LIMIT 1;
                        """,
                        (hitl_request_id, now),
                    ).fetchone()
                if row:
                    return self._row_to_checkpoint(row)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed reading checkpoint for hitl {hitl_request_id}: {e}")
        return None

    def get_latest_checkpoint_for_thread(
        self,
        channel_id: str,
        thread_ts: str,
        status: str | None = None,
        pause_reason: str | None = None,
        agent_key: str | None = None,
    ) -> TurnCheckpoint | None:
        """Retrieves the latest checkpoint for a given thread, optionally filtered by status, pause_reason and agent_key."""
        now = time.time()
        try:
            with get_connection() as conn:
                clauses = ["channel_id = ?", "thread_ts = ?"]
                params: list[Any] = [channel_id, thread_ts]
                if status is not None:
                    clauses.append("status = ?")
                    params.append(status)
                else:
                    clauses.append("status IN ('PENDING', 'ACTIVE')")
                if pause_reason is not None:
                    clauses.append("pause_reason = ?")
                    params.append(pause_reason)
                if agent_key is not None:
                    clauses.append("agent_key = ?")
                    params.append(agent_key)
                clauses.append("expires_at > ?")
                params.append(now)
                sql = f"SELECT * FROM turn_checkpoints WHERE {' AND '.join(clauses)} ORDER BY created_at DESC LIMIT 1;"
                row = conn.execute(sql, tuple(params)).fetchone()
                if row:
                    return self._row_to_checkpoint(row)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed reading checkpoint for thread {channel_id}:{thread_ts}: {e}")
        return None

    def list_active_checkpoints_for_thread(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        exclude_checkpoint_id: str | None = None,
        my_generation: int | None = None,
    ) -> list[TurnCheckpoint]:
        """DA1-08 (DEEP-212): lists unexpired PENDING/ACTIVE/RESUMING checkpoints of a thread."""
        now = time.time()
        try:
            with get_connection() as conn:
                clauses = [
                    "channel_id = ?",
                    "thread_ts = ?",
                    "status IN ('PENDING', 'ACTIVE', 'RESUMING')",
                    "expires_at > ?",
                ]
                params: list[Any] = [channel_id, thread_ts, now]
                if exclude_checkpoint_id is not None:
                    clauses.append("checkpoint_id != ?")
                    params.append(exclude_checkpoint_id)
                if my_generation is not None:
                    clauses.append("my_generation = ?")
                    params.append(my_generation)
                sql = (
                    f"SELECT * FROM turn_checkpoints WHERE {' AND '.join(clauses)} ORDER BY created_at ASC;"
                )
                return [self._row_to_checkpoint(row) for row in conn.execute(sql, tuple(params)).fetchall()]
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed listing active checkpoints for {channel_id}:{thread_ts}: {e}")
            return []

    def list_active_checkpoint_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        """Plan 293: ordered, deduplicated agent_keys of unexpired PENDING/ACTIVE/RESUMING
        checkpoints for the thread, so a /stop on a HITL- or circuit-breaker-paused thread
        includes the paused agent in stop_snapshot.remaining_agents."""
        now = time.time()
        agents: list[str] = []
        try:
            with get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT agent_key FROM turn_checkpoints
                    WHERE channel_id = ? AND thread_ts = ?
                      AND status IN ('PENDING', 'ACTIVE', 'RESUMING')
                      AND expires_at > ?
                    ORDER BY created_at ASC;
                    """,
                    (channel_id, thread_ts, now),
                ).fetchall()
                for row in rows:
                    agent_key = str(row["agent_key"])
                    if agent_key and agent_key not in agents:
                        agents.append(agent_key)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed listing active checkpoint agents for {channel_id}:{thread_ts}: {e}")
        return agents

    def has_other_active_checkpoints(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        exclude_checkpoint_id: str,
        my_generation: int | None = None,
    ) -> bool:
        """DA1-08 (DEEP-212): True when sibling checkpoints besides the given one are still pausing."""
        return bool(
            self.list_active_checkpoints_for_thread(
                channel_id,
                thread_ts,
                exclude_checkpoint_id=exclude_checkpoint_id,
                my_generation=my_generation,
            )
        )

    def claim_for_resume(self, checkpoint_id: str) -> bool:
        """
        Atomically transitions an unexpired checkpoint from PENDING/ACTIVE to RESUMING
        using compare-and-swap semantics to prevent double-resumption races.
        """
        now = time.time()
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'RESUMING', claimed_at = ?
                    WHERE checkpoint_id = ?
                      AND status IN ('PENDING', 'ACTIVE')
                      AND expires_at > ?;
                    """,
                    (now, checkpoint_id, now),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed claiming checkpoint {checkpoint_id} for resume: {e}")
            return False

    def release_claim(self, checkpoint_id: str) -> bool:
        """
        Reverts a RESUMING checkpoint back to ACTIVE without redacting payloads so
        graceful shutdown cancellation can safely resume later.
        """
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'ACTIVE', claimed_at = NULL
                    WHERE checkpoint_id = ? AND status = 'RESUMING';
                    """,
                    (checkpoint_id,),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed releasing claim for {checkpoint_id}: {e}")
            return False

    def touch_claim(self, checkpoint_id: str) -> bool:
        """DA1-11 (DEEP-217): heartbeats claimed_at on a RESUMING checkpoint; False on non-RESUMING rows."""
        now = time.time()
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET claimed_at = ?
                    WHERE checkpoint_id = ? AND status = 'RESUMING';
                    """,
                    (now, checkpoint_id),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed touching claim for {checkpoint_id}: {e}")
            return False

    def recover_stale_resuming(
        self,
        older_than_seconds: float,
        *,
        include_null_claimed_at: bool = False,
        exclude_threads: set[tuple[str, str]] | None = None,
    ) -> int:
        """
        Reclaims RESUMING checkpoints whose claim is older than the cutoff back to ACTIVE.

        At startup (older_than_seconds <= 0, include_null_claimed_at=True) this reclaims all
        orphaned RESUMING rows regardless of how quickly the process restarted; periodically
        (older_than_seconds=300.0) it reclaims only claims older than the cutoff.

        DA1-11 (DEEP-217): when older_than_seconds > 0, rows claimed by a LIVE event-loop task
        (registered via live_claim_scope) or belonging to threads in ``exclude_threads`` are
        never reclaimed. Startup recovery (older_than_seconds <= 0) reclaims unconditionally.
        """
        try:
            with get_db_transaction(immediate=True) as conn:
                if older_than_seconds <= 0:
                    if include_null_claimed_at:
                        cur = conn.execute(
                            """
                            UPDATE turn_checkpoints
                            SET status = 'ACTIVE', claimed_at = NULL
                            WHERE status = 'RESUMING';
                            """
                        )
                    else:
                        cur = conn.execute(
                            """
                            UPDATE turn_checkpoints
                            SET status = 'ACTIVE', claimed_at = NULL
                            WHERE status = 'RESUMING' AND claimed_at IS NOT NULL;
                            """
                        )
                else:
                    cutoff = time.time() - older_than_seconds
                    with self._live_claims_lock:
                        live_ids = set(self._live_claim_ids)
                    exclude = exclude_threads or set()
                    base_clauses = ["status = 'RESUMING'"]
                    params: list[Any] = []
                    if include_null_claimed_at:
                        base_clauses.append("(claimed_at IS NULL OR claimed_at < ?)")
                    else:
                        base_clauses.append("claimed_at IS NOT NULL")
                        base_clauses.append("claimed_at < ?")
                    params.append(cutoff)
                    if live_ids:
                        base_clauses.append(f"checkpoint_id NOT IN ({', '.join('?' for _ in live_ids)})")
                        params.extend(sorted(live_ids))
                    if exclude:
                        base_clauses.append(
                            f"(channel_id, thread_ts) NOT IN ({', '.join('(?, ?)' for _ in exclude)})"
                        )
                        for c_id, t_ts in sorted(exclude):
                            params.extend([c_id, t_ts])
                    cur = conn.execute(
                        f"""
                        UPDATE turn_checkpoints
                        SET status = 'ACTIVE', claimed_at = NULL
                        WHERE {' AND '.join(base_clauses)};
                        """,
                        tuple(params),
                    )
                recovered = cur.rowcount
                if recovered:
                    logger.warning(
                        f"[CHECKPOINT] Recovered {recovered} stale RESUMING checkpoint(s) "
                        f"(older_than_seconds={older_than_seconds}) back to ACTIVE."
                    )
                return recovered
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed recovering stale RESUMING checkpoints: {e}")
            return 0

    def update_messages(
        self,
        checkpoint_id: str,
        messages: list[dict[str, Any]],
        token_mapping: dict[str, Any] | None = None,
    ) -> bool:
        """Persists updated messages (and optional token_mapping) on an active or resuming checkpoint.

        DA1-11 (DEEP-217): also refreshes claimed_at on RESUMING rows so a live resume is never
        reclaimed by periodic recover_stale_resuming while it is actively writing progress.
        """
        try:
            messages_json = json.dumps(messages, default=str)
            now = time.time()
            with get_db_transaction(immediate=True) as conn:
                if token_mapping is not None:
                    cur = conn.execute(
                        """
                        UPDATE turn_checkpoints
                        SET messages_json = ?, token_mapping_json = ?,
                            claimed_at = CASE WHEN status = 'RESUMING' THEN ? ELSE claimed_at END
                        WHERE checkpoint_id = ? AND status IN ('PENDING', 'ACTIVE', 'RESUMING');
                        """,
                        (messages_json, json.dumps(token_mapping, default=str), now, checkpoint_id),
                    )
                else:
                    cur = conn.execute(
                        """
                        UPDATE turn_checkpoints
                        SET messages_json = ?,
                            claimed_at = CASE WHEN status = 'RESUMING' THEN ? ELSE claimed_at END
                        WHERE checkpoint_id = ? AND status IN ('PENDING', 'ACTIVE', 'RESUMING');
                        """,
                        (messages_json, now, checkpoint_id),
                    )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed updating messages for {checkpoint_id}: {e}")
            return False

    def update_accumulated_history(
        self, checkpoint_id: str, accumulated_history: list[dict[str, Any]]
    ) -> bool:
        """Persists reduced sibling accumulated_history onto a paused checkpoint."""
        try:
            history_json = json.dumps(accumulated_history, default=str)
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET accumulated_history_json = ?
                    WHERE checkpoint_id = ? AND status IN ('PENDING', 'ACTIVE');
                    """,
                    (history_json, checkpoint_id),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed updating accumulated_history for {checkpoint_id}: {e}")
            return False

    def mark_resumed(self, checkpoint_id: str) -> bool:
        """Updates checkpoint status to RESUMED and redacts payload upon continuation."""
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'RESUMED', claimed_at = NULL, messages_json = '[]', accumulated_history_json = '[]',
                        pending_tool_call_json = '{}', token_mapping_json = '{}', prompt = ''
                    WHERE checkpoint_id = ? AND status IN ('PENDING', 'ACTIVE', 'RESUMING');
                    """,
                    (checkpoint_id,),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed marking resumed {checkpoint_id}: {e}")
            return False

    def mark_failed_resume(self, checkpoint_id: str) -> bool:
        """Transitions a claimed RESUMING checkpoint to ABANDONED on unrecoverable resume error."""
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'ABANDONED', claimed_at = NULL, messages_json = '[]', accumulated_history_json = '[]',
                        pending_tool_call_json = '{}', token_mapping_json = '{}', prompt = ''
                    WHERE checkpoint_id = ? AND status = 'RESUMING';
                    """,
                    (checkpoint_id,),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed marking failed resume {checkpoint_id}: {e}")
            return False

    def mark_resolved(self, checkpoint_id: str) -> bool:
        """Updates checkpoint status to RESOLVED and redacts payload upon completion."""
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'RESOLVED', messages_json = '[]', accumulated_history_json = '[]',
                        pending_tool_call_json = '{}', token_mapping_json = '{}', prompt = ''
                    WHERE checkpoint_id = ?;
                    """,
                    (checkpoint_id,),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed marking resolved {checkpoint_id}: {e}")
            return False

    def mark_abandoned(self, checkpoint_id: str) -> bool:
        """Updates checkpoint status to ABANDONED and redacts payload."""
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'ABANDONED', claimed_at = NULL, messages_json = '[]', accumulated_history_json = '[]',
                        pending_tool_call_json = '{}', token_mapping_json = '{}', prompt = ''
                    WHERE checkpoint_id = ?;
                    """,
                    (checkpoint_id,),
                )
                return cur.rowcount > 0
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed marking abandoned {checkpoint_id}: {e}")
            return False

    def has_active_checkpoint(self, channel_id: str, thread_ts: str) -> bool:
        """Returns True if any unexpired PENDING/ACTIVE/RESUMING checkpoint exists for the thread."""
        now = time.time()
        try:
            with get_connection() as conn:
                row = conn.execute(
                    """
                    SELECT 1 FROM turn_checkpoints
                    WHERE channel_id = ? AND thread_ts = ?
                      AND status IN ('PENDING', 'ACTIVE', 'RESUMING')
                      AND expires_at > ?
                    LIMIT 1;
                    """,
                    (channel_id, thread_ts, now),
                ).fetchone()
                return row is not None
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed checking active checkpoint for {channel_id}:{thread_ts}: {e}")
            return False

    def list_hitl_intermediate_msgs(self, channel_id: str, thread_ts: str) -> list[tuple[str, str]]:
        """DA1-13 (DEEP-221): returns (channel_id, intermediate_msg_ts) pairs of HITL-paused
        checkpoints for the thread, so callers can update orphaned status messages before abandoning."""
        now = time.time()
        try:
            with get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT channel_id, intermediate_msg_ts FROM turn_checkpoints
                    WHERE channel_id = ? AND thread_ts = ?
                      AND pause_reason = 'hitl'
                      AND intermediate_msg_ts IS NOT NULL AND intermediate_msg_ts != ''
                      AND status IN ('PENDING', 'ACTIVE', 'RESUMING')
                      AND expires_at > ?
                    """,
                    (channel_id, thread_ts, now),
                ).fetchall()
                return [(str(r["channel_id"]), str(r["intermediate_msg_ts"])) for r in rows]
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed listing HITL intermediate msgs for {channel_id}:{thread_ts}: {e}")
            return []

    def abandon_thread_checkpoints(self, channel_id: str, thread_ts: str) -> int:
        """Marks all PENDING/ACTIVE checkpoints for a thread as ABANDONED and redacts payloads."""
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    """
                    UPDATE turn_checkpoints
                    SET status = 'ABANDONED', claimed_at = NULL, messages_json = '[]', accumulated_history_json = '[]',
                        pending_tool_call_json = '{}', token_mapping_json = '{}', prompt = ''
                    WHERE channel_id = ? AND thread_ts = ? AND status IN ('PENDING', 'ACTIVE');
                    """,
                    (channel_id, thread_ts),
                )
                return cur.rowcount
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed abandoning thread checkpoints for {channel_id}:{thread_ts}: {e}")
            return 0

    def abandon_checkpoints_for_hitl_requests(
        self,
        request_ids: list[str],
        *,
        conn: Any = None,
    ) -> int:
        """DEEP-225 (T-2.4): marks PENDING/ACTIVE checkpoints tied to the given HITL request
        ids as ABANDONED and redacts their payload columns, so an expired hitl_approvals row
        never leaves a paired turn_checkpoint ACTIVE (which would deadlock sibling resumption).
        Runs inside the caller's transaction when ``conn`` is provided."""
        if not request_ids:
            return 0

        def _abandon(c: Any) -> int:
            placeholders = ", ".join("?" for _ in request_ids)
            cur = c.execute(
                f"""
                UPDATE turn_checkpoints
                SET status = 'ABANDONED', claimed_at = NULL, messages_json = '[]', accumulated_history_json = '[]',
                    pending_tool_call_json = '{{}}', token_mapping_json = '{{}}', prompt = ''
                WHERE hitl_request_id IN ({placeholders}) AND status IN ('PENDING', 'ACTIVE');
                """,
                tuple(request_ids),
            )
            return int(cur.rowcount)

        try:
            if conn is not None:
                return _abandon(conn)
            with get_db_transaction(immediate=True) as own_conn:
                return _abandon(own_conn)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed abandoning checkpoints for HITL requests {request_ids}: {e}")
            return 0

    def prune_expired(self) -> int:
        """Prunes checkpoints whose expiration timestamp has passed."""
        now = time.time()
        try:
            with get_db_transaction(immediate=True) as conn:
                cur = conn.execute(
                    "DELETE FROM turn_checkpoints WHERE expires_at < ?;",
                    (now,),
                )
                return cur.rowcount
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[CHECKPOINT] Failed pruning expired checkpoints: {e}")
            return 0


# Global singleton instance
turn_checkpoint_store = TurnCheckpointStore()
