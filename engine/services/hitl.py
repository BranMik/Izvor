import hashlib
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from core.database import get_connection, get_db_transaction
from services.slack import post_message_to_slack

logger = logging.getLogger(__name__)

HITL_DEFAULT_TTL_SECONDS = 600.0  # 10 minutes


def compute_args_hash(fn_args: dict[str, Any] | None) -> str:
    """Computes a deterministic SHA-256 hash of tool call arguments."""
    try:
        normalized = json.dumps(fn_args or {}, sort_keys=True, default=str)
    except (json.JSONDecodeError, ValueError):
        normalized = str(fn_args or {})
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


@dataclass
class PendingHITLRequest:
    request_id: str
    channel_id: str
    thread_ts: str
    agent_name: str
    skill_name: str
    fn_name: str
    fn_args: dict[str, Any]
    args_hash: str
    initiator_user_id: str | None
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=lambda: time.time() + HITL_DEFAULT_TTL_SECONDS)
    status: str = "PENDING"

    def is_expired(self) -> bool:
        return time.time() > self.expires_at


def _row_to_request(row: Any) -> PendingHITLRequest:
    try:
        fn_args = json.loads(row["fn_args"]) if row["fn_args"] else {}
    except (json.JSONDecodeError, ValueError):
        fn_args = {}
    return PendingHITLRequest(
        request_id=row["request_id"],
        channel_id=row["channel_id"],
        thread_ts=row["thread_ts"],
        agent_name=row["agent_name"],
        skill_name=row["skill_name"],
        fn_name=row["fn_name"],
        fn_args=fn_args,
        args_hash=row["args_hash"],
        initiator_user_id=row["initiator_user_id"],
        created_at=float(row["created_at"]),
        expires_at=float(row["expires_at"]),
        status=row["status"],
    )


_PRUNE_INTERVAL_SECONDS = 30.0
_last_prune_ts: float = 0.0


def reset_hitl_prune_throttle() -> None:
    """Resets the prune throttle timestamp so tests can force a prune deterministically."""
    global _last_prune_ts
    _last_prune_ts = 0.0


def _prune_expired() -> None:
    """Deletes expired PENDING hitl_approvals. DA-206: throttled to at most one DELETE
    write per _PRUNE_INTERVAL_SECONDS instead of on every read.

    DEEP-225 (T-2.4): inside the same transaction, paired PENDING/ACTIVE turn_checkpoints
    of the expired requests are marked ABANDONED so an expired hitl_approvals row never
    leaves a checkpoint ACTIVE for ~24h (which would deadlock scatter sibling resumption
    and lock out Circuit-Breaker Continue Sequence)."""
    global _last_prune_ts
    now = time.time()
    if now - _last_prune_ts < _PRUNE_INTERVAL_SECONDS:
        return
    _last_prune_ts = now
    try:
        from services.turn_checkpoint_store import turn_checkpoint_store

        with get_db_transaction(immediate=True) as conn:
            rows = conn.execute(
                "SELECT request_id FROM hitl_approvals WHERE status = 'PENDING' AND expires_at < ?;",
                (now,),
            ).fetchall()
            expired_ids = [str(row["request_id"]) for row in rows]
            conn.execute("DELETE FROM hitl_approvals WHERE status = 'PENDING' AND expires_at < ?;", (now,))
            if expired_ids:
                abandoned = turn_checkpoint_store.abandon_checkpoints_for_hitl_requests(expired_ids, conn=conn)
                if abandoned:
                    logger.info(
                        f"[HITL] Pruned {len(expired_ids)} expired request(s) and abandoned "
                        f"{abandoned} paired turn_checkpoint(s)."
                    )
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] Prune expired SQLite failed: {e}")


def has_pending_request_for_thread(channel_id: str, thread_ts: str) -> bool:
    """Returns True if any unexpired PENDING HITL approval exists for the thread."""
    _prune_expired()
    now = time.time()
    try:
        with get_connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM hitl_approvals
                WHERE channel_id = ? AND thread_ts = ? AND status = 'PENDING' AND expires_at > ?
                LIMIT 1;
                """,
                (channel_id, thread_ts, now),
            ).fetchone()
            return row is not None
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] SQLite has_pending_request_for_thread failed: {e}")
        return False


def get_hitl_request_status(request_id: str) -> str | None:
    """DEEP-225 (R-2): returns the current status of a hitl_approvals row WITHOUT pruning,
    or None when the row was deleted (fully expired). Lets button handlers distinguish a
    genuinely expired request from one already APPROVED/DENIED/CONSUMED by a live execution."""
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT status FROM hitl_approvals WHERE request_id = ?;",
                (request_id,),
            ).fetchone()
            if row:
                return str(row["status"])
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] SQLite get_hitl_request_status failed: {e}")
    return None


def has_live_or_in_flight_hitl_request_for_thread(channel_id: str, thread_ts: str) -> bool:
    """DEEP-225 (R-2) + Plan 299 (T-2.2): True when the thread has a live unexpired PENDING
    request OR an unexpired APPROVED/DENIED request with a live paired checkpoint
    (PENDING/ACTIVE/RESUMING, itself unexpired) whose background execution may still be in
    flight. Used by Continue Sequence so it never abandons a just-approved unclaimed
    checkpoint — and so an expired/aborted APPROVED row never locks the thread out forever."""
    _prune_expired()
    now = time.time()
    try:
        with get_connection() as conn:
            row = conn.execute(
                """
                SELECT 1 FROM hitl_approvals ha
                WHERE ha.channel_id = ? AND ha.thread_ts = ?
                  AND ha.expires_at > ?
                  AND (
                      ha.status = 'PENDING'
                      OR (
                          ha.status IN ('APPROVED', 'DENIED')
                          AND EXISTS (
                              SELECT 1 FROM turn_checkpoints tc
                              WHERE tc.hitl_request_id = ha.request_id
                                AND tc.status IN ('PENDING', 'ACTIVE', 'RESUMING')
                                AND tc.expires_at > ?
                          )
                      )
                  )
                LIMIT 1;
                """,
                (channel_id, thread_ts, now, now),
            ).fetchone()
            return row is not None
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] SQLite has_live_or_in_flight_hitl_request_for_thread failed: {e}")
        return False


def expire_hitl_request(request_id: str) -> bool:
    """Immediately invalidates a single PENDING or APPROVED HITL approval request by ID.

    Plan 299 (T-2.2, Schema v18): the row transitions to status='DENIED' with
    expires_at = now - 1.0 (NO 'EXPIRED' status — the Schema v18 CHECK constraint only
    allows PENDING/APPROVED/DENIED/CONSUMED). Used to close APPROVED rows whose handler
    aborted early (thread stop, supersession, invalid args, lost claim race)."""
    now = time.time()
    try:
        with get_db_transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = 'DENIED', expires_at = ?
                WHERE request_id = ? AND status IN ('PENDING', 'APPROVED');
                """,
                (now - 1.0, request_id),
            )
            return cur.rowcount > 0
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] SQLite expire_hitl_request failed for {request_id}: {e}")
        return False


def expire_thread_requests(channel_id: str, thread_ts: str) -> int:
    """Immediately invalidates all PENDING HITL approval requests for a thread."""
    now = time.time()
    try:
        with get_db_transaction(immediate=True) as conn:
            cur = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = 'DENIED', expires_at = ?
                WHERE channel_id = ? AND thread_ts = ? AND status = 'PENDING';
                """,
                (now - 1.0, channel_id, thread_ts),
            )
            return cur.rowcount
    except Exception as e:  # noqa: BLE001
        logger.debug(f"[HITL] SQLite expire_thread_requests failed: {e}")
        return 0


def get_pending_request(request_id: str) -> PendingHITLRequest | None:
    _prune_expired()
    now = time.time()
    try:
        with get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM hitl_approvals WHERE request_id = ? AND expires_at > ? AND status = 'PENDING';",
                (request_id, now),
            ).fetchone()
            if row:
                return _row_to_request(row)
    except Exception as e:  # noqa: BLE001
        logger.error(f"[HITL] SQLite get_pending_request failed: {e}")
    return None


def approve_hitl_request(request_id: str) -> PendingHITLRequest | None:
    """Marks a pending HITL request as approved atomically in SQLite."""
    _prune_expired()
    now = time.time()
    try:
        with get_db_transaction(immediate=True) as conn:
            cursor = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = 'APPROVED'
                WHERE request_id = ? AND status = 'PENDING' AND expires_at > ?;
                """,
                (request_id, now),
            )
            if cursor.rowcount > 0:
                row = conn.execute(
                    "SELECT * FROM hitl_approvals WHERE request_id = ?;",
                    (request_id,),
                ).fetchone()
                if row:
                    return _row_to_request(row)
    except Exception as e:  # noqa: BLE001
        logger.error(f"[HITL] SQLite approve_hitl_request failed: {e}")
    return None


def deny_hitl_request(request_id: str) -> PendingHITLRequest | None:
    """Denies a pending HITL request atomically in SQLite."""
    _prune_expired()
    now = time.time()
    try:
        with get_db_transaction(immediate=True) as conn:
            cursor = conn.execute(
                """
                UPDATE hitl_approvals
                SET status = 'DENIED'
                WHERE request_id = ? AND status = 'PENDING' AND expires_at > ?;
                """,
                (request_id, now),
            )
            if cursor.rowcount > 0:
                row = conn.execute(
                    "SELECT * FROM hitl_approvals WHERE request_id = ?;",
                    (request_id,),
                ).fetchone()
                if row:
                    return _row_to_request(row)
    except Exception as e:  # noqa: BLE001
        logger.error(f"[HITL] SQLite deny_hitl_request failed: {e}")
    return None


def consume_tool_approval(
    channel_id: str,
    thread_ts: str,
    fn_name: str,
    fn_args: dict[str, Any] | None = None,
    agent_name: str | None = None,
) -> bool:
    """
    Checks and consumes a single-use approval for the given tool, arguments, and agent atomically.
    Returns True if an unexpired approval existed and was consumed; False otherwise.
    Wildcard function-level approvals without argument hash matching are rejected.
    """
    _prune_expired()
    now = time.time()
    args_hash = compute_args_hash(fn_args)

    try:
        with get_db_transaction(immediate=True) as conn:
            sql = """
                SELECT request_id FROM hitl_approvals
                WHERE channel_id = ? AND thread_ts = ? AND fn_name = ?
                  AND args_hash = ?
                  AND status = 'APPROVED' AND expires_at > ?
            """
            params: list[Any] = [channel_id, thread_ts, fn_name, args_hash, now]
            if agent_name:
                sql += " AND agent_name = ?"
                params.append(agent_name)
            sql += " LIMIT 1;"

            row = conn.execute(sql, tuple(params)).fetchone()

            if row:
                req_id = row["request_id"]
                cur = conn.execute(
                    "UPDATE hitl_approvals SET status = 'CONSUMED' WHERE request_id = ? AND status = 'APPROVED';",
                    (req_id,),
                )
                if cur.rowcount > 0:
                    return True
    except Exception as e:  # noqa: BLE001
        logger.error(f"[HITL] SQLite consume_tool_approval failed: {e}")

    return False


async def approve_hitl_request_async(request_id: str) -> PendingHITLRequest | None:
    """DAR-12: off-loop serialized wrapper for approve_hitl_request."""
    from core.database import run_db_write

    result: PendingHITLRequest | None = await run_db_write(lambda _conn: approve_hitl_request(request_id))
    return result


async def deny_hitl_request_async(request_id: str) -> PendingHITLRequest | None:
    """DAR-12: off-loop serialized wrapper for deny_hitl_request."""
    from core.database import run_db_write

    result: PendingHITLRequest | None = await run_db_write(lambda _conn: deny_hitl_request(request_id))
    return result


async def consume_tool_approval_async(
    channel_id: str,
    thread_ts: str,
    fn_name: str,
    fn_args: dict[str, Any] | None = None,
    agent_name: str | None = None,
) -> bool:
    """DAR-12: off-loop serialized wrapper for consume_tool_approval."""
    from core.database import run_db_write

    result: bool = await run_db_write(
        lambda _conn: consume_tool_approval(channel_id, thread_ts, fn_name, fn_args, agent_name=agent_name)
    )
    return result


def register_hitl_request(
    channel_id: str,
    thread_ts: str,
    fn_name: str,
    fn_args: dict[str, Any] | None = None,
    agent_name: str = "Agent",
    skill_name: str = "Skill",
    initiator_user_id: str | None = None,
    ttl_seconds: float = HITL_DEFAULT_TTL_SECONDS,
) -> PendingHITLRequest:
    """Registers an in-memory pending request and returns the created record."""
    _prune_expired()
    request_id = str(uuid.uuid4())
    args = fn_args or {}
    args_hash = compute_args_hash(args)
    now = time.time()

    req = PendingHITLRequest(
        request_id=request_id,
        channel_id=channel_id,
        thread_ts=thread_ts,
        agent_name=agent_name,
        skill_name=skill_name,
        fn_name=fn_name,
        fn_args=args,
        args_hash=args_hash,
        initiator_user_id=initiator_user_id,
        created_at=now,
        expires_at=now + ttl_seconds,
        status="PENDING",
    )

    try:
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO hitl_approvals (
                    request_id, channel_id, thread_ts, agent_name, skill_name, fn_name, fn_args, args_hash, initiator_user_id, status, created_at, expires_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?);
                """,
                (
                    request_id,
                    channel_id,
                    thread_ts,
                    agent_name,
                    skill_name,
                    fn_name,
                    json.dumps(args, sort_keys=True, default=str),
                    args_hash,
                    initiator_user_id,
                    now,
                    now + ttl_seconds,
                ),
            )
    except Exception as e:
        logger.error(f"[HITL] SQLite register_hitl_request failed: {e}")
        raise

    return req


async def post_hitl_approval_card(
    req: PendingHITLRequest,
    fn_args: dict[str, Any],
) -> None:
    """Posts an interactive Slack HITL approval card for an already-registered request."""
    from pipeline.entity_resolver import entity_resolver

    agent_display = entity_resolver.get_username(req.agent_name)
    args_str = str(fn_args).replace("```", "'''")[:1000]
    initiator_note = f"\n*Initiator:* <@{req.initiator_user_id}>" if req.initiator_user_id else ""
    blocks: list[dict[str, Any]] = [
        {
            "type": "section",
            "text": {
                "type": "mrkdwn",
                "text": (
                    f"⚠️ *Action Required: Human-in-the-Loop Approval*\n"
                    f"Agent *{agent_display}* wants to execute a destructive tool.\n"
                    f"*Skill:* `{req.skill_name}`\n"
                    f"*Tool:* `{req.fn_name}`{initiator_note}\n"
                    f"*Arguments:* ```{args_str}```"
                ),
            },
        },
        {
            "type": "actions",
            "elements": [
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Approve", "emoji": True},
                    "style": "primary",
                    "value": req.request_id,
                    "action_id": "hitl_approve_tool",
                },
                {
                    "type": "button",
                    "text": {"type": "plain_text", "text": "Deny", "emoji": True},
                    "style": "danger",
                    "value": req.request_id,
                    "action_id": "hitl_deny_tool",
                },
            ],
        },
    ]
    await post_message_to_slack(
        channel_id=req.channel_id,
        thread_ts=req.thread_ts,
        text=f"Approval required for {req.fn_name}",
        blocks=blocks,
    )


async def request_human_approval(
    channel_id: str,
    thread_ts: str,
    agent_name: str,
    skill_name: str,
    fn_name: str,
    fn_args: dict[str, Any],
    initiator_user_id: str | None = None,
) -> str:
    """
    Creates a pending HITL request and posts an interactive approval card to Slack.
    Returns the generated request_id.
    """
    req = register_hitl_request(
        channel_id=channel_id,
        thread_ts=thread_ts,
        fn_name=fn_name,
        fn_args=fn_args,
        agent_name=agent_name,
        skill_name=skill_name,
        initiator_user_id=initiator_user_id,
    )
    await post_hitl_approval_card(req, fn_args)
    return req.request_id
