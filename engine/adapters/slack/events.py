import json
import logging
import re
import time
from typing import Any

from fastapi import BackgroundTasks, HTTPException, Request, Response
from starlette.requests import ClientDisconnect

from core.database import get_connection, get_db_transaction, run_db_write
from core.slack_security import verify_slack_signature
from core.thread_locks import (
    _THREAD_INGRESS_LOCKS as _THREAD_INGRESS_LOCKS,
    _THREAD_INGRESS_LOCKS_MAX as _THREAD_INGRESS_LOCKS_MAX,
    get_thread_ingress_lock,
    make_erased_event_tombstone_id,
    reset_thread_ingress_locks as reset_thread_ingress_locks,
)
from core.slash_boundary import EXPLICIT_APP_MENTION_PATTERN
from orchestration.agent_router import process_and_respond
from orchestration.thread_state import thread_state_manager
from pipeline.directive_parser import is_continue_command, is_stop_command
from pipeline.entity_resolver import entity_resolver
from services.slack import post_system_message
from services.slack.views import safe_publish_home as _safe_publish_home

logger = logging.getLogger("IzvorBackend.SlackEvents")


class EventDeduplicationCache:
    """
    Time-to-live (TTL) bounded cache for Slack event deduplication.
    Pure SQLite state engine backed by table `event_dedup`.
    """

    def __init__(
        self,
        ttl_seconds: float = 3600.0,
        maxsize: int = 2000,
        db_evict_interval: float = 60.0,
    ):
        self.ttl_seconds = ttl_seconds
        self.maxsize = maxsize
        self.db_evict_interval = db_evict_interval
        self._last_db_evict: float = 0.0

    def _format_key(self, key: Any) -> str:
        if isinstance(key, (tuple, list)):
            return f"{key[0]}:{key[1]}"
        return str(key)

    def _evict_expired(self, force: bool = False) -> None:
        now = time.time()
        if force or (now - self._last_db_evict >= self.db_evict_interval):
            self._last_db_evict = now
            cutoff = now - self.ttl_seconds
            try:
                with get_db_transaction(immediate=True) as conn:
                    conn.execute("DELETE FROM event_dedup WHERE received_at < ?", (cutoff,))
            except Exception as e:  # noqa: BLE001
                logger.debug("Event dedup periodic eviction error: %s", e)

    def _enforce_maxsize(self, conn: Any) -> None:
        cursor = conn.execute("SELECT COUNT(*) FROM event_dedup")
        row = cursor.fetchone()
        count = int(row[0]) if row else 0
        if count > self.maxsize:
            num_to_evict = max(1, int(count * 0.2))
            conn.execute(
                """
                DELETE FROM event_dedup
                WHERE event_id IN (
                    SELECT event_id FROM event_dedup ORDER BY received_at ASC LIMIT ?
                )
                """,
                (num_to_evict,),
            )

    def _handle_claim_db_error(self, event_id: str, err: Exception) -> None:
        """Logs + audits a DB failure during dedup claim so caller can safely answer HTTP 503."""
        logger.error("Event dedup DB error; claim unavailable (fail-closed, caller should 503): %s", err)
        try:
            from services.audit_logger import log_audit_event

            log_audit_event(
                event_type="EVENT_DEDUP_DB_ERROR",
                actor={"type": "system", "id": "event_dedup"},
                action="claim_event",
                target=event_id,
                details={"error": str(err)[:200]},
                severity="CRITICAL",
                status="DEGRADED",
            )
        except Exception as ae:  # noqa: BLE001
            logger.debug("Event dedup DB-error audit emission failed: %s", ae)

    def claim_event(self, key: Any, *, thread_ts: str | None = None) -> bool | None:
        """
        Atomically claims an event in SQLite event_dedup table via INSERT OR IGNORE.

        DA-309: SQLite is the single source of truth — there is no in-memory fallback.
        Returns True if the event is new (claim acquired), False if duplicate (already
        claimed), and None when the claim is unavailable (DB error) so the caller can
        answer HTTP 503 and let Slack retry later instead of risking a duplicate turn.
        """
        now = time.time()
        self._evict_expired()
        event_id = self._format_key(key)
        channel_id: str | None = None
        if isinstance(key, (tuple, list)) and len(key) >= 1:
            channel_id = str(key[0])
        elif ":" in event_id:
            channel_id = event_id.split(":", 1)[0]
        cutoff = now - self.ttl_seconds

        tombstone_id = make_erased_event_tombstone_id(event_id)
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    "DELETE FROM event_dedup WHERE event_id = ? AND received_at < ?",
                    (event_id, cutoff),
                )
                # DEEP-230 (T-2.6): an erased event's SHA-256 tombstone still counts as claimed,
                # so Slack X-Slack-Retry-Num retries cannot replay a GDPR-erased prompt.
                tombstone_row = conn.execute(
                    "SELECT 1 FROM event_dedup WHERE event_id = ? AND received_at >= ?",
                    (tombstone_id, cutoff),
                ).fetchone()
                if tombstone_row is not None:
                    return False
                cursor = conn.execute(
                    "INSERT OR IGNORE INTO event_dedup (event_id, received_at, channel_id, thread_ts) VALUES (?, ?, ?, ?)",
                    (event_id, float(now), channel_id, thread_ts),
                )
                if cursor.rowcount > 0:
                    self._enforce_maxsize(conn)
                    return True
                return False
        except Exception as e:  # noqa: BLE001
            self._handle_claim_db_error(event_id, e)
            return None

    async def claim_event_async(self, key: Any, *, thread_ts: str | None = None) -> bool | None:
        """
        DA-206 / DAR-03: async claim — runs the whole claim (including the periodic evict write) on
        the serialized off-loop DB writer thread, so the event loop is never head-of-line
        blocked by BEGIN IMMEDIATE contention. Returns True/False like claim_event, or None
        when the claim is unavailable (including outer BEGIN IMMEDIATE failure -> caller answers 503).
        """
        event_id = self._format_key(key)
        try:
            claimed: bool | None = await run_db_write(lambda conn: self.claim_event(key, thread_ts=thread_ts))
            return claimed
        except Exception as e:  # noqa: BLE001
            self._handle_claim_db_error(event_id, e)
            return None

    def __contains__(self, key: Any) -> bool:
        """DB-only membership check (DA-309: no in-memory fallback; errors read as not-present).

        DEEP-230 (T-2.6): an erased event's SHA-256 tombstone also counts as present, so a
        replayed Slack retry of a GDPR-erased event is still treated as a duplicate."""
        self._evict_expired()
        event_id = self._format_key(key)
        tombstone_id = make_erased_event_tombstone_id(event_id)
        now = time.time()
        cutoff = now - self.ttl_seconds
        try:
            with get_connection() as conn:
                cursor = conn.execute(
                    "SELECT 1 FROM event_dedup WHERE event_id IN (?, ?) AND received_at >= ?",
                    (event_id, tombstone_id, cutoff),
                )
                return cursor.fetchone() is not None
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup lookup error: %s", e)
            return False

    def __getitem__(self, key: Any) -> float:
        self._evict_expired()
        event_id = self._format_key(key)
        now = time.time()
        cutoff = now - self.ttl_seconds
        try:
            with get_connection() as conn:
                cursor = conn.execute(
                    "SELECT received_at FROM event_dedup WHERE event_id = ? AND received_at >= ?",
                    (event_id, cutoff),
                )
                row = cursor.fetchone()
                if row is not None:
                    return float(row["received_at"])
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup getitem error: %s", e)
        raise KeyError(key)

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __setitem__(self, key: Any, value: float) -> None:
        self._evict_expired()
        event_id = self._format_key(key)
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    "INSERT OR REPLACE INTO event_dedup (event_id, received_at) VALUES (?, ?)",
                    (event_id, float(value)),
                )
                self._enforce_maxsize(conn)
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup insert error: %s", e)

    def __len__(self) -> int:
        self._evict_expired()
        cutoff = time.time() - self.ttl_seconds
        try:
            with get_connection() as conn:
                cursor = conn.execute(
                    "SELECT COUNT(*) FROM event_dedup WHERE received_at >= ?",
                    (cutoff,),
                )
                row = cursor.fetchone()
                return int(row[0]) if row else 0
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup len error: %s", e)
            return 0

    def clear(self) -> None:
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute("DELETE FROM event_dedup")
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup clear error: %s", e)

    def pop(self, key: Any, default: Any = None) -> Any:
        event_id = self._format_key(key)
        try:
            with get_db_transaction(immediate=True) as conn:
                cursor = conn.execute("SELECT received_at FROM event_dedup WHERE event_id = ?", (event_id,))
                row = cursor.fetchone()
                if row is not None:
                    conn.execute("DELETE FROM event_dedup WHERE event_id = ?", (event_id,))
                    return float(row["received_at"])
        except Exception as e:  # noqa: BLE001
            logger.debug("Event dedup pop error: %s", e)
        return default


_ALLOWED_MESSAGE_SUBTYPES: frozenset[str | None] = frozenset({None, "file_share", "thread_broadcast"})


# Global cache for request deduplication
PROCESSED_EVENTS: EventDeduplicationCache = EventDeduplicationCache(ttl_seconds=600.0, maxsize=2000)

# DA1-12 (DEEP-218): bounded per-thread ingress locks serialize stop/normal dispatch per
# (channel_id, thread_ts) so a concurrent message can never erase a /stop or interleave
# interrupt -> dispatch ordering. DEEP-230 (T-2.6): the registry lives in L1
# core.thread_locks (single source of truth); the names above are re-exported here for
# existing callers/tests. Plan 299 (T-2.4): the legacy private alias for the ingress lock
# getter is removed — all call sites use get_thread_ingress_lock directly.

def is_explicit_app_mention(raw_text: str, bot_user_id: str | None = None) -> bool:
    """
    Checks if raw_text contains an explicit mention of the app.
    Requires an explicit '@' prefix (@Izvor, @app_mention)
    or Slack user mention format (<@bot_user_id>) so common nouns
    (like Croatian 'izvor') do not trigger false mentions.
    """
    if not raw_text:
        return False
    if bot_user_id and re.search(rf"<@{re.escape(bot_user_id)}(?:\|[^>\r\n]+)?>", raw_text):
        return True
    return bool(re.search(rf"{EXPLICIT_APP_MENTION_PATTERN}\b", raw_text, re.IGNORECASE))


async def handle_slack_events(request: Request, background_tasks: BackgroundTasks) -> Any:
    """
    Primary Webhook handler receiving Events API payloads from Slack.
    Handles URL verification challenges, security signature checks, deduplication,
    retries handling, and triggers agent completion.
    """
    headers = request.headers

    # 1. Log Slack retries if present (deduplication cache handles duplicate events)
    retry_num = headers.get("x-slack-retry-num") or headers.get("X-Slack-Retry-Num")
    if retry_num:
        logger.info(f"[WEBHOOK] Received Slack retry request (X-Slack-Retry-Num: {retry_num})")

    # 2. Read request body bytes safely
    try:
        body_bytes = await request.body()
    except ClientDisconnect:
        logger.info("Slack client disconnected before body could be read.")
        return Response(status_code=200)

    # 3. Verify Slack HMAC Signature
    client_host = request.client.host if request.client and request.client.host else None
    if not verify_slack_signature(body_bytes, headers, client_host=client_host):
        logger.warning("Rejected unauthorized request to /slack/events")
        raise HTTPException(status_code=401, detail="Invalid Slack signature")

    # 4. Parse JSON payload
    try:
        data = await request.json()
    except (json.JSONDecodeError, UnicodeError, ValueError) as e:
        logger.error(f"Failed to parse Slack event JSON: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON payload") from e

    # 5. Handle Slack URL Verification Challenge
    if data.get("type") == "url_verification":
        logger.info("Handling Slack url_verification challenge")
        return {"challenge": data.get("challenge")}

    # 6. Handle Event Callbacks (message.channels, app_mention)
    if data.get("type") == "event_callback":
        event = data.get("event", {})
        authorizations = data.get("authorizations")
        bot_user_id = (
            authorizations[0].get("user_id")
            if (authorizations and isinstance(authorizations, list) and len(authorizations) > 0)
            else None
        )

        event_type = event.get("type")
        # 6a. Handle App Home Opened
        if event_type == "app_home_opened":
            user_id = event.get("user")
            tab = event.get("tab")
            if (tab == "home" or tab is None) and user_id:
                logger.info(
                    f"[WEBHOOK] Received app_home_opened event for user {user_id}. Publishing App Home view in background."
                )
                background_tasks.add_task(_safe_publish_home, user_id=user_id)
            return Response(status_code=200)

        if event_type in ["message", "app_mention"]:
            channel_id = event.get("channel")
            ts = event.get("ts")
            thread_ts = event.get("thread_ts") or ts
            raw_text = event.get("text") or ""
            subtype = event.get("subtype")
            files = event.get("files") or []
            has_files = bool(isinstance(files, list) and files)

            logger.info(
                f"[WEBHOOK] Received {event_type} (subtype={subtype}, has_files={has_files}) - channel: {channel_id}, ts: {ts}, thread_ts: {thread_ts}"
            )

            # 6c-pre. Reject bot messages and non-user message subtypes before processing
            is_bot = (
                event.get("bot_id")
                or subtype == "bot_message"
                or (bot_user_id is not None and event.get("user") == bot_user_id)
            )
            if is_bot:
                logger.info(
                    f"[WEBHOOK] Skipping bot message in channel {channel_id} (ts: {ts}) - internal backend loop handles agent chaining"
                )
                return Response(status_code=200)

            if subtype not in _ALLOWED_MESSAGE_SUBTYPES:
                logger.info(
                    f"[WEBHOOK] Skipping disallowed message subtype '{subtype}' in channel {channel_id} (ts: {ts})"
                )
                return Response(status_code=200)

            if channel_id and ts and (raw_text or has_files):
                # 6b. DA-309: the `in PROCESSED_EVENTS` pre-check is removed — claim_event's
                # INSERT OR IGNORE inside BEGIN IMMEDIATE is the only gate. On DB error the
                # claim returns None and we answer 503 so Slack retries later (no duplicate turns).
                event_key = (channel_id, ts)

                # DA1-12 (DEEP-218): parse the Slack event ts once for the monotonic watermark.
                try:
                    event_ts: float | None = float(ts)
                except (TypeError, ValueError):
                    event_ts = None

                # 6d. Extract nominations and tags (/[Agent_Key]) matching EntityResolver SSOT grammar
                from pipeline.entity_resolver.resolver import NOMINATION_TAG_REGEX

                has_tag = False
                for match in NOMINATION_TAG_REGEX.finditer(raw_text):
                    tag = match.group(1)
                    if entity_resolver.resolve_candidates(tag):
                        has_tag = True
                        break

                is_app_name_mention = is_explicit_app_mention(raw_text, bot_user_id)

                is_mention_or_dm = (
                    (event_type == "app_mention") or (channel_id and channel_id.startswith("D")) or is_app_name_mention
                )

                # Uniform ingress gate: only mention, DM, or valid /[Agent] tag triggers processing.
                # No slash command (including /stop) triggers Izvor on its own in a channel.
                should_process = bool(has_tag or is_mention_or_dm)

                if not should_process:
                    logger.info(f"Skipping plain user message in channel {channel_id} without mention/tag")
                    logger.info("[WEBHOOK] Ignoring event - should_process evaluated to False")
                    return Response(status_code=200)

                # DA1-12 (DEEP-218): serialize the whole stop/normal dispatch block per thread so a
                # concurrent M1 + /stop race can never erase the stop or reorder interrupt/dispatch.
                async with get_thread_ingress_lock(channel_id, thread_ts):
                    # Check if the user message is a stop command (highest-precedence immediate stop)
                    if is_stop_command(raw_text):
                        claimed = await PROCESSED_EVENTS.claim_event_async(event_key, thread_ts=thread_ts)
                        if claimed is None:
                            logger.error(
                                f"[WEBHOOK] Dedup claim unavailable (DB error) for stop command in {channel_id}, ts {ts}; answering 503"
                            )
                            return Response(status_code=503)
                        if not claimed:
                            logger.info(
                                f"[WEBHOOK] Deduplicated stop command for channel {channel_id}, ts {ts} (ALREADY PROCESSED)"
                            )
                            return Response(status_code=200)
                        if event_ts is not None:
                            last_ts = thread_state_manager.get_last_user_event_ts(channel_id, thread_ts)
                            if last_ts is not None and event_ts < last_ts:
                                logger.info(
                                    f"[WEBHOOK] Ignoring stale out-of-order Slack stop event (ts={ts} < last={last_ts}) in {channel_id}"
                                )
                                return Response(
                                    status_code=200,
                                    content=json.dumps({"ok": True, "ignored": "stale_event"}),
                                    media_type="application/json",
                                )
                        logger.info(
                            f"[WEBHOOK] Stop command received from user in channel {channel_id}, thread {thread_ts}. Stopping thread discussion."
                        )
                        await thread_state_manager.request_stop_async(channel_id, thread_ts)
                        if event_ts is not None:
                            await thread_state_manager.record_user_event_ts_if_newer_async(channel_id, thread_ts, event_ts)
                        return Response(status_code=200)

                    # Atomically claim event in processed events list to prevent double execution
                    claimed = await PROCESSED_EVENTS.claim_event_async(event_key, thread_ts=thread_ts)
                    if claimed is None:
                        logger.error(
                            f"[WEBHOOK] Dedup claim unavailable (DB error) for {event_type} in {channel_id}, ts {ts}; answering 503"
                        )
                        return Response(status_code=503)
                    if not claimed:
                        logger.info(
                            f"[WEBHOOK] Deduplicated event {event_type} for channel {channel_id}, ts {ts} (ALREADY PROCESSED)"
                        )
                        return Response(status_code=200)

                    # DA1-12 (DEEP-218): drop delayed out-of-order webhooks so they can never cancel
                    # a newer message's task or clear a /stop that already landed.
                    if event_ts is not None:
                        last_ts = thread_state_manager.get_last_user_event_ts(channel_id, thread_ts)
                        if last_ts is not None and event_ts < last_ts:
                            logger.info(
                                f"[WEBHOOK] Ignoring stale out-of-order Slack event (ts={ts} < last={last_ts}) in {channel_id}"
                            )
                            return Response(
                                status_code=200,
                                content=json.dumps({"ok": True, "ignored": "stale_event"}),
                                media_type="application/json",
                            )

                    # Plan 293: a /continue or /resume arriving while a discussion is already
                    # running must NOT interrupt it — acknowledge and return 200.
                    if (
                        is_continue_command(raw_text)
                        and thread_state_manager.is_discussion_active(channel_id, thread_ts)
                        and not thread_state_manager.is_stopped(channel_id, thread_ts)
                    ):
                        logger.info(
                            f"[WEBHOOK] /continue or /resume received while discussion already active in {channel_id}:{thread_ts}; not interrupting."
                        )
                        if event_ts is not None:
                            await thread_state_manager.record_user_event_ts_if_newer_async(channel_id, thread_ts, event_ts)
                        background_tasks.add_task(
                            post_system_message,
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            text="ℹ️ *Discussion Already Active*: This thread is currently running and does not need to be resumed.",
                        )
                        return Response(status_code=200)

                    if thread_state_manager.is_discussion_active(channel_id, thread_ts):
                        logger.info(
                            f"[WEBHOOK] Ongoing discussion in thread {thread_ts} detected. Interrupting discussion for new query (len: {len(raw_text)})"
                        )
                        await thread_state_manager.interrupt_discussion_async(channel_id, thread_ts)

                    if event_ts is not None:
                        await thread_state_manager.record_user_event_ts_if_newer_async(channel_id, thread_ts, event_ts)

                    logger.info(
                        f"[WEBHOOK] DISPATCHING BackgroundTask for '{event_type}' - channel: {channel_id}, thread: {thread_ts}"
                    )
                    # Dispatch agent discussion loop asynchronously via thread_state_manager
                    thread_state_manager.dispatch_discussion_task(
                        channel_id=channel_id,
                        thread_ts=thread_ts,
                        coro=process_and_respond(
                            channel_id=channel_id,
                            thread_ts=thread_ts,
                            raw_text=raw_text,
                            bot_user_id=bot_user_id,
                            is_bot_trigger=False,
                            run_internal_loop=True,
                            user_id=event.get("user"),
                        ),
                    )

    logger.info("[WEBHOOK] Returning 200 OK immediately to Slack")
    return Response(status_code=200)
