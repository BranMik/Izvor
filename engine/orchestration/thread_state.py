import asyncio
import json
import logging
import os
import threading
import time
from typing import Any

from core.database import get_connection, get_db_transaction
from core.models import FileContext
from orchestration.state import (
    DiscussionStateStore,
    RoundEvidenceStore,
    ThreadContextStore,
    TurnRetryStateStore,
)
from orchestration.state.context_store import _safe_json
from orchestration.state.discussion_store import is_workflow_override

logger = logging.getLogger(__name__)


def _loads_json(raw: Any) -> Any:
    """Best-effort json.loads for TEXT columns; returns None on missing/invalid JSON."""
    if not raw:
        return None
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None


class ThreadStateManager:
    """Facade managing runtime discussion states, tasks, limits, retries, and context per Slack thread.

    Decomposed into cohesive domain stores:
    - self.discussion: DiscussionStateStore (tasks, remaining agents, custom flows, stop requests)
    - self.retry: TurnRetryStateStore (rate-limit retries, 503 error backoff, generations)
    - self.context: ThreadContextStore (history limits, word limits, locked languages, file context)
    - self.evidence: RoundEvidenceStore (shared read-only tool results per round)
    """

    def __init__(self) -> None:
        self.discussion = DiscussionStateStore()
        self.retry = TurnRetryStateStore()
        self.context = ThreadContextStore()
        self.evidence = RoundEvidenceStore()

        self.thread_last_activity: dict[tuple[str, str], float] = {}
        # DA1-06 (DEEP-211): guards every read/write/iteration of thread_last_activity so
        # concurrent tasks and the off-loop "izvor-db-writer" thread never race the dict.
        self._activity_lock = threading.RLock()
        self._cleanup_hooks: list[Any] = []
        self._reset_hooks: list[Any] = []

        def _spend_cleanup(c_id: str, t_ts: str) -> None:
            try:
                from pipeline.spend_governance import spend_governance

                spend_governance.clear_session(f"{c_id}:{t_ts}")
            except Exception as e:  # noqa: BLE001
                logger.debug("Spend cleanup hook error: %s", e)

        def _spend_reset() -> None:
            try:
                from pipeline.spend_governance import spend_governance

                spend_governance.clear_all_sessions()
            except Exception as e:  # noqa: BLE001
                logger.debug("Spend reset hook error: %s", e)

        self.register_cleanup_hook(_spend_cleanup)
        self.register_reset_hook(_spend_reset)

        self._max_tracked_threads_override: int | None = None
        self._ttl_seconds_override: float | None = None
        self._task_dispatcher_override: Any = None

    def configure_capacity(
        self,
        max_tracked_threads: int | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        self._max_tracked_threads_override = max_tracked_threads
        self._ttl_seconds_override = ttl_seconds

    def reset_capacity(self) -> None:
        self._max_tracked_threads_override = None
        self._ttl_seconds_override = None

    def configure_task_dispatcher(self, fn: Any) -> None:
        self._task_dispatcher_override = fn

    def reset_task_dispatcher(self) -> None:
        self._task_dispatcher_override = None

    @property
    def ttl_seconds(self) -> float:
        if self._ttl_seconds_override is not None:
            return float(self._ttl_seconds_override)
        return float(os.getenv("THREAD_STATE_TTL_SECONDS", "3600.0"))

    @property
    def max_tracked_threads(self) -> int:
        if self._max_tracked_threads_override is not None:
            return int(self._max_tracked_threads_override)
        return int(os.getenv("MAX_TRACKED_THREADS", "500"))

    def _check_capacity(self) -> None:
        with self._activity_lock:
            over_capacity = len(self.thread_last_activity) > self.max_tracked_threads
            if not over_capacity:
                return
        self.cleanup_expired_threads(self.ttl_seconds)
        with self._activity_lock:
            if len(self.thread_last_activity) <= self.max_tracked_threads:
                return
            # DA1-09 (DEEP-213): snapshot candidates under the lock, then evict outside it so
            # cleanup_thread (which takes SQLite locks) can never invert lock order.
            sorted_threads = sorted(self.thread_last_activity.items(), key=lambda item: item[1])
        for (c_id, t_ts), _ in sorted_threads:
            with self._activity_lock:
                if len(self.thread_last_activity) <= self.max_tracked_threads:
                    break
            # DA1-09 (DEEP-213): never evict a thread protected by a live task, paused status,
            # active checkpoint, or pending HITL request.
            if self.is_eviction_protected(c_id, t_ts):
                # Plan 299 (T-2.5): a thread protected ONLY by its resumable stop_snapshot keeps
                # its SQLite row + snapshot fully intact (cleanup_expired_threads and retention
                # pruning still see them, and /continue can still resume) but must not pin the
                # in-memory activity entry — pop just the dict entry so the bounded registry
                # stays bounded when many threads are stopped.
                if not self._has_active_runtime_protection(c_id, t_ts):
                    with self._activity_lock:
                        self.thread_last_activity.pop((c_id, t_ts), None)
                continue
            self.cleanup_thread(c_id, t_ts)

    def _touch(self, channel_id: str, thread_ts: str, sync_db: bool = False) -> None:
        now = time.time()
        with self._activity_lock:
            self.thread_last_activity[(channel_id, thread_ts)] = now
        if sync_db:
            try:
                with get_db_transaction(immediate=True) as conn:
                    conn.execute(
                        "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                        (now, channel_id, thread_ts),
                    )
            except Exception as e:  # noqa: BLE001
                logger.debug("Thread session touch DB error: %s", e)
        self._check_capacity()

    def touch(self, channel_id: str, thread_ts: str) -> None:
        self._touch(channel_id, thread_ts, sync_db=True)

    def get_last_activity(self, channel_id: str, thread_ts: str) -> float | None:
        with self._activity_lock:
            if (channel_id, thread_ts) in self.thread_last_activity:
                return self.thread_last_activity[(channel_id, thread_ts)]
        try:
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT last_activity FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                    (channel_id, thread_ts),
                )
                row = cursor.fetchone()
                if row:
                    act = float(row["last_activity"])
                    with self._activity_lock:
                        self.thread_last_activity[(channel_id, thread_ts)] = act
                    return act
        except Exception as e:  # noqa: BLE001
            logger.debug("Thread session get_last_activity DB error: %s", e)
        return None

    # --- ThreadContextStore Delegation ---
    def get_history_limit(self, channel_id: str, thread_ts: str) -> dict[str, int] | None:
        return self.context.get_history_limit(channel_id, thread_ts)

    def set_history_limit(self, channel_id: str, thread_ts: str, limit: int, prior_cutoff_index: int) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_history_limit(channel_id, thread_ts, limit, prior_cutoff_index)

    def clear_history_limit(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_history_limit(channel_id, thread_ts)

    def get_max_words(self, channel_id: str, thread_ts: str) -> int | None:
        return self.context.get_max_words(channel_id, thread_ts)

    def set_max_words(self, channel_id: str, thread_ts: str, max_words: int) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_max_words(channel_id, thread_ts, max_words)

    def clear_max_words(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_max_words(channel_id, thread_ts)

    def get_min_words(self, channel_id: str, thread_ts: str) -> int | None:
        return self.context.get_min_words(channel_id, thread_ts)

    def set_min_words(self, channel_id: str, thread_ts: str, min_words: int) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_min_words(channel_id, thread_ts, min_words)

    def clear_min_words(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_min_words(channel_id, thread_ts)

    def get_scribe_max_words(self, channel_id: str, thread_ts: str) -> int | None:
        return self.context.get_scribe_max_words(channel_id, thread_ts)

    def set_scribe_max_words(self, channel_id: str, thread_ts: str, max_words: int) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_scribe_max_words(channel_id, thread_ts, max_words)

    def clear_scribe_max_words(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_scribe_max_words(channel_id, thread_ts)

    def get_scribe_min_words(self, channel_id: str, thread_ts: str) -> int | None:
        return self.context.get_scribe_min_words(channel_id, thread_ts)

    def set_scribe_min_words(self, channel_id: str, thread_ts: str, min_words: int) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_scribe_min_words(channel_id, thread_ts, min_words)

    def clear_scribe_min_words(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_scribe_min_words(channel_id, thread_ts)

    def get_language(self, channel_id: str, thread_ts: str) -> str | None:
        return self.context.get_language(channel_id, thread_ts)

    def set_language(self, channel_id: str, thread_ts: str, language: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_language(channel_id, thread_ts, language)

    def clear_language(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_language(channel_id, thread_ts)

    def get_excluded_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.context.get_excluded_agents(channel_id, thread_ts)

    def set_excluded_agents(self, channel_id: str, thread_ts: str, agents: list[str]) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_excluded_agents(channel_id, thread_ts, agents)

    def add_excluded_agent(self, channel_id: str, thread_ts: str, agent: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.add_excluded_agent(channel_id, thread_ts, agent)

    def remove_excluded_agent(self, channel_id: str, thread_ts: str, agent: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.remove_excluded_agent(channel_id, thread_ts, agent)

    def clear_excluded_agents(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_excluded_agents(channel_id, thread_ts)

    def get_included_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.context.get_included_agents(channel_id, thread_ts)

    def set_included_agents(self, channel_id: str, thread_ts: str, agents: list[str]) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_included_agents(channel_id, thread_ts, agents)

    def add_included_agent(self, channel_id: str, thread_ts: str, agent: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.add_included_agent(channel_id, thread_ts, agent)

    def remove_included_agent(self, channel_id: str, thread_ts: str, agent: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.remove_included_agent(channel_id, thread_ts, agent)

    def clear_included_agents(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_included_agents(channel_id, thread_ts)

    def get_format_modifiers(self, channel_id: str, thread_ts: str) -> dict[str, Any]:
        return self.context.get_format_modifiers(channel_id, thread_ts)

    def set_format_modifiers(
        self, channel_id: str, thread_ts: str, modifiers: dict[str, Any]
    ) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_format_modifiers(channel_id, thread_ts, modifiers)

    def clear_format_modifiers(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_format_modifiers(channel_id, thread_ts)

    def revoke_all(self, channel_id: str, thread_ts: str) -> None:
        self._touch(channel_id, thread_ts)
        self.context.revoke_all(channel_id, thread_ts)
        self.clear_workflow_snapshot(channel_id, thread_ts)
        self.clear_remaining_agents(channel_id, thread_ts)
        self.clear_round_sequence(channel_id, thread_ts)
        self.clear_skill_priority_tiers(channel_id, thread_ts)
        # Plan 293 invariant 4: revoke_all must never leave a resumable stop_snapshot behind.
        self.clear_stop_snapshot(channel_id, thread_ts)

    def is_workflow_override(self, channel_id: str, thread_ts: str) -> bool:
        """Returns True if the thread has an explicit admin-set thread_override workflow snapshot."""
        snap = self.get_workflow_snapshot(channel_id, thread_ts)
        return is_workflow_override(snap)

    def get_file_context(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        return self.context.get_file_context(channel_id, thread_ts)

    def set_file_context(self, channel_id: str, thread_ts: str, file_context: dict[str, Any] | FileContext) -> None:
        self._touch(channel_id, thread_ts)
        self.context.set_file_context(channel_id, thread_ts, file_context)

    def clear_file_context(self, channel_id: str, thread_ts: str) -> None:
        self.context.clear_file_context(channel_id, thread_ts)

    # --- TurnRetryStateStore Delegation ---
    def get_503_errored_agents(self, channel_id: str, thread_ts: str) -> set[str]:
        return self.retry.get_503_errored_agents(channel_id, thread_ts)

    def has_agent_503_errored(self, channel_id: str, thread_ts: str, agent_key: str) -> bool:
        return self.retry.has_agent_503_errored(channel_id, thread_ts, agent_key)

    def mark_agent_503_errored(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self._touch(channel_id, thread_ts)
        self.retry.mark_agent_503_errored(channel_id, thread_ts, agent_key)

    def clear_503_errored_agents(self, channel_id: str, thread_ts: str) -> None:
        self.retry.clear_503_errored_agents(channel_id, thread_ts)

    def get_retry_queue(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.retry.get_retry_queue(channel_id, thread_ts)

    def add_to_retry_queue(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self._touch(channel_id, thread_ts)
        self.retry.add_to_retry_queue(channel_id, thread_ts, agent_key)

    def pop_retry_agent(self, channel_id: str, thread_ts: str, agent_key: str | None = None) -> str | None:
        self._touch(channel_id, thread_ts)
        return self.retry.pop_retry_agent(channel_id, thread_ts, agent_key)

    def has_pending_retries(self, channel_id: str, thread_ts: str) -> bool:
        return self.retry.has_pending_retries(channel_id, thread_ts)

    def clear_retry_queue(self, channel_id: str, thread_ts: str) -> None:
        self.retry.clear_retry_queue(channel_id, thread_ts)

    def get_already_retried(self, channel_id: str, thread_ts: str) -> set[str]:
        return self.retry.get_already_retried(channel_id, thread_ts)

    def is_already_retried(self, channel_id: str, thread_ts: str, agent_key: str) -> bool:
        return self.retry.is_already_retried(channel_id, thread_ts, agent_key)

    def mark_already_retried(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self._touch(channel_id, thread_ts)
        self.retry.mark_already_retried(channel_id, thread_ts, agent_key)

    def clear_already_retried(self, channel_id: str, thread_ts: str) -> None:
        self.retry.clear_already_retried(channel_id, thread_ts)

    def get_generation(self, channel_id: str, thread_ts: str) -> int:
        return self.retry.get_generation(channel_id, thread_ts)

    def increment_generation(self, channel_id: str, thread_ts: str) -> int:
        self._touch(channel_id, thread_ts)
        return self.retry.increment_generation(channel_id, thread_ts)

    # --- DiscussionStateStore Delegation ---
    def get_remaining_agents(self, channel_id: str, thread_ts: str, default: list[str] | None = None) -> list[str]:
        return self.discussion.get_remaining_agents(channel_id, thread_ts, default)

    def set_remaining_agents(self, channel_id: str, thread_ts: str, agents: list[str]) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_remaining_agents(channel_id, thread_ts, agents)

    def pop_remaining_agent(self, channel_id: str, thread_ts: str, agent_key: str | None = None) -> str | None:
        self._touch(channel_id, thread_ts)
        return self.discussion.pop_remaining_agent(channel_id, thread_ts, agent_key)

    def remove_remaining_agent(self, channel_id: str, thread_ts: str, agent_key: str) -> bool:
        self._touch(channel_id, thread_ts)
        return self.discussion.remove_remaining_agent(channel_id, thread_ts, agent_key)

    def pop_random_remaining_agent(self, channel_id: str, thread_ts: str) -> str | None:
        self._touch(channel_id, thread_ts)
        return self.discussion.pop_random_remaining_agent(channel_id, thread_ts)


    def has_remaining_agents_key(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.has_remaining_agents_key(channel_id, thread_ts)

    def clear_remaining_agents(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_remaining_agents(channel_id, thread_ts)

    def get_active_task(self, channel_id: str, thread_ts: str) -> asyncio.Task | None:
        return self.discussion.get_active_task(channel_id, thread_ts)

    def set_active_task(self, channel_id: str, thread_ts: str, task: asyncio.Task) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_active_task(channel_id, thread_ts, task)

    def pop_active_task(self, channel_id: str, thread_ts: str) -> asyncio.Task | None:
        return self.discussion.pop_active_task(channel_id, thread_ts)

    def clear_active_task(self, channel_id: str, thread_ts: str, task: asyncio.Task | None = None) -> None:
        self.discussion.clear_active_task(channel_id, thread_ts, task)

    def dispatch_discussion_task(self, channel_id: str, thread_ts: str, coro: Any) -> None:
        """Dispatches an asynchronous discussion agent loop, attaching error tracking and state registry natively."""
        if self._task_dispatcher_override is not None:
            return self._task_dispatcher_override(channel_id, thread_ts, coro)
        from core.task_utils import safe_create_task

        self._touch(channel_id, thread_ts)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        task = safe_create_task(coro, name=f"discussion:{channel_id}:{thread_ts}")
        self.discussion.set_active_task(channel_id, thread_ts, task)

    def is_custom_flow(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.is_custom_flow(channel_id, thread_ts)

    def set_custom_flow(self, channel_id: str, thread_ts: str, is_custom: bool = True) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_custom_flow(channel_id, thread_ts, is_custom)

    def clear_custom_flow(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_custom_flow(channel_id, thread_ts)

    def is_open_debate(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.is_open_debate(channel_id, thread_ts)

    def set_open_debate(self, channel_id: str, thread_ts: str, is_open: bool = True) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_open_debate(channel_id, thread_ts, is_open)

    def clear_open_debate(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_open_debate(channel_id, thread_ts)

    def is_stopped(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.is_stopped(channel_id, thread_ts)

    def clear_stop(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_stop(channel_id, thread_ts)

    def get_rounds(self, channel_id: str, thread_ts: str) -> int:
        return self.discussion.get_rounds(channel_id, thread_ts)

    def set_rounds(self, channel_id: str, thread_ts: str, rounds: int) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_rounds(channel_id, thread_ts, rounds)

    def decrement_rounds(self, channel_id: str, thread_ts: str) -> int:
        self._touch(channel_id, thread_ts)
        return self.discussion.decrement_rounds(channel_id, thread_ts)

    def clear_rounds(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_rounds(channel_id, thread_ts)

    def get_round_sequence(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.discussion.get_round_sequence(channel_id, thread_ts)

    def set_round_sequence(self, channel_id: str, thread_ts: str, sequence: list[str]) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_round_sequence(channel_id, thread_ts, sequence)

    def clear_round_sequence(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_round_sequence(channel_id, thread_ts)

    def get_initial_prompt(self, channel_id: str, thread_ts: str) -> str | None:
        return self.discussion.get_initial_prompt(channel_id, thread_ts)

    def set_initial_prompt(self, channel_id: str, thread_ts: str, prompt: str) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_initial_prompt(channel_id, thread_ts, prompt)

    def clear_initial_prompt(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_initial_prompt(channel_id, thread_ts)

    def get_active_prompt(self, channel_id: str, thread_ts: str) -> str | None:
        return self.discussion.get_active_prompt(channel_id, thread_ts)

    def set_active_prompt(self, channel_id: str, thread_ts: str, prompt: str) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_active_prompt(channel_id, thread_ts, prompt)

    def clear_active_prompt(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_active_prompt(channel_id, thread_ts)

    def get_is_pure_skill_task(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.get_is_pure_skill_task(channel_id, thread_ts)

    def set_is_pure_skill_task(self, channel_id: str, thread_ts: str, is_pure: bool) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_is_pure_skill_task(channel_id, thread_ts, is_pure)

    def clear_is_pure_skill_task(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_is_pure_skill_task(channel_id, thread_ts)

    def get_workflow_snapshot(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        return self.discussion.get_workflow_snapshot(channel_id, thread_ts)

    def set_workflow_snapshot(self, channel_id: str, thread_ts: str, snapshot: dict[str, Any]) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_workflow_snapshot(channel_id, thread_ts, snapshot)

    def clear_workflow_snapshot(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_workflow_snapshot(channel_id, thread_ts)

    # --- DA1-07 / DA1-12: initiator principal & monotonic user-event timestamp ---
    def set_initiator_user_id(self, channel_id: str, thread_ts: str, user_id: str | None) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_initiator_user_id(channel_id, thread_ts, user_id)

    def get_initiator_user_id(self, channel_id: str, thread_ts: str) -> str | None:
        return self.discussion.get_initiator_user_id(channel_id, thread_ts)

    def get_last_user_event_ts(self, channel_id: str, thread_ts: str) -> float | None:
        return self.discussion.get_last_user_event_ts(channel_id, thread_ts)

    def record_user_event_ts_if_newer(self, channel_id: str, thread_ts: str, event_ts: float) -> float | None:
        """Monotonically records the newest Slack event ts for the thread (DA1-12 DEEP-218)."""
        self._touch(channel_id, thread_ts)
        return self.discussion.record_user_event_ts_if_newer(channel_id, thread_ts, event_ts)

    async def record_user_event_ts_if_newer_async(self, channel_id: str, thread_ts: str, event_ts: float) -> float | None:
        """Off-loop variant of record_user_event_ts_if_newer for the "izvor-db-writer" path."""
        from core.database import run_db_write

        self._touch(channel_id, thread_ts, sync_db=False)
        return await run_db_write(
            lambda _conn: self.discussion.record_user_event_ts_if_newer(channel_id, thread_ts, event_ts)
        )

    # --- Cross-Store Coordination & Lifecycle ---
    def _invalidate_thread_pauses(self, channel_id: str, thread_ts: str) -> list[tuple[str, str]]:
        """Abandons open turn checkpoints and expires pending HITL requests for the thread.

        DA1-13 (DEEP-221): returns the (channel_id, intermediate_msg_ts) pairs of orphaned HITL
        status messages captured BEFORE abandonment. Never schedules tasks itself — this runs on
        the off-loop "izvor-db-writer" thread where no event loop exists; callers on the event loop
        schedule the cancellation via _schedule_orphan_cancel().
        """
        try:
            from services.hitl import expire_thread_requests
            from services.turn_checkpoint_store import turn_checkpoint_store

            orphaned_msgs = turn_checkpoint_store.list_hitl_intermediate_msgs(channel_id, thread_ts)
            turn_checkpoint_store.abandon_thread_checkpoints(channel_id, thread_ts)
            expire_thread_requests(channel_id, thread_ts)
            return orphaned_msgs
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[THREAD STATE] Failed invalidating thread pauses for {(channel_id, thread_ts)}: {e}")
            return []

    def _schedule_orphan_cancel(self, channel_id: str, thread_ts: str, orphaned_msgs: list[tuple[str, str]]) -> None:
        """Best-effort event-loop scheduling of orphaned HITL message cancellation (DA1-13)."""
        if not orphaned_msgs:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            # No running loop on this thread (e.g. off-loop DB writer) — skip; the messages are
            # already abandoned in the DB, this is only a Slack cosmetics update.
            logger.debug(f"[THREAD STATE] No running event loop; skipping orphan msg cancel for {(channel_id, thread_ts)}")
            return

        from core.task_utils import safe_create_task

        async def _cancel_orphaned_msgs() -> None:
            from services.slack import update_slack_message

            for ch_id, msg_ts in orphaned_msgs:
                try:
                    await update_slack_message(channel_id=ch_id, ts=msg_ts, text="_⏹️ Cancelled._")
                except Exception as upd_err:  # noqa: BLE001
                    logger.debug(f"[THREAD STATE] Failed cancelling orphaned msg {msg_ts}: {upd_err}")

        safe_create_task(_cancel_orphaned_msgs(), name=f"cancel_orphaned_hitl:{channel_id}:{thread_ts}")

    def is_discussion_active(self, channel_id: str, thread_ts: str) -> bool:
        if self.discussion.is_active(channel_id, thread_ts) or self.retry.has_pending_retries(
            channel_id, thread_ts
        ):
            return True
        try:
            from services.hitl import has_pending_request_for_thread
            from services.turn_checkpoint_store import turn_checkpoint_store

            if turn_checkpoint_store.has_active_checkpoint(channel_id, thread_ts):
                return True
            if has_pending_request_for_thread(channel_id, thread_ts):
                return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[THREAD STATE] Pause-state check failed for {(channel_id, thread_ts)}: {e}")
        return False

    def is_eviction_protected(self, channel_id: str, thread_ts: str) -> bool:
        """DA1-09 (DEEP-213): True only when a live task, paused status, active checkpoint, or
        pending HITL request makes the thread ineligible for TTL/LRU eviction. A stale non-paused
        thread with leftover remaining_agents but none of those is NOT protected, mirroring the
        SQLite cleanup query (status != 'paused' AND no active checkpoint AND no pending HITL).
        DEEP-227 (T-3.1): a thread holding a resumable /stop snapshot is also protected so
        /continue can still resume it."""
        if self._has_active_runtime_protection(channel_id, thread_ts):
            return True
        if self.discussion.get_stop_snapshot(channel_id, thread_ts) is not None:
            return True
        return False

    def _has_active_runtime_protection(self, channel_id: str, thread_ts: str) -> bool:
        """Plan 299 (T-2.5): the runtime-protection subset of is_eviction_protected — live task,
        paused status, active checkpoint, or pending HITL request — EXCLUDING the resumable
        stop_snapshot. The snapshot protects the SQLite row (TTL cleanup / retention) but must
        not pin the in-memory thread_last_activity entry (bounded-registry eviction)."""
        task = self.get_active_task(channel_id, thread_ts)
        if task and not task.done():
            return True
        if self.discussion.is_paused(channel_id, thread_ts):
            return True
        try:
            from services.hitl import has_pending_request_for_thread
            from services.turn_checkpoint_store import turn_checkpoint_store

            if turn_checkpoint_store.has_active_checkpoint(channel_id, thread_ts):
                return True
            if has_pending_request_for_thread(channel_id, thread_ts):
                return True
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[THREAD STATE] Eviction-protection check failed for {(channel_id, thread_ts)}: {e}")
        return False

    def suspend_thread(self, channel_id: str, thread_ts: str) -> None:
        """Suspends thread execution (e.g., for circuit breakers), keeping context intact for resumption."""
        self._touch(channel_id, thread_ts)
        self.discussion.set_paused(channel_id, thread_ts, True)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        logger.info(f"[THREAD STATE] Thread {(channel_id, thread_ts)} suspended. Routing queue preserved.")

    def _interrupt_discussion_db(self, channel_id: str, thread_ts: str) -> list[tuple[str, str]]:
        from core.database import get_db_transaction

        with get_db_transaction(immediate=True) as conn:
            new_gen = self.retry.increment_generation(channel_id, thread_ts)
            logger.info(
                f"[THREAD STATE] Interrupting discussion for thread {(channel_id, thread_ts)}. New generation: {new_gen}"
            )
            orphaned_msgs = self._invalidate_thread_pauses(channel_id, thread_ts)
            snap_updates: dict[str, Any] = {}
            existing_snap = self.discussion.get_workflow_snapshot(channel_id, thread_ts)
            if not is_workflow_override(existing_snap):
                snap_updates["workflow_snapshot"] = None
            self.discussion._update_fields(
                channel_id,
                thread_ts,
                status="completed",
                remaining_agents=None,
                custom_flow=0,
                open_debate=0,
                stop_requested=0,
                rounds=0,
                is_pure_skill_task=0,
                consensus_reached=0,
                convergence_speakers="[]",
                skill_priority_tiers="[]",
                # Plan 293 invariant 4: interrupts (new prompt / forget) never leave resumable state.
                stop_snapshot=None,
                **snap_updates,
            )
            self.context._update_fields(
                channel_id,
                thread_ts,
                history_limit_config=None,
                file_context=None,
            )
            self.retry.clear_retry_queue(channel_id, thread_ts)
            self.retry.clear_already_retried(channel_id, thread_ts)
            self.retry.clear_503_errored_agents(channel_id, thread_ts)
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                (time.time(), channel_id, thread_ts),
            )
            logger.info(
                f"[THREAD STATE] Stop persisted for thread {(channel_id, thread_ts)}. New generation: {new_gen}"
            )
            return orphaned_msgs
        return []

    def interrupt_discussion(self, channel_id: str, thread_ts: str) -> None:
        self._touch(channel_id, thread_ts, sync_db=False)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        orphaned = self._interrupt_discussion_db(channel_id, thread_ts)
        # DA1-06 (DEEP-211): in-memory evidence eviction runs OUTSIDE the SQLite
        # stop/interrupt transaction to avoid holding DB locks during store mutation.
        self.evidence.clear_thread_evidence(channel_id, thread_ts)
        # DA1-13: best-effort orphan-message cancel on the event loop (if one is running here).
        self._schedule_orphan_cancel(channel_id, thread_ts, orphaned)

    async def interrupt_discussion_async(self, channel_id: str, thread_ts: str) -> None:
        """DAR-12: cancels asyncio task on the event loop, then runs DB mutations off-loop."""
        from core.database import run_db_write

        self._touch(channel_id, thread_ts, sync_db=False)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        orphaned = await run_db_write(lambda _conn: self._interrupt_discussion_db(channel_id, thread_ts))
        # DA1-06 (DEEP-211): clear evidence outside the SQLite transaction.
        self.evidence.clear_thread_evidence(channel_id, thread_ts)
        # DA1-13 (DEEP-221): schedule orphaned HITL message updates on THIS event loop.
        self._schedule_orphan_cancel(channel_id, thread_ts, orphaned or [])

    def _build_stop_snapshot(
        self,
        channel_id: str,
        thread_ts: str,
        interrupted_agents: list[str] | None,
        completed_scatter: set[str] | None,
    ) -> dict[str, Any] | None:
        """Plan 293: captures the resumable stop_snapshot from live thread state.

        Must be called BEFORE _invalidate_thread_pauses() (which abandons checkpoints) and
        before any field resets. Returns None when there is nothing worth resuming (no
        in-flight/checkpoint/remaining agents and at most one round), so repeated /stop calls
        preserve any previously stored snapshot instead of overwriting it with an empty one.
        """
        from services.turn_checkpoint_store import turn_checkpoint_store

        checkpoint_agents = turn_checkpoint_store.list_active_checkpoint_agents(channel_id, thread_ts)
        session_row = self.discussion._get_row(channel_id, thread_ts) or {}
        context_row = self.context._get_row(channel_id, thread_ts) or {}

        existing_remaining: list[str] = []
        raw_remaining = session_row.get("remaining_agents")
        if raw_remaining:
            parsed = _loads_json(raw_remaining)
            if isinstance(parsed, list):
                existing_remaining = [str(a) for a in parsed if a]
        completed = set(completed_scatter or [])
        resume_remaining = list(
            dict.fromkeys(
                a
                for a in (list(interrupted_agents or []) + list(checkpoint_agents) + existing_remaining)
                if a and a not in completed
            )
        )
        existing_rounds = int(session_row.get("rounds") or 0)
        if not resume_remaining and existing_rounds <= 1:
            return None

        raw_sequence = _loads_json(session_row.get("round_sequence"))
        raw_speakers = _loads_json(session_row.get("convergence_speakers"))
        raw_tiers = _loads_json(session_row.get("skill_priority_tiers"))
        return {
            "version": 1,
            "stopped_at": time.time(),
            # Interrupted in-flight speaker(s) first, then paused checkpoint agents, then
            # the remaining queue — deduplicated and ordered, completed scatter agents dropped.
            "remaining_agents": resume_remaining,
            "active_prompt": session_row.get("active_prompt") or session_row.get("initial_prompt"),
            "is_pure_skill_task": bool(session_row.get("is_pure_skill_task")),
            "rounds": existing_rounds,
            "round_sequence": [str(a) for a in raw_sequence] if isinstance(raw_sequence, list) else [],
            "custom_flow": bool(session_row.get("custom_flow")),
            "open_debate": bool(session_row.get("open_debate")),
            "consensus_reached": bool(session_row.get("consensus_reached")),
            "convergence_speakers": [str(a) for a in raw_speakers] if isinstance(raw_speakers, list) else [],
            "skill_priority_tiers": (
                [[str(a) for a in tier if a] for tier in raw_tiers if isinstance(tier, list) and any(tier)]
                if isinstance(raw_tiers, list)
                else []
            ),
            "workflow_snapshot": _loads_json(session_row.get("workflow_snapshot")),
            "file_context": _loads_json(context_row.get("file_context")),
            "history_limit_config": _loads_json(context_row.get("history_limit_config")),
        }

    def _request_stop_db(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        preserve_resumable_state: bool = True,
        interrupted_agents: list[str] | None = None,
        completed_scatter: set[str] | None = None,
    ) -> list[tuple[str, str]]:
        from core.database import get_db_transaction

        with get_db_transaction(immediate=True) as conn:
            new_gen = self.retry.increment_generation(channel_id, thread_ts)
            # Plan 293: capture the resumable snapshot BEFORE _invalidate_thread_pauses()
            # abandons checkpoints and before the field resets below wipe live state.
            stop_snapshot_updates: dict[str, Any] = {}
            if preserve_resumable_state:
                snapshot = self._build_stop_snapshot(channel_id, thread_ts, interrupted_agents, completed_scatter)
                if snapshot is not None:
                    stop_snapshot_updates["stop_snapshot"] = _safe_json(snapshot)
                # When snapshot is None (nothing resumable), omit stop_snapshot from the
                # updates so a repeated /stop preserves any previously stored snapshot.
            else:
                # Guardrail/interrupt isolation: blocked prompts never leave resumable state.
                stop_snapshot_updates["stop_snapshot"] = None
            orphaned_msgs = self._invalidate_thread_pauses(channel_id, thread_ts)
            snap_updates: dict[str, Any] = {}
            existing_snap = self.discussion.get_workflow_snapshot(channel_id, thread_ts)
            if not is_workflow_override(existing_snap):
                snap_updates["workflow_snapshot"] = None
            self.discussion._update_fields(
                channel_id,
                thread_ts,
                status="completed",
                stop_requested=1,
                remaining_agents=None,
                custom_flow=0,
                open_debate=0,
                rounds=0,
                is_pure_skill_task=0,
                consensus_reached=0,
                convergence_speakers="[]",
                skill_priority_tiers="[]",
                **snap_updates,
                **stop_snapshot_updates,
            )
            self.context._update_fields(
                channel_id,
                thread_ts,
                history_limit_config=None,
                file_context=None,
            )
            self.retry.clear_retry_queue(channel_id, thread_ts)
            self.retry.clear_already_retried(channel_id, thread_ts)
            self.retry.clear_503_errored_agents(channel_id, thread_ts)
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                (time.time(), channel_id, thread_ts),
            )
            logger.info(
                f"[THREAD STATE] Stop persisted for thread {(channel_id, thread_ts)}. New generation: {new_gen}"
            )
            return orphaned_msgs
        return []

    def _trigger_stop_notifications(self, channel_id: str, thread_ts: str) -> None:
        logger.info(f"[THREAD STATE] Stop requested for thread {(channel_id, thread_ts)}. Queues and limits cleared.")
        try:
            from agents import trigger_thread_notes_update, trigger_usage_update

            trigger_thread_notes_update(channel_id=channel_id, thread_ts=thread_ts, is_completed=True)
            trigger_usage_update(channel_id=channel_id, thread_ts=thread_ts, is_completed=True)
        except Exception as e:  # noqa: BLE001 - Error boundary ensures notification errors do not abort stop request
            logger.debug(f"[THREAD STATE] Could not finalize thread note or usage on stop: {e}")

    def request_stop(self, channel_id: str, thread_ts: str, *, preserve_resumable_state: bool = True) -> None:
        self._touch(channel_id, thread_ts, sync_db=False)
        # Plan 293: capture the interrupted in-flight speaker(s) and completed scatter agents
        # BEFORE cancel_active_task(), so they land first in the resumable stop_snapshot.
        interrupted_agents = self.discussion.pop_in_flight_agents(channel_id, thread_ts)
        completed_scatter = self.discussion.pop_completed_scatter_agents(channel_id, thread_ts)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        orphaned = self._request_stop_db(
            channel_id,
            thread_ts,
            preserve_resumable_state=preserve_resumable_state,
            interrupted_agents=interrupted_agents,
            completed_scatter=completed_scatter,
        )
        # DA1-06 (DEEP-211): clear evidence outside the SQLite transaction — but only for
        # non-resumable stops (guardrail blocks). A user /stop preserves RoundEvidenceStore.
        if not preserve_resumable_state:
            self.evidence.clear_thread_evidence(channel_id, thread_ts)
        # DA1-13: best-effort orphan-message cancel on the event loop (if one is running here).
        self._schedule_orphan_cancel(channel_id, thread_ts, orphaned)
        self._trigger_stop_notifications(channel_id, thread_ts)

    async def request_stop_async(self, channel_id: str, thread_ts: str, *, preserve_resumable_state: bool = True) -> None:
        """DAR-12: cancels asyncio task on the event loop, runs DB stop off-loop, then notifies."""
        from core.database import run_db_write

        self._touch(channel_id, thread_ts, sync_db=False)
        # Plan 293: pop in-flight/scatter state before cancelling the live task.
        interrupted_agents = self.discussion.pop_in_flight_agents(channel_id, thread_ts)
        completed_scatter = self.discussion.pop_completed_scatter_agents(channel_id, thread_ts)
        self.discussion.cancel_active_task(channel_id, thread_ts)
        orphaned = await run_db_write(
            lambda _conn: self._request_stop_db(
                channel_id,
                thread_ts,
                preserve_resumable_state=preserve_resumable_state,
                interrupted_agents=interrupted_agents,
                completed_scatter=completed_scatter,
            )
        )
        # DA1-06 (DEEP-211): clear evidence outside the SQLite transaction — user /stop
        # (preserve_resumable_state=True) keeps shared round evidence for /continue.
        if not preserve_resumable_state:
            self.evidence.clear_thread_evidence(channel_id, thread_ts)
        # DA1-13 (DEEP-221): schedule orphaned HITL message updates on THIS event loop.
        self._schedule_orphan_cancel(channel_id, thread_ts, orphaned or [])
        self._trigger_stop_notifications(channel_id, thread_ts)

    def restore_stop_snapshot(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        snapshot: dict[str, Any],
        resume_remaining: list[str],
        restored_prompt: str,
        restored_rounds: int,
    ) -> tuple[str, list[str]]:
        """Plan 293: atomically restores a persisted stop_snapshot into live thread state.

        Pops the interrupted speaker (``resume_remaining[0]``) as the next agent, prunes
        skill_priority_tiers to agents still queued, keeps a newer thread_override workflow
        snapshot when one exists, clears stop_snapshot, and restores file_context /
        history_limit_config into thread_context. Returns (first_agent, remaining_after).
        """
        if not resume_remaining:
            raise ValueError("restore_stop_snapshot requires a non-empty resume_remaining queue")
        from core.database import get_db_transaction

        with get_db_transaction(immediate=True) as conn:
            first_agent = str(resume_remaining[0])
            remaining_after = [str(a) for a in resume_remaining[1:]]

            tiers_raw = snapshot.get("skill_priority_tiers") or []
            pruned_tiers = [
                [str(a) for a in tier if a in remaining_after]
                for tier in tiers_raw
                if isinstance(tier, list)
            ]
            pruned_tiers = [tier for tier in pruned_tiers if tier]

            existing_snap = self.discussion.get_workflow_snapshot(channel_id, thread_ts)
            workflow_snapshot = (
                existing_snap if is_workflow_override(existing_snap) else snapshot.get("workflow_snapshot")
            )

            self.discussion._update_fields(
                channel_id,
                thread_ts,
                status="active",
                stop_requested=0,
                stop_snapshot=None,
                # DEEP-222 (T-2.1): persist "[]" (not NULL) when the final speaker is resumed so
                # ContextPrepStage never treats SQL NULL as uninitialized and falls back to
                # get_initial_agents() (which would re-run the whole panel).
                remaining_agents=json.dumps(remaining_after),
                rounds=max(0, int(restored_rounds)),
                round_sequence=json.dumps(snapshot.get("round_sequence") or []),
                custom_flow=1 if snapshot.get("custom_flow") else 0,
                open_debate=1 if snapshot.get("open_debate") else 0,
                is_pure_skill_task=1 if snapshot.get("is_pure_skill_task") else 0,
                consensus_reached=1 if snapshot.get("consensus_reached") else 0,
                convergence_speakers=json.dumps(snapshot.get("convergence_speakers") or []),
                skill_priority_tiers=json.dumps(pruned_tiers),
                active_prompt=restored_prompt if restored_prompt else None,
                workflow_snapshot=_safe_json(workflow_snapshot) if isinstance(workflow_snapshot, dict) else None,
            )
            context_updates: dict[str, Any] = {}
            file_context = snapshot.get("file_context")
            if file_context is not None:
                context_updates["file_context"] = _safe_json(file_context)
            history_limit_config = snapshot.get("history_limit_config")
            if history_limit_config is not None:
                context_updates["history_limit_config"] = json.dumps(history_limit_config)
            if context_updates:
                self.context._update_fields(channel_id, thread_ts, **context_updates)
            conn.execute(
                "UPDATE thread_sessions SET last_activity = ? WHERE channel_id = ? AND thread_ts = ?",
                (time.time(), channel_id, thread_ts),
            )
            logger.info(
                f"[THREAD STATE] Restored stop_snapshot for thread {(channel_id, thread_ts)}: "
                f"first_agent={first_agent}, remaining={remaining_after}, rounds={restored_rounds}"
            )
            return first_agent, remaining_after

    def register_cleanup_hook(self, hook: Any) -> None:
        """Registers a callback (channel_id: str, thread_ts: str) -> None for satellite state cleanup."""
        if hook not in self._cleanup_hooks:
            self._cleanup_hooks.append(hook)

    def register_reset_hook(self, hook: Any) -> None:
        """Registers a callback () -> None for global satellite state reset."""
        if hook not in self._reset_hooks:
            self._reset_hooks.append(hook)

    def clear_round_execution_state(self, channel_id: str, thread_ts: str, preserve_stop: bool = False) -> None:
        """
        Clears ephemeral execution queue and tasks when a round or discussion concludes, preserving persistent context.

        Verified thread evidence (RoundEvidenceStore) is intentionally PRESERVED here so that
        follow-up turns, later rounds, and the InternalRevisor keep access to ground truth gathered
        earlier in the thread. Evidence remains bounded by TTL (3600s), per-thread cap (32 items),
        and global LRU cap (256 entries), and is only wiped on interrupt_discussion(), request_stop(),
        cleanup_thread(), and reset_all().

        DA1-09 (DEEP-213): with ``preserve_stop=True`` the ``stop_requested`` flag survives the
        cleanup (used on loop-stop exit) while ``thread_generations``, ``thread_context``, and
        ``source="thread_override"`` workflow snapshots remain intact.

        Plan 293 invariant 3: with ``preserve_stop=True`` the resumable ``stop_snapshot`` also
        survives (loop exited after detecting /stop); a normal round completion
        (``preserve_stop=False``) clears it.
        """
        self._touch(channel_id, thread_ts)
        self._invalidate_thread_pauses(channel_id, thread_ts)
        snap_updates: dict[str, Any] = {}
        existing_snap = self.discussion.get_workflow_snapshot(channel_id, thread_ts)
        if not is_workflow_override(existing_snap):
            snap_updates["workflow_snapshot"] = None
        if not preserve_stop:
            snap_updates["stop_snapshot"] = None
        self.discussion._update_fields(
            channel_id,
            thread_ts,
            status="completed",
            remaining_agents=None,
            custom_flow=0,
            open_debate=0,
            stop_requested=0 if not preserve_stop else 1,
            rounds=0,
            is_pure_skill_task=0,
            consensus_reached=0,
            convergence_speakers="[]",
            skill_priority_tiers="[]",
            **snap_updates,
        )
        self.retry.clear_retry_queue(channel_id, thread_ts)
        self.retry.clear_already_retried(channel_id, thread_ts)
        self.retry.clear_503_errored_agents(channel_id, thread_ts)
        self.context._update_fields(channel_id, thread_ts, file_context=None)
        # Persistent context (language, max_words, min_words, scribe_max_words, scribe_min_words,
        # excluded_agents, included_agents, format_modifiers, round_sequences, initial_prompts)
        # remains intact for subsequent rounds, as does verified round evidence.

    def cleanup_thread(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        skip_task: asyncio.Task[Any] | None = None,
    ) -> None:
        self.discussion.clear_thread(channel_id, thread_ts, skip_task=skip_task)
        self.retry.clear_thread(channel_id, thread_ts)
        self.context.clear_thread(channel_id, thread_ts)
        self.evidence.clear_thread_evidence(channel_id, thread_ts)
        with self._activity_lock:
            self.thread_last_activity.pop((channel_id, thread_ts), None)
        for hook in list(self._cleanup_hooks):
            try:
                hook(channel_id, thread_ts)
            except Exception as e:  # noqa: BLE001 - Error boundary isolates third-party hook failure from thread cleanup
                logger.debug(f"[THREAD STATE] Error executing cleanup hook for {(channel_id, thread_ts)}: {e}")

    async def drain_thread_task(
        self,
        channel_id: str,
        thread_ts: str,
        caller_task: asyncio.Task[Any] | None = None,
    ) -> None:
        """DA1-15 (DEEP-219): pops the live discussion task and cancels+awaits it on the event loop."""
        key = (channel_id, thread_ts)
        task = self.discussion.active_thread_tasks.pop(key, None)
        if task is not None and task is not caller_task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception) as exc:  # noqa: BLE001
                logger.debug("[DRAIN] cancelled task ended (%s)", type(exc).__name__)

    def reset_all(self) -> None:
        self.discussion.reset()
        self.retry.reset()
        self.context.reset()
        self.evidence.reset_all()
        with self._activity_lock:
            self.thread_last_activity.clear()
        for hook in list(self._reset_hooks):
            try:
                hook()
            except Exception as e:  # noqa: BLE001 - Error boundary isolates individual hook failure from global reset
                logger.debug(f"[THREAD STATE] Error executing reset hook: {e}")

    def set_consensus_reached(self, channel_id: str, thread_ts: str, reached: bool = True) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_consensus_reached(channel_id, thread_ts, reached)

    def is_consensus_reached(self, channel_id: str, thread_ts: str) -> bool:
        return self.discussion.is_consensus_reached(channel_id, thread_ts)

    def record_convergence_speaker(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.record_convergence_speaker(channel_id, thread_ts, agent_key)

    def get_convergence_speakers(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.discussion.get_convergence_speakers(channel_id, thread_ts)

    def clear_convergence_speakers(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_convergence_speakers(channel_id, thread_ts)

    def get_skill_priority_tiers(self, channel_id: str, thread_ts: str) -> list[list[str]]:
        return self.discussion.get_skill_priority_tiers(channel_id, thread_ts)

    def set_skill_priority_tiers(self, channel_id: str, thread_ts: str, tiers: list[list[str]]) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_skill_priority_tiers(channel_id, thread_ts, tiers)

    def clear_skill_priority_tiers(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_skill_priority_tiers(channel_id, thread_ts)

    # --- Plan 293: in-flight tracking & resumable stop_snapshot delegation ---
    def mark_agent_in_flight(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self.discussion.mark_agent_in_flight(channel_id, thread_ts, agent_key)

    def clear_agent_in_flight(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self.discussion.clear_agent_in_flight(channel_id, thread_ts, agent_key)

    def pop_in_flight_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.discussion.pop_in_flight_agents(channel_id, thread_ts)

    def get_in_flight_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        return self.discussion.get_in_flight_agents(channel_id, thread_ts)

    def mark_scatter_agent_completed(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        self.discussion.mark_scatter_agent_completed(channel_id, thread_ts, agent_key)

    def pop_completed_scatter_agents(self, channel_id: str, thread_ts: str) -> set[str]:
        return self.discussion.pop_completed_scatter_agents(channel_id, thread_ts)

    def clear_completed_scatter_agents(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_completed_scatter_agents(channel_id, thread_ts)

    def get_stop_snapshot(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        return self.discussion.get_stop_snapshot(channel_id, thread_ts)

    def set_stop_snapshot(self, channel_id: str, thread_ts: str, snapshot: dict[str, Any] | None) -> None:
        self._touch(channel_id, thread_ts)
        self.discussion.set_stop_snapshot(channel_id, thread_ts, snapshot)

    def clear_stop_snapshot(self, channel_id: str, thread_ts: str) -> None:
        self.discussion.clear_stop_snapshot(channel_id, thread_ts)

    def get_round_evidence(self, channel_id: str, thread_ts: str) -> list[Any]:
        """Returns all shared evidence items recorded for this thread."""
        return self.evidence.get_round_evidence(channel_id, thread_ts)

    def get_shared_evidence_source_agents(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        file_name: str | None = None,
        tool_names: set[str] | list[str] | None = None,
        exclude_file_names: set[str] | None = None,
        agent_key: str | None = None,
    ) -> list[str]:
        """Returns deduplicated agent keys whose shared evidence matches file_name or tool_names."""
        return self.evidence.find_matching_evidence_agents(
            channel_id,
            thread_ts,
            file_name=file_name,
            tool_names=tool_names,
            exclude_file_names=exclude_file_names,
            agent_key=agent_key,
        )

    def format_round_evidence(
        self,
        channel_id: str,
        thread_ts: str,
        max_items: int = 5,
        max_chars: int | None = None,
        exclude_file_names: set[str] | None = None,
        agent_key: str | None = None,
    ) -> str | None:
        """Formats the latest verified round evidence into a structured string block."""
        return self.evidence.format_evidence_block(
            channel_id,
            thread_ts,
            max_items=max_items,
            max_chars=max_chars,
            exclude_file_names=exclude_file_names,
            agent_key=agent_key,
        )

    def add_round_evidence(
        self,
        channel_id: str,
        thread_ts: str,
        tool_name: str,
        arguments: Any,
        result: str,
        agent_key: str,
        scope_key: str | None = None,
        allowed_agents: Any = None,
    ) -> Any:
        """Adds verified tool execution result to the thread's round evidence store."""
        rounds = self.get_rounds(channel_id, thread_ts)
        return self.evidence.add_evidence(
            channel_id=channel_id,
            thread_ts=thread_ts,
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            agent_key=agent_key,
            round_index=rounds,
            scope_key=scope_key,
            allowed_agents=allowed_agents,
        )


    def cleanup_expired_threads(self, ttl_seconds: float | None = None) -> int:
        if ttl_seconds is None:
            ttl_seconds = self.ttl_seconds
        now = time.time()
        evicted_count = 0

        # Reap completed tasks from active_thread_tasks
        done_keys = [k for k, task in list(self.discussion.active_thread_tasks.items()) if task.done()]
        for k in done_keys:
            self.discussion.active_thread_tasks.pop(k, None)

        # Prune inactive threads exceeding TTL (only skip if task is currently running or the
        # discussion is active/paused/checkpointed/HITL-pending — DA1-09 DEEP-213 protection)
        with self._activity_lock:
            candidates = [key for key, last_time in list(self.thread_last_activity.items()) if (now - last_time) > ttl_seconds]
        for channel_id, thread_ts in candidates:
            if self.is_eviction_protected(channel_id, thread_ts):
                continue
            self.cleanup_thread(channel_id, thread_ts)
            evicted_count += 1

        # Purge from SQLite thread_sessions & thread_context for any inactive threads exceeding TTL
        # Only delete threads that do not have an active in-memory task running, are not paused,
        # and have no unexpired active checkpoints or pending HITL requests (DA1-09 DEEP-213)
        cutoff = now - ttl_seconds
        active_running_keys = {
            (c_id, t_ts)
            for (c_id, t_ts), task in list(self.discussion.active_thread_tasks.items())
            if task and not task.done()
        }
        try:
            with get_db_transaction(immediate=True) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    """
                    SELECT ts.channel_id, ts.thread_ts
                    FROM thread_sessions ts
                    WHERE ts.last_activity < ?
                      AND ts.status != 'paused'
                      -- DEEP-227 (T-3.1): exempt stopped threads with a resumable snapshot
                      -- from the 1h TTL purge (longer retention still prunes them).
                      AND ts.stop_snapshot IS NULL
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
                    (cutoff, now, now),
                )
                expired_rows = cursor.fetchall()
                to_delete = [
                    (row[0], row[1])
                    for row in expired_rows
                    if (row[0], row[1]) not in active_running_keys
                ]
                if to_delete:
                    cursor.executemany(
                        "DELETE FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                        to_delete,
                    )
                    cursor.executemany(
                        "DELETE FROM thread_context WHERE channel_id = ? AND thread_ts = ?",
                        to_delete,
                    )
                    cursor.executemany(
                        "DELETE FROM thread_retry_state WHERE channel_id = ? AND thread_ts = ?",
                        to_delete,
                    )
                    # thread_generations survives whenever an unexpired checkpoint exists so a
                    # resumed checkpoint still sees its original my_generation (DA1-09).
                    cursor.executemany(
                        """
                        DELETE FROM thread_generations WHERE channel_id = ? AND thread_ts = ?
                          AND NOT EXISTS (
                              SELECT 1 FROM turn_checkpoints tc
                              WHERE tc.channel_id = thread_generations.channel_id
                                AND tc.thread_ts = thread_generations.thread_ts
                                AND tc.status IN ('PENDING', 'ACTIVE', 'RESUMING') AND tc.expires_at > ?
                          )
                        """,
                        [(row[0], row[1], now) for row in to_delete],
                    )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[THREAD STATE] SQLite cleanup error: {e}")

        if evicted_count > 0:
            logger.info(f"[THREAD STATE] Pruned {evicted_count} inactive thread state(s) exceeding TTL ({ttl_seconds}s)")
        return evicted_count


# Default singleton instance
thread_state_manager = ThreadStateManager()

try:
    from core.registry import set_thread_state_provider
    from services.retention_service import register_thread_purge_hook

    set_thread_state_provider(lambda: thread_state_manager)
    register_thread_purge_hook("thread_state", thread_state_manager.cleanup_thread)
except (ImportError, AttributeError, TypeError) as _re:
    logger.debug(f"[THREAD STATE] Could not register core/retention hooks: {_re}")

__all__ = [
    "DiscussionStateStore",
    "ThreadContextStore",
    "ThreadStateManager",
    "TurnRetryStateStore",
    "thread_state_manager",
]

