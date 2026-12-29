import asyncio
from collections.abc import Callable
import json
import logging
import random
import sqlite3
import threading
import time
from typing import Any, TypeVar, overload

from core.database import get_connection, get_db_transaction
from orchestration.state.context_store import _safe_json

logger = logging.getLogger(__name__)
_T = TypeVar("_T")


def is_workflow_override(snapshot: dict[str, Any] | None) -> bool:
    """Returns True if the snapshot was explicitly set via /select_workflow (thread_override)."""
    return isinstance(snapshot, dict) and snapshot.get("source") == "thread_override"


class DiscussionStateStore:
    """Manages active discussion tasks, remaining agent queues, custom flow tags, and stop requests per Slack thread using pure SQLite state."""

    def __init__(self) -> None:
        self.active_thread_tasks: dict[tuple[str, str], asyncio.Task[Any]] = {}
        # Plan 293: thread-safe in-memory tracking of agents currently executing a turn
        # (in-flight) and scatter-branch agents that already completed, so a user-initiated
        # /stop can capture the interrupted speaker(s) first in the resumable stop_snapshot.
        self._in_flight_lock = threading.RLock()
        self._in_flight_agents: dict[tuple[str, str], list[str]] = {}
        self._completed_scatter_agents: dict[tuple[str, str], set[str]] = {}

    def _get_row(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        try:
            with get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT status, remaining_agents, custom_flow, stop_requested, rounds, round_sequence, initial_prompt, "
                    "active_prompt, is_pure_skill_task, workflow_snapshot, open_debate, consensus_reached, convergence_speakers, "
                    "skill_priority_tiers, stop_snapshot, created_at, last_activity, last_user_event_ts, initiator_user_id "
                    "FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                    (channel_id, thread_ts),
                )
                row = cursor.fetchone()
                return dict(row) if row else None
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[DISCUSSION STORE] Failed to read session from DB for ({channel_id}, {thread_ts}): {e}")
            return None

    @overload
    def _mutate_fields(
        self,
        channel_id: str,
        thread_ts: str,
        mutator: Callable[[dict[str, Any]], tuple[dict[str, Any], _T]],
    ) -> _T | None: ...

    @overload
    def _mutate_fields(
        self,
        channel_id: str,
        thread_ts: str,
        mutator: Callable[[dict[str, Any]], tuple[dict[str, Any], _T]],
        default_result: _T,
    ) -> _T: ...

    def _mutate_fields(
        self,
        channel_id: str,
        thread_ts: str,
        mutator: Callable[[dict[str, Any]], tuple[dict[str, Any], _T]],
        default_result: _T | None = None,
    ) -> _T | None:
        now = time.time()
        try:
            with get_db_transaction(immediate=True) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT status, remaining_agents, custom_flow, stop_requested, rounds, round_sequence, "
                    "initial_prompt, active_prompt, is_pure_skill_task, workflow_snapshot, open_debate, "
                    "consensus_reached, convergence_speakers, skill_priority_tiers, stop_snapshot, "
                    "created_at, last_user_event_ts, initiator_user_id "
                    "FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                    (channel_id, thread_ts),
                )
                row = cursor.fetchone()
                row_existed = row is not None
                data: dict[str, Any] = dict(row) if row else {
                    "status": "active",
                    "remaining_agents": None,
                    "custom_flow": 0,
                    "stop_requested": 0,
                    "rounds": 0,
                    "round_sequence": "[]",
                    "initial_prompt": None,
                    "active_prompt": None,
                    "is_pure_skill_task": 0,
                    "workflow_snapshot": None,
                    "open_debate": 0,
                    "consensus_reached": 0,
                    "convergence_speakers": "[]",
                    "skill_priority_tiers": "[]",
                    "stop_snapshot": None,
                    "created_at": now,
                    "last_user_event_ts": None,
                    "initiator_user_id": None,
                }
                data, result = mutator(data)

                # Check if session has any active data
                rem_agents_val = data["remaining_agents"]
                has_data = (
                    rem_agents_val is not None
                    or data.get("status") == "paused"
                    or data["custom_flow"] == 1
                    or data["stop_requested"] == 1
                    or data["rounds"] > 0
                    or data["round_sequence"] not in (None, "[]", "")
                    or data["initial_prompt"] is not None
                    or data["active_prompt"] is not None
                    or data["is_pure_skill_task"] == 1
                    or data["workflow_snapshot"] is not None
                    or data["open_debate"] == 1
                    or data["consensus_reached"] == 1
                    or data["convergence_speakers"] not in (None, "[]", "")
                    or data["skill_priority_tiers"] not in (None, "[]", "")
                    or data.get("stop_snapshot") is not None
                )

                if not has_data:
                    if row_existed:
                        # DA-207: tombstone instead of DELETE. The thread_context row
                        # (language lock, exclusions, file context) intentionally survives,
                        # and both pruners discover stale keys via thread_sessions — deleting
                        # the session row here would orphan thread_context forever.
                        # DA1-07 (DEEP-218): last_user_event_ts is deliberately NOT cleared
                        # here so the monotonic event watermark survives tombstoned rows.
                        conn.execute(
                            """
                            UPDATE thread_sessions
                            SET status = 'completed', remaining_agents = NULL, custom_flow = 0,
                                stop_requested = 0, rounds = 0, round_sequence = '[]',
                                initial_prompt = NULL, active_prompt = NULL, is_pure_skill_task = 0,
                                workflow_snapshot = NULL, open_debate = 0, consensus_reached = 0,
                                convergence_speakers = '[]', skill_priority_tiers = '[]',
                                stop_snapshot = NULL, last_activity = ?
                            WHERE channel_id = ? AND thread_ts = ?
                            """,
                            (now, channel_id, thread_ts),
                        )
                else:
                    rounds_count = data["rounds"]
                    # Plan 299 (T-2.5): a thread holding a resumable stop_snapshot stays
                    # 'completed' even when /rounds N (or remaining_agents) is updated after
                    # /stop — otherwise abandoned stopped threads flip back to 'active' and
                    # become permanently immune to multi-day retention pruning. Plan 305: the
                    # 1h TTL cleanup is RAM-only and never deletes SQLite rows, so the snapshot
                    # needs no TTL exemption; multi-day retention (retention_service.py)
                    # reclaims aged rows.
                    has_stop_snapshot = data.get("stop_snapshot") is not None
                    is_active = (not has_stop_snapshot) and (
                        (rounds_count > 0) or (rem_agents_val is not None and rem_agents_val != "[]")
                    )
                    status = "paused" if data.get("status") == "paused" else ("active" if is_active else "completed")
                    conn.execute(
                        """
                        INSERT INTO thread_sessions (
                            channel_id, thread_ts, status, remaining_agents, custom_flow,
                            stop_requested, rounds, round_sequence, initial_prompt,
                            active_prompt, is_pure_skill_task, workflow_snapshot, open_debate,
                            consensus_reached, convergence_speakers, skill_priority_tiers,
                            stop_snapshot, created_at, last_activity, last_user_event_ts, initiator_user_id
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(channel_id, thread_ts) DO UPDATE SET
                            status = excluded.status,
                            remaining_agents = excluded.remaining_agents,
                            custom_flow = excluded.custom_flow,
                            stop_requested = excluded.stop_requested,
                            rounds = excluded.rounds,
                            round_sequence = excluded.round_sequence,
                            initial_prompt = excluded.initial_prompt,
                            active_prompt = excluded.active_prompt,
                            is_pure_skill_task = excluded.is_pure_skill_task,
                            workflow_snapshot = excluded.workflow_snapshot,
                            open_debate = excluded.open_debate,
                            consensus_reached = excluded.consensus_reached,
                            convergence_speakers = excluded.convergence_speakers,
                            skill_priority_tiers = excluded.skill_priority_tiers,
                            stop_snapshot = excluded.stop_snapshot,
                            last_activity = excluded.last_activity,
                            last_user_event_ts = excluded.last_user_event_ts,
                            initiator_user_id = excluded.initiator_user_id;
                        """,
                        (
                            channel_id,
                            thread_ts,
                            status,
                            data["remaining_agents"],
                            data["custom_flow"],
                            data["stop_requested"],
                            data["rounds"],
                            data["round_sequence"],
                            data["initial_prompt"],
                            data["active_prompt"],
                            data["is_pure_skill_task"],
                            data["workflow_snapshot"],
                            data["open_debate"],
                            data["consensus_reached"],
                            data["convergence_speakers"],
                            data["skill_priority_tiers"],
                            data.get("stop_snapshot"),
                            data["created_at"],
                            now,
                            data.get("last_user_event_ts"),
                            data.get("initiator_user_id"),
                        ),
                    )
                return result
        except sqlite3.Error as e:
            logger.error(
                f"[DISCUSSION STORE] SQLite error updating session in DB for ({channel_id}, {thread_ts}): {e}",
                exc_info=True,
            )
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(
                f"[DISCUSSION STORE] Failed to update session in DB for ({channel_id}, {thread_ts}): {e}",
                exc_info=True,
            )
            return default_result

    def _update_fields(self, channel_id: str, thread_ts: str, **updates: Any) -> None:
        def _apply(data: dict[str, Any]) -> tuple[dict[str, Any], None]:
            for k, v in updates.items():
                if k in data:
                    data[k] = v
            return data, None

        self._mutate_fields(channel_id, thread_ts, _apply)

    def get_remaining_agents(
        self, channel_id: str, thread_ts: str, default: list[str] | None = None
    ) -> list[str]:
        """Returns the list of remaining agents scheduled for this thread."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("remaining_agents") is not None:
            try:
                return list(json.loads(row["remaining_agents"]))
            except (json.JSONDecodeError, TypeError):
                pass
        if default is not None:
            return list(default)
        return []

    def set_remaining_agents(
        self, channel_id: str, thread_ts: str, agents: list[str]
    ) -> None:
        """Sets the remaining agents scheduled for this thread."""
        agents_list = list(agents)
        updates: dict[str, Any] = {"remaining_agents": json.dumps(agents_list)}
        if agents_list:
            updates["status"] = "active"
        self._update_fields(channel_id, thread_ts, **updates)
        logger.info(
            f"[DISCUSSION STORE] Set remaining agents for {(channel_id, thread_ts)}: {agents_list}"
        )

    def pop_remaining_agent(
        self, channel_id: str, thread_ts: str, agent_key: str | None = None
    ) -> str | None:
        """Pops a specific agent or the next agent from remaining agents list atomically."""

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
            raw = data.get("remaining_agents")
            if raw is None:
                return data, None
            try:
                agents: list[str] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return data, None
            if not agents:
                return data, None
            if agent_key is None:
                popped = agents.pop(0)
                data["remaining_agents"] = json.dumps(agents)
                return data, popped
            if agent_key in agents:
                agents.remove(agent_key)
                data["remaining_agents"] = json.dumps(agents)
                return data, agent_key
            return data, None

        return self._mutate_fields(channel_id, thread_ts, _mutator, default_result=None)

    def remove_remaining_agent(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> bool:
        """Removes a specific agent from the remaining agents list atomically."""

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            raw = data.get("remaining_agents")
            if raw is None:
                return data, False
            try:
                agents: list[str] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return data, False
            if agent_key in agents:
                agents.remove(agent_key)
                data["remaining_agents"] = json.dumps(agents)
                return data, True
            return data, False

        return bool(self._mutate_fields(channel_id, thread_ts, _mutator, default_result=False))

    def pop_random_remaining_agent(
        self, channel_id: str, thread_ts: str
    ) -> str | None:
        """Pops a random agent from remaining agents list atomically."""

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
            raw = data.get("remaining_agents")
            if raw is None:
                return data, None
            try:
                agents: list[str] = json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return data, None
            if not agents:
                return data, None
            chosen = random.choice(agents)
            agents.remove(chosen)
            data["remaining_agents"] = json.dumps(agents)
            return data, chosen

        return self._mutate_fields(channel_id, thread_ts, _mutator, default_result=None)

    def has_remaining_agents_key(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if remaining_agents is explicitly set (even if empty) for this thread."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("remaining_agents") is not None)

    def clear_remaining_agents(self, channel_id: str, thread_ts: str) -> None:
        """Clears remaining agents for this thread."""
        self._update_fields(channel_id, thread_ts, remaining_agents=None)

    def get_active_task(
        self, channel_id: str, thread_ts: str
    ) -> asyncio.Task[Any] | None:
        """Gets active asyncio Task for this thread."""
        return self.active_thread_tasks.get((channel_id, thread_ts))

    def set_active_task(
        self, channel_id: str, thread_ts: str, task: asyncio.Task[Any]
    ) -> None:
        """Associates an active asyncio Task with this thread, cancelling any prior live task."""
        from core.task_utils import safe_cancel_task

        thread_key = (channel_id, thread_ts)
        prev = self.active_thread_tasks.get(thread_key)
        if prev is not None and prev is not task and not prev.done():
            safe_cancel_task(prev, skip_task=task)
        self.active_thread_tasks[thread_key] = task

    def pop_active_task(
        self, channel_id: str, thread_ts: str
    ) -> asyncio.Task[Any] | None:
        """Removes and returns active asyncio Task for this thread."""
        return self.active_thread_tasks.pop((channel_id, thread_ts), None)

    def clear_active_task(
        self,
        channel_id: str,
        thread_ts: str,
        task: asyncio.Task[Any] | None = None,
    ) -> None:
        """Clears active task for this thread, optionally only if it matches current task."""
        thread_key = (channel_id, thread_ts)
        if task is None or self.active_thread_tasks.get(thread_key) == task:
            self.active_thread_tasks.pop(thread_key, None)

    def cancel_active_task(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        skip_task: asyncio.Task[Any] | None = None,
    ) -> asyncio.Task[Any] | None:
        """Cancels and pops active task if running and not the current/skipped asyncio task."""
        from core.task_utils import safe_cancel_task

        thread_key = (channel_id, thread_ts)
        task = self.active_thread_tasks.pop(thread_key, None)
        if safe_cancel_task(task, skip_task=skip_task):
            logger.info(
                f"[DISCUSSION STORE] Cancelling active background task for thread {thread_key}"
            )
        return task

    def is_custom_flow(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if this thread is running an ad-hoc custom tagged agent flow."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("custom_flow"))

    def set_custom_flow(
        self, channel_id: str, thread_ts: str, is_custom: bool = True
    ) -> None:
        """Enables or disables custom flow flag for this thread."""
        self._update_fields(channel_id, thread_ts, custom_flow=1 if is_custom else 0)

    def clear_custom_flow(self, channel_id: str, thread_ts: str) -> None:
        """Clears custom flow flag for this thread."""
        self._update_fields(channel_id, thread_ts, custom_flow=0)

    def is_open_debate(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if this thread is running an open debate without fixed start/end chains."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("open_debate"))

    def set_open_debate(
        self, channel_id: str, thread_ts: str, is_open: bool = True
    ) -> None:
        """Enables or disables open debate mode for this thread."""
        self._update_fields(channel_id, thread_ts, open_debate=1 if is_open else 0)

    def clear_open_debate(self, channel_id: str, thread_ts: str) -> None:
        """Clears open debate flag for this thread."""
        self._update_fields(channel_id, thread_ts, open_debate=0)

    def is_stopped(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if stop has been requested for this thread."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("stop_requested"))

    def request_stop(self, channel_id: str, thread_ts: str) -> None:
        """Marks thread for stopping."""
        self._update_fields(channel_id, thread_ts, stop_requested=1)

    def clear_stop(self, channel_id: str, thread_ts: str) -> None:
        """Clears stop flag for this thread."""
        self._update_fields(channel_id, thread_ts, stop_requested=0)

    def get_rounds(self, channel_id: str, thread_ts: str) -> int:
        """Returns the number of remaining discussion rounds for this thread."""
        row = self._get_row(channel_id, thread_ts)
        return int(row["rounds"]) if row and row.get("rounds") is not None else 0

    def set_rounds(self, channel_id: str, thread_ts: str, rounds: int) -> None:
        """Sets the remaining discussion rounds for this thread."""
        r = max(0, int(rounds))
        self._update_fields(channel_id, thread_ts, rounds=r)
        logger.info(f"[DISCUSSION STORE] Set rounds for {(channel_id, thread_ts)}: {r}")

    def decrement_rounds(self, channel_id: str, thread_ts: str) -> int:
        """Decrements the remaining discussion rounds for this thread by 1 atomically."""

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], int]:
            curr = int(data["rounds"]) if data.get("rounds") is not None else 0
            new_val = max(0, curr - 1)
            data["rounds"] = new_val
            return data, new_val

        new_val = int(self._mutate_fields(channel_id, thread_ts, _mutator, default_result=0) or 0)
        logger.info(f"[DISCUSSION STORE] Decremented rounds for {(channel_id, thread_ts)}: {new_val}")
        return new_val

    def clear_rounds(self, channel_id: str, thread_ts: str) -> None:
        """Clears remaining discussion rounds for this thread."""
        self._update_fields(channel_id, thread_ts, rounds=0)

    def get_round_sequence(self, channel_id: str, thread_ts: str) -> list[str]:
        """Returns the established agent sequence for a round in this thread."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("round_sequence"):
            try:
                return list(json.loads(row["round_sequence"]))
            except (json.JSONDecodeError, TypeError):
                return []
        return []

    def set_round_sequence(self, channel_id: str, thread_ts: str, sequence: list[str]) -> None:
        """Saves the established agent sequence for a round in this thread."""
        seq_list = list(sequence)
        self._update_fields(channel_id, thread_ts, round_sequence=json.dumps(seq_list))
        logger.info(f"[DISCUSSION STORE] Set round sequence for {(channel_id, thread_ts)}: {seq_list}")

    def clear_round_sequence(self, channel_id: str, thread_ts: str) -> None:
        """Clears the established round sequence for this thread."""
        self._update_fields(channel_id, thread_ts, round_sequence="[]")

    def get_initial_prompt(self, channel_id: str, thread_ts: str) -> str | None:
        """Returns the initial user prompt that started this thread."""
        row = self._get_row(channel_id, thread_ts)
        return str(row["initial_prompt"]) if row and row.get("initial_prompt") else None

    def set_initial_prompt(self, channel_id: str, thread_ts: str, prompt: str) -> None:
        """Sets the initial user prompt that started this thread if not already set (atomic RMW)."""
        if not prompt:
            return

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            if not data.get("initial_prompt"):
                data["initial_prompt"] = prompt
                return data, True
            return data, False

        stored = self._mutate_fields(channel_id, thread_ts, _mutator, default_result=False)
        if stored:
            logger.info(f"[DISCUSSION STORE] Stored initial prompt for {(channel_id, thread_ts)} (length: {len(prompt)})")

    def clear_initial_prompt(self, channel_id: str, thread_ts: str) -> None:
        """Clears the stored initial user prompt for this thread."""
        self._update_fields(channel_id, thread_ts, initial_prompt=None)

    def get_active_prompt(self, channel_id: str, thread_ts: str) -> str | None:
        """Returns the active human user prompt for the current round in this thread."""
        row = self._get_row(channel_id, thread_ts)
        return str(row["active_prompt"]) if row and row.get("active_prompt") else None

    def set_active_prompt(self, channel_id: str, thread_ts: str, prompt: str) -> None:
        """Updates the active human user prompt for the current round in this thread."""
        if not prompt or not str(prompt).strip():
            return
        self._update_fields(channel_id, thread_ts, active_prompt=str(prompt).strip())
        logger.info(f"[DISCUSSION STORE] Set active prompt for {(channel_id, thread_ts)} (length: {len(str(prompt).strip())})")

    def clear_active_prompt(self, channel_id: str, thread_ts: str) -> None:
        """Clears the active human user prompt for this thread."""
        self._update_fields(channel_id, thread_ts, active_prompt=None)

    def get_is_pure_skill_task(self, channel_id: str, thread_ts: str) -> bool:
        """Returns whether the current round in this thread is a pure skill task."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("is_pure_skill_task"))

    def set_is_pure_skill_task(self, channel_id: str, thread_ts: str, is_pure: bool) -> None:
        """Persists whether the current round in this thread is a pure skill task."""
        self._update_fields(channel_id, thread_ts, is_pure_skill_task=1 if is_pure else 0)

    def clear_is_pure_skill_task(self, channel_id: str, thread_ts: str) -> None:
        """Resets the pure-skill task flag for this thread."""
        self._update_fields(channel_id, thread_ts, is_pure_skill_task=0)

    def set_paused(self, channel_id: str, thread_ts: str, paused: bool = True) -> None:
        """Persists explicit paused/resumed status for this thread."""
        self._update_fields(channel_id, thread_ts, status="paused" if paused else "completed")

    def is_paused(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if this thread is currently persisted in a paused state."""
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("status") == "paused")

    def is_active(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if there is an active running task, paused session, or pending remaining agents."""
        thread_key = (channel_id, thread_ts)
        task = self.active_thread_tasks.get(thread_key)
        if task and not task.done():
            return True
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("status") == "paused":
            return True
        if row and row.get("remaining_agents") is not None:
            try:
                return bool(json.loads(row["remaining_agents"]))
            except (json.JSONDecodeError, TypeError):
                pass
        return False

    def set_initiator_user_id(self, channel_id: str, thread_ts: str, user_id: str | None) -> None:
        """DA1-07 (DEEP-311): persists the thread initiator principal for HITL/CB resumptions."""
        self._update_fields(channel_id, thread_ts, initiator_user_id=user_id)

    def get_initiator_user_id(self, channel_id: str, thread_ts: str) -> str | None:
        row = self._get_row(channel_id, thread_ts)
        return str(row["initiator_user_id"]) if row and row.get("initiator_user_id") else None

    def get_last_user_event_ts(self, channel_id: str, thread_ts: str) -> float | None:
        """DA1-12 (DEEP-218): returns the monotonic last user event watermark for the thread."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("last_user_event_ts") is not None:
            try:
                return float(row["last_user_event_ts"])
            except (TypeError, ValueError):
                return None
        return None

    def record_user_event_ts_if_newer(
        self, channel_id: str, thread_ts: str, event_ts: float
    ) -> float | None:
        """Atomically records event_ts only when it is newer than the stored watermark."""

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], float | None]:
            current = data.get("last_user_event_ts")
            try:
                current_f = float(current) if current is not None else None
            except (TypeError, ValueError):
                current_f = None
            new_f = float(event_ts)
            if current_f is None or new_f > current_f:
                data["last_user_event_ts"] = new_f
                return data, new_f
            return data, current_f

        return self._mutate_fields(channel_id, thread_ts, _mutator, default_result=None)

    def set_consensus_reached(self, channel_id: str, thread_ts: str, reached: bool = True) -> None:
        self._update_fields(channel_id, thread_ts, consensus_reached=1 if reached else 0)

    def is_consensus_reached(self, channel_id: str, thread_ts: str) -> bool:
        row = self._get_row(channel_id, thread_ts)
        return bool(row and row.get("consensus_reached"))

    def get_workflow_snapshot(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        """Returns the cached workflow configuration snapshot for this thread, if captured."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("workflow_snapshot"):
            try:
                snapshot = json.loads(row["workflow_snapshot"])
            except (json.JSONDecodeError, TypeError):
                return None
            return snapshot if isinstance(snapshot, dict) else None
        return None

    def set_workflow_snapshot(self, channel_id: str, thread_ts: str, snapshot: dict[str, Any]) -> None:
        """Captures a frozen workflow configuration snapshot for this thread."""
        snap_dict = dict(snapshot)
        self._update_fields(channel_id, thread_ts, workflow_snapshot=json.dumps(snap_dict))
        logger.info(
            f"[DISCUSSION STORE] Captured workflow snapshot for {(channel_id, thread_ts)}: {snap_dict.get('workflow_id')} ({snap_dict.get('mode')})"
        )

    def clear_workflow_snapshot(self, channel_id: str, thread_ts: str) -> None:
        """Clears the workflow configuration snapshot for this thread."""
        self._update_fields(channel_id, thread_ts, workflow_snapshot=None)

    def record_convergence_speaker(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        """Records a unique agent key in the convergence speaker streak atomically and persists to SQLite."""
        if not agent_key:
            return

        def _mutator(data: dict[str, Any]) -> tuple[dict[str, Any], None]:
            try:
                speakers = list(json.loads(data["convergence_speakers"])) if data.get("convergence_speakers") else []
            except (json.JSONDecodeError, TypeError):
                speakers = []
            if agent_key not in speakers:
                speakers.append(agent_key)
                data["convergence_speakers"] = json.dumps(speakers)
            return data, None

        self._mutate_fields(channel_id, thread_ts, _mutator)

    def get_convergence_speakers(self, channel_id: str, thread_ts: str) -> list[str]:
        """Returns the list of speakers in the current convergence streak from SQLite."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("convergence_speakers"):
            try:
                return list(json.loads(row["convergence_speakers"]))
            except (json.JSONDecodeError, TypeError):
                return []
        return []

    def clear_convergence_speakers(self, channel_id: str, thread_ts: str) -> None:
        """Clears the convergence speaker streak for this thread in memory and SQLite."""
        self._update_fields(channel_id, thread_ts, convergence_speakers="[]")

    def get_skill_priority_tiers(self, channel_id: str, thread_ts: str) -> list[list[str]]:
        """Returns the persisted skill-authorized priority tiers, keeping only non-empty lists of non-empty strings."""
        row = self._get_row(channel_id, thread_ts)
        raw = row.get("skill_priority_tiers") if row else None
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            return []
        if not isinstance(parsed, list):
            return []
        tiers: list[list[str]] = []
        for tier in parsed:
            if not isinstance(tier, list):
                continue
            cleaned = [str(a) for a in tier if a]
            if cleaned:
                tiers.append(cleaned)
        return tiers

    def set_skill_priority_tiers(self, channel_id: str, thread_ts: str, tiers: list[list[str]]) -> None:
        """Normalizes and persists skill-authorized priority tiers (dedup within tier, drop empty tiers)."""
        normalized: list[list[str]] = []
        for tier in tiers or []:
            cleaned = list(dict.fromkeys(str(a) for a in tier if a))
            if cleaned:
                normalized.append(cleaned)
        self._update_fields(channel_id, thread_ts, skill_priority_tiers=json.dumps(normalized))
        logger.info(
            f"[DISCUSSION STORE] Set skill priority tiers for {(channel_id, thread_ts)}: {normalized}"
        )

    def clear_skill_priority_tiers(self, channel_id: str, thread_ts: str) -> None:
        """Clears the skill-authorized priority tiers for this thread."""
        self._update_fields(channel_id, thread_ts, skill_priority_tiers="[]")

    # --- Plan 293: thread-safe in-flight / completed-scatter tracking (in-memory) ---
    def mark_agent_in_flight(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        """Marks an agent as currently executing a turn for this thread (deduplicated, ordered)."""
        if not agent_key:
            return
        with self._in_flight_lock:
            in_flight = self._in_flight_agents.setdefault((channel_id, thread_ts), [])
            if agent_key not in in_flight:
                in_flight.append(agent_key)

    def clear_agent_in_flight(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        """Removes an agent from the in-flight set (defensive cleanup when its turn ends)."""
        if not agent_key:
            return
        with self._in_flight_lock:
            in_flight = self._in_flight_agents.get((channel_id, thread_ts))
            if in_flight is not None:
                if agent_key in in_flight:
                    in_flight.remove(agent_key)
                if not in_flight:
                    self._in_flight_agents.pop((channel_id, thread_ts), None)

    def pop_in_flight_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        """Atomically drains and returns the ordered in-flight agent keys for this thread."""
        with self._in_flight_lock:
            return self._in_flight_agents.pop((channel_id, thread_ts), [])

    def get_in_flight_agents(self, channel_id: str, thread_ts: str) -> list[str]:
        """Read-only snapshot of the currently in-flight agent keys (never pops)."""
        with self._in_flight_lock:
            return list(self._in_flight_agents.get((channel_id, thread_ts), []))

    def mark_scatter_agent_completed(self, channel_id: str, thread_ts: str, agent_key: str) -> None:
        """Records a completed isolated-branch (scatter) agent so /stop never re-queues it."""
        if not agent_key:
            return
        with self._in_flight_lock:
            self._completed_scatter_agents.setdefault((channel_id, thread_ts), set()).add(agent_key)

    def pop_completed_scatter_agents(self, channel_id: str, thread_ts: str) -> set[str]:
        """Atomically drains and returns the completed scatter agent keys for this thread."""
        with self._in_flight_lock:
            return self._completed_scatter_agents.pop((channel_id, thread_ts), set())

    def clear_completed_scatter_agents(self, channel_id: str, thread_ts: str) -> None:
        """Clears the completed scatter agent set for this thread (e.g. when a scatter wave commits)."""
        with self._in_flight_lock:
            self._completed_scatter_agents.pop((channel_id, thread_ts), None)

    # --- Plan 293: resumable /stop snapshot (SQLite stop_snapshot column) ---
    def get_stop_snapshot(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        """Returns the persisted stop_snapshot dict, restoring file_context.authorized_agents to a set."""
        row = self._get_row(channel_id, thread_ts)
        if row and row.get("stop_snapshot"):
            try:
                data = json.loads(row["stop_snapshot"])
            except (json.JSONDecodeError, TypeError):
                return None
            if isinstance(data, dict):
                file_context = data.get("file_context")
                if isinstance(file_context, dict) and isinstance(file_context.get("authorized_agents"), list):
                    file_context["authorized_agents"] = set(file_context["authorized_agents"])
                return data
        return None

    def set_stop_snapshot(self, channel_id: str, thread_ts: str, snapshot: dict[str, Any] | None) -> None:
        """Persists (or clears, when None) the resumable stop_snapshot JSON for this thread."""
        serialized = _safe_json(snapshot) if snapshot is not None else None
        self._update_fields(channel_id, thread_ts, stop_snapshot=serialized)
        logger.info(
            f"[DISCUSSION STORE] {'Set' if serialized is not None else 'Cleared'} stop_snapshot for {(channel_id, thread_ts)}"
        )

    def clear_stop_snapshot(self, channel_id: str, thread_ts: str) -> None:
        """Clears the resumable stop_snapshot for this thread."""
        self.set_stop_snapshot(channel_id, thread_ts, None)

    def clear_thread(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        skip_task: asyncio.Task[Any] | None = None,
    ) -> None:
        """Purges discussion state for this thread in a single atomic operation."""
        self.cancel_active_task(channel_id, thread_ts, skip_task=skip_task)
        with self._in_flight_lock:
            self._in_flight_agents.pop((channel_id, thread_ts), None)
            self._completed_scatter_agents.pop((channel_id, thread_ts), None)
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    "DELETE FROM thread_sessions WHERE channel_id = ? AND thread_ts = ?",
                    (channel_id, thread_ts),
                )
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[DISCUSSION STORE] Failed to delete session from DB: {e}")

    def reset(self) -> None:
        """Resets all discussion states across all threads."""
        self.active_thread_tasks.clear()
        with self._in_flight_lock:
            self._in_flight_agents.clear()
            self._completed_scatter_agents.clear()
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute("DELETE FROM thread_sessions")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[DISCUSSION STORE] Failed to reset thread_sessions table: {e}")
