import json
import logging
import sqlite3
import time

from core.database import get_connection, get_db_transaction

logger = logging.getLogger(__name__)


def _parse_json_list(raw: str | None) -> list[str]:
    """Parses a JSON string column into a list, treating NULL/corrupt values as empty."""
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        logger.warning("[RETRY STORE] Corrupt JSON list in thread_retry_state; treating as empty.")
        return []
    return list(value) if isinstance(value, list) else []


class TurnRetryStateStore:
    """Manages rate-limit retry queues, 503 high-demand error tracking, and turn generations per Slack thread.

    All state is persisted in SQLite (thread_retry_state / thread_generations tables) so that
    retry queues, 503 tracking, and generation counters survive process restarts. Read-modify-write
    operations run inside an IMMEDIATE transaction so concurrent turns cannot lose updates.
    """

    def _load_state(self, conn: sqlite3.Connection, channel_id: str, thread_ts: str) -> dict[str, list[str]]:
        row = conn.execute(
            """
            SELECT retry_queue_json, already_retried_json, errored_503_json
            FROM thread_retry_state
            WHERE channel_id = ? AND thread_ts = ?;
            """,
            (channel_id, thread_ts),
        ).fetchone()
        if row is None:
            return {"queue": [], "already": [], "errored": []}
        return {
            "queue": _parse_json_list(row[0]),
            "already": _parse_json_list(row[1]),
            "errored": _parse_json_list(row[2]),
        }

    def _save_state(
        self,
        conn: sqlite3.Connection,
        channel_id: str,
        thread_ts: str,
        queue: list[str],
        already: list[str],
        errored: list[str],
    ) -> None:
        conn.execute(
            """
            INSERT INTO thread_retry_state
                (channel_id, thread_ts, retry_queue_json, already_retried_json, errored_503_json, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(channel_id, thread_ts) DO UPDATE SET
                retry_queue_json = excluded.retry_queue_json,
                already_retried_json = excluded.already_retried_json,
                errored_503_json = excluded.errored_503_json,
                updated_at = excluded.updated_at;
            """,
            (
                channel_id,
                thread_ts,
                json.dumps(queue),
                json.dumps(sorted(already)),
                json.dumps(sorted(errored)),
                time.time(),
            ),
        )

    def get_retry_queue(self, channel_id: str, thread_ts: str) -> list[str]:
        """Returns the pending rate-limit retry queue for this thread."""
        with get_connection() as conn:
            return self._load_state(conn, channel_id, thread_ts)["queue"]

    def add_to_retry_queue(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> None:
        """Appends an agent to the rate-limit retry queue for this thread."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if agent_key not in state["queue"]:
                state["queue"].append(agent_key)
                self._save_state(
                    conn, channel_id, thread_ts, state["queue"], state["already"], state["errored"]
                )
                logger.info(
                    f"[RETRY STORE] Added {agent_key} to retry queue for {(channel_id, thread_ts)}. "
                    f"Current queue: {state['queue']}"
                )

    def pop_retry_agent(
        self, channel_id: str, thread_ts: str, agent_key: str | None = None
    ) -> str | None:
        """Pops a specific agent or the next agent from the retry queue."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            queue = state["queue"]
            if not queue:
                return None
            if agent_key is None:
                popped = queue.pop(0)
            elif agent_key in queue:
                queue.remove(agent_key)
                popped = agent_key
            else:
                return None
            self._save_state(
                conn, channel_id, thread_ts, queue, state["already"], state["errored"]
            )
            return popped

    def has_pending_retries(self, channel_id: str, thread_ts: str) -> bool:
        """Checks if there are any agents queued for rate-limit retry."""
        return bool(self.get_retry_queue(channel_id, thread_ts))

    def clear_retry_queue(self, channel_id: str, thread_ts: str) -> None:
        """Clears the retry queue for this thread."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if state["queue"]:
                self._save_state(
                    conn, channel_id, thread_ts, [], state["already"], state["errored"]
                )

    def get_already_retried(self, channel_id: str, thread_ts: str) -> set[str]:
        """Returns the set of agents that have already been retried once in this thread."""
        with get_connection() as conn:
            return set(self._load_state(conn, channel_id, thread_ts)["already"])

    def is_already_retried(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> bool:
        """Checks if an agent has already undergone a rate-limit retry."""
        return agent_key in self.get_already_retried(channel_id, thread_ts)

    def mark_already_retried(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> None:
        """Marks an agent as already retried to prevent infinite retry loops."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if agent_key not in state["already"]:
                state["already"].append(agent_key)
                self._save_state(
                    conn, channel_id, thread_ts, state["queue"], state["already"], state["errored"]
                )

    def clear_already_retried(self, channel_id: str, thread_ts: str) -> None:
        """Clears the already retried set for this thread."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if state["already"]:
                self._save_state(
                    conn, channel_id, thread_ts, state["queue"], [], state["errored"]
                )

    def get_503_errored_agents(
        self, channel_id: str, thread_ts: str
    ) -> set[str]:
        """Returns set of agent keys that encountered 503/high-demand error in this thread."""
        with get_connection() as conn:
            return set(self._load_state(conn, channel_id, thread_ts)["errored"])

    def has_agent_503_errored(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> bool:
        """Checks if a specific agent has already errored with 503/high-demand in this thread."""
        return agent_key in self.get_503_errored_agents(channel_id, thread_ts)

    def mark_agent_503_errored(
        self, channel_id: str, thread_ts: str, agent_key: str
    ) -> None:
        """Marks that an agent has errored with 503/high-demand in this thread."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if agent_key not in state["errored"]:
                state["errored"].append(agent_key)
                self._save_state(
                    conn, channel_id, thread_ts, state["queue"], state["already"], state["errored"]
                )
                logger.info(
                    f"[RETRY STORE] Marked agent '{agent_key}' as 503-errored for thread "
                    f"{(channel_id, thread_ts)}. All 503 errored agents in thread: {state['errored']}"
                )

    def clear_503_errored_agents(self, channel_id: str, thread_ts: str) -> None:
        """Clears 503 errored agents tracking for this thread."""
        with get_db_transaction(immediate=True) as conn:
            state = self._load_state(conn, channel_id, thread_ts)
            if state["errored"]:
                self._save_state(
                    conn, channel_id, thread_ts, state["queue"], state["already"], []
                )

    def get_generation(self, channel_id: str, thread_ts: str) -> int:
        """Gets current generation counter for this thread."""
        with get_connection() as conn:
            row = conn.execute(
                "SELECT generation FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;",
                (channel_id, thread_ts),
            ).fetchone()
            return int(row[0]) if row else 0

    def increment_generation(self, channel_id: str, thread_ts: str) -> int:
        """Atomically increments and returns the generation counter for this thread."""
        now = time.time()
        with get_db_transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT generation FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;",
                (channel_id, thread_ts),
            ).fetchone()
            new_gen = (int(row[0]) if row else 0) + 1
            conn.execute(
                """
                INSERT INTO thread_generations (channel_id, thread_ts, generation, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(channel_id, thread_ts) DO UPDATE SET
                    generation = excluded.generation,
                    updated_at = excluded.updated_at;
                """,
                (channel_id, thread_ts, new_gen, now),
            )
            return new_gen

    def clear_generation(self, channel_id: str, thread_ts: str) -> None:
        """Clears generation counter for this thread."""
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "DELETE FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;",
                (channel_id, thread_ts),
            )

    def clear_thread(self, channel_id: str, thread_ts: str) -> None:
        """Purges retry and generation state for this thread."""
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                "DELETE FROM thread_retry_state WHERE channel_id = ? AND thread_ts = ?;",
                (channel_id, thread_ts),
            )
            conn.execute(
                "DELETE FROM thread_generations WHERE channel_id = ? AND thread_ts = ?;",
                (channel_id, thread_ts),
            )

    def reset(self) -> None:
        """Resets all retry states and generations across all threads."""
        with get_db_transaction(immediate=True) as conn:
            conn.execute("DELETE FROM thread_retry_state;")
            conn.execute("DELETE FROM thread_generations;")
