from datetime import datetime, timedelta, tzinfo
import logging
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Literal

from core.config import get_report_timezone
from core.database import DatabaseManager, get_connection, get_db_transaction
from core.domain import PeriodSpendSummary, SpendMetrics
from core.paths import DB_PATH
from services.pricing_service import get_model_pricing

logger = logging.getLogger(__name__)

UsagePeriod = Literal["day", "week", "month"]
LedgerScope = Literal["production", "testing"]

_LEDGER_TABLES: dict[LedgerScope, str] = {
    "production": "spend_ledger",
    "testing": "test_spend_ledger",
}


def sync_spend_ledger_to_test_ledger(
    source_db_path: Path | str,
    target_db_path: Path | str | None = None,
    *,
    source: str = "e2e",
    run_id: str | None = None,
    min_id: int = 0,
) -> int:
    """
    Copies recorded live-LLM spend_ledger rows (with id > min_id) from an isolated
    temporary test DB into the canonical DB's test_spend_ledger table without mutating
    global db_manager state.
    """
    src = Path(source_db_path).resolve()
    target = Path(target_db_path if target_db_path is not None else DB_PATH).resolve()
    if not src.exists() or src == target:
        return 0

    rows: list[tuple[Any, ...]] = []
    src_conn = sqlite3.connect(str(src), timeout=5.0)
    try:
        src_conn.row_factory = sqlite3.Row
        table_exists = src_conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'spend_ledger';"
        ).fetchone()
        if not table_exists:
            return 0
        fetched = src_conn.execute(
            """
            SELECT channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp
            FROM spend_ledger
            WHERE id > ? AND (prompt_tokens > 0 OR completion_tokens > 0 OR cost_usd > 0.0)
            ORDER BY id ASC;
            """,
            (int(min_id),),
        ).fetchall()
        src_label = (source or "e2e").strip() or "e2e"
        for r in fetched:
            rows.append(
                (
                    src_label,
                    run_id,
                    str(r["channel_id"]),
                    str(r["thread_ts"]),
                    str(r["model_name"]),
                    int(r["prompt_tokens"]),
                    int(r["completion_tokens"]),
                    float(r["cost_usd"]),
                    float(r["timestamp"]),
                )
            )
    finally:
        src_conn.close()

    if not rows:
        return 0

    target_mgr = DatabaseManager(db_path=target)
    try:
        with target_mgr.transaction(immediate=True) as target_conn:
            target_conn.executemany(
                """
                INSERT INTO test_spend_ledger (
                    source, run_id, channel_id, thread_ts, model_name,
                    prompt_tokens, completion_tokens, cost_usd, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                rows,
            )
    finally:
        target_mgr.close_all_connections()

    return len(rows)


def get_period_bounds(
    period: UsagePeriod,
    now: datetime | None = None,
    tz: tzinfo | None = None,
) -> tuple[datetime, datetime]:
    """Returns (start_dt, end_dt) for the current calendar day, ISO week (Mon-now), or month in IZVOR_TIMEZONE."""
    target_tz = tz if tz is not None else get_report_timezone()
    if now is not None:
        now_dt = now.astimezone(target_tz) if now.tzinfo is not None else now.replace(tzinfo=target_tz)
    else:
        now_dt = datetime.now(target_tz)

    if period == "day":
        start_date = now_dt.date()
    elif period == "week":
        start_date = now_dt.date() - timedelta(days=now_dt.weekday())
    elif period == "month":
        start_date = now_dt.date().replace(day=1)
    else:
        raise ValueError(f"Unsupported usage period: {period!r}")

    start_dt = datetime(start_date.year, start_date.month, start_date.day, 0, 0, 0, tzinfo=target_tz)
    return start_dt, now_dt


def _parse_session_id(session_id: str) -> tuple[str, str]:
    if ":" in session_id:
        c, t = session_id.split(":", 1)
        return c, t
    return session_id, ""


class SpendGovernance:
    """
    Service for real-time token accounting, monetary cost calculation,
    daily spend tracking, and circuit-breaker budget enforcement.
    Persists all token usage and costs to SQLite spend_ledger.
    """

    def __init__(self, default_threshold_usd: float = 1.0, default_daily_budget_usd: float = 10.0):
        self.default_threshold_usd = default_threshold_usd
        self.default_daily_budget_usd = default_daily_budget_usd
        self._lock = threading.RLock()
        self._active_reservations: dict[str, dict[str, float]] = {}
        self._daily_reset_offset_ts: float | None = None
        # DA-301 / DAR-09: in-memory fail-closed fallback accounting. Per-session totals are
        # cleared when a session finishes, while timestamped daily entries survive clear_session()
        # and respect the same UTC-midnight / _daily_reset_offset_ts cutoff as get_daily_spend().
        self._fallback_cost_usd: dict[str, float] = {}
        self._daily_fallback_entries: list[tuple[float, float]] = []

    def seed_active_reservations_for_tests(self, session_id: str, reservations: dict[str, float]) -> None:
        """Test-only seeding of active budget reservations (DI instead of mutating _active_reservations)."""
        with self._lock:
            self._active_reservations[session_id] = dict(reservations)

    def reset_fallback_counters_for_tests(self) -> None:
        """Test-only reset of the in-memory fallback counters (DI instead of mutating privates)."""
        with self._lock:
            self._fallback_cost_usd.clear()
            self._daily_fallback_entries.clear()

    def estimate_cost_usd(self, model_name: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = get_model_pricing(model_name)
        p_rate = float(
            pricing.input_price_per_1m
            if hasattr(pricing, "input_price_per_1m")
            else pricing.get("input_price_per_1m", 0.0)
        )
        c_rate = float(
            pricing.output_price_per_1m
            if hasattr(pricing, "output_price_per_1m")
            else pricing.get("output_price_per_1m", 0.0)
        )
        return (prompt_tokens * p_rate + completion_tokens * c_rate) / 1_000_000.0

    def _emit_persistence_failure_audit(self, session_id: str, model_name: str, error: Exception) -> None:
        """Escalates a spend-ledger persistence failure: warning log + audit event (never raises)."""
        logger.warning(
            f"[SPEND GOVERNANCE] spend_ledger write failed for session {session_id} "
            f"(model={model_name}); counting in in-memory fallback: {error}"
        )
        try:
            from services.audit_logger import log_audit_event

            log_audit_event(
                event_type="SPEND_LEDGER_WRITE_FAILED",
                actor={"type": "system", "id": "spend_governance"},
                action="persist_usage",
                target=session_id,
                details={"model": model_name, "error": str(error)[:200]},
                severity="WARNING",
                status="DEGRADED",
            )
        except Exception as audit_err:  # noqa: BLE001
            logger.debug(f"[SPEND GOVERNANCE] Failed emitting persistence-failure audit: {audit_err}")

    def record_fallback_usage(self, session_id: str, cost_usd: float = 0.0) -> None:
        """Counts usage in both per-session and timestamped daily in-memory fallbacks."""
        now_ts = time.time()
        with self._lock:
            if cost_usd:
                self._fallback_cost_usd[session_id] = self._fallback_cost_usd.get(session_id, 0.0) + cost_usd
                self._daily_fallback_entries.append((now_ts, float(cost_usd)))

    def get_fallback_cost_usd(self, session_id: str | None = None) -> float:
        """Returns in-memory per-session fallback cost (or total across active fallback sessions)."""
        with self._lock:
            if session_id is not None:
                return self._fallback_cost_usd.get(session_id, 0.0)
            return sum(self._fallback_cost_usd.values())

    def get_daily_fallback_cost_usd(self) -> float:
        """DAR-09: returns in-memory fallback cost for today, surviving clear_session() and
        honoring IZVOR_TIMEZONE midnight + _daily_reset_offset_ts."""
        today_start = get_period_bounds("day")[0].timestamp()
        with self._lock:
            cutoff = max(today_start, self._daily_reset_offset_ts or 0.0)
            self._daily_fallback_entries = [
                (ts, cost) for ts, cost in self._daily_fallback_entries if ts >= cutoff
            ]
            return sum(cost for _, cost in self._daily_fallback_entries)

    def record_attempted_call(self, session_id: str, model_name: str) -> None:
        """
        DA-301: records a zero-usage attempted-call marker row for cancelled/failed LLM calls
        so billed-but-unmeasured calls are at least visible in spend_ledger. On DB failure the
        attempt is escalated via warning log + SPEND_LEDGER_WRITE_FAILED audit.
        """
        model_name = (model_name or "unknown").strip().lower() or "unknown"
        channel_id, thread_ts = _parse_session_id(session_id)
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO spend_ledger (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp)
                    VALUES (?, ?, ?, 0, 0, 0.0, ?);
                    """,
                    (channel_id, thread_ts, model_name, time.time()),
                )
        except Exception as e:  # noqa: BLE001
            self._emit_persistence_failure_audit(session_id, model_name, e)

    def record_usage(
        self,
        session_id: str,
        model_name: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        *,
        raise_on_error: bool = False,
    ) -> None:
        """Records token usage for a model within a session and writes directly to SQLite spend_ledger."""
        model_name = (model_name or "unknown").strip().lower() or "unknown"
        delta_cost = self.estimate_cost_usd(model_name, prompt_tokens, completion_tokens)

        # Persist to SQLite spend_ledger
        channel_id, thread_ts = _parse_session_id(session_id)
        now_ts = time.time()
        try:
            with get_db_transaction(immediate=True) as conn:
                conn.execute(
                    """
                    INSERT INTO spend_ledger (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, delta_cost, now_ts),
                )
        except Exception as e:  # noqa: BLE001
            if raise_on_error:
                raise
            # DA-301: fail-open write became loud + fail-closed via in-memory fallback counter
            self._emit_persistence_failure_audit(session_id, model_name, e)
            self.record_fallback_usage(session_id, cost_usd=delta_cost)

    def get_daily_spend(self) -> float:
        """Returns the current accumulated spend for today in USD from SQLite spend_ledger."""
        today_start = get_period_bounds("day")[0].timestamp()
        cutoff = max(today_start, getattr(self, "_daily_reset_offset_ts", 0.0) or 0.0)

        try:
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(cost_usd), 0.0) AS daily_cost FROM spend_ledger WHERE timestamp >= ?;",
                    (cutoff,),
                ).fetchone()
                if row:
                    return round(float(row["daily_cost"]), 6)
        except sqlite3.Error as e:
            logger.error(f"[SPEND GOVERNANCE] Failed querying daily spend from SQLite: {e}")
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"[SPEND GOVERNANCE] Unexpected error querying daily spend from SQLite: {e}")

        return 0.0

    def reset_daily_spend(self) -> None:
        """Manually resets the daily spend ledger."""
        with self._lock:
            self._daily_reset_offset_ts = time.time()
            self._daily_fallback_entries.clear()

    def get_daily_test_spend(self) -> float:
        """Returns today's accumulated testing spend (E2E & AI Evals) in USD from test_spend_ledger."""
        today_start = get_period_bounds("day")[0].timestamp()
        try:
            with get_connection() as conn:
                row = conn.execute(
                    "SELECT COALESCE(SUM(cost_usd), 0.0) AS daily_test_cost FROM test_spend_ledger WHERE timestamp >= ?;",
                    (today_start,),
                ).fetchone()
                if row:
                    return round(float(row["daily_test_cost"]), 6)
        except sqlite3.Error as e:
            logger.error(f"[SPEND GOVERNANCE] Failed querying daily test spend from SQLite: {e}")
            raise
        return 0.0

    def get_usage_summary(
        self,
        period: UsagePeriod,
        *,
        ledger: LedgerScope = "production",
        now: datetime | None = None,
        tz: tzinfo | None = None,
    ) -> PeriodSpendSummary:
        """Aggregates token and USD spend from SQLite spend_ledger or test_spend_ledger in IZVOR_TIMEZONE."""
        table_name = _LEDGER_TABLES.get(ledger)
        if table_name is None:
            raise ValueError(f"Unsupported ledger scope: {ledger!r}")

        start_dt, end_dt = get_period_bounds(period, now=now, tz=tz)
        start_ts = start_dt.timestamp()
        end_ts = end_dt.timestamp()
        tz_label = end_dt.tzname() or str(end_dt.tzinfo or "UTC")

        models: dict[str, dict[str, Any]] = {}
        total_prompt = 0
        total_completion = 0
        total_cost = 0.0
        total_calls = 0
        thread_count = 0

        try:
            with get_connection() as conn:
                rows = conn.execute(
                    f"""
                    SELECT
                        model_name,
                        COALESCE(SUM(prompt_tokens), 0) AS p,
                        COALESCE(SUM(completion_tokens), 0) AS c,
                        COALESCE(SUM(cost_usd), 0.0) AS cost,
                        COUNT(*) AS calls
                    FROM {table_name}
                    WHERE timestamp >= ? AND timestamp <= ?
                    GROUP BY model_name
                    ORDER BY cost DESC, (p + c) DESC, model_name ASC;
                    """,
                    (start_ts, end_ts),
                ).fetchall()
                for r in rows:
                    m_name = str(r["model_name"])
                    p_toks = int(r["p"])
                    c_toks = int(r["c"])
                    m_cost = float(r["cost"])
                    m_calls = int(r["calls"])
                    models[m_name] = {
                        "prompt_tokens": p_toks,
                        "completion_tokens": c_toks,
                        "total_tokens": p_toks + c_toks,
                        "cost_usd": round(m_cost, 6),
                        "call_count": m_calls,
                    }
                    total_prompt += p_toks
                    total_completion += c_toks
                    total_cost += m_cost
                    total_calls += m_calls

                t_row = conn.execute(
                    f"""
                    SELECT COUNT(DISTINCT channel_id || ':' || thread_ts) AS thread_count
                    FROM {table_name}
                    WHERE timestamp >= ? AND timestamp <= ? AND channel_id != 'system';
                    """,
                    (start_ts, end_ts),
                ).fetchone()
                if t_row is not None:
                    thread_count = int(t_row["thread_count"])
        except sqlite3.Error as e:
            logger.error(f"[SPEND GOVERNANCE] Failed querying {ledger} {period} usage summary from SQLite: {e}")
            raise

        return PeriodSpendSummary(
            period=period,
            start_ts=start_ts,
            end_ts=end_ts,
            timezone_name=tz_label,
            total_prompt_tokens=total_prompt,
            total_completion_tokens=total_completion,
            total_tokens=total_prompt + total_completion,
            total_cost_usd=round(total_cost, 6),
            call_count=total_calls,
            thread_count=thread_count,
            models=models,
        )

    def get_multi_period_usage_summary(
        self,
        periods: tuple[UsagePeriod, ...] = ("day", "week", "month"),
        *,
        ledger: LedgerScope = "production",
        now: datetime | None = None,
        tz: tzinfo | None = None,
    ) -> dict[str, PeriodSpendSummary]:
        """Computes usage summaries across multiple periods using a single consistent timestamp snapshot."""
        target_tz = tz if tz is not None else get_report_timezone()
        if now is not None:
            snapshot_now = now.astimezone(target_tz) if now.tzinfo is not None else now.replace(tzinfo=target_tz)
        else:
            snapshot_now = datetime.now(target_tz)
        return {
            p: self.get_usage_summary(p, ledger=ledger, now=snapshot_now, tz=target_tz)
            for p in periods
        }

    def calculate_spend(self, session_id: str) -> SpendMetrics:
        """
        Calculates total tokens and monetary cost in USD for a given session from SQLite spend_ledger.
        """
        channel_id, thread_ts = _parse_session_id(session_id)

        try:
            with get_connection() as conn:
                rows = conn.execute(
                    """
                    SELECT model_name, SUM(prompt_tokens) AS p, SUM(completion_tokens) AS c, SUM(cost_usd) AS cost
                    FROM spend_ledger
                    WHERE channel_id = ? AND thread_ts = ?
                    GROUP BY model_name;
                    """,
                    (channel_id, thread_ts),
                ).fetchall()

                if rows:
                    total_prompt = 0
                    total_completion = 0
                    total_cost = 0.0
                    cost_by_model: dict[str, float] = {}
                    tokens_by_model: dict[str, dict[str, int]] = {}

                    for r in rows:
                        m_name = r["model_name"]
                        p_toks = int(r["p"])
                        c_toks = int(r["c"])
                        c_cost = float(r["cost"])

                        total_prompt += p_toks
                        total_completion += c_toks
                        total_cost += c_cost
                        cost_by_model[m_name] = c_cost
                        tokens_by_model[m_name] = {"prompt": p_toks, "completion": c_toks}

                    return SpendMetrics(
                        session_id=session_id,
                        total_prompt_tokens=total_prompt,
                        total_completion_tokens=total_completion,
                        total_cost_usd=round(total_cost, 6),
                        cost_by_model=cost_by_model,
                        tokens_by_model=tokens_by_model,
                    )
        except sqlite3.Error as e:
            logger.error(f"[SPEND GOVERNANCE] Failed querying session spend from SQLite: {e}")
            raise
        except Exception as e:  # noqa: BLE001
            logger.error(f"[SPEND GOVERNANCE] Unexpected error querying session spend from SQLite: {e}")

        return SpendMetrics(
            session_id=session_id,
            total_prompt_tokens=0,
            total_completion_tokens=0,
            total_cost_usd=0.0,
            cost_by_model={},
            tokens_by_model={},
        )

    def reserve_budget(
        self,
        session_id: str,
        reservation_id: str,
        estimated_usd: float,
        threshold_usd: float | None = None,
        daily_budget_usd: float | None = None,
        enabled: bool = True,
    ) -> bool:
        """
        Atomically checks if reserving estimated_usd would breach thread or daily budget.
        If budget allows, stores reservation and returns True; otherwise returns False.
        """
        with self._lock:
            daily_limit = (
                daily_budget_usd
                if daily_budget_usd is not None
                else self.default_daily_budget_usd
            )
            limit = threshold_usd if threshold_usd is not None else self.default_threshold_usd
            try:
                daily_spend = self.get_daily_spend() + self.get_daily_fallback_cost_usd()
                all_active_res = sum(
                    sum(res.values()) for res in self._active_reservations.values()
                )
                if daily_limit > 0 and (daily_spend + all_active_res + estimated_usd) >= daily_limit:
                    logger.warning(
                        f"[SPEND GOVERNANCE] Cannot reserve ${estimated_usd:.4f}; would exceed daily budget (${daily_spend + all_active_res + estimated_usd:.4f} >= ${daily_limit:.4f})"
                    )
                    return False

                if enabled:
                    metrics = self.calculate_spend(session_id)
                    session_cost = metrics.total_cost_usd + self.get_fallback_cost_usd(session_id)
                    active_res_for_session = sum(self._active_reservations.get(session_id, {}).values())
                    if limit > 0 and (session_cost + active_res_for_session + estimated_usd) >= limit:
                        logger.warning(
                            f"[SPEND GOVERNANCE] Cannot reserve ${estimated_usd:.4f}; would exceed session threshold (${session_cost + active_res_for_session + estimated_usd:.4f} >= ${limit:.4f})"
                        )
                        return False
            except sqlite3.Error as db_err:
                if daily_limit > 0 or (enabled and limit > 0):
                    logger.warning(
                        f"[SPEND GOVERNANCE] SQLite storage error during reserve_budget; failing closed: {db_err}"
                    )
                    return False

            if session_id not in self._active_reservations:
                self._active_reservations[session_id] = {}
            self._active_reservations[session_id][reservation_id] = estimated_usd
            return True

    def release_reservation(self, session_id: str, reservation_id: str) -> None:
        """Releases an active budget reservation."""
        with self._lock:
            if session_id in self._active_reservations:
                self._active_reservations[session_id].pop(reservation_id, None)
                if not self._active_reservations[session_id]:
                    del self._active_reservations[session_id]

    def get_active_reservations_usd(
        self,
        session_id: str | None = None,
        exclude_reservation_id: str | None = None,
    ) -> float:
        """Returns total active reservations in USD for a session or globally."""
        with self._lock:
            if session_id is not None:
                return sum(
                    val
                    for res_id, val in self._active_reservations.get(session_id, {}).items()
                    if exclude_reservation_id is None or res_id != exclude_reservation_id
                )
            return sum(
                val
                for res in self._active_reservations.values()
                for res_id, val in res.items()
                if exclude_reservation_id is None or res_id != exclude_reservation_id
            )

    def is_budget_exceeded(
        self,
        session_id: str,
        threshold_usd: float | None = None,
        enabled: bool = True,
        current_cost_usd: float | None = None,
        daily_budget_usd: float | None = None,
        exclude_reservation_id: str | None = None,
    ) -> tuple[bool, float, float]:
        """
        Checks if session cost or daily aggregated spend has reached or exceeded the monetary budget threshold.
        Returns: `(is_exceeded, current_cost_usd, threshold_usd)`.
        """
        daily_limit = (
            daily_budget_usd
            if daily_budget_usd is not None
            else self.default_daily_budget_usd
        )
        limit = threshold_usd if threshold_usd is not None else self.default_threshold_usd

        try:
            # 1. Check daily budget threshold (always enforced, independent of per-thread breaker)
            daily_spend = (
                self.get_daily_spend()
                + self.get_active_reservations_usd(exclude_reservation_id=exclude_reservation_id)
                + self.get_daily_fallback_cost_usd()  # DA-301 / DAR-09: daily fallback survives clear_session()
            )
            if daily_limit > 0 and daily_spend >= daily_limit:
                logger.warning(
                    f"[SPEND GOVERNANCE] Daily budget exceeded: ${daily_spend:.4f} >= ${daily_limit:.4f} USD."
                )
                return True, daily_spend, daily_limit

            if not enabled:
                return False, 0.0, 0.0

            # 2. Check per-session threshold
            active_session_res = self.get_active_reservations_usd(
                session_id,
                exclude_reservation_id=exclude_reservation_id,
            )
            if current_cost_usd is not None:
                cost = current_cost_usd + active_session_res + self.get_fallback_cost_usd(session_id)
            else:
                metrics = self.calculate_spend(session_id)
                cost = metrics.total_cost_usd + active_session_res + self.get_fallback_cost_usd(session_id)
            is_tripped = limit > 0 and cost >= limit
            return is_tripped, cost, limit
        except sqlite3.Error as db_err:
            if daily_limit > 0 or enabled:
                effective_limit = daily_limit if daily_limit > 0 else limit
                logger.warning(
                    f"[SPEND GOVERNANCE] SQLite storage error during is_budget_exceeded; failing closed: {db_err}"
                )
                return True, float("inf"), effective_limit
            return False, 0.0, 0.0

    def clear_session(self, session_id: str) -> None:
        """Clears active budget reservations and per-session fallback for a completed session."""
        with self._lock:
            self._active_reservations.pop(session_id, None)
            self._fallback_cost_usd.pop(session_id, None)

    def clear_all_sessions(self) -> None:
        """Clears all active budget reservations and fallback totals across all sessions."""
        with self._lock:
            self._active_reservations.clear()
            self._fallback_cost_usd.clear()
            self._daily_fallback_entries.clear()


# Global default instance
spend_governance = SpendGovernance()

