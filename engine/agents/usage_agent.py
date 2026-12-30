import asyncio
import logging
import math
import time
from collections.abc import Callable
from datetime import datetime
from typing import Any

from services.pricing_service import get_model_pricing
from services.slack import (
    get_channel_name,
    get_or_create_usage_channel,
    post_usage_message,
    update_usage_message,
)

from core.task_utils import safe_create_task
from core.config import USAGE_CHANNEL_NAME, get_report_timezone

logger = logging.getLogger(__name__)

_MIN_VALID_SLACK_EPOCH = 1356998400.0  # 2013-01-01 00:00:00 UTC (predates Slack launch)

# Safe margin below Slack's 4,000-byte chat.update limit and the 3,800-byte ceiling
# enforced by _sanitize_and_truncate_slack_text, so usage reports are never truncated.
_USAGE_REPORT_MAX_UTF8_BYTES = 3600


def _utf8_byte_len(text: str) -> int:
    """Returns the UTF-8 byte length of a string (Slack enforces message limits in bytes, not characters)."""
    return len(text.encode("utf-8"))


def _build_full_model_lines(models: dict[str, dict[str, Any]]) -> list[str]:
    """Tier 1 breakdown: full 4-line per-model token/cost details."""
    lines: list[str] = []
    for model_name, m_info in models.items():
        p_tok = m_info["prompt_tokens"]
        c_tok = m_info["completion_tokens"]
        tot_tok = m_info["total_tokens"]
        in_cost = m_info["input_cost_usd"]
        out_cost = m_info["output_cost_usd"]
        m_cost = m_info["total_cost_usd"]
        in_rate = m_info["input_price_per_1m"]
        out_rate = m_info["output_price_per_1m"]

        lines.append(f"• *`{model_name}`*")
        lines.append(
            f"   ├ 📥 *Prompt (Input):* `{p_tok:,}` tok.  |  *${in_cost:.5f}*  _(${in_rate:.2f}/1M)_"
        )
        lines.append(
            f"   ├ 📤 *Completion (Output):* `{c_tok:,}` tok.  |  *${out_cost:.5f}*  _(${out_rate:.2f}/1M)_"
        )
        lines.append(
            f"   └ 🔹 *Model Total:* `{tot_tok:,}` tokens  |  *${m_cost:.5f} USD*"
        )
    return lines


def _build_compact_model_line(model_name: str, m_info: dict[str, Any]) -> str:
    """Tier 2/3 breakdown: single-line per-model token/cost summary."""
    p_tok = m_info["prompt_tokens"]
    c_tok = m_info["completion_tokens"]
    m_cost = m_info["total_cost_usd"]
    return f"• *`{model_name}`*: `{p_tok:,}` in / `{c_tok:,}` out | *${m_cost:.5f} USD*"


def _build_pricing_source_lines(models: dict[str, dict[str, Any]]) -> list[str]:
    """Builds deduplicated pricing source lines grouped by (source_url, source_name) in deterministic order."""
    counts: dict[tuple[str, str], int] = {}
    for m_info in models.values():
        s_name = str(m_info.get("source") or "Official Docs / Web").strip()
        s_url = str(m_info.get("source_url") or "").strip()
        key = (s_url, s_name)
        counts[key] = counts.get(key, 0) + 1

    lines: list[str] = []
    for s_url, s_name in sorted(counts):
        count = counts[(s_url, s_name)]
        count_suffix = f" _({count} models)_" if count > 1 else ""
        if s_url:
            label = s_name or s_url
            lines.append(f"• <{s_url}|{label}>{count_suffix}")
        else:
            lines.append(f"• _{s_name}_{count_suffix}")
    return lines


def _assemble_usage_report(
    header_lines: list[str],
    model_lines: list[str],
    totals_lines: list[str],
    source_lines: list[str],
    footer_lines: list[str],
) -> str:
    """Joins the usage report sections into the final Slack mrkdwn message."""
    lines = [*header_lines, *model_lines, *totals_lines]
    if source_lines:
        lines.append("━" * 38)
        lines.append("*🌐 PRICING SOURCES & WEB REFERENCES:*")
        lines.extend(source_lines)
    lines.extend(footer_lines)
    return "\n".join(lines)


def parse_thread_creation_time(thread_ts: str) -> str:
    """Parses Slack thread_ts epoch string into a human-readable datetime string in the configured report timezone (default Europe/Zagreb CET/CEST)."""
    try:
        ts_float = float(thread_ts)
        if not math.isfinite(ts_float) or ts_float < _MIN_VALID_SLACK_EPOCH:
            return "Unknown"
        dt = datetime.fromtimestamp(ts_float, tz=get_report_timezone())
        return dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    except (ValueError, TypeError, OSError, OverflowError):
        return "Unknown"


class ThreadUsageTracker:
    """Tracks token consumption, monetary expenses, and live summary card updates in #izvor-usage using pure SQLite state."""

    def __init__(self) -> None:
        self.usage_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self.running_usage_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self.pending_usage_updates: dict[tuple[str, str], bool] = {}
        self.pending_usage_completed: dict[tuple[str, str], bool] = {}

    def get_lock(self, channel_id: str, thread_ts: str) -> asyncio.Lock:
        """Returns or creates an asyncio.Lock for a specific thread."""
        thread_key = (channel_id, thread_ts)
        if thread_key not in self.usage_locks:
            self.usage_locks[thread_key] = asyncio.Lock()
        return self.usage_locks[thread_key]

    def cleanup_thread(self, channel_id: str, thread_ts: str) -> None:
        """Cleans up in-memory runtime locks and active tasks for an evicted thread."""
        from core.task_utils import safe_cancel_task

        thread_key = (channel_id, thread_ts)
        self.usage_locks.pop(thread_key, None)
        task = self.running_usage_tasks.pop(thread_key, None)
        safe_cancel_task(task)
        self.pending_usage_updates.pop(thread_key, None)
        self.pending_usage_completed.pop(thread_key, None)

    def reset_runtime_state(self) -> None:
        """Cleans up all in-memory runtime locks and tasks across all threads."""
        from core.task_utils import safe_cancel_task

        for task in list(self.running_usage_tasks.values()):
            safe_cancel_task(task)
        self.usage_locks.clear()
        self.running_usage_tasks.clear()
        self.pending_usage_updates.clear()
        self.pending_usage_completed.clear()

    async def drain_thread_usage_task(
        self,
        channel_id: str,
        thread_ts: str,
        caller_task: asyncio.Task[None] | None = None,
    ) -> None:
        """DA1-15 (DEEP-219): clears pending flags, pops the running usage task, and cancels+awaits it on the event loop."""
        thread_key = (channel_id, thread_ts)
        self.pending_usage_updates.pop(thread_key, None)
        self.pending_usage_completed.pop(thread_key, None)
        task = self.running_usage_tasks.pop(thread_key, None)
        if task is not None and task is not caller_task and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception) as exc:  # noqa: BLE001
                logger.debug("[DRAIN] cancelled task ended (%s)", type(exc).__name__)

    def get_thread_meta(self, channel_id: str, thread_ts: str) -> dict[str, Any] | None:
        """Fetches thread usage metadata directly from SQLite thread_usage_meta."""
        try:
            from core.database import get_connection

            with get_connection() as conn:
                row = conn.execute(
                    """
                    SELECT channel_id, thread_ts, channel_name, created_at_str, usage_msg_ts, is_completed, last_updated
                    FROM thread_usage_meta
                    WHERE channel_id = ? AND thread_ts = ?;
                    """,
                    (channel_id, thread_ts),
                ).fetchone()
                if row:
                    return {
                        "channel_id": row["channel_id"],
                        "channel_name": row["channel_name"],
                        "thread_ts": row["thread_ts"],
                        "created_at_str": row["created_at_str"],
                        "usage_msg_ts": row["usage_msg_ts"],
                        "is_completed": bool(row["is_completed"]),
                        "last_updated": float(row["last_updated"]),
                    }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[USAGE AGENT] Failed fetching thread meta from SQLite: {e}")
        return None

    def upsert_thread_meta(
        self,
        channel_id: str,
        thread_ts: str,
        *,
        raise_on_error: bool = False,
        **updates: Any,
    ) -> dict[str, Any]:
        """Upserts metadata fields into SQLite thread_usage_meta atomically."""
        now = time.time()
        try:
            from core.database import get_db_transaction

            with get_db_transaction(immediate=True) as conn:
                row = conn.execute(
                    """
                    SELECT channel_id, thread_ts, channel_name, created_at_str, usage_msg_ts, is_completed, last_updated
                    FROM thread_usage_meta
                    WHERE channel_id = ? AND thread_ts = ?;
                    """,
                    (channel_id, thread_ts),
                ).fetchone()

                current = dict(row) if row else {
                    "channel_id": channel_id,
                    "thread_ts": thread_ts,
                    "channel_name": f"#{channel_id}",
                    "created_at_str": parse_thread_creation_time(thread_ts),
                    "usage_msg_ts": None,
                    "is_completed": 0,
                    "last_updated": now,
                }
                for k, v in updates.items():
                    if k in current:
                        if k == "is_completed":
                            current[k] = int(bool(v))
                        elif k == "last_updated":
                            current[k] = float(v)
                        else:
                            current[k] = str(v) if v is not None else None

                current["last_updated"] = now
                conn.execute(
                    """
                    INSERT INTO thread_usage_meta (channel_id, thread_ts, channel_name, created_at_str, usage_msg_ts, is_completed, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(channel_id, thread_ts) DO UPDATE SET
                        channel_name = excluded.channel_name,
                        created_at_str = excluded.created_at_str,
                        usage_msg_ts = excluded.usage_msg_ts,
                        is_completed = excluded.is_completed,
                        last_updated = excluded.last_updated;
                    """,
                    (
                        channel_id,
                        thread_ts,
                        current["channel_name"],
                        current["created_at_str"],
                        current["usage_msg_ts"],
                        current["is_completed"],
                        current["last_updated"],
                    ),
                )
                return {
                    "channel_id": current["channel_id"],
                    "thread_ts": current["thread_ts"],
                    "channel_name": current["channel_name"],
                    "created_at_str": current["created_at_str"],
                    "usage_msg_ts": current["usage_msg_ts"],
                    "is_completed": bool(current["is_completed"]),
                    "last_updated": current["last_updated"],
                }
        except Exception as e:  # noqa: BLE001
            if raise_on_error:
                raise
            logger.debug(f"[USAGE AGENT] Failed upserting thread meta to SQLite: {e}")
            return {
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "channel_name": str(updates.get("channel_name", f"#{channel_id}")),
                "created_at_str": parse_thread_creation_time(thread_ts),
                "usage_msg_ts": updates.get("usage_msg_ts"),
                "is_completed": bool(updates.get("is_completed", False)),
                "last_updated": now,
            }

    def clear_all(self) -> None:
        """Resets runtime state and clears all rows from SQLite thread_usage_meta."""
        self.reset_runtime_state()
        try:
            from core.database import get_db_transaction

            with get_db_transaction(immediate=True) as conn:
                conn.execute("DELETE FROM thread_usage_meta;")
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[USAGE AGENT] Failed clearing thread_usage_meta: {e}")

    def record_tokens(
        self,
        channel_id: str,
        thread_ts: str,
        model_name: str,
        prompt_tokens: int,
        completion_tokens: int,
        channel_name: str | None = None,
    ) -> dict[str, Any]:
        """
        Accumulates input and output tokens for a specific model within a thread.
        Persists atomically to SQLite spend_ledger and SQLite thread_usage_meta.
        """
        from core.database import get_db_transaction
        from pipeline.spend_governance import spend_governance

        session_id = f"{channel_id}:{thread_ts}"
        norm_model = (model_name or "unknown").strip().lower() or "unknown"
        updates: dict[str, Any] = {}
        if channel_name:
            updates["channel_name"] = channel_name

        try:
            with get_db_transaction(immediate=True):
                spend_governance.record_usage(
                    session_id=session_id,
                    model_name=norm_model,
                    prompt_tokens=int(prompt_tokens),
                    completion_tokens=int(completion_tokens),
                    raise_on_error=True,
                )
                meta = self.upsert_thread_meta(
                    channel_id,
                    thread_ts,
                    raise_on_error=True,
                    **updates,
                )
        except Exception as e:  # noqa: BLE001
            delta_cost = spend_governance.estimate_cost_usd(
                norm_model, int(prompt_tokens), int(completion_tokens)
            )
            spend_governance.record_fallback_usage(session_id, cost_usd=delta_cost)
            logger.warning(f"[USAGE AGENT] Spend governance recording failed; counted in fallback: {e}")
            try:
                from services.audit_logger import log_audit_event

                log_audit_event(
                    event_type="SPEND_LEDGER_WRITE_FAILED",
                    actor={"type": "system", "id": "usage_agent"},
                    action="record_usage",
                    target=session_id,
                    details={"model": model_name, "error": str(e)[:200]},
                    severity="WARNING",
                    status="DEGRADED",
                )
            except Exception as audit_err:  # noqa: BLE001
                logger.debug(f"[USAGE AGENT] Failed emitting persistence-failure audit: {audit_err}")
            meta = {
                "channel_id": channel_id,
                "thread_ts": thread_ts,
                "channel_name": str(updates.get("channel_name", f"#{channel_id}")),
                "created_at_str": parse_thread_creation_time(thread_ts),
                "usage_msg_ts": None,
                "is_completed": False,
                "last_updated": time.time(),
            }

        logger.info(
            f"[USAGE AGENT] Recorded tokens for thread {thread_ts} | Model: {model_name} | "
            f"New Prompt={prompt_tokens}, Completion={completion_tokens}"
        )
        return meta

    def calculate_thread_costs(self, channel_id: str, thread_ts: str) -> dict[str, Any]:
        """
        Computes exact monetary costs per model and grand totals for a given thread
        by querying SQLite spend_ledger via spend_governance and SQLite thread_usage_meta.
        """
        meta = self.get_thread_meta(channel_id, thread_ts) or {}
        session_id = f"{channel_id}:{thread_ts}"
        models_tokens: dict[str, dict[str, int]] = {}

        try:
            from pipeline.spend_governance import spend_governance

            metrics = spend_governance.calculate_spend(session_id)
            if metrics.tokens_by_model:
                models_tokens = {
                    m: {
                        "prompt_tokens": tok.get("prompt", 0),
                        "completion_tokens": tok.get("completion", 0),
                        "total_tokens": tok.get("prompt", 0) + tok.get("completion", 0),
                    }
                    for m, tok in metrics.tokens_by_model.items()
                }
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[USAGE AGENT] Failed querying spend metrics: {e}")

        models_breakdown = {}
        grand_prompt_tokens = 0
        grand_completion_tokens = 0
        grand_total_tokens = 0
        grand_total_cost_usd = 0.0

        for model_name, stats in models_tokens.items():
            p_tokens = stats.get("prompt_tokens", 0)
            c_tokens = stats.get("completion_tokens", 0)
            t_tokens = stats.get("total_tokens", p_tokens + c_tokens)

            pricing = get_model_pricing(model_name)
            in_rate_1m = (
                pricing.input_price_per_1m
                if hasattr(pricing, "input_price_per_1m")
                else pricing.get("input_price_per_1m", 1.0)
            )
            out_rate_1m = (
                pricing.output_price_per_1m
                if hasattr(pricing, "output_price_per_1m")
                else pricing.get("output_price_per_1m", 3.0)
            )

            in_cost = (p_tokens / 1_000_000.0) * in_rate_1m
            out_cost = (c_tokens / 1_000_000.0) * out_rate_1m
            model_total_cost = in_cost + out_cost

            source = (
                pricing.source
                if hasattr(pricing, "source")
                else pricing.get("source", "Pricing Cache")
            )
            source_url = (
                pricing.source_url
                if hasattr(pricing, "source_url")
                else pricing.get("source_url", "")
            )

            models_breakdown[model_name] = {
                "prompt_tokens": p_tokens,
                "completion_tokens": c_tokens,
                "total_tokens": t_tokens,
                "input_price_per_1m": in_rate_1m,
                "output_price_per_1m": out_rate_1m,
                "input_cost_usd": in_cost,
                "output_cost_usd": out_cost,
                "total_cost_usd": model_total_cost,
                "source": source,
                "source_url": source_url,
            }

            grand_prompt_tokens += p_tokens
            grand_completion_tokens += c_tokens
            grand_total_tokens += t_tokens
            grand_total_cost_usd += model_total_cost

        parsed_created = parse_thread_creation_time(thread_ts)
        return {
            "channel_id": channel_id,
            "channel_name": meta.get("channel_name", f"#{channel_id}"),
            "thread_ts": thread_ts,
            "created_at_str": parsed_created if parsed_created != "Unknown" else (meta.get("created_at_str") or "Unknown"),
            "is_completed": meta.get("is_completed", False),
            "models": models_breakdown,
            "grand_prompt_tokens": grand_prompt_tokens,
            "grand_completion_tokens": grand_completion_tokens,
            "grand_total_tokens": grand_total_tokens,
            "grand_total_cost_usd": grand_total_cost_usd,
        }

    def get_thread_total_cost_usd(self, channel_id: str, thread_ts: str) -> float:
        """Returns the current grand total monetary cost in USD for a given thread."""
        costs = self.calculate_thread_costs(channel_id, thread_ts)
        return float(costs.get("grand_total_cost_usd", 0.0))

    async def format_usage_slack_message(
        self, channel_id: str, thread_ts: str, is_completed: bool = False
    ) -> str:
        """
        Generates the formatted Slack Mrkdwn message representing the current
        token and monetary consumption for the thread. Renders in up to three
        tiers (full breakdown -> compact lines -> top-N by cost with overflow
        rollup) so the report always fits Slack's UTF-8 byte limits without
        truncating the header, grand totals, or metrics notice.
        """
        existing_entry = self.get_thread_meta(channel_id, thread_ts) or {}
        existing_name = existing_entry.get("channel_name")

        if existing_name and not existing_name.startswith(("#C", "#D")):
            ch_name = existing_name
        else:
            ch_name = await get_channel_name(channel_id)
            self.upsert_thread_meta(channel_id, thread_ts, channel_name=ch_name)

        if is_completed:
            self.upsert_thread_meta(channel_id, thread_ts, is_completed=True)

        cost_data = self.calculate_thread_costs(channel_id, thread_ts)
        created_at = cost_data["created_at_str"]
        completed_status = is_completed or cost_data["is_completed"]

        status_str = "✅ *Completed*" if completed_status else "🟢 *In Progress / Active*"

        header_lines = [
            "📊 *THREAD USAGE REPORT (TOKENS & COSTS)*",
            "━" * 38,
            f"📍 *Channel:* `{ch_name}`",
            f"📅 *Thread Created:* `{created_at}`",
            f"🧵 *Thread TS:* `{thread_ts}`",
            f"🔄 *Discussion Status:* {status_str}",
            "━" * 38,
            "*BREAKDOWN BY MODEL:*",
        ]

        totals_lines = [
            "━" * 38,
            "*📈 GRAND TOTAL THREAD USAGE:*",
            f"📥 Total Input Tokens: *{cost_data['grand_prompt_tokens']:,}*",
            f"📤 Total Output Tokens: *{cost_data['grand_completion_tokens']:,}*",
            f"🔢 Total Tokens: *{cost_data['grand_total_tokens']:,}*",
            f"💰 *TOTAL COST:* *${cost_data['grand_total_cost_usd']:.5f} USD*",
        ]

        curr_time = datetime.now(get_report_timezone()).strftime("%H:%M:%S %Z")
        footer_lines = [
            "━" * 38,
            "💡 *METRICS NOTICE:* The primary metric is *token consumption*. "
            "Displayed prices are orientational estimates only and may be inaccurate, so it is recommended to verify them on the provider's official pricing pages.",
            f"\n_🕒 Last updated: {curr_time} | Rates refreshed every 7 days_",
        ]

        models: dict[str, dict[str, Any]] = cost_data["models"]
        if not models:
            return _assemble_usage_report(
                header_lines,
                ["_(No tokens recorded yet for this thread)_"],
                totals_lines,
                [],
                footer_lines,
            )

        source_lines = _build_pricing_source_lines(models)

        # Tier 1 (Standard): full 4-line per-model breakdown + deduplicated pricing sources.
        tier1_msg = _assemble_usage_report(
            header_lines, _build_full_model_lines(models), totals_lines, source_lines, footer_lines
        )
        if _utf8_byte_len(tier1_msg) <= _USAGE_REPORT_MAX_UTF8_BYTES:
            return tier1_msg

        # Tier 2 (Compact): 1-line per-model breakdown + deduplicated pricing sources.
        compact_lines = {
            name: _build_compact_model_line(name, info) for name, info in models.items()
        }
        tier2_msg = _assemble_usage_report(
            header_lines, list(compact_lines.values()), totals_lines, source_lines, footer_lines
        )
        if _utf8_byte_len(tier2_msg) <= _USAGE_REPORT_MAX_UTF8_BYTES:
            return tier2_msg

        # Tier 3 (Top-N by cost + overflow rollup): Header, Grand Total, Total Cost,
        # Pricing Sources, and Metrics Notice stay strictly within the UTF-8 byte budget.
        sorted_models = sorted(
            models.items(), key=lambda kv: (-kv[1]["total_cost_usd"], kv[0])
        )
        fixed_bytes = _utf8_byte_len(
            _assemble_usage_report(header_lines, [], totals_lines, source_lines, footer_lines)
        )
        if fixed_bytes > _USAGE_REPORT_MAX_UTF8_BYTES:
            source_lines = [
                f"• _{len(source_lines)} unique pricing source(s) omitted to fit Slack limits_"
            ]

        for included_count in range(len(sorted_models), -1, -1):
            included = sorted_models[:included_count]
            remaining = sorted_models[included_count:]
            model_lines = [compact_lines[name] for name, _ in included]
            if remaining:
                rem_tokens = sum(info["total_tokens"] for _, info in remaining)
                rem_cost = sum(info["total_cost_usd"] for _, info in remaining)
                model_lines.append(
                    f"• _...and {len(remaining)} additional model(s): `{rem_tokens:,}` tokens | *${rem_cost:.5f} USD*_"
                )
            tier3_msg = _assemble_usage_report(
                header_lines, model_lines, totals_lines, source_lines, footer_lines
            )
            if _utf8_byte_len(tier3_msg) <= _USAGE_REPORT_MAX_UTF8_BYTES:
                return tier3_msg

        # Defensive fallback: fixed sections only (the outbound Slack sanitizer remains the final backstop).
        return _assemble_usage_report(header_lines, [], totals_lines, source_lines, footer_lines)

    async def update_usage_for_thread(
        self,
        channel_id: str,
        thread_ts: str,
        is_completed: bool = False,
    ) -> dict[str, Any]:
        """
        Asynchronously creates or updates the single dedicated usage report message
        inside the usage channel for the specified thread.
        """
        lock = self.get_lock(channel_id, thread_ts)

        async with lock:
            try:
                logger.info(
                    f"[USAGE AGENT] Updating usage report for thread {thread_ts} (channel {channel_id}, completed={is_completed})..."
                )

                usage_ch_id = await get_or_create_usage_channel()
                if not usage_ch_id:
                    logger.error(
                        f"[USAGE AGENT] Could not resolve or create '{USAGE_CHANNEL_NAME}' channel. Aborting usage update."
                    )
                    return {"ok": False, "error": "Usage channel not available"}

                formatted_text = await self.format_usage_slack_message(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    is_completed=is_completed,
                )

                entry = self.get_thread_meta(channel_id, thread_ts) or {}
                usage_msg_ts = entry.get("usage_msg_ts")

                if not usage_msg_ts:
                    post_res: dict[str, Any] = await post_usage_message(
                        channel_id=usage_ch_id,
                        text=formatted_text,
                        username="Izvor Usage Analyst",
                        icon_emoji=":bar_chart:",
                    )
                    new_msg_ts = post_res.get("ts")
                    if new_msg_ts:
                        self.upsert_thread_meta(channel_id, thread_ts, usage_msg_ts=new_msg_ts)
                        logger.info(
                            f"[USAGE AGENT] Created new usage report message {new_msg_ts} in channel {usage_ch_id} for thread {thread_ts}"
                        )
                    return post_res
                else:
                    update_res: dict[str, Any] = await update_usage_message(
                        channel_id=usage_ch_id,
                        message_ts=usage_msg_ts,
                        text=formatted_text,
                    )
                    if update_res.get("ok"):
                        logger.info(
                            f"[USAGE AGENT] Updated existing usage report message {usage_msg_ts} in channel {usage_ch_id} for thread {thread_ts}"
                        )
                    else:
                        logger.warning(
                            f"[USAGE AGENT] Failed updating existing usage report message {usage_msg_ts} in channel {usage_ch_id} for thread {thread_ts}: {update_res.get('error')}"
                        )
                    return update_res

            except asyncio.CancelledError:
                logger.info(f"[USAGE AGENT] Usage update task cancelled for thread {thread_ts}")
                raise
            except (TimeoutError, asyncio.TimeoutError) as e:
                logger.warning(f"[USAGE AGENT] Timeout updating usage for thread {thread_ts}: {e}")
                return {"ok": False, "error": str(e)}
            except (KeyError, ValueError, TypeError) as e:
                logger.error(f"[USAGE AGENT] Data error updating usage for thread {thread_ts}: {e}")
                return {"ok": False, "error": str(e)}
            except Exception as e:
                logger.exception(f"[USAGE AGENT] Error updating usage for thread {thread_ts}")
                return {"ok": False, "error": str(e)}

    async def _usage_worker(
        self,
        channel_id: str,
        thread_ts: str,
        is_completed: bool = False,
    ) -> None:
        """
        Background worker loop that processes usage report updates and automatically
        picks up any pending updates queued while the worker was busy.
        """
        thread_key = (channel_id, thread_ts)
        pending_initial_completed = is_completed
        try:
            while True:
                self.pending_usage_updates[thread_key] = False
                iter_completed = pending_initial_completed or self.pending_usage_completed.pop(
                    thread_key, False
                )
                pending_initial_completed = False

                await self.update_usage_for_thread(
                    channel_id=channel_id,
                    thread_ts=thread_ts,
                    is_completed=iter_completed,
                )
                if not self.pending_usage_updates.get(thread_key, False):
                    break
        except asyncio.CancelledError:
            logger.info(f"[USAGE AGENT] Worker task cancelled for thread {thread_ts}")
        finally:
            self.running_usage_tasks.pop(thread_key, None)
            self.pending_usage_updates.pop(thread_key, None)
            self.pending_usage_completed.pop(thread_key, None)

    def trigger_update(
        self,
        channel_id: str,
        thread_ts: str,
        is_completed: bool = False,
    ) -> asyncio.Task[None] | None:
        """
        Dispatches live thread usage calculation/update as a non-blocking background task.
        Coalesces rapid successive triggers so only one worker runs with pending follow-up.
        """
        thread_key = (channel_id, thread_ts)
        if is_completed:
            self.pending_usage_completed[thread_key] = True

        existing_task = self.running_usage_tasks.get(thread_key)
        if existing_task and not existing_task.done():
            self.pending_usage_updates[thread_key] = True
            logger.debug(
                f"[USAGE AGENT] Usage update already active for thread {thread_ts}. Queued pending sync."
            )
            return existing_task

        coro = self._usage_worker(
            channel_id=channel_id,
            thread_ts=thread_ts,
            is_completed=is_completed,
        )
        try:
            task = safe_create_task(coro, name=f"usage_update_{thread_ts}")
            self.running_usage_tasks[thread_key] = task
            self.pending_usage_updates[thread_key] = False
            return task
        except RuntimeError as e:
            coro.close()
            logger.error(
                f"[USAGE AGENT] Runtime error dispatching background usage update task: {e}"
            )
            return None
        except Exception as e:  # noqa: BLE001 - Background task dispatcher error boundary
            coro.close()
            logger.error(
                f"[USAGE AGENT] Failed to dispatch background usage update task: {e}"
            )
            return None


# Default singleton instance
usage_tracker = ThreadUsageTracker()

_record_thread_tokens_override: Callable[..., dict[str, Any]] | None = None
_calculate_thread_costs_override: Callable[..., dict[str, Any]] | None = None
_trigger_usage_update_override: Callable[..., asyncio.Task[None] | None] | None = None


def configure_record_thread_tokens(fn: Callable[..., dict[str, Any]]) -> None:
    """Configures an in-memory record_thread_tokens override for tests and DI."""
    global _record_thread_tokens_override
    _record_thread_tokens_override = fn


def reset_record_thread_tokens() -> None:
    """Resets the in-memory record_thread_tokens override."""
    global _record_thread_tokens_override
    _record_thread_tokens_override = None


def configure_calculate_thread_costs(fn: Callable[..., dict[str, Any]]) -> None:
    """Configures an in-memory calculate_thread_costs override for tests and DI."""
    global _calculate_thread_costs_override
    _calculate_thread_costs_override = fn


def reset_calculate_thread_costs() -> None:
    """Resets the in-memory calculate_thread_costs override."""
    global _calculate_thread_costs_override
    _calculate_thread_costs_override = None


def configure_trigger_usage_update(fn: Callable[..., asyncio.Task[None] | None]) -> None:
    """Configures an in-memory trigger_usage_update override for tests and DI."""
    global _trigger_usage_update_override
    _trigger_usage_update_override = fn


def reset_trigger_usage_update() -> None:
    """Resets the in-memory trigger_usage_update override."""
    global _trigger_usage_update_override
    _trigger_usage_update_override = None


def record_thread_tokens(
    channel_id: str,
    thread_ts: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    channel_name: str | None = None,
) -> dict[str, Any]:
    if _record_thread_tokens_override is not None:
        return _record_thread_tokens_override(
            channel_id=channel_id,
            thread_ts=thread_ts,
            model_name=model_name,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            channel_name=channel_name,
        )
    return usage_tracker.record_tokens(
        channel_id=channel_id,
        thread_ts=thread_ts,
        model_name=model_name,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        channel_name=channel_name,
    )


def calculate_thread_costs(channel_id: str, thread_ts: str) -> dict[str, Any]:
    if _calculate_thread_costs_override is not None:
        return _calculate_thread_costs_override(channel_id, thread_ts)
    return usage_tracker.calculate_thread_costs(channel_id, thread_ts)


async def format_usage_slack_message(
    channel_id: str, thread_ts: str, is_completed: bool = False
) -> str:
    return await usage_tracker.format_usage_slack_message(
        channel_id, thread_ts, is_completed=is_completed
    )


async def update_usage_for_thread(
    channel_id: str,
    thread_ts: str,
    is_completed: bool = False,
) -> dict[str, Any]:
    return await usage_tracker.update_usage_for_thread(
        channel_id, thread_ts, is_completed=is_completed
    )


def trigger_usage_update(
    channel_id: str,
    thread_ts: str,
    is_completed: bool = False,
) -> asyncio.Task[None] | None:
    if _trigger_usage_update_override is not None:
        return _trigger_usage_update_override(channel_id, thread_ts, is_completed=is_completed)
    return usage_tracker.trigger_update(
        channel_id, thread_ts, is_completed=is_completed
    )


def cleanup_thread_usage(channel_id: str, thread_ts: str) -> None:
    usage_tracker.cleanup_thread(channel_id, thread_ts)


def reset_thread_usage() -> None:
    usage_tracker.reset_runtime_state()


try:
    from orchestration.thread_state import thread_state_manager

    thread_state_manager.register_cleanup_hook(cleanup_thread_usage)
    thread_state_manager.register_reset_hook(reset_thread_usage)
except (ImportError, AttributeError, TypeError) as _e:
    logger.debug(f"[USAGE AGENT] Could not register thread_state hooks: {_e}")

try:
    from core.registry import register_token_recorder
    from services.retention_service import register_thread_purge_hook

    register_token_recorder(record_thread_tokens)
    register_thread_purge_hook("usage_tracker", cleanup_thread_usage)
except (ImportError, AttributeError, TypeError) as _re:
    logger.debug(f"[USAGE AGENT] Could not register core/retention hooks: {_re}")

