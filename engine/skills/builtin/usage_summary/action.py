"""
Action handler for the usage_summary skill.
Executes deterministically (zero LLM calls) when /usage, /usage_summary, /usage-summary, or /spend is parsed.
Queries SQLite spend_ledger via spend_governance and posts a Slack mrkdwn expense summary.
"""

from __future__ import annotations

from datetime import datetime
import logging
from typing import Any, Literal

from core.config import get_report_timezone
from core.domain import PeriodSpendSummary

logger = logging.getLogger(__name__)

UsagePeriod = Literal["day", "week", "month"]

_PERIOD_ALIASES: dict[str, UsagePeriod] = {
    "day": "day",
    "today": "day",
    "week": "week",
    "month": "month",
}
_DETAIL_ALIASES: frozenset[str] = frozenset({"detailed", "detail", "details"})

_PERIOD_META: dict[UsagePeriod, tuple[str, str]] = {
    "day": ("📅", "Today"),
    "week": ("📆", "This Week"),
    "month": ("🗓️", "This Month"),
}


def parse_usage_args(
    raw_args: list[str] | None,
) -> tuple[list[UsagePeriod], bool, list[str]]:
    """
    Parses optional `/usage` argument tokens into `(periods, detailed, invalid_tokens)`.
    Order-independent; bare `/usage` defaults to `["day", "week", "month"]` with `detailed=False`.
    """
    selected_period: UsagePeriod | None = None
    saw_all = False
    detailed = False
    invalid_tokens: list[str] = []

    for raw in raw_args or []:
        tok = str(raw).strip().strip("[]").lower()
        if not tok:
            continue
        if tok in _PERIOD_ALIASES:
            canonical = _PERIOD_ALIASES[tok]
            if saw_all or (selected_period is not None and selected_period != canonical):
                invalid_tokens.append(tok)
            else:
                selected_period = canonical
        elif tok == "all":
            if selected_period is not None:
                invalid_tokens.append(tok)
            else:
                saw_all = True
        elif tok in _DETAIL_ALIASES:
            detailed = True
        else:
            invalid_tokens.append(tok)

    periods: list[UsagePeriod] = [selected_period] if selected_period else ["day", "week", "month"]
    return periods, detailed, invalid_tokens


def _format_period_window(summary: PeriodSpendSummary, tz: Any) -> str:
    start_dt = datetime.fromtimestamp(summary.start_ts, tz=tz)
    end_dt = datetime.fromtimestamp(summary.end_ts, tz=tz)
    tz_label = summary.timezone_name or end_dt.tzname() or "UTC"
    if summary.period == "day":
        return f"{start_dt:%Y-%m-%d 00:00} → {end_dt:%H:%M} {tz_label}"
    return f"{start_dt:%Y-%m-%d} → {end_dt:%Y-%m-%d} {tz_label}"


def _has_usage(summary: PeriodSpendSummary | None) -> bool:
    return summary is not None and (
        summary.call_count > 0 or summary.total_tokens > 0 or summary.total_cost_usd > 0.0
    )


def _append_ledger_metrics(
    lines: list[str],
    summary: PeriodSpendSummary,
    *,
    period_key: str,
    detailed: bool,
    daily_budget_usd: float | None,
    is_testing: bool,
) -> None:
    thread_label = "Test Threads" if is_testing else "Active Threads"
    lines.append(
        f"📥 Input Tokens: *{summary.total_prompt_tokens:,}*  |  "
        f"📤 Output Tokens: *{summary.total_completion_tokens:,}*"
    )
    lines.append(
        f"🔢 Total Tokens: *{summary.total_tokens:,}*  |  "
        f"💰 Estimated Cost: *${summary.total_cost_usd:.5f} USD*"
    )
    lines.append(
        f"🧵 {thread_label}: *{summary.thread_count}*  |  "
        f"⚡ LLM Calls: *{summary.call_count}*"
    )

    if not is_testing and period_key == "day" and daily_budget_usd is not None and daily_budget_usd > 0:
        pct = (summary.total_cost_usd / daily_budget_usd) * 100.0
        cap_icon = "🔴" if summary.total_cost_usd >= daily_budget_usd else ("🟡" if pct >= 80.0 else "🟢")
        lines.append(
            f"🛡️ Daily Cap: {cap_icon} *${summary.total_cost_usd:.4f} / ${daily_budget_usd:.2f} USD* ({pct:.1f}%)"
        )

    if detailed:
        lines.append("*Model Breakdown:*")
        if not summary.models:
            lines.append("   _(No usage recorded in this period)_")
        else:
            for model_name, m_info in summary.models.items():
                lines.append(
                    f"   • `{model_name}`: `{m_info['total_tokens']:,}` tok "
                    f"(in: `{m_info['prompt_tokens']:,}`, out: `{m_info['completion_tokens']:,}`)  |  "
                    f"*${m_info['cost_usd']:.5f} USD*  _({m_info['call_count']} calls)_"
                )


def format_usage_summary_markdown(
    summaries: dict[str, PeriodSpendSummary],
    *,
    test_summaries: dict[str, PeriodSpendSummary] | None = None,
    detailed: bool = False,
    daily_budget_usd: float | None = None,
    now: datetime | None = None,
) -> str:
    """Formats period usage and expense summaries into clean Slack mrkdwn."""
    tz = get_report_timezone()
    if now is not None:
        now_dt = now.astimezone(tz) if now.tzinfo is not None else now.replace(tzinfo=tz)
    else:
        now_dt = datetime.now(tz)

    first_summary = next(iter(summaries.values()), None)
    tz_label = (
        first_summary.timezone_name
        if first_summary and first_summary.timezone_name
        else (now_dt.tzname() or str(tz))
    )
    mode_label = "Detailed by Model" if detailed else "Grand Totals"

    lines = [
        "📊 *WORKSPACE USAGE & EXPENSE SUMMARY*",
        "━" * 38,
        f"🕒 *Timezone:* `{tz_label}`  |  📋 *View:* `{mode_label}`",
    ]

    for period_key in ("day", "week", "month"):
        summary = summaries.get(period_key)
        if summary is None:
            continue
        icon, label = _PERIOD_META[period_key]
        window_str = _format_period_window(summary, tz)

        lines.append("━" * 38)
        lines.append(f"{icon} *{label}*  _({window_str})_")

        test_s = (test_summaries or {}).get(period_key)
        if _has_usage(test_s):
            assert test_s is not None
            lines.append("🏭 *Production:*")
            _append_ledger_metrics(
                lines,
                summary,
                period_key=period_key,
                detailed=detailed,
                daily_budget_usd=daily_budget_usd,
                is_testing=False,
            )
            lines.append("🧪 *Testing (E2E & Evals):*")
            _append_ledger_metrics(
                lines,
                test_s,
                period_key=period_key,
                detailed=detailed,
                daily_budget_usd=None,
                is_testing=True,
            )
            comb_tokens = summary.total_tokens + test_s.total_tokens
            comb_cost = summary.total_cost_usd + test_s.total_cost_usd
            lines.append(
                f"∑ *Combined Total:* *{comb_tokens:,}* tokens  |  *${comb_cost:.5f} USD*"
            )
        else:
            _append_ledger_metrics(
                lines,
                summary,
                period_key=period_key,
                detailed=detailed,
                daily_budget_usd=daily_budget_usd,
                is_testing=False,
            )

    lines.append("━" * 38)
    lines.append(
        "💡 *METRICS NOTICE:* The primary metric is *token consumption*. "
        "Displayed USD prices are orientational estimates only."
    )
    lines.append(
        f"_🕒 Generated: {now_dt:%Y-%m-%d %H:%M:%S} {tz_label} | "
        "Usage: `/usage [day|week|month] [detailed]`_"
    )
    return "\n".join(lines)


async def run(ctx: Any, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Deterministically formats workspace spend summary and halts further agent invocation."""
    from config_store.app_settings import get_daily_budget_usd
    from pipeline.spend_governance import spend_governance
    from services.slack.messages import post_system_message

    inp = getattr(ctx, "input", ctx)
    channel_id = getattr(inp, "channel_id", "")
    thread_ts = getattr(inp, "thread_ts", "")

    raw_args = (params or {}).get("args")
    periods, detailed, invalid_tokens = parse_usage_args(
        raw_args if isinstance(raw_args, list) else None
    )

    if invalid_tokens:
        bad_str = ", ".join(f"`{t}`" for t in invalid_tokens)
        msg = (
            f"⚠️ *Invalid `/usage` option(s)*: {bad_str}.\n"
            "_Usage: `/usage [day | week | month] [detailed]` (aliases: `/usage_summary`, `/spend`)_"
        )
        try:
            await post_system_message(channel_id=channel_id, thread_ts=thread_ts, text=msg)
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[USAGE SUMMARY] Failed posting usage syntax hint to {channel_id}:{thread_ts}: {post_err}")
        return {"ok": True, "halted": True, "action": "usage_summary"}

    snapshot_now = datetime.now(get_report_timezone())
    try:
        prod_summaries = spend_governance.get_multi_period_usage_summary(
            tuple(periods), ledger="production", now=snapshot_now
        )
        test_summaries = spend_governance.get_multi_period_usage_summary(
            tuple(periods), ledger="testing", now=snapshot_now
        )
        daily_budget = get_daily_budget_usd()
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[USAGE SUMMARY] Failed querying spend ledger: {exc}")
        try:
            await post_system_message(
                channel_id=channel_id,
                thread_ts=thread_ts,
                text="⚠️ *Usage Summary Unavailable*: Could not read spend ledger from database.",
            )
        except Exception as post_err:  # noqa: BLE001
            logger.warning(f"[USAGE SUMMARY] Failed posting DB error notice to {channel_id}:{thread_ts}: {post_err}")
        return {"ok": False, "halted": True, "action": "usage_summary", "error": str(exc)}

    report_text = format_usage_summary_markdown(
        prod_summaries,
        test_summaries=test_summaries,
        detailed=detailed,
        daily_budget_usd=daily_budget,
        now=snapshot_now,
    )

    try:
        await post_system_message(
            channel_id=channel_id,
            thread_ts=thread_ts,
            text=report_text,
        )
    except Exception as post_err:  # noqa: BLE001
        logger.warning(f"[USAGE SUMMARY] Failed posting usage summary to {channel_id}:{thread_ts}: {post_err}")

    return {"ok": True, "halted": True, "action": "usage_summary"}

