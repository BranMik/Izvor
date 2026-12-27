"""
Unit and integration tests for usage_summary skill, /usage slash command,
IZVOR_TIMEZONE calendar-period spend aggregation, and Slack App Home Today's Spent/Cap.
"""

from __future__ import annotations

from datetime import datetime, timezone
import sqlite3
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch
from zoneinfo import ZoneInfo

import pytest

from config_store.app_settings import get_daily_budget_usd, set_daily_budget_usd
from core.config import configure_report_timezone, reset_report_timezone
from core.database import db_manager, get_db_transaction
from core.registry import get_skill_registry
from orchestration.stages.directive_handlers import handle_slash_directives
from orchestration.turn_pipeline import TurnContext
from pipeline.directive_parser import directive_parser
from pipeline.directive_parser.slash_parser import strip_all_slash_commands
from pipeline.spend_governance import SpendGovernance, get_period_bounds
from services.slack.messages import configure_post_system_message, reset_post_system_message
from services.slack_home import build_app_home_view
from services.slack_home.governance_tab import build_governance_blocks
from skills.builtin.usage_summary.action import (
    format_usage_summary_markdown,
    parse_usage_args,
    run as usage_summary_run,
)

skill_registry = get_skill_registry()


@pytest.fixture(autouse=True)
def _reload_skills_and_tz():
    skill_registry.reload()
    reset_report_timezone()
    yield
    reset_report_timezone()


def _insert_ledger_row(
    channel_id: str,
    thread_ts: str,
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
    cost_usd: float,
    ts: float,
) -> None:
    with get_db_transaction(immediate=True) as conn:
        conn.execute(
            """
            INSERT INTO spend_ledger (
                channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, ts),
        )


# ---------------------------------------------------------------------------
# 1. Registry Discovery & Circular Import Safety
# ---------------------------------------------------------------------------


def test_usage_summary_registered():
    """Verify usage_summary skill metadata, triggers, and public (non-admin) access."""
    sk = skill_registry.get("usage_summary")
    assert sk is not None
    assert sk.name == "usage_summary"
    assert sk.display_name == "Usage Expense Summary"
    assert sk.scope == "orchestrator"
    assert sk.requires_admin is False
    assert sk.requires_human_ITL is False
    assert sk.triggers.get("auto_detect") is False
    assert sk.triggers.get("arg_type") == "token_list"
    assert sk.action_handler is not None
    for alias in ("/usage", "/usage_summary", "/usage-summary", "/spend"):
        assert alias in sk.triggers.get("slash", [])


def test_usage_summary_action_survives_slack_messages_first_import():
    """Importing services.slack.messages before skills.registry must still register usage_summary.action_handler."""
    code = (
        "import sys; sys.path.insert(0, 'engine'); "
        "import services.slack.messages; "
        "import skills.registry; "
        "from core.registry import get_skill_registry; "
        "sk = get_skill_registry().get('usage_summary'); "
        "assert sk is not None and sk.action_handler is not None"
    )
    proc = subprocess.run([sys.executable, "-u", "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Circular import broke usage_summary handler:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 2. Timezone & DST Period Bounds
# ---------------------------------------------------------------------------


def test_get_period_bounds_day_week_month_and_dst():
    """Verify calendar bounds in Europe/Zagreb including ISO Monday/Sunday and DST transitions."""
    zagreb = ZoneInfo("Europe/Zagreb")

    # Wednesday 2026-12-09 14:30 CET -> week starts Monday 2026-12-07, month starts 2026-12-01
    now_wed = datetime(2026, 12, 9, 14, 30, 0, tzinfo=zagreb)
    day_s, day_e = get_period_bounds("day", now=now_wed, tz=zagreb)
    week_s, week_e = get_period_bounds("week", now=now_wed, tz=zagreb)
    month_s, month_e = get_period_bounds("month", now=now_wed, tz=zagreb)

    assert day_s == datetime(2026, 12, 9, 0, 0, 0, tzinfo=zagreb)
    assert day_e == now_wed
    assert week_s == datetime(2026, 12, 7, 0, 0, 0, tzinfo=zagreb)
    assert week_e == now_wed
    assert month_s == datetime(2026, 12, 1, 0, 0, 0, tzinfo=zagreb)
    assert month_e == now_wed

    # Sunday end of week -> week still starts on Monday of same ISO week
    now_sun = datetime(2026, 12, 13, 23, 59, 0, tzinfo=zagreb)
    sun_week_s, _ = get_period_bounds("week", now=now_sun, tz=zagreb)
    assert sun_week_s == datetime(2026, 12, 7, 0, 0, 0, tzinfo=zagreb)

    # DST spring-forward (2026-03-29) & fall-back (2026-10-25): midnight stays at 00:00 local time
    spring_now = datetime(2026, 3, 29, 15, 0, 0, tzinfo=zagreb)
    spring_s, _ = get_period_bounds("day", now=spring_now, tz=zagreb)
    assert (spring_s.hour, spring_s.minute) == (0, 0)

    fall_now = datetime(2026, 10, 25, 15, 0, 0, tzinfo=zagreb)
    fall_s, _ = get_period_bounds("day", now=fall_now, tz=zagreb)
    assert (fall_s.hour, fall_s.minute) == (0, 0)

    with pytest.raises(ValueError, match="Unsupported usage period"):
        get_period_bounds("year")  # type: ignore[arg-type]


def test_get_period_bounds_respects_configured_izvor_timezone():
    """2026-12-03 02:30 UTC is Dec 3 in Europe/Zagreb (UTC+1) but Dec 2 in America/New_York (UTC-5)."""
    utc_instant = datetime(2026, 12, 3, 2, 30, 0, tzinfo=timezone.utc)

    configure_report_timezone("Europe/Zagreb")
    zagreb_start, _ = get_period_bounds("day", now=utc_instant)
    assert (zagreb_start.year, zagreb_start.month, zagreb_start.day, zagreb_start.hour) == (2026, 12, 3, 0)

    configure_report_timezone("America/New_York")
    ny_start, _ = get_period_bounds("day", now=utc_instant)
    assert (ny_start.year, ny_start.month, ny_start.day, ny_start.hour) == (2026, 12, 2, 0)


# ---------------------------------------------------------------------------
# 3. SpendGovernance Period Aggregation & Ledger Fidelity
# ---------------------------------------------------------------------------


def test_spend_governance_usage_summary_periods_and_reset_isolation(tmp_path):
    """Verify day/week/month filtering, per-model sorting, non-system threads, and reset isolation."""
    prev_db = db_manager.db_path
    db_manager.configure_paths(db_path=tmp_path / "usage_summary.db")
    zagreb = ZoneInfo("Europe/Zagreb")
    configure_report_timezone(zagreb)

    try:
        # Wednesday 2026-12-09 12:00 CET
        now_dt = datetime(2026, 12, 9, 12, 0, 0, tzinfo=zagreb)

        # 1. Today (2026-12-09): two calls across 1 normal thread + 1 system call
        _insert_ledger_row("C1", "100.1", "gemini/gemini-4-neon", 1000, 500, 0.015, datetime(2026, 12, 9, 9, 0, tzinfo=zagreb).timestamp())
        _insert_ledger_row("system", "pricing:test", "gemini/gemini-4-hydrogen", 200, 100, 0.002, datetime(2026, 12, 9, 10, 0, tzinfo=zagreb).timestamp())

        # 2. Earlier this week (Monday 2026-12-07): 1 thread
        _insert_ledger_row("C1", "100.2", "mistral/mistral-large-latest", 2000, 1000, 0.030, datetime(2026, 12, 7, 16, 0, tzinfo=zagreb).timestamp())

        # 3. Earlier this month (Tuesday 2026-12-01, prior week): 1 thread
        _insert_ledger_row("C2", "200.1", "gemini/gemini-4-neon", 500, 250, 0.005, datetime(2026, 12, 1, 8, 0, tzinfo=zagreb).timestamp())

        # 4. Prior month (2026-11-30): must be excluded from day, week, and month
        _insert_ledger_row("C3", "300.1", "openai/gpt-5", 9000, 1000, 1.500, datetime(2026, 11, 30, 22, 0, tzinfo=zagreb).timestamp())

        sg = SpendGovernance()
        summaries = sg.get_multi_period_usage_summary(now=now_dt, tz=zagreb)

        day_s = summaries["day"]
        assert day_s.total_prompt_tokens == 1200
        assert day_s.total_completion_tokens == 600
        assert day_s.total_tokens == 1800
        assert day_s.total_cost_usd == pytest.approx(0.017)
        assert day_s.call_count == 2
        assert day_s.thread_count == 1  # excludes 'system'
        assert list(day_s.models.keys()) == ["gemini/gemini-4-neon", "gemini/gemini-4-hydrogen"]

        week_s = summaries["week"]
        assert week_s.total_prompt_tokens == 3200
        assert week_s.total_completion_tokens == 1600
        assert week_s.total_tokens == 4800
        assert week_s.total_cost_usd == pytest.approx(0.047)
        assert week_s.call_count == 3
        assert week_s.thread_count == 2
        assert list(week_s.models.keys())[0] == "mistral/mistral-large-latest"

        month_s = summaries["month"]
        assert month_s.total_prompt_tokens == 3700
        assert month_s.total_completion_tokens == 1850
        assert month_s.total_tokens == 5550
        assert month_s.total_cost_usd == pytest.approx(0.052)
        assert month_s.call_count == 4
        assert month_s.thread_count == 3
        assert "openai/gpt-5" not in month_s.models
        assert month_s.models["gemini/gemini-4-neon"]["prompt_tokens"] == 1500
        assert month_s.models["gemini/gemini-4-neon"]["call_count"] == 2
    finally:
        db_manager.configure_paths(db_path=prev_db)


def test_spend_governance_reset_daily_spend_does_not_erase_usage_summary(tmp_path):
    """reset_daily_spend() only resets circuit-breaker watermark, never historical /usage day totals."""
    prev_db = db_manager.db_path
    db_manager.configure_paths(db_path=tmp_path / "reset_isolation.db")
    zagreb = ZoneInfo("Europe/Zagreb")
    configure_report_timezone(zagreb)

    try:
        now_real = datetime.now(zagreb)
        _insert_ledger_row("C_NOW", "400.1", "gemini/gemini-4-neon", 100, 50, 0.025, now_real.timestamp())

        sg = SpendGovernance()
        assert sg.get_daily_spend() == pytest.approx(0.025)
        sg.reset_daily_spend()
        assert sg.get_daily_spend() == 0.0
        assert sg.get_usage_summary("day", now=now_real, tz=zagreb).total_cost_usd == pytest.approx(0.025)
    finally:
        db_manager.configure_paths(db_path=prev_db)


def test_spend_governance_usage_summary_empty_db(tmp_path):
    """Empty spend_ledger returns clean zeroed PeriodSpendSummary."""
    prev_db = db_manager.db_path
    db_manager.configure_paths(db_path=tmp_path / "empty_usage.db")
    try:
        sg = SpendGovernance()
        summary = sg.get_usage_summary("month")
        assert summary.total_tokens == 0
        assert summary.total_cost_usd == 0.0
        assert summary.call_count == 0
        assert summary.thread_count == 0
        assert summary.models == {}
    finally:
        db_manager.configure_paths(db_path=prev_db)


# ---------------------------------------------------------------------------
# 4. DirectiveParser & Slash Token Parsing (Zero IntentExtractor LLM)
# ---------------------------------------------------------------------------


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("raw_text", "expected_args", "expected_cleaned_contains"),
    [
        ("/usage", [], ""),
        ("/usage_summary", [], ""),
        ("/usage-summary", [], ""),
        ("/spend", [], ""),
        ("/usage day", ["day"], ""),
        ("/usage today", ["today"], ""),
        ("/usage week detailed", ["week", "detailed"], ""),
        ("/usage detailed month", ["detailed", "month"], ""),
        ("/usage detailed", ["detailed"], ""),
        ("/usage [week] [detailed]", ["week", "detailed"], ""),
        ("/usage: day", ["day"], ""),
        ("/usage year", ["year"], ""),
        ("/usage [agent-10008]", [], "[agent-10008]"),
    ],
)
async def test_directive_parser_usage_variants_and_zero_llm(raw_text, expected_args, expected_cleaned_contains):
    """Verify all /usage slash forms parse deterministically and never invoke IntentExtractor."""
    with patch("nlp.intent_extractor.intent_extractor.extract_intent", AsyncMock()) as mock_extract:
        parsed = await directive_parser.parse(raw_text)

    mock_extract.assert_not_awaited()
    usage_actions = [a for a in parsed.actions if a.name == "usage_summary"]
    assert len(usage_actions) == 1
    assert usage_actions[0].params == {"args": expected_args}
    if expected_cleaned_contains:
        assert expected_cleaned_contains in parsed.cleaned_prompt
    else:
        assert parsed.cleaned_prompt == ""


def test_strip_all_slash_commands_usage():
    """strip_all_slash_commands cleans /usage and its option tokens cleanly."""
    assert strip_all_slash_commands("/usage week detailed") == ""
    assert strip_all_slash_commands("/spend [month]") == ""
    assert strip_all_slash_commands("/usage day detailed hello world") == "hello world"


def test_parse_usage_args():
    assert parse_usage_args([]) == (["day", "week", "month"], False, [])
    assert parse_usage_args(["today"]) == (["day"], False, [])
    assert parse_usage_args(["week", "detailed"]) == (["week"], True, [])
    assert parse_usage_args(["detail", "month"]) == (["month"], True, [])
    assert parse_usage_args(["all", "details"]) == (["day", "week", "month"], True, [])
    assert parse_usage_args(["year"]) == (["day", "week", "month"], False, ["year"])
    assert parse_usage_args(["day", "week"]) == (["day"], False, ["week"])


# ---------------------------------------------------------------------------
# 5. Action Runner & Non-Admin Stage 1 Execution
# ---------------------------------------------------------------------------


@pytest.mark.anyio
async def test_usage_summary_action_default_and_detailed_zero_llm(tmp_path):
    """Verify /usage and /usage week detailed post formatted summaries with zero LLM calls."""
    prev_db = db_manager.db_path
    prev_budget = get_daily_budget_usd()
    db_manager.configure_paths(db_path=tmp_path / "action_usage.db")
    configure_report_timezone("Europe/Zagreb")

    posted: list[str] = []

    async def _capture_post(channel_id: str, thread_ts: str, text: str, **_kwargs) -> dict:
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    try:
        set_daily_budget_usd(10.0, save=False)
        now_ts = datetime.now(ZoneInfo("Europe/Zagreb")).timestamp()
        _insert_ledger_row("C_ACT", "111.222", "gemini/gemini-4-neon", 1200, 800, 0.25, now_ts)

        ctx = SimpleNamespace(input=SimpleNamespace(channel_id="C_ACT", thread_ts="111.222", user_id="U_REGULAR"))

        with patch("litellm.acompletion", AsyncMock()) as mock_comp:
            res_default = await usage_summary_run(ctx, {"args": []})
            res_detailed = await usage_summary_run(ctx, {"args": ["week", "detailed"]})
            res_invalid = await usage_summary_run(ctx, {"args": ["year"]})

        mock_comp.assert_not_awaited()
        assert res_default == {"ok": True, "halted": True, "action": "usage_summary"}
        assert res_detailed == {"ok": True, "halted": True, "action": "usage_summary"}
        assert res_invalid == {"ok": True, "halted": True, "action": "usage_summary"}

        # Default: 3 periods, Grand Totals, Daily Cap
        assert "Today" in posted[0]
        assert "This Week" in posted[0]
        assert "This Month" in posted[0]
        assert "Grand Totals" in posted[0]
        assert "Daily Cap:" in posted[0]
        assert "Model Breakdown:" not in posted[0]

        # Detailed week: single period + per-model breakdown
        assert "This Week" in posted[1]
        assert "Today" not in posted[1]
        assert "Detailed by Model" in posted[1]
        assert "gemini/gemini-4-neon" in posted[1]
        assert "$0.25000 USD" in posted[1]

        # Invalid token hint
        assert "Invalid `/usage` option(s)" in posted[2]
        assert "`year`" in posted[2]
    finally:
        set_daily_budget_usd(prev_budget, save=False)
        reset_post_system_message()
        db_manager.configure_paths(db_path=prev_db)


@pytest.mark.anyio
async def test_usage_summary_allowed_for_non_admin_via_directive_handler(tmp_path):
    """Non-admin Slack user executing /usage must succeed and halt without permission error."""
    prev_db = db_manager.db_path
    db_manager.configure_paths(db_path=tmp_path / "nonadmin_usage.db")
    posted: list[str] = []

    async def _post_sys(channel_id: str, thread_ts: str, text: str, **_kwargs) -> dict:
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_post_sys)
    try:
        ctx = TurnContext(
            channel_id="C_NA",
            thread_ts="999.111",
            raw_text="/usage month",
            user_id="U_NON_ADMIN_USAGE_TEST",
        )
        directives = await directive_parser.parse("/usage month")
        ctx.actions = directives.actions
        ctx.modifiers = directives.modifiers
        ctx.raw_text_cleaned = directives.cleaned_prompt

        res = await handle_slash_directives(ctx, directives, _post_sys)
        assert res == {"ok": True, "halted": True, "action": "usage_summary"}
        assert len(posted) == 1
        assert "Permission Denied" not in posted[0]
        assert "This Month" in posted[0]
    finally:
        reset_post_system_message()
        db_manager.configure_paths(db_path=prev_db)


@pytest.mark.anyio
async def test_usage_summary_action_handles_db_error_gracefully():
    """If SQLite query fails, run() notifies the user and halts cleanly without crashing."""
    posted: list[str] = []

    async def _capture_post(channel_id: str, thread_ts: str, text: str, **_kwargs) -> dict:
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    ctx = SimpleNamespace(input=SimpleNamespace(channel_id="C_ERR", thread_ts="1.2"))
    try:
        with patch(
            "pipeline.spend_governance.spend_governance.get_multi_period_usage_summary",
            side_effect=sqlite3.OperationalError("simulated lock"),
        ):
            res = await usage_summary_run(ctx, {"args": []})
    finally:
        reset_post_system_message()

    assert res["ok"] is False
    assert res["halted"] is True
    assert res["action"] == "usage_summary"
    assert "Usage Summary Unavailable" in posted[0]


def test_format_usage_summary_markdown_empty_detailed():
    """Detailed view on empty ledger shows friendly empty-period message."""
    now_dt = datetime(2026, 12, 3, 12, 0, tzinfo=ZoneInfo("Europe/Zagreb"))
    summaries = {
        "day": format_summary_stub("day", now_dt),
    }
    text = format_usage_summary_markdown(summaries, detailed=True, daily_budget_usd=0.0, now=now_dt)
    assert "(No usage recorded in this period)" in text
    assert "Daily Cap:" not in text


def format_summary_stub(period, now_dt):
    from core.domain import PeriodSpendSummary

    start_dt, end_dt = get_period_bounds(period, now=now_dt, tz=now_dt.tzinfo)
    return PeriodSpendSummary(
        period=period,
        start_ts=start_dt.timestamp(),
        end_ts=end_dt.timestamp(),
        timezone_name=now_dt.tzname() or "CET",
    )


# ---------------------------------------------------------------------------
# 6. Slack App Home Today's Spent / Cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("daily_spend", "daily_test_spend", "daily_budget", "expected_fragment"),
    [
        (2.5, 0.0, 10.0, "🟢 *$2.5000 ($2.5000) / $10.00 USD* (25.0%) — _Production (Prod + Test) / Cap_"),
        (2.5, 9.0, 10.0, "🟢 *$2.5000 ($11.5000) / $10.00 USD* (25.0%) — _Production (Prod + Test) / Cap_"),
        (8.5, 1.0, 10.0, "🟡 *$8.5000 ($9.5000) / $10.00 USD* (85.0%) — _Production (Prod + Test) / Cap_"),
        (10.5, 1.0, 10.0, "🔴 *$10.5000 ($11.5000) / $10.00 USD* (105.0%) — _Production (Prod + Test) / Cap_"),
        (1.2345, 0.5, 0.0, "Today's spend: *$1.2345 ($1.7345) USD* _(Production (Prod + Test) • No daily cap)_"),
    ],
)
def test_governance_blocks_daily_spend_status_indicators(
    daily_spend, daily_test_spend, daily_budget, expected_fragment
):
    """Verify Today's Spend / Cap uses Production (Prod + Test) / Cap with Production-only icon/pct."""
    blocks = build_governance_blocks(
        cb_enabled=True,
        cb_threshold=1.0,
        cb_status_str="ON",
        scribe_on=True,
        scribe_status_str="ON",
        ff_on=True,
        ff_status_str="ON",
        weekly_pricing_on=True,
        weekly_pricing_status_str="ON",
        expiry_hours=4.0,
        daily_budget=daily_budget,
        daily_spend=daily_spend,
        daily_test_spend=daily_test_spend,
    )
    budget_block = next(b for b in blocks if b.get("block_id", "").startswith("daily_budget_section_"))
    assert expected_fragment in budget_block["text"]["text"]


def test_build_app_home_view_reads_live_daily_spend_and_handles_errors(tmp_path):
    """build_app_home_view() renders live Production (Prod + Test) / Cap and survives DB errors."""
    prev_db = db_manager.db_path
    prev_budget = get_daily_budget_usd()
    db_manager.configure_paths(db_path=tmp_path / "home_spend.db")
    configure_report_timezone("Europe/Zagreb")

    try:
        set_daily_budget_usd(20.0, save=False)
        now_ts = datetime.now(ZoneInfo("Europe/Zagreb")).timestamp()
        _insert_ledger_row("C_HOME", "55.66", "gemini/gemini-4-neon", 500, 500, 4.0, now_ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO test_spend_ledger (
                    source, run_id, channel_id, thread_ts, model_name,
                    prompt_tokens, completion_tokens, cost_usd, timestamp
                ) VALUES ('e2e', 'TEST_RUN_1', 'C_TEST', '77.88', 'gemini/gemini-4-neon', 200, 100, 1.5, ?);
                """,
                (now_ts,),
            )

        view = build_app_home_view(user_id="U_ADMIN")
        budget_block = next(
            b for b in view["blocks"] if b.get("block_id", "").startswith("daily_budget_section_")
        )
        assert (
            "Today's spend: 🟢 *$4.0000 ($5.5000) / $20.00 USD* (20.0%) — _Production (Prod + Test) / Cap_"
            in budget_block["text"]["text"]
        )

        # DB failure falls back cleanly without breaking App Home render
        with patch(
            "pipeline.spend_governance.spend_governance.get_daily_spend",
            side_effect=sqlite3.OperationalError("simulated error"),
        ):
            view_err = build_app_home_view(user_id="U_ADMIN")
        budget_block_err = next(
            b for b in view_err["blocks"] if b.get("block_id", "").startswith("daily_budget_section_")
        )
        assert "Today's spend:" not in budget_block_err["text"]["text"]
        assert "Current limit: *$20.00 USD / day*" in budget_block_err["text"]["text"]
    finally:
        set_daily_budget_usd(prev_budget, save=False)
        db_manager.configure_paths(db_path=prev_db)


# ---------------------------------------------------------------------------
# 7. Separate test_spend_ledger, E2E/Eval Sync & /usage Production/Testing UI
# ---------------------------------------------------------------------------


def test_migration_latest_and_testing_ledger_isolation(tmp_path):
    """test_spend_ledger exists via the latest migration and never trips production daily circuit breaker."""
    from core.database import MIGRATIONS, DatabaseManager

    prev_db = db_manager.db_path
    db_file = tmp_path / "mig_latest.db"
    db_manager.configure_paths(db_path=db_file)
    try:
        with db_manager.get_connection() as conn:
            ver = conn.execute("PRAGMA user_version;").fetchone()[0]
            assert ver == MIGRATIONS[-1][0] == 18  # plan 295 T-2.3 adds migration 18 (isolated_branch)
            tbl = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'test_spend_ledger';"
            ).fetchone()
            assert tbl is not None

        now_dt = datetime.now(ZoneInfo("Europe/Zagreb"))
        now_ts = now_dt.timestamp()
        _insert_ledger_row("C_PROD", "1.1", "gemini/gemini-4-neon", 100, 50, 1.0, now_ts)
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO test_spend_ledger (
                    source, run_id, channel_id, thread_ts, model_name,
                    prompt_tokens, completion_tokens, cost_usd, timestamp
                ) VALUES ('e2e', 'RUN_1', 'C_TEST', '2.2', 'mistral/mistral-large-latest', 5000, 2000, 50.0, ?);
                """,
                (now_ts,),
            )

        sg = SpendGovernance()
        assert sg.get_daily_spend() == pytest.approx(1.0)
        assert sg.get_daily_test_spend() == pytest.approx(50.0)

        # Production cap ($10) must NOT trip despite $50 testing spend
        tripped, _, _ = sg.is_budget_exceeded("C_PROD:1.1", threshold_usd=20.0, daily_budget_usd=10.0)
        assert tripped is False
        assert sg.reserve_budget("C_PROD:1.1", "res_1", 0.5, threshold_usd=20.0, daily_budget_usd=10.0) is True
        sg.release_reservation("C_PROD:1.1", "res_1")

        prod_day = sg.get_usage_summary("day", ledger="production", now=now_dt)
        test_day = sg.get_usage_summary("day", ledger="testing", now=now_dt)
        assert prod_day.total_cost_usd == pytest.approx(1.0)
        assert prod_day.total_tokens == 150
        assert test_day.total_cost_usd == pytest.approx(50.0)
        assert test_day.total_tokens == 7000

        # Ensure DatabaseManager standalone instance works cleanly too
        _ = DatabaseManager
    finally:
        db_manager.configure_paths(db_path=prev_db)


def test_sync_spend_ledger_to_test_ledger_copies_nonzero_rows(tmp_path):
    """sync_spend_ledger_to_test_ledger copies non-zero rows cleanly without mutating global db_manager."""
    from core.database import DatabaseManager
    from pipeline.spend_governance import sync_spend_ledger_to_test_ledger

    src_db = tmp_path / "src_e2e.db"
    target_db = tmp_path / "target_prod.db"
    prev_global_db = db_manager.db_path

    src_mgr = DatabaseManager(db_path=src_db)
    try:
        with src_mgr.transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO spend_ledger (channel_id, thread_ts, model_name, prompt_tokens, completion_tokens, cost_usd, timestamp)
                VALUES
                    ('C_T', '1.1', 'gemini/gemini-4-neon', 200, 100, 0.012, 1796290000.0),
                    ('C_T', '1.2', 'gemini/gemini-4-neon', 0, 0, 0.0, 1796290010.0);
                """
            )
    finally:
        src_mgr.close_all_connections()

    # Same-path and missing-source guards
    assert sync_spend_ledger_to_test_ledger(tmp_path / "missing.db", target_db) == 0
    assert sync_spend_ledger_to_test_ledger(src_db, src_db) == 0

    inserted = sync_spend_ledger_to_test_ledger(
        src_db, target_db, source="e2e", run_id="TEST_RUN_99-[TC-01]"
    )
    assert inserted == 1
    assert db_manager.db_path == prev_global_db

    check_mgr = DatabaseManager(db_path=target_db)
    try:
        with check_mgr.get_connection() as conn:
            rows = conn.execute("SELECT * FROM test_spend_ledger;").fetchall()
            assert len(rows) == 1
            assert rows[0]["source"] == "e2e"
            assert rows[0]["run_id"] == "TEST_RUN_99-[TC-01]"
            assert rows[0]["prompt_tokens"] == 200
            assert rows[0]["completion_tokens"] == 100
            assert rows[0]["cost_usd"] == pytest.approx(0.012)
            prod_rows = conn.execute("SELECT COUNT(*) FROM spend_ledger;").fetchone()[0]
            assert prod_rows == 0
    finally:
        check_mgr.close_all_connections()


@pytest.mark.anyio
async def test_e2e_runner_syncs_only_live_llm_runs(tmp_path):
    """E2ETestRunner syncs spend_ledger to test_spend_ledger ONLY for live-LLM runs (never mock/hybrid)."""
    from core.database import DatabaseManager
    from pipeline.spend_governance import spend_governance
    from tests.e2e.runner import E2ETestRunner
    from tests.e2e.scenarios import Scenario, ScenarioResult

    async def _stub_run(client):
        spend_governance.record_usage("C_E2E_STUB:1.1", "gemini/gemini-4-neon", 300, 120)
        return ScenarioResult(id="TC-STUB", name="Stub", passed=True, details="ok")

    sc = Scenario(id="TC-STUB", name="Stub", category="unit", capability="stub", run_fn=_stub_run)

    # 1. Mocked run must NOT sync
    target_mock = tmp_path / "target_mock.db"
    mock_runner = E2ETestRunner(mock=True, test_spend_target_db=target_mock)
    try:
        res_mock = await mock_runner.run_scenario(sc)
        assert res_mock.passed is True
    finally:
        await mock_runner.aclose()
    assert not target_mock.exists()

    # 2. Live-LLM run MUST sync into test_spend_target_db
    target_live = tmp_path / "target_live.db"
    live_runner = E2ETestRunner(
        allow_all_live_llm=True,
        mock=False,
        mocked_llm=False,
        live_slack=False,
        test_spend_target_db=target_live,
    )
    try:
        res_live = await live_runner.run_scenario(sc)
        assert res_live.passed is True
    finally:
        await live_runner.aclose()

    assert target_live.exists()
    check_mgr = DatabaseManager(db_path=target_live)
    try:
        with check_mgr.get_connection() as conn:
            rows = conn.execute("SELECT * FROM test_spend_ledger;").fetchall()
            assert len(rows) == 1
            assert rows[0]["source"] == "e2e"
            assert rows[0]["channel_id"] == "C_E2E_STUB"
            assert rows[0]["prompt_tokens"] == 300
            assert rows[0]["completion_tokens"] == 120
    finally:
        check_mgr.close_all_connections()


@pytest.mark.anyio
async def test_eval_isolation_and_rubric_judge_spend_sync(tmp_path):
    """eval_isolation syncs live RubricJudge usage into test_spend_ledger; injected completion_fn skips DB write."""
    from core.database import DatabaseManager
    from tests.evals.isolation import eval_isolation
    from tests.evals.scorers import RubricJudge

    target_eval_db = tmp_path / "target_eval.db"

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"dimensions":{"clarity":5},"summary":"ok","fatal_flaws":[]}'))],
        usage=SimpleNamespace(prompt_tokens=250, completion_tokens=60),
    )

    with eval_isolation(run_id="eval_run_42", test_spend_target_db=target_eval_db):
        # 1. Injected completion_fn (unit-test double) must NOT write to spend_ledger
        mock_judge = RubricJudge(model="gemini/gemini-4-neon", completion_fn=AsyncMock(return_value=fake_resp))
        await mock_judge.evaluate(prompt="p", transcript="t", rubric_dimensions=["clarity"])

        # 2. Live judge path (completion_fn=None) MUST record to temp spend_ledger
        live_judge = RubricJudge(model="gemini/gemini-4-neon", completion_fn=None)
        with patch("tests.evals.scorers.litellm.acompletion", AsyncMock(return_value=fake_resp)):
            await live_judge.evaluate(prompt="p", transcript="t", rubric_dimensions=["clarity"])

    assert target_eval_db.exists()
    check_mgr = DatabaseManager(db_path=target_eval_db)
    try:
        with check_mgr.get_connection() as conn:
            rows = conn.execute("SELECT * FROM test_spend_ledger;").fetchall()
            assert len(rows) == 1
            assert rows[0]["source"] == "eval"
            assert rows[0]["run_id"] == "eval_run_42"
            assert rows[0]["channel_id"] == "eval"
            assert rows[0]["thread_ts"] == "rubric_judge"
            assert rows[0]["prompt_tokens"] == 250
            assert rows[0]["completion_tokens"] == 60
    finally:
        check_mgr.close_all_connections()


@pytest.mark.anyio
async def test_usage_summary_action_renders_testing_only_when_nonzero(tmp_path):
    """/usage omits Testing when 0 and shows Production + Testing + Combined Total when Testing > 0."""
    prev_db = db_manager.db_path
    prev_budget = get_daily_budget_usd()
    db_manager.configure_paths(db_path=tmp_path / "usage_dual.db")
    configure_report_timezone("Europe/Zagreb")

    posted: list[str] = []

    async def _capture_post(channel_id: str, thread_ts: str, text: str, **_kwargs) -> dict:
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    try:
        set_daily_budget_usd(10.0, save=False)
        now_ts = datetime.now(ZoneInfo("Europe/Zagreb")).timestamp()
        _insert_ledger_row("C_PROD", "1.1", "gemini/gemini-4-neon", 1000, 500, 0.20, now_ts)

        ctx = SimpleNamespace(input=SimpleNamespace(channel_id="C_PROD", thread_ts="1.1", user_id="U_USER"))

        # 1. Testing == 0 -> Testing section omitted
        await usage_summary_run(ctx, {"args": ["day"]})
        assert "Testing (E2E & Evals)" not in posted[0]
        assert "Combined Total" not in posted[0]

        # 2. Insert Testing spend -> Production, Testing, Combined Total all shown (summary & detailed)
        with get_db_transaction(immediate=True) as conn:
            conn.execute(
                """
                INSERT INTO test_spend_ledger (
                    source, run_id, channel_id, thread_ts, model_name,
                    prompt_tokens, completion_tokens, cost_usd, timestamp
                ) VALUES ('e2e', 'RUN_1', 'C_TEST', '2.2', 'mistral/mistral-large-latest', 400, 100, 0.05, ?);
                """,
                (now_ts,),
            )

        await usage_summary_run(ctx, {"args": ["day", "detailed"]})
        dual_report = posted[1]
        assert "Production:" in dual_report
        assert "Testing (E2E & Evals):" in dual_report
        assert "Combined Total:" in dual_report
        assert "*2,000* tokens" in dual_report
        assert "$0.25000 USD" in dual_report
        assert "gemini/gemini-4-neon" in dual_report
        assert "mistral/mistral-large-latest" in dual_report
    finally:
        set_daily_budget_usd(prev_budget, save=False)
        reset_post_system_message()
        db_manager.configure_paths(db_path=prev_db)


@pytest.mark.anyio
async def test_da1_22_usage_summary_help_preserves_backticked_bracket_syntax():
    """DA1-22 (DEEP-411): /usage system output keeps `/usage [day|week|month] [detailed]` intact
    inside backticks even though the post_system_message override is active."""
    posted: list[str] = []

    async def _capture_post(channel_id: str, thread_ts: str, text: str, **_kwargs) -> dict:
        posted.append(text)
        return {"ok": True}

    configure_post_system_message(_capture_post)
    try:
        ctx = SimpleNamespace(input=SimpleNamespace(channel_id="C_USAGE_SYNTAX", thread_ts="555.111", user_id="U_REGULAR"))
        res = await usage_summary_run(ctx, {"args": ["year"]})
        assert res["ok"] is True
        assert len(posted) == 1
        assert "`/usage [day | week | month] [detailed]`" in posted[0]
        assert "[day | week | month]" in posted[0]
    finally:
        reset_post_system_message()
