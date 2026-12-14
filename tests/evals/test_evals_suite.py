from __future__ import annotations

import pytest

from tests.evals.reporting import save_report
from tests.evals.runner import DEFAULT_RESULTS_DIR, EvalRunner
from tests.evals.suites import ALL_SUITES


@pytest.mark.anyio
@pytest.mark.parametrize("suite_name", ALL_SUITES)
async def test_eval_suite(suite_name: str, request, isolate_database_for_tests):
    """Executes each live AI evaluation suite via pytest tests/evals/test_evals_suite.py."""
    raw_case = request.config.getoption("eval_case") if hasattr(request.config, "getoption") else None
    max_cost = (
        float(request.config.getoption("eval_max_cost_usd"))
        if hasattr(request.config, "getoption")
        else 1.00
    )
    judge_model = (
        request.config.getoption("eval_judge_model")
        if hasattr(request.config, "getoption")
        else None
    )
    judge_timeout = (
        request.config.getoption("eval_judge_timeout")
        if hasattr(request.config, "getoption")
        else None
    )
    live_slack = (
        bool(request.config.getoption("eval_live_slack"))
        if hasattr(request.config, "getoption")
        else False
    )
    live_channel = (
        request.config.getoption("eval_channel")
        if hasattr(request.config, "getoption")
        else None
    )
    pacing = (
        request.config.getoption("eval_pacing")
        if hasattr(request.config, "getoption")
        else None
    )
    base_settings_only = (
        bool(request.config.getoption("eval_base_settings_only"))
        if hasattr(request.config, "getoption")
        else False
    )
    case_ids = {c.strip().upper() for c in str(raw_case).split(",") if c.strip()} if raw_case else None

    runner = EvalRunner(
        suites=[suite_name],
        case_ids=case_ids,
        judge_model=judge_model,
        judge_timeout_seconds=judge_timeout,
        max_cost_usd=max_cost,
        results_dir=DEFAULT_RESULTS_DIR,
        live_slack=live_slack,
        live_channel_id=live_channel,
        pacing=pacing,
        # DA1-21: None lets eval_isolation auto-decide (base-only under pytest by default);
        # --eval-base-settings-only forces False explicitly.
        include_custom_settings=(False if base_settings_only else None),
        # DA1-21: under pytest, route any live spend sync into the isolated per-test DB
        # instead of the canonical data/izvor.db.
        test_spend_target_db=isolate_database_for_tests,
    )
    report = await runner.run()
    _json_path, _md_path, _transcripts_path = save_report(report, DEFAULT_RESULTS_DIR)

    assert not report.budget_halted, (
        f"Eval suite '{suite_name}' halted by budget cap (${max_cost:.2f})"
    )
    summary = report.suites.get(suite_name)
    assert summary is not None
    if summary.cases:
        assert summary.mean_score >= 0.5, (
            f"Suite '{suite_name}' mean_score={summary.mean_score:.4f} below minimum floor 0.50"
        )

