"""
Pytest integration for E2E Hybrid Simulation Test Suite.
Allows running the scenarios via `pytest tests/e2e/test_e2e_suite.py`.
Collects all scenarios from `ALL_SCENARIOS` and executes them using `E2ETestRunner`.
Default mode executes with live LLMs; pass `--mock` (or `E2E_MOCK=1`) for offline simulation.
"""

import os

import pytest

from tests.e2e.runner import E2ETestRunner
from tests.e2e.scenarios import ALL_SCENARIOS, Scenario


@pytest.mark.anyio
@pytest.mark.parametrize("scenario", ALL_SCENARIOS, ids=[s.id for s in ALL_SCENARIOS])
async def test_scenario(scenario: Scenario, request, isolate_database_for_tests):
    mock_opt = (
        request.config.getoption("mock")
        if hasattr(request.config, "getoption")
        else False
    )
    mock_env = os.getenv("E2E_MOCK", "0").strip().lower()
    mock = mock_opt or (mock_env in ("1", "true", "yes"))

    llm_opt = (
        request.config.getoption("hybrid_mocked_llm")
        if hasattr(request.config, "getoption")
        else False
    )
    llm_env = os.getenv("E2E_HYBRID_MOCKED_LLM", "0").strip().lower()
    mocked_llm = llm_opt or (llm_env in ("1", "true", "yes"))

    # DA1-21: under pytest, route any live spend sync into the isolated per-test DB
    # instead of the canonical data/izvor.db.
    runner = E2ETestRunner(
        mock=mock,
        mocked_llm=mocked_llm,
        test_spend_target_db=isolate_database_for_tests,
    )
    try:
        result = await runner.run_scenario(scenario)
    finally:
        await runner.aclose()
    assert result.passed, f"{scenario.id} ({scenario.name}) failed: {result.details}"
