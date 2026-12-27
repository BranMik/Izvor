"""DEEP-416 (T-4.2): the fail-closed live-LLM guard must stay installed when the E2E suite
runs in offline mock mode (`pytest tests/e2e/ --mock` or E2E_MOCK=1), and must be lifted
cleanly for live E2E runs. Run with: pytest tests/e2e/test_mock_guard.py --mock"""

from __future__ import annotations

import asyncio
import os

import pytest


def _mock_mode_requested(request) -> bool:
    mock_opt = (
        request.config.getoption("mock")
        if hasattr(request.config, "getoption")
        else False
    )
    mock_env = os.getenv("E2E_MOCK", "0").strip().lower()
    return bool(mock_opt) or mock_env in ("1", "true", "yes")


async def _unmocked_llm_call():
    import litellm

    from core.llm_utils import execute_llm_with_retry

    await execute_llm_with_retry(
        func=litellm.acompletion,
        kwargs={"model": "gemini/gemini-3.8-flash", "messages": [{"role": "user", "content": "ping"}]},
        agent_key="mock_guard_probe",
        thread_key=("C_MOCK_GUARD", "1"),
    )


def test_t4_2_mock_mode_installs_fail_closed_guard(request) -> None:
    """Positive: under --mock the E2E conftest keeps the fail-closed default guard installed."""
    if not _mock_mode_requested(request):
        pytest.skip("requires --mock / E2E_MOCK=1")
    from core.llm_utils import get_default_llm_guard

    assert get_default_llm_guard() is not None


def test_t4_2_mock_mode_blocks_unmocked_llm_call_without_touching_litellm(
    request, guard_unmocked_llm_calls_for_tests
) -> None:
    """Negative: under --mock, execute_llm_with_retry on unmocked litellm.acompletion raises
    RuntimeError from the fail-closed guard (never reaching the network)."""
    if not _mock_mode_requested(request):
        pytest.skip("requires --mock / E2E_MOCK=1")
    from core.llm_utils import reset_llm_completion_fn

    reset_llm_completion_fn()  # ensure no completion override is installed for this probe
    with pytest.raises(RuntimeError, match="Real LLM API call blocked"):
        asyncio.run(_unmocked_llm_call())
    assert len(guard_unmocked_llm_calls_for_tests) == 1
    assert "mock_guard_probe" in guard_unmocked_llm_calls_for_tests[0]
    # The guard recorded the hit before raising; clear it so the fixture teardown assert stays green.
    guard_unmocked_llm_calls_for_tests.clear()


def test_t4_2_live_mode_resets_default_guard_cleanly(request) -> None:
    """Positive: when --mock is NOT requested and E2E_MOCK is unset, tests/e2e/conftest.py
    lifts the fail-closed guard for live E2E runs (guard is None during the test)."""
    if _mock_mode_requested(request):
        pytest.skip("live-mode only (no --mock / E2E_MOCK)")
    from core.llm_utils import get_default_llm_guard

    assert get_default_llm_guard() is None
