"""Shared fail-closed LLM guard scope for pytest conftest fixtures (DEEP-416 / T-4.2).

Lives in its own module (not in a conftest.py) so both tests/conftest.py and
tests/e2e/conftest.py can import it without a pytest conftest module-name collision.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from core.llm_utils import configure_default_llm_guard, reset_default_llm_guard


@contextmanager
def fail_closed_llm_guard_scope() -> Iterator[list[str]]:
    """
    Installs the fail-closed default LLM guard for the duration of the block: any unmocked
    live LLM call (litellm.acompletion without configure_llm_completion_fn) raises
    RuntimeError instead of hitting the network. Yields the list of recorded hits and,
    on exit, resets the guard and asserts zero unmocked hits were recorded.
    """
    unmocked_hits: list[str] = []

    def _fail_closed_llm_guard(*, agent_key: str = "unknown", kwargs: dict | None = None) -> None:
        model = (kwargs or {}).get("model", "<unspecified>")
        unmocked_hits.append(f"{agent_key}(model={model})")
        raise RuntimeError(
            f"Real LLM API call blocked during pytest run (agent={agent_key}, model={model}): "
            "mock litellm.acompletion, configure_llm_completion_fn(...), or configure_intent_extractor(...) first."
        )

    configure_default_llm_guard(_fail_closed_llm_guard)
    try:
        yield unmocked_hits
    finally:
        reset_default_llm_guard()
        assert not unmocked_hits, (
            f"Test attempted {len(unmocked_hits)} unmocked live LLM call(s): {unmocked_hits}"
        )
