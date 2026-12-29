"""Shared fail-closed LLM guard scope for pytest conftest fixtures (DEEP-416 / T-4.2).

Lives in its own module (not in a conftest.py) so both tests/conftest.py and
tests/e2e/conftest.py can import it without a pytest conftest module-name collision.
"""

from __future__ import annotations

import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from core.llm_utils import configure_default_llm_guard, reset_default_llm_guard

# Stash key used to share the per-test unmocked-hit list between the autouse fixture
# (which populates it) and the pytest_runtest_call hookwrapper (which surfaces hits
# as a call-phase FAILED instead of a teardown ERROR).
UNMOCKED_LLM_HITS_KEY: pytest.StashKey[list[str]] = pytest.StashKey()

# Module stems whose frames are infrastructure, not the test's own call site.
_SKIP_FRAME_STEMS: frozenset[str] = frozenset({
    "_llm_guard_helper",
    "llm_utils",
    "contextlib",
    "traceback",
})

# Stdlib package directory names whose frames are infrastructure.
_SKIP_FRAME_PACKAGES: tuple[str, ...] = ("asyncio", "unittest", "concurrent")


def _should_skip_frame(filename: str) -> bool:
    normalized = filename.replace("\\", "/")
    basename = normalized.rsplit("/", 1)[-1]
    stem = basename[:-3] if basename.endswith(".py") else basename
    if stem in _SKIP_FRAME_STEMS:
        return True
    return any(f"/{pkg}/" in normalized for pkg in _SKIP_FRAME_PACKAGES)


def _extract_caller_site() -> str:
    """Walks the stack backwards past guard/llm_utils/stdlib frames to find the
    test's own call site, returning "relpath:lineno in funcname" (fallback "<unknown>")."""
    try:
        stack = traceback.extract_stack()
    except Exception:
        return "<unknown>"
    project_root = Path(__file__).resolve().parents[1]
    for frame in reversed(stack):
        if _should_skip_frame(frame.filename):
            continue
        try:
            display = Path(frame.filename).resolve().relative_to(project_root).as_posix()
        except ValueError:
            display = frame.filename.replace("\\", "/").rsplit("/", 1)[-1]
        return f"{display}:{frame.lineno} in {frame.name}"
    return "<unknown>"


def report_unmocked_llm_hits_after_call(item: pytest.Item, outcome) -> None:
    """Called from the pytest_runtest_call hookwrapper after the test body finishes.

    If unmocked LLM hits were recorded during the call phase:
    - When the test body swallowed the RuntimeError and appeared to pass, fail the test
      cleanly in the call phase via pytest.fail (surfacing as FAILED, not teardown ERROR).
    - When the test body already failed for another reason, attach the hits as a report
      section without masking the primary failure.
    In both cases the shared hits list is cleared so the fixture's finally-block assert
    does not raise a duplicate teardown ERROR.
    """
    hits = item.stash.get(UNMOCKED_LLM_HITS_KEY, None)
    if not hits:
        return
    snapshot = list(hits)
    hits.clear()
    if outcome.excinfo is None:
        pytest.fail(
            f"Test attempted {len(snapshot)} unmocked live LLM call(s): {snapshot}",
            pytrace=False,
        )
    else:
        item.add_report_section("call", "unmocked_llm_calls", "\n".join(snapshot))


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
        caller_site = _extract_caller_site()
        unmocked_hits.append(f"{agent_key}(model={model}) at {caller_site}")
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
