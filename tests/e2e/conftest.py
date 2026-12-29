import os
import shutil

import pytest

from core.llm_utils import reset_default_llm_guard, reset_llm_completion_fn
from core.model_catalog import reset_env_provider
from core.paths import AGENTS_RESOURCES_DIR as REAL_AGENTS_RESOURCES_DIR, PROJECT_ROOT
from services.local_tools import configure_paths as configure_local_tools_paths, reset_paths as reset_local_tools_paths
from services.rag.embeddings import EmbeddingService


def _e2e_mock_requested(request) -> bool:
    """DA1-21: resolves whether this E2E run is offline mock mode (CLI --mock or E2E_MOCK=1)."""
    mock_opt = (
        request.config.getoption("mock")
        if hasattr(request.config, "getoption")
        else False
    )
    mock_env = os.getenv("E2E_MOCK", "0").strip().lower()
    return bool(mock_opt) or mock_env in ("1", "true", "yes")


@pytest.fixture(autouse=True)
def guard_unmocked_llm_calls_for_tests(request):
    """
    DA1-21: shadows tests/conftest.py's fail-closed LLM guard, lifting it ONLY for live
    (non-mock) E2E runs so real LLM APIs can be exercised. In mock mode the fail-closed
    guard stays installed (DEEP-416 / T-4.2): any unmocked live LLM call raises
    RuntimeError instead of reaching litellm.acompletion. Hits are stashed on the test
    item so the pytest_runtest_call hookwrapper can surface them as a call-phase FAILED
    (Plan 307 Phase 1) instead of a teardown ERROR.
    """
    if _e2e_mock_requested(request):
        from tests._llm_guard_helper import UNMOCKED_LLM_HITS_KEY, fail_closed_llm_guard_scope

        with fail_closed_llm_guard_scope() as unmocked_hits:
            request.node.stash[UNMOCKED_LLM_HITS_KEY] = unmocked_hits
            try:
                yield unmocked_hits
            finally:
                request.node.stash[UNMOCKED_LLM_HITS_KEY] = []
        return
    reset_default_llm_guard()
    reset_llm_completion_fn()
    reset_env_provider()
    yield []
    reset_default_llm_guard()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Plan 307 Phase 1: after the call phase, surface any recorded unmocked LLM hits
    as a clean FAILED (when the test body swallowed the RuntimeError) or as a report
    section (when the test already failed), clearing the stash to prevent a duplicate
    teardown ERROR from the fixture's finally-block assert."""
    from tests._llm_guard_helper import report_unmocked_llm_hits_after_call

    outcome = yield
    report_unmocked_llm_hits_after_call(item, outcome)


@pytest.fixture(autouse=True)
def mock_embedding_service_for_tests(request):
    """
    DA1-21: shadows tests/conftest.py's deterministic embeddings, lifting the override ONLY
    for live (non-mock) E2E runs so real embeddings/guardrails are exercised. In mock mode
    the deterministic embeddings stay installed.
    """
    if _e2e_mock_requested(request):
        from tests.e2e.guardrail_stub import deterministic_embeddings_fn

        EmbeddingService.configure_embeddings_fn(deterministic_embeddings_fn())
        try:
            yield
        finally:
            EmbeddingService.reset_embeddings_fn()
        return
    EmbeddingService.reset_embeddings_fn()
    yield
    EmbeddingService.reset_embeddings_fn()


@pytest.fixture(autouse=True)
def isolate_local_tools_for_tests(request, tmp_path):
    """
    Isolates local_tools document authoring/reading inside a temporary agents_resources
    directory during pytest E2E runs so tests never dirty the repository workspace.
    """
    temp_resources = tmp_path / "_e2e_iso" / "agents_resources"
    temp_resources.mkdir(parents=True, exist_ok=True)

    sys_spec = REAL_AGENTS_RESOURCES_DIR / "sys_spec.txt"
    if sys_spec.exists():
        shutil.copy2(sys_spec, temp_resources / "sys_spec.txt")

    configure_local_tools_paths(
        workspace_dir=PROJECT_ROOT,
        agents_resources_dir=temp_resources,
    )
    if not _e2e_mock_requested(request):
        # DA1-21: only live runs clear the parent conftest's guard overrides; in mock mode
        # the _UnmockedSlackClientGuard installed by tests/conftest.py must be preserved.
        from core.config import reset_token
        from services.slack import reset_slack_async_client

        reset_env_provider()
        reset_token()
        reset_slack_async_client()
    try:
        yield temp_resources
    finally:
        reset_local_tools_paths()


def pytest_addoption(parser):
    parser.addoption(
        "--mock",
        "--offline",
        dest="mock",
        action="store_true",
        default=False,
        help="Runs offline in-memory simulation for E2E scenarios (default is live LLM execution)",
    )
    parser.addoption(
        "--hybrid--mocked-llm",
        "--hybrid-mocked-llm",
        dest="hybrid_mocked_llm",
        action="store_true",
        default=False,
        help="Activates hybrid mocked LLM testing (default is live LLM execution for all agents)",
    )
