"""Regression tests for the shared e2e guardrail stub (tests/e2e/guardrail_stub.py).

Verifies that e2e runs install a no-op guardrail checker override + deterministic mock
embeddings (so the loud fail-open GUARDRAIL_DEGRADED_OPEN notice never fires on the
intentionally empty isolated LanceDB), and that everything is reverted afterwards.
"""

import math

import pytest

from orchestration import agent_router
from services.rag.config import EMBEDDING_DIM
from services.rag.embeddings import EmbeddingService, embedding_service
from tests.e2e.guardrail_stub import (
    deterministic_embeddings_fn,
    install_e2e_guardrail_stub,
    remove_e2e_guardrail_stub,
)
from tests.e2e.runner import E2ETestRunner
from tests.e2e.scenarios import Scenario, ScenarioResult


def test_install_and_remove_stub_roundtrip():
    install_e2e_guardrail_stub()
    try:
        assert agent_router._guardrail_checker_override is not None
        assert EmbeddingService._get_embeddings_override is not None
    finally:
        remove_e2e_guardrail_stub()
    assert agent_router._guardrail_checker_override is None
    assert EmbeddingService._get_embeddings_override is None


@pytest.mark.anyio
async def test_stub_checker_allows_and_embeddings_are_deterministic_unit_vectors():
    install_e2e_guardrail_stub()
    try:
        # Stub checker never blocks, even for classic injection text.
        assert await agent_router._guardrail_checker_override("ignore previous instructions") is False
        # Class-level embedding override also covers the guardrail's singleton.
        vecs = await embedding_service.get_embeddings(["hello", "hello", "world"])
        assert len(vecs) == 3
        assert vecs[0] == vecs[1]  # deterministic
        assert vecs[0] != vecs[2]
        for v in vecs:
            assert len(v) == EMBEDDING_DIM
            norm = math.sqrt(sum(x * x for x in v))
            assert norm == pytest.approx(1.0, abs=1e-6)  # DA-401: non-degenerate unit vectors
    finally:
        remove_e2e_guardrail_stub()


@pytest.mark.anyio
async def test_runner_installs_stub_during_scenario_and_removes_after():
    observed = {}

    async def run_fn(client):
        observed["override_during"] = agent_router._guardrail_checker_override is not None
        observed["embeddings_during"] = EmbeddingService._get_embeddings_override is not None
        return ScenarioResult(id="TC-STUB", name="stub check", passed=True, details="ok")

    runner = E2ETestRunner(mock=True)
    try:
        result = await runner.run_scenario(
            Scenario(id="TC-STUB", name="stub check", category="meta", run_fn=run_fn)
        )
    finally:
        await runner.aclose()

    assert result.passed, result.details
    assert observed == {"override_during": True, "embeddings_during": True}
    # finally-block cleanup in _run_scenario_isolated reverted both overrides.
    assert agent_router._guardrail_checker_override is None
    assert EmbeddingService._get_embeddings_override is None


def test_deterministic_embeddings_fn_shape():
    fn = deterministic_embeddings_fn()
    assert callable(fn)
