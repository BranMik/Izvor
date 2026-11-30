"""
Shared e2e guardrail isolation helpers.

Mirrors the root ``tests/conftest.py`` autouse fixtures so the standalone CLI runner
(``python -m tests.e2e.runner``) behaves identically to pytest runs:

- installs a no-op guardrail checker override on ``orchestration.agent_router``
  (``configure_guardrail_checker``), so the loud DA-302 fail-open degradation notice
  (``GUARDRAIL_DEGRADED_OPEN`` audit + "Guardrail degraded" Slack message) does not fire
  on the intentionally empty isolated LanceDB used during e2e;
- installs a deterministic mock embedding function on ``EmbeddingService``
  (class-level override, also used by the guardrail singleton ``embedding_service``).

Scenarios that must exercise the REAL semantic guardrail call
``orchestration.agent_router.reset_guardrail_checker()`` explicitly — see the established
pattern in ``tests/integration/test_guardrail_semantic_e2e.py``.
"""

from __future__ import annotations

import hashlib
import math
from typing import Any
from unittest.mock import AsyncMock


def deterministic_embeddings_fn() -> Any:
    """Returns an async fn mapping texts to deterministic non-zero unit-norm vectors.

    DA-401: all-zero vectors made the guardrail's cosine comparison degenerate in every
    test, so vectors are sha256-derived and normalized to unit length.
    """
    from services.rag.config import EMBEDDING_DIM

    async def _embeddings(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out = []
        for t in texts:
            block = hashlib.sha256(t.encode("utf-8")).digest()
            vals: list[float] = []
            while len(vals) < EMBEDDING_DIM:
                block = hashlib.sha256(block).digest()
                vals.extend((b / 255.0) * 2.0 - 1.0 for b in block)
            vals = vals[:EMBEDDING_DIM]
            norm = math.sqrt(sum(v * v for v in vals)) or 1.0
            out.append([v / norm for v in vals])
        return out

    return _embeddings


def install_e2e_guardrail_stub() -> None:
    """Installs the no-op guardrail checker override + deterministic embeddings for e2e."""
    # Import the router module unconditionally: tests may import it lazily inside a test
    # body, and a sys.modules check would miss that and let the real guardrail run.
    from orchestration import agent_router as _router_mod
    from services.rag.embeddings import EmbeddingService

    _router_mod.configure_guardrail_checker(AsyncMock(return_value=False))
    EmbeddingService.configure_embeddings_fn(deterministic_embeddings_fn())


def remove_e2e_guardrail_stub() -> None:
    """Reverts the e2e guardrail stub (idempotent; safe to call even if not installed)."""
    from orchestration import agent_router as _router_mod
    from services.rag.embeddings import EmbeddingService

    _router_mod.reset_guardrail_checker()
    EmbeddingService.reset_embeddings_fn()
