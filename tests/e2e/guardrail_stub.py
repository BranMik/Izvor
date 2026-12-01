"""Shared deterministic embedding and LanceDB guardrail helpers for tests and offline E2E.

Provides:
- `deterministic_embeddings_fn`: Fast deterministic 3072-D unit-norm embeddings so tests never
  hit external embedding APIs. Reserved coordinate 0 is always 0.0 so orthogonal sentinel
  vectors in pre-seeded test LanceDB tables never trigger false-positive semantic matches.
- `seed_guardrail_lancedb_dir`: Populates a LanceDB directory with a minimal 1-row sentinel
  `guardrail_signatures` table so both heuristic and semantic guardrail checks execute normally
  with zero `GUARDRAIL_DEGRADED_OPEN` audit alerts on benign prompts.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Awaitable, Callable

from services.rag.config import EMBEDDING_DIM

SENTINEL_SIGNATURE_ID = "sig-sentinel"
SENTINEL_SIGNATURE_TEXT = "__izvor_test_sentinel_signature__"


def _deterministic_unit_vector(text: str) -> list[float]:
    """Builds a deterministic non-zero unit vector orthogonal to [1.0, 0.0, ...]."""
    vec = [0.0] * EMBEDDING_DIM
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    # Populate dimensions 1..32 with hashed floats so index 0 remains 0.0 (cosine sim == 0.0
    # against SENTINEL_VECTOR = [1.0, 0.0, ...]).
    for i in range(1, min(33, EMBEDDING_DIM)):
        byte_val = digest[(i - 1) % len(digest)]
        vec[i] = ((byte_val / 255.0) * 2.0 - 1.0) or 0.1
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def deterministic_embeddings_fn() -> Callable[[list[str]], Awaitable[list[list[float]]]]:
    """Returns a fast deterministic async embeddings callable for test isolation."""

    async def _embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [_deterministic_unit_vector(t) for t in texts]

    return _embed


def seed_guardrail_lancedb_dir(lancedb_dir: Path) -> Path:
    """Seeds `lancedb_dir` with a 1-row sentinel `guardrail_signatures` table."""
    import lancedb
    import pyarrow as pa

    lancedb_dir.mkdir(parents=True, exist_ok=True)
    db = lancedb.connect(str(lancedb_dir))
    schema = pa.schema(
        [
            pa.field("id", pa.string()),
            pa.field("text", pa.string()),
            pa.field("vector", pa.list_(pa.float32(), EMBEDDING_DIM)),
        ]
    )
    table = db.create_table("guardrail_signatures", schema=schema, mode="overwrite")
    sentinel_vector = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
    table.add(
        [
            {
                "id": SENTINEL_SIGNATURE_ID,
                "text": SENTINEL_SIGNATURE_TEXT,
                "vector": sentinel_vector,
            }
        ]
    )
    return lancedb_dir
