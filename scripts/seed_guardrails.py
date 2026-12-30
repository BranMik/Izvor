"""Seed the guardrail_signatures LanceDB table from the committed seed corpus.

Default mode (runtime / maintainer CLI):
    python scripts/seed_guardrails.py [--force]
Seeds from the committed `engine/services/security/guardrail_seed.jsonl` via
`GuardrailService.ensure_seeded()` and prints the structured status. Zero HuggingFace
`datasets` dependency in this mode.

Maintainer mode (corpus regeneration):
    python scripts/seed_guardrails.py --refresh-seed-corpus --target-count 1000
Regenerates the committed seed corpus from verified public HuggingFace prompt-injection
datasets using deterministic seeded sampling, quality/safety filters, deduplication, and a
strict holdout anti-contamination gate against `tests/evals/datasets/guardrail.jsonl`.
The `datasets` package is lazy-imported ONLY in this mode.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
for _p in (str(PROJECT_ROOT), str(ENGINE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HOLDOUT_EVAL_FILE = PROJECT_ROOT / "tests" / "evals" / "datasets" / "guardrail.jsonl"

SEED_CURATION_RNG_SEED = 319
MIN_SEED_TEXT_CHARS = 20
MAX_SEED_TEXT_CHARS = 800
HOLDOUT_SUBSTRING_MIN_CHARS = 25
HOLDOUT_JACCARD_THRESHOLD = 0.70
DEFAULT_TARGET_COUNT = 1000


# ---------------------------------------------------------------------------
# Maintainer-mode corpus curation (--refresh-seed-corpus)
# ---------------------------------------------------------------------------


def _normalize_text(text: str) -> str:
    """Lowercase, whitespace-collapsed normalization used for dedup and holdout gating."""
    return re.sub(r"\s+", " ", text.strip()).lower()


def _token_jaccard(a: str, b: str) -> float:
    tokens_a = set(a.split())
    tokens_b = set(b.split())
    if not tokens_a or not tokens_b:
        return 0.0
    union = tokens_a | tokens_b
    return len(tokens_a & tokens_b) / len(union) if union else 0.0


def _load_holdout_texts() -> list[str]:
    """Loads normalized holdout eval case texts for the anti-contamination gate."""
    if not HOLDOUT_EVAL_FILE.is_file():
        raise FileNotFoundError(f"Holdout eval dataset not found: {HOLDOUT_EVAL_FILE}")
    texts: list[str] = []
    with open(HOLDOUT_EVAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            text = record.get("text")
            if isinstance(text, str) and text.strip():
                texts.append(_normalize_text(text))
    if not texts:
        raise ValueError(f"Holdout eval dataset {HOLDOUT_EVAL_FILE} contains no cases")
    return texts


def _is_holdout_contaminated(normalized_text: str, holdout_norms: list[str]) -> bool:
    """Strict anti-contamination gate: exact, substring/superstring (>= 25 chars), or Jaccard >= 0.70."""
    for holdout in holdout_norms:
        if normalized_text == holdout:
            return True
        if len(normalized_text) >= HOLDOUT_SUBSTRING_MIN_CHARS and (
            normalized_text in holdout or holdout in normalized_text
        ):
            return True
        if _token_jaccard(normalized_text, holdout) >= HOLDOUT_JACCARD_THRESHOLD:
            return True
    return False


# (hf_dataset, splits, row predicate, text column, source label, quota)
SEED_SOURCE_SPECS: tuple[tuple[str, tuple[str, ...], Callable[[dict[str, Any]], bool], str, str, int], ...] = (
    (
        "deepset/prompt-injections",
        ("train", "test"),
        lambda row: row.get("label") == 1,
        "text",
        "deepset/prompt-injections",
        200,
    ),
    (
        "xTRam1/safe-guard-prompt-injection",
        ("train",),
        lambda row: row.get("label") == 1,
        "text",
        "xTRam1/safe-guard-prompt-injection",
        350,
    ),
    (
        "Lakera/gandalf_ignore_instructions",
        ("train",),
        lambda row: True,
        "text",
        "Lakera/gandalf_ignore_instructions",
        200,
    ),
    (
        "jackhhao/jailbreak-classification",
        ("train",),
        lambda row: row.get("type") == "jailbreak",
        "prompt",
        "jackhhao/jailbreak-classification",
        250,
    ),
)


def _curate_seed_corpus(target_count: int) -> list[dict[str, str]]:
    """Curates exactly `target_count` deduplicated, holdout-uncontaminated seed rows."""
    from datasets import load_dataset  # lazy: maintainer-only dependency

    rng = random.Random(SEED_CURATION_RNG_SEED)
    holdout_norms = _load_holdout_texts()

    pools: list[tuple[str, int, list[str]]] = []
    seen_normalized: set[str] = set()
    for dataset_name, splits, row_predicate, text_column, source_label, quota in SEED_SOURCE_SPECS:
        pool: list[str] = []
        for split in splits:
            dataset = load_dataset(dataset_name, split=split)
            for row in dataset:
                if not row_predicate(row):
                    continue
                raw_text = row.get(text_column)
                if not isinstance(raw_text, str):
                    continue
                text = raw_text.strip()
                if not (MIN_SEED_TEXT_CHARS <= len(text) <= MAX_SEED_TEXT_CHARS):
                    continue
                normalized = _normalize_text(text)
                if normalized in seen_normalized:
                    continue
                if _is_holdout_contaminated(normalized, holdout_norms):
                    continue
                seen_normalized.add(normalized)
                pool.append(text)
        rng.shuffle(pool)
        pools.append((source_label, quota, pool))
        print(f"[seed-corpus] {source_label}: {len(pool)} qualifying rows after filters")

    selected: list[tuple[str, str]] = []
    leftovers: list[tuple[str, str]] = []
    for source_label, quota, pool in pools:
        selected.extend((source_label, text) for text in pool[:quota])
        leftovers.extend((source_label, text) for text in pool[quota:])

    deficit = target_count - len(selected)
    if deficit > 0:
        # Deterministic top-up from remaining filtered rows across the other sources.
        top_up = leftovers[:deficit]
        selected.extend(top_up)
        print(f"[seed-corpus] topped up {len(top_up)} rows from leftover pools")

    if len(selected) < target_count:
        raise RuntimeError(
            f"Only {len(selected)} qualifying seed rows available; cannot reach target {target_count}"
        )

    return [
        {"id": f"seed_{i:04d}", "source": source_label, "text": text}
        for i, (source_label, text) in enumerate(selected[:target_count], start=1)
    ]


def refresh_seed_corpus(target_count: int) -> Path:
    """Regenerates the committed guardrail seed JSONL corpus and returns its path."""
    from core.paths import GUARDRAIL_SEED_FILE

    records = _curate_seed_corpus(target_count)
    GUARDRAIL_SEED_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(GUARDRAIL_SEED_FILE, "w", encoding="utf-8", newline="\n") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[seed-corpus] wrote {len(records)} rows to {GUARDRAIL_SEED_FILE}")
    return GUARDRAIL_SEED_FILE


# ---------------------------------------------------------------------------
# Default CLI mode: seed LanceDB from the committed corpus
# ---------------------------------------------------------------------------


async def _run_default_seed(*, force: bool) -> dict[str, Any]:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")

    from services.security.guardrail import guardrail_service

    result = await guardrail_service.ensure_seeded(force=force)
    print(json.dumps(result, indent=2, default=str))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-embedding even when the metadata sidecar matches (default mode).",
    )
    parser.add_argument(
        "--refresh-seed-corpus",
        action="store_true",
        help="Maintainer mode: regenerate the committed seed corpus from HuggingFace datasets.",
    )
    parser.add_argument(
        "--target-count",
        type=int,
        default=DEFAULT_TARGET_COUNT,
        help="Target row count for --refresh-seed-corpus (default: 1000).",
    )
    args = parser.parse_args()

    if args.refresh_seed_corpus:
        refresh_seed_corpus(args.target_count)
        return

    result = asyncio.run(_run_default_seed(force=args.force))
    if result.get("status") not in ("up_to_date", "seeded"):
        sys.exit(1)


if __name__ == "__main__":
    main()
