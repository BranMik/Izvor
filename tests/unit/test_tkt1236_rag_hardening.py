"""Unit tests for TKT-1236: RAG Unicode SQL IDs, collision-free sanitize_id, code-fence parsing, shared doc PII map, and config_hash re-sync."""

from __future__ import annotations

from pathlib import Path

import pytest

from config_store.system_settings import system_settings_manager
from services.rag.config import EMBEDDING_DIM
from services.rag.document_parser import DocumentParser, sanitize_id
from services.rag.manifest_manager import ManifestManager
from services.rag.sync_engine import SyncReconciliationEngine
from services.rag.vector_store import VectorStore, _sql_literal


def test_vector_store_sql_literal_accepts_unicode_identifiers_and_blocks_injection():
    """_SAFE_ID_RE permits valid Unicode letters/digits while still blocking SQL injection."""
    assert _sql_literal("izvještaj_čćžšđ/sec.md") == "'izvještaj_čćžšđ/sec.md'"
    assert _sql_literal("doc_東京_01") == "'doc_東京_01'"

    with pytest.raises(ValueError):
        _sql_literal("doc'; DROP TABLE x; --")
    with pytest.raises(ValueError):
        _sql_literal("doc\x00bad")


def test_document_parser_sanitize_id_collision_free_and_code_fence_preservation(tmp_path: Path):
    """sanitize_id distinguishes 'a-b.md' vs 'a_b.md'; _parse_markdown ignores '#' inside fenced code blocks."""
    assert sanitize_id("shared/a-b.md") != sanitize_id("shared/a_b.md")
    assert len(sanitize_id("shared/a-b.md").rsplit("_", 1)[1]) == 8

    md_file = tmp_path / "fences.md"
    md_file.write_text(
        "# Real Top Heading\n\n"
        "Intro text.\n\n"
        "```bash\n"
        "# This shell comment is NOT a heading\n"
        "echo hello\n"
        "```\n\n"
        "~~~\n"
        "## Tilde fence comment is also NOT a heading\n"
        "~~~\n\n"
        "## Second Real Heading\n\n"
        "Closing section text.\n",
        encoding="utf-8",
    )
    chunks = DocumentParser().parse_file(md_file, "shared/fences.md", "shared")
    headers = [c.section_header for c in chunks]
    assert "# Real Top Heading" in headers
    assert "## Second Real Heading" in headers
    assert "# This shell comment is NOT a heading" not in headers
    assert "## Tilde fence comment is also NOT a heading" not in headers
    assert any("# This shell comment is NOT a heading" in c.text for c in chunks)
    assert any("## Tilde fence comment is also NOT a heading" in c.text for c in chunks)


def test_document_parser_shares_pii_token_mapping_across_chunks(tmp_path: Path):
    """Ingestion-time PII masking shares one document token_mapping so repeated entities keep identical aliases."""
    orig_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "AT_INGESTION", save=False)
    try:
        md_file = tmp_path / "pii_doc.md"
        md_file.write_text(
            "# Section One\n\nPrimary contact is alice@example.com for approvals.\n\n"
            "# Section Two\n\nSecondary is bob@example.com, and cc alice@example.com again.\n",
            encoding="utf-8",
        )
        chunks = DocumentParser(max_chunk_chars=250, chunk_overlap_chars=0, min_chunk_chars=20).parse_file(
            md_file, "shared/pii_doc.md", "shared"
        )
        assert len(chunks) == 2
        assert "<EMAIL_0>" in chunks[0].text
        assert "<EMAIL_1>" in chunks[1].text
        assert "<EMAIL_0>" in chunks[1].text
        assert "alice@example.com" not in chunks[0].text
        assert "alice@example.com" not in chunks[1].text
        assert "bob@example.com" not in chunks[1].text
    finally:
        system_settings_manager.set_rag_setting("pii_masking", orig_mode, save=False)


@pytest.mark.anyio
async def test_sync_engine_triggers_clean_reindex_when_rag_config_drifts(tmp_path: Path):
    """Changing embedding_model, pii_masking, or chunk sizes forces re-indexing via manifest config_hash."""
    knowledge_dir = tmp_path / "rag_knowledge"
    shared_dir = knowledge_dir / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    (shared_dir / "policy.md").write_text(
        "# Security Policy\n\nContact secops@example.com for escalations.\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "custom_cache" / "file_manifest.json"
    db_dir = tmp_path / "custom_cache" / "lancedb"

    class _ModelFakeEmbedder:
        def __init__(self, model: str) -> None:
            self.model = model
            self.calls = 0

        async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
            self.calls += 1
            return [[0.05] * EMBEDDING_DIM for _ in texts]

    manifest_mgr = ManifestManager(manifest_path=manifest_path)
    store = VectorStore(db_dir=db_dir)
    embedder = _ModelFakeEmbedder("model-v1")
    engine = SyncReconciliationEngine(
        knowledge_dir=knowledge_dir,
        manifest_manager=manifest_mgr,
        store=store,
        embedder=embedder,
        parser=DocumentParser(max_chunk_chars=500, chunk_overlap_chars=50, min_chunk_chars=20),
    )

    # 1. Initial sync indexes 1 new document and persists config_hash
    stats1 = await engine.reconcile()
    assert stats1 == {"new": 1, "modified": 0, "deleted": 0, "unchanged": 0, "errors": []}
    initial_hash = manifest_mgr.get_config_hash()
    assert initial_hash is not None
    assert "__meta__" not in manifest_mgr.get_all_records()

    # 2. Repeat sync with unchanged files & config -> fast-path unchanged (0 re-embeds)
    stats2 = await engine.reconcile()
    assert stats2 == {"new": 0, "modified": 0, "deleted": 0, "unchanged": 1, "errors": []}
    assert embedder.calls == 1

    # 3. Change embedding_model -> config_hash drifts -> forces full re-index even without file edit
    embedder.model = "model-v2"
    stats3 = await engine.reconcile()
    assert stats3 == {"new": 0, "modified": 1, "deleted": 0, "unchanged": 0, "errors": []}
    assert embedder.calls == 2
    assert manifest_mgr.get_config_hash() != initial_hash

    # 4. Corrupt PDF raises and is captured in stats["errors"] rather than silently marked indexed (TKT-1413)
    bad_pdf = shared_dir / "broken.pdf"
    bad_pdf.write_bytes(b"%PDF-not-a-valid-stream")
    stats4 = await engine.reconcile()
    assert len(stats4["errors"]) == 1
    assert any("broken.pdf" in err.get("doc_id", "") for err in stats4["errors"])
    assert "shared/broken.pdf" not in manifest_mgr.get_all_records()


@pytest.mark.anyio
async def test_rag_retrieval_masking_shares_mapping_and_dynamic_embedding_model():
    """TKT-1302 & TKT-1310: RAG AT_RETRIEVAL shares turn_token_mapping across chunks and EmbeddingService resolves model dynamically."""
    from unittest.mock import MagicMock

    from services.rag.embeddings import EmbeddingService
    from services.rag.service import RAGService

    prev_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    prev_model = system_settings_manager.get_rag_setting("embedding_model", "gemini/gemini-embedding-001")
    system_settings_manager.set_rag_setting("pii_masking", "AT_RETRIEVAL", save=False)
    try:
        dyn_embedder = EmbeddingService()
        system_settings_manager.set_rag_setting("embedding_model", "openai/text-embedding-3-large", save=False)
        assert dyn_embedder.model == "openai/text-embedding-3-large"

        fake_store = MagicMock()
        fake_store.search.return_value = [
            {"doc_id": "doc1.md", "section_header": "A", "text": "Primary is alice@alpha.org"},
            {"doc_id": "doc2.md", "section_header": "B", "text": "Secondary is bob@beta.org and alice@alpha.org"},
        ]

        class _StaticEmbedder:
            async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.2] for _ in texts]

        rag = RAGService(store=fake_store, embedder=_StaticEmbedder())
        turn_mapping = {"<EMAIL_0>": "prompt@user.com"}
        out = await rag.search("contacts", agent_name="agent-10001", token_mapping=turn_mapping)

        assert "<EMAIL_1>" in out
        assert "<EMAIL_2>" in out
        assert "alice@alpha.org" not in out
        assert "bob@beta.org" not in out
        assert turn_mapping["<EMAIL_0>"] == "prompt@user.com"
        assert turn_mapping["<EMAIL_1>"] == "alice@alpha.org"
        assert turn_mapping["<EMAIL_2>"] == "bob@beta.org"
    finally:
        system_settings_manager.set_rag_setting("pii_masking", prev_mode, save=False)
        system_settings_manager.set_rag_setting("embedding_model", prev_model, save=False)


@pytest.mark.anyio
async def test_rag_dynamic_dim_batch_size_top_k_chunk_sizes_and_table_reset(tmp_path: Path):
    """Analysis 13 #11: schema dim, batch_size, default_top_k, parser chunk sizes, and dim-drift table reset are dynamic."""
    from services.rag.embeddings import EmbeddingService
    from services.rag.service import RAGService
    from services.rag.vector_store import _get_rag_schema

    prev_dim = system_settings_manager.get_rag_setting("embedding_dim", 3072)
    prev_batch = system_settings_manager.get_rag_setting("embedding_batch_size", 32)
    prev_top_k = system_settings_manager.get_rag_setting("default_top_k", 6)
    prev_max_chunk = system_settings_manager.get_rag_setting("max_chunk_chars", 3500)
    prev_overlap = system_settings_manager.get_rag_setting("chunk_overlap_chars", 300)
    prev_min_chunk = system_settings_manager.get_rag_setting("min_chunk_chars", 80)

    try:
        # 1. _get_rag_schema() dynamically follows rag.embedding_dim
        system_settings_manager.set_rag_setting("embedding_dim", 16, save=False)
        schema_16 = _get_rag_schema()
        assert schema_16.field("vector").type.list_size == 16

        # 2. DocumentParser dynamically resolves chunk sizes when unpinned
        parser = DocumentParser()
        system_settings_manager.set_rag_setting("max_chunk_chars", 900, save=False)
        system_settings_manager.set_rag_setting("chunk_overlap_chars", 90, save=False)
        system_settings_manager.set_rag_setting("min_chunk_chars", 40, save=False)
        assert parser.max_chunk_chars == 900
        assert parser.chunk_overlap_chars == 90
        assert parser.min_chunk_chars == 40
        assert parser.text_splitter.chunk_size == 900

        # 3. EmbeddingService dynamically follows rag.embedding_batch_size
        batch_sizes_seen: list[int] = []

        async def _fake_embed(**kwargs):
            batch = kwargs["input"]
            batch_sizes_seen.append(len(batch))
            dim = int(system_settings_manager.get_rag_setting("embedding_dim", 16))
            return type(
                "Resp",
                (),
                {
                    "data": [{"embedding": [0.1] * dim} for _ in batch],
                    "usage": type("Usage", (), {"prompt_tokens": len(batch), "total_tokens": len(batch)})(),
                },
            )()

        embedder = EmbeddingService(embed_func=_fake_embed)
        system_settings_manager.set_rag_setting("embedding_batch_size", 2, save=False)
        vecs = await embedder.get_embeddings(["a", "b", "c", "d", "e"])
        assert len(vecs) == 5
        assert batch_sizes_seen == [2, 2, 1]

        # 4. SyncReconciliationEngine resets LanceDB table when embedding_dim drifts (16 -> 8)
        kb_dir = tmp_path / "kb"
        shared_dir = kb_dir / "shared"
        shared_dir.mkdir(parents=True, exist_ok=True)
        (shared_dir / "guide.md").write_text("# Guide\n\nDynamic vector dimensions test.", encoding="utf-8")

        manifest_mgr = ManifestManager(manifest_path=tmp_path / "manifest.json")
        store = VectorStore(db_dir=tmp_path / "lancedb")
        sync_engine = SyncReconciliationEngine(
            knowledge_dir=kb_dir,
            manifest_manager=manifest_mgr,
            store=store,
            embedder=embedder,
            parser=parser,
        )

        stats_16 = await sync_engine.reconcile()
        assert stats_16["new"] == 1
        assert stats_16["errors"] == []
        assert store.get_table_vector_dim() == 16

        system_settings_manager.set_rag_setting("embedding_dim", 8, save=False)
        stats_8 = await sync_engine.reconcile()
        assert stats_8["new"] == 1
        assert stats_8["errors"] == []
        assert store.get_table_vector_dim() == 8

        # 5. RAGService.search() & VectorStore.search() use dynamic default_top_k when max_results is omitted
        system_settings_manager.set_rag_setting("default_top_k", 3, save=False)
        from unittest.mock import MagicMock

        spy_store = MagicMock()
        spy_store.search.return_value = []
        rag = RAGService(store=spy_store, embedder=embedder)
        await rag.search("guide", agent_name="agent-10001")
        assert spy_store.search.call_args.kwargs["top_k"] == 3
    finally:
        system_settings_manager.set_rag_setting("embedding_dim", prev_dim, save=False)
        system_settings_manager.set_rag_setting("embedding_batch_size", prev_batch, save=False)
        system_settings_manager.set_rag_setting("default_top_k", prev_top_k, save=False)
        system_settings_manager.set_rag_setting("max_chunk_chars", prev_max_chunk, save=False)
        system_settings_manager.set_rag_setting("chunk_overlap_chars", prev_overlap, save=False)
        system_settings_manager.set_rag_setting("min_chunk_chars", prev_min_chunk, save=False)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_rag_retrieval_backpass_remasks_earlier_chunks_with_later_tokens():
    """Plan 272 (Phase 4): when a later retrieved chunk discovers a PII token, the retrieval
    back-pass remasks earlier chunks so every result chunk shares one token vocabulary."""
    from unittest.mock import MagicMock

    from services.rag.service import RAGService

    prev_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "AT_RETRIEVAL", save=False)
    try:
        fake_store = MagicMock()
        fake_store.search.return_value = [
            {"doc_id": "doc1.md", "section_header": "A", "text": "Escalate to `Elena Vance` if needed."},
            {"doc_id": "doc2.md", "section_header": "B", "text": "Owner: Elena Vance"},
        ]

        class _StaticEmbedder:
            async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.2] for _ in texts]

        rag = RAGService(store=fake_store, embedder=_StaticEmbedder())
        turn_mapping: dict[str, str] = {}
        out = await rag.search("owner", agent_name="agent-10001", token_mapping=turn_mapping)

        assert "Elena Vance" not in out
        assert "<PERSON_0>" in out
        assert "<PERSON_1>" not in out
        assert turn_mapping.get("<PERSON_0>") == "Elena Vance"
    finally:
        system_settings_manager.set_rag_setting("pii_masking", prev_mode, save=False)


@pytest.mark.presidio
@pytest.mark.anyio
async def test_rag_retrieval_reuses_turn_token_mapping_without_spawning_new_tokens():
    """Plan 272 (Phase 4): a retrieved chunk mentioning an entity already present in the
    turn's token_mapping is remasked to the existing token instead of creating <PERSON_1>."""
    from unittest.mock import MagicMock

    from services.rag.service import RAGService

    prev_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "AT_RETRIEVAL", save=False)
    try:
        fake_store = MagicMock()
        fake_store.search.return_value = [
            {"doc_id": "doc1.md", "section_header": "A", "text": "Ping `Elena Vance` now."},
        ]

        class _StaticEmbedder:
            async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.2] for _ in texts]

        rag = RAGService(store=fake_store, embedder=_StaticEmbedder())
        turn_mapping = {"<PERSON_0>": "Elena Vance"}
        out = await rag.search("ping", agent_name="agent-10001", token_mapping=turn_mapping)

        assert "Elena Vance" not in out
        assert "<PERSON_0>" in out
        assert "<PERSON_1>" not in out
        assert turn_mapping == {"<PERSON_0>": "Elena Vance"}
    finally:
        system_settings_manager.set_rag_setting("pii_masking", prev_mode, save=False)


@pytest.mark.anyio
async def test_rag_retrieval_masking_disabled_preserves_plaintext():
    """Plan 272 (Phase 4) negative: with pii_masking=NONE the retrieval path must not mask
    or remask anything, leaving chunk text untouched."""
    from unittest.mock import MagicMock

    from services.rag.service import RAGService

    prev_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "NONE", save=False)
    try:
        fake_store = MagicMock()
        fake_store.search.return_value = [
            {"doc_id": "doc1.md", "section_header": "A", "text": "Owner: Elena Vance"},
        ]

        class _StaticEmbedder:
            async def get_embeddings(self, texts: list[str]) -> list[list[float]]:
                return [[0.1, 0.2] for _ in texts]

        rag = RAGService(store=fake_store, embedder=_StaticEmbedder())
        turn_mapping: dict[str, str] = {}
        out = await rag.search("owner", agent_name="agent-10001", token_mapping=turn_mapping)

        assert "Owner: Elena Vance" in out
        assert "<PERSON_" not in out
        assert turn_mapping == {}
    finally:
        system_settings_manager.set_rag_setting("pii_masking", prev_mode, save=False)


@pytest.mark.presidio
def test_document_parser_ingestion_backpass_remasks_earlier_chunks(tmp_path: Path):
    """Plan 272 (Phase 4): at ingestion, chunks parsed before a PII token was discovered in a
    later section are back-remasked so the whole document uses one token vocabulary."""
    orig_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "AT_INGESTION", save=False)
    try:
        md_file = tmp_path / "pii_backpass.md"
        md_file.write_text(
            "# Section One\n\nEscalate to `Elena Vance` if needed.\n\n"
            "# Section Two\n\nOwner: Elena Vance approved the change.\n",
            encoding="utf-8",
        )
        chunks = DocumentParser(max_chunk_chars=250, chunk_overlap_chars=0, min_chunk_chars=20).parse_file(
            md_file, "shared/pii_backpass.md", "shared"
        )
        assert len(chunks) == 2
        for chunk in chunks:
            assert "Elena Vance" not in chunk.text
            assert "<PERSON_1>" not in chunk.text
        assert any("<PERSON_0>" in chunk.text for chunk in chunks)
    finally:
        system_settings_manager.set_rag_setting("pii_masking", orig_mode, save=False)


def test_document_parser_ingestion_masking_disabled_preserves_plaintext(tmp_path: Path):
    """Plan 272 (Phase 4) negative: with pii_masking=NONE ingestion must not mask or remask,
    leaving the original plaintext in every chunk."""
    orig_mode = system_settings_manager.get_rag_setting("pii_masking", "AT_RETRIEVAL")
    system_settings_manager.set_rag_setting("pii_masking", "NONE", save=False)
    try:
        md_file = tmp_path / "plain.md"
        md_file.write_text(
            "# Section One\n\nEscalate to Elena Vance if needed.\n\n"
            "# Section Two\n\nOwner: Elena Vance approved the change.\n",
            encoding="utf-8",
        )
        chunks = DocumentParser(max_chunk_chars=250, chunk_overlap_chars=0, min_chunk_chars=20).parse_file(
            md_file, "shared/plain.md", "shared"
        )
        assert len(chunks) == 2
        assert any("Elena Vance" in chunk.text for chunk in chunks)
        assert all("<PERSON_" not in chunk.text for chunk in chunks)
    finally:
        system_settings_manager.set_rag_setting("pii_masking", orig_mode, save=False)


