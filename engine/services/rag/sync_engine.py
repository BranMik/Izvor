import asyncio
import logging
from pathlib import Path
from typing import Any

from .config import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    LANCEDB_DIR,
    MANIFEST_PATH,
    RAG_KNOWLEDGE_DIR,
    get_pii_masking_mode,
    get_rag_setting,
)
from .document_parser import DocumentParser
from .embeddings import EmbeddingService, embedding_service
from .manifest_manager import ManifestManager, compute_rag_config_hash
from .vector_store import VectorStore, vector_store

logger = logging.getLogger(__name__)


class SyncReconciliationEngine:
    """
    Scans rag_knowledge/ on startup or on demand, compares with file_manifest.json,
    and reconciles new, modified, and deleted documents into LanceDB.
    """

    def __init__(
        self,
        knowledge_dir: Path = RAG_KNOWLEDGE_DIR,
        manifest_manager: ManifestManager | None = None,
        store: VectorStore | None = None,
        embedder: EmbeddingService | None = None,
        parser: DocumentParser | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.manifest_manager = manifest_manager or ManifestManager()
        self.vector_store = store or vector_store
        self.embedder = embedder or embedding_service
        self.parser = parser or DocumentParser()
        self._lock: asyncio.Lock | None = None
        self._lock_loop: asyncio.AbstractEventLoop | None = None

    def configure_paths(
        self,
        *,
        knowledge_dir: Path | None = None,
        db_dir: Path | None = None,
        manifest_path: Path | None = None,
    ) -> None:
        """Repoints knowledge dir / LanceDB / manifest (DI for tests)."""
        if knowledge_dir is not None:
            self.knowledge_dir = Path(knowledge_dir)
        if db_dir is not None:
            self.vector_store.configure_paths(db_dir=db_dir)
        if manifest_path is not None:
            self.manifest_manager.configure_paths(manifest_path=manifest_path)

    def reset_paths(self) -> None:
        """Restores canonical knowledge dir / LanceDB / manifest paths."""
        self.configure_paths(
            knowledge_dir=RAG_KNOWLEDGE_DIR,
            db_dir=LANCEDB_DIR,
            manifest_path=MANIFEST_PATH,
        )

    @property
    def lock(self) -> asyncio.Lock:
        try:
            current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        if self._lock is None or (current_loop is not None and self._lock_loop is not current_loop):
            self._lock = asyncio.Lock()
            self._lock_loop = current_loop
        return self._lock

    def _current_config_hash(self) -> str:
        embedding_model = str(
            getattr(self.embedder, "model", None) or get_rag_setting("embedding_model", EMBEDDING_MODEL)
        )
        embedding_dim = max(1, int(get_rag_setting("embedding_dim", EMBEDDING_DIM)))
        return compute_rag_config_hash(
            embedding_model=embedding_model,
            embedding_dim=embedding_dim,
            pii_masking=get_pii_masking_mode(),
            max_chunk_chars=self.parser.max_chunk_chars,
            chunk_overlap_chars=self.parser.chunk_overlap_chars,
            min_chunk_chars=self.parser.min_chunk_chars,
        )

    async def verify_manifest_consistency(self) -> dict[str, int]:
        """
        DA-205: startup consistency check — for every manifest entry, verify its chunk_ids
        still exist in the vector store. Entries with missing chunks are invalidated
        (removed from the manifest) so the next reconcile re-indexes those docs as "new".
        Returns {'checked': N, 'invalidated': M}.
        """
        stats = {"checked": 0, "invalidated": 0}
        try:
            records = self.manifest_manager.get_all_records()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[RAG Sync] Manifest consistency check skipped (manifest unreadable): {e}")
            return stats
        for rel_doc_id, rec in records.items():
            chunk_ids = list(rec.get("chunk_ids") or [])
            if not chunk_ids:
                continue
            stats["checked"] += 1
            try:
                existing = await asyncio.to_thread(self.vector_store.count_existing_chunk_ids, chunk_ids)
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[RAG Sync] Could not verify chunks for '{rel_doc_id}': {e}")
                continue
            if existing < len(chunk_ids):
                logger.warning(
                    f"[RAG Sync] Manifest/vector-store mismatch for '{rel_doc_id}': "
                    f"{existing}/{len(chunk_ids)} chunk(s) present; invalidating manifest entry for re-index."
                )
                try:
                    self.manifest_manager.remove_document(rel_doc_id)
                    stats["invalidated"] += 1
                except Exception as e:  # noqa: BLE001
                    logger.error(f"[RAG Sync] Failed invalidating manifest entry for '{rel_doc_id}': {e}")
        if stats["invalidated"]:
            try:
                self.manifest_manager.save()
            except Exception as e:  # noqa: BLE001
                logger.error(f"[RAG Sync] Failed saving manifest after consistency invalidation: {e}")
        return stats

    async def reconcile(self) -> dict[str, Any]:
        """
        Executes non-blocking reconciliation pass.
        Returns counts of processed files: {'new': N, 'modified': M, 'deleted': D, 'unchanged': U}.
        """
        async with self.lock:
            logger.info(f"[RAG Sync] Starting knowledge reconciliation for {self.knowledge_dir}...")
            manifest_invalidated = False
            active_dim = max(1, int(get_rag_setting("embedding_dim", EMBEDDING_DIM)))
            try:
                existing_dim = await asyncio.to_thread(self.vector_store.get_table_vector_dim)
            except Exception as dim_err:  # noqa: BLE001
                logger.debug(f"[RAG Sync] Could not inspect existing vector dimension: {dim_err}")
                existing_dim = None
            if existing_dim is not None and existing_dim != active_dim:
                logger.warning(
                    f"[RAG Sync] Embedding dimension changed ({existing_dim} -> {active_dim}); "
                    "resetting vector table and forcing full re-index."
                )
                await asyncio.to_thread(self.vector_store.reset_table, active_dim)
                for stale_doc_id in list(self.manifest_manager.get_all_records().keys()):
                    self.manifest_manager.remove_document(stale_doc_id)
                manifest_invalidated = True

            # DA-205: startup consistency check before diffing — heal manifest entries whose
            # chunks vanished (e.g. crash mid-swap) so those docs re-index as "new".
            try:
                consistency = await self.verify_manifest_consistency()
                if consistency.get("invalidated"):
                    logger.warning(
                        f"[RAG Sync] Startup consistency check invalidated {consistency['invalidated']} manifest entr(ies)."
                    )
            except Exception as e:  # noqa: BLE001
                logger.warning(f"[RAG Sync] Startup manifest consistency check failed (continuing): {e}")
            stats: dict[str, Any] = {"new": 0, "modified": 0, "deleted": 0, "unchanged": 0}
            current_config_hash = self._current_config_hash()
            had_errors = False

            diff = await asyncio.to_thread(
                self.manifest_manager.diff_filesystem,
                self.knowledge_dir,
                True,
                current_config_hash,
            )
            stats["errors"] = []
            stats["unchanged"] = len(diff["unchanged"])
            if diff.get("config_drifted"):
                logger.info("[RAG Sync] Detected RAG configuration drift; re-indexing documents.")

            # 1. Process deletions
            for rel_doc_id, old_chunk_ids in diff["deleted"]:
                try:
                    if old_chunk_ids:
                        await asyncio.to_thread(self.vector_store.delete_by_chunk_ids, old_chunk_ids)
                    else:
                        await asyncio.to_thread(self.vector_store.delete_by_doc_id, rel_doc_id)
                    self.manifest_manager.remove_document(rel_doc_id)
                    stats["deleted"] += 1
                    logger.info(f"[RAG Sync] Deleted {rel_doc_id} from vector store and manifest")
                except Exception as e:  # noqa: BLE001
                    had_errors = True
                    stats["errors"].append({"doc_id": rel_doc_id, "operation": "delete", "error": str(e)})
                    logger.error(f"[RAG Sync] Error deleting {rel_doc_id}: {e}")

            # 2. Process modified files (atomic swap: parse & embed before purging old chunks)
            for rel_doc_id, path, agent_id, sha256, mtime, old_chunk_ids in diff["modified"]:
                old_chunks_deleted = False
                try:
                    chunks = await asyncio.to_thread(self.parser.parse_file, path, rel_doc_id, agent_id)
                    if chunks:
                        texts = [c.text for c in chunks]
                        vectors = await self.embedder.get_embeddings(texts)
                        if not vectors or len(vectors) != len(chunks):
                            raise RuntimeError(
                                f"Embedding generation failed for '{rel_doc_id}': "
                                f"expected {len(chunks)} vector(s), got {len(vectors) if vectors else 0}"
                            )
                        chunk_ids = [c.chunk_id for c in chunks]
                    else:
                        vectors = []
                        chunk_ids = []

                    if old_chunk_ids:
                        await asyncio.to_thread(self.vector_store.delete_by_chunk_ids, old_chunk_ids)
                    else:
                        await asyncio.to_thread(self.vector_store.delete_by_doc_id, rel_doc_id)
                    old_chunks_deleted = True

                    if chunks:
                        await asyncio.to_thread(
                            self.vector_store.insert_chunks, chunks, vectors, rebuild_index=False
                        )

                    self.manifest_manager.record_document(
                        rel_doc_id=rel_doc_id,
                        agent_id=agent_id,
                        sha256=sha256,
                        mtime=mtime,
                        chunk_ids=chunk_ids,
                    )
                    stats["modified"] += 1
                    logger.info(f"[RAG Sync] Updated {rel_doc_id} ({len(chunk_ids)} chunks)")
                except Exception as e:  # noqa: BLE001
                    had_errors = True
                    stats["errors"].append({"doc_id": rel_doc_id, "operation": "modify", "error": str(e)})
                    logger.error(f"[RAG Sync] Error updating {rel_doc_id}: {e}")
                    # DA-205: if the swap failed AFTER old chunks were deleted, the manifest
                    # entry now points at missing chunks — invalidate it so the next reconcile
                    # classifies the doc as "new" and re-indexes fully. Failures before the
                    # delete (parse/embed) leave the old index intact and keep the entry.
                    if old_chunks_deleted:
                        try:
                            removed_ids = self.manifest_manager.remove_document(rel_doc_id)
                            manifest_invalidated = True
                            if removed_ids:
                                logger.warning(
                                    f"[RAG Sync] Invalidated manifest entry for '{rel_doc_id}' "
                                    f"({len(removed_ids)} stale chunk id(s)) after mid-swap failure; will re-index."
                                )
                        except Exception as me:  # noqa: BLE001
                            logger.error(f"[RAG Sync] Failed invalidating manifest entry for {rel_doc_id}: {me}")

            # 3. Process new files
            for rel_doc_id, path, agent_id, sha256, mtime in diff["new"]:
                try:
                    chunks = await asyncio.to_thread(self.parser.parse_file, path, rel_doc_id, agent_id)
                    if chunks:
                        texts = [c.text for c in chunks]
                        vectors = await self.embedder.get_embeddings(texts)
                        if not vectors or len(vectors) != len(chunks):
                            raise RuntimeError(
                                f"Embedding generation failed for '{rel_doc_id}': "
                                f"expected {len(chunks)} vector(s), got {len(vectors) if vectors else 0}"
                            )
                        await asyncio.to_thread(
                            self.vector_store.insert_chunks, chunks, vectors, rebuild_index=False
                        )
                        chunk_ids = [c.chunk_id for c in chunks]
                    else:
                        chunk_ids = []

                    self.manifest_manager.record_document(
                        rel_doc_id=rel_doc_id,
                        agent_id=agent_id,
                        sha256=sha256,
                        mtime=mtime,
                        chunk_ids=chunk_ids,
                    )
                    stats["new"] += 1
                    logger.info(f"[RAG Sync] Indexed new file {rel_doc_id} ({len(chunk_ids)} chunks)")
                except Exception as e:  # noqa: BLE001
                    had_errors = True
                    stats["errors"].append({"doc_id": rel_doc_id, "operation": "index", "error": str(e)})
                    logger.error(f"[RAG Sync] Error indexing new file {rel_doc_id}: {e}")

            # Rebuild FTS index once per sync batch and persist updated manifest & config_hash
            has_mutations = stats["new"] > 0 or stats["modified"] > 0 or stats["deleted"] > 0
            if has_mutations:
                await asyncio.to_thread(self.vector_store.rebuild_fts_index)

            if not had_errors and (has_mutations or self.manifest_manager.get_config_hash() != current_config_hash):
                self.manifest_manager.set_config_hash(current_config_hash)
                await asyncio.to_thread(self.manifest_manager.save)
            elif has_mutations or manifest_invalidated:
                await asyncio.to_thread(self.manifest_manager.save)

            logger.info(
                f"[RAG Sync] Reconciliation completed: "
                f"{stats['new']} new, {stats['modified']} modified, "
                f"{stats['deleted']} deleted, {stats['unchanged']} unchanged."
            )
            return stats


# Global singleton sync engine
rag_sync_engine = SyncReconciliationEngine()
