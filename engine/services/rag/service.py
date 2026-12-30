import asyncio
import json
import logging

from .config import DEFAULT_TOP_K, get_rag_setting
from .embeddings import EmbeddingService, embedding_service
from .vector_store import VectorStore, vector_store

logger = logging.getLogger(__name__)

_CACHED_CITATION_INSTRUCTIONS: str | None = None


def configure_citation_instructions_cache_for_tests(value: str | None) -> None:
    """Test-only override of the cached citation instructions (DI instead of assigning the module private)."""
    global _CACHED_CITATION_INSTRUCTIONS
    _CACHED_CITATION_INSTRUCTIONS = value


def reset_citation_instructions_cache() -> None:
    """Resets the citation-instructions cache to the unloaded state."""
    configure_citation_instructions_cache_for_tests(None)


def _load_citation_instructions() -> str:
    """Loads citation and fidelity instructions from external markdown file with caching."""
    global _CACHED_CITATION_INSTRUCTIONS
    if _CACHED_CITATION_INSTRUCTIONS is not None:
        return _CACHED_CITATION_INSTRUCTIONS
    try:
        from .config import CITATION_INSTRUCTIONS_PATH

        if CITATION_INSTRUCTIONS_PATH.exists():
            _CACHED_CITATION_INSTRUCTIONS = CITATION_INSTRUCTIONS_PATH.read_text(encoding="utf-8").strip()
            return _CACHED_CITATION_INSTRUCTIONS
    except (OSError, UnicodeDecodeError) as e:
        logger.debug(f"[RAG Service] Could not load citation instructions: {e}")
    return ""


class RAGService:
    """
    High-level facade for querying the agent-oriented RAG system.
    """

    def __init__(
        self,
        store: VectorStore | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.vector_store = store or vector_store
        self.embedder = embedder or embedding_service

    async def search(
        self,
        query: str,
        agent_name: str = "",
        scope: str = "all",
        max_results: int | None = None,
        token_mapping: dict[str, str] | None = None,
        thread_key: tuple[str, str] | None = None,
    ) -> str:
        """
        Executes hybrid search and returns a structured markdown string
        with citations (doc_id, section_header) and text excerpts.
        """
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            return "Error: Search query cannot be empty."

        effective_max_results = (
            max(1, int(max_results))
            if max_results is not None
            else max(1, int(get_rag_setting("default_top_k", DEFAULT_TOP_K)))
        )

        raw_agent_name = (
            getattr(agent_name, "id", None)
            if hasattr(agent_name, "id")
            else (str(agent_name) if agent_name is not None else "")
        )
        clean_agent_name = raw_agent_name if isinstance(raw_agent_name, str) else ""

        # Generate query vector
        query_vector = None
        try:
            if thread_key is not None:
                vectors = await self.embedder.get_embeddings([cleaned_query], thread_key=thread_key)
            else:
                vectors = await self.embedder.get_embeddings([cleaned_query])
            if vectors:
                query_vector = vectors[0]
        except Exception as e:  # noqa: BLE001
            logger.warning(f"[RAG Service] Failed to compute query vector: {e}. Falling back to BM25 text search.")

        # Execute search in vector store
        try:
            results = await asyncio.to_thread(
                self.vector_store.search,
                query_text=cleaned_query,
                query_vector=query_vector,
                agent_name=clean_agent_name,
                scope=scope,
                top_k=effective_max_results,
            )
        except Exception as e:  # noqa: BLE001
            logger.error(f"[RAG Service] Search execution failed: {e}")
            return json.dumps({"isError": True, "error": f"Knowledge base search failed: {e}"})

        if not results:
            scope_desc = (
                f"agent '{agent_name}' and shared knowledge" if scope == "all" else f"agent '{agent_name}' only"
            )
            return f"No relevant documentation found for '{cleaned_query}' in {scope_desc}."

        # Format results as readable markdown citations
        output_blocks = [f'### Knowledge Base Search Results for: *"{cleaned_query}"*\n']
        from services.security.pii_masker import pii_masker

        masking_active = pii_masker.should_mask_at_retrieval()
        active_mapping: dict[str, str] = token_mapping if token_mapping is not None else {}
        collected: list[tuple[str, str, str]] = []
        for item in results:
            doc_id = item.get("doc_id", "Unknown")
            section = item.get("section_header", "Overview")
            text = item.get("text", "").strip()
            if masking_active:
                text, new_map = await pii_masker.async_mask(text, existing_mapping=active_mapping)
                if new_map:
                    active_mapping.update(new_map)
            collected.append((doc_id, section, text))

        # Back-pass: remasks earlier chunks with tokens discovered in later chunks so
        # every retrieved chunk shares one consistent token vocabulary.
        if masking_active and active_mapping:
            collected = [
                (doc_id, section, pii_masker.remask_with_mapping(text, active_mapping))
                for doc_id, section, text in collected
            ]

        for idx, (doc_id, section, text) in enumerate(collected, start=1):
            output_blocks.append(f"**[{idx}] `{doc_id}` — {section}**\n> {text.replace(chr(10), chr(10) + '> ')}\n")

        instructions = _load_citation_instructions()
        if instructions:
            output_blocks.append(f"\n{instructions}")

        return "\n".join(output_blocks)


# Global singleton facade
rag_service = RAGService()
