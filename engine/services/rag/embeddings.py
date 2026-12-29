import inspect
import logging
from collections.abc import Awaitable
from typing import Any

from .config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL, get_rag_setting

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Asynchronous embedding generator using LiteLLM to interface
    with Gemini (or OpenAI / local models) with batching.
    """

    _get_embeddings_override: Any = None

    @classmethod
    def configure_embeddings_fn(cls, fn: Any) -> None:
        cls._get_embeddings_override = staticmethod(fn) if fn is not None else None

    @classmethod
    def reset_embeddings_fn(cls) -> None:
        cls._get_embeddings_override = None

    @classmethod
    def get_embeddings_fn(cls) -> Any:
        """Returns the currently configured embeddings override callable (or None)."""
        return cls._get_embeddings_override

    def __init__(self, model: str | None = None, embed_func: Any = None) -> None:
        self._custom_model = model
        self._embed_func = embed_func

    @property
    def model(self) -> str:
        """Resolves embedding model dynamically from SystemSettingsManager when not explicitly pinned."""
        if self._custom_model:
            return self._custom_model
        return str(get_rag_setting("embedding_model", EMBEDDING_MODEL))

    @model.setter
    def model(self, value: str | None) -> None:
        self._custom_model = value

    async def get_embeddings(
        self,
        texts: list[str],
        *,
        thread_key: tuple[str, str] | None = None,
    ) -> list[list[float]]:
        """
        Embeds a list of texts in batches and returns list of embedding float vectors.
        """
        if self._embed_func is None and EmbeddingService._get_embeddings_override is not None:
            res: list[list[float]] | Awaitable[list[list[float]]] = EmbeddingService._get_embeddings_override(texts)
            if inspect.isawaitable(res):
                return await res
            return res

        if not texts:
            return []

        # Clean empty texts
        cleaned_texts = [t if t.strip() else " " for t in texts]
        results: list[list[float]] = []
        batch_size = max(1, int(get_rag_setting("embedding_batch_size", EMBEDDING_BATCH_SIZE)))

        for i in range(0, len(cleaned_texts), batch_size):
            batch = cleaned_texts[i : i + batch_size]
            batch_vectors = await self._embed_batch(batch, thread_key=thread_key)
            results.extend(batch_vectors)

        return results

    async def _embed_batch(
        self,
        batch: list[str],
        max_retries: int = 3,
        *,
        thread_key: tuple[str, str] | None = None,
    ) -> list[list[float]]:
        from core.llm_utils import _get_litellm, execute_llm_with_retry
        from core.registry import (
            get_active_thread_key,
            is_token_recorder_registered,
            record_token_usage,
        )

        effective_tk = thread_key or get_active_thread_key()
        is_thread_scoped = bool(
            isinstance(effective_tk, tuple)
            and len(effective_tk) == 2
            and effective_tk[0]
            and effective_tk[1]
            and effective_tk[0] != "system"
        )
        llm_thread_key: tuple[str, str] = (
            effective_tk if (is_thread_scoped and effective_tk is not None) else ("system", "embeddings")
        )

        embed_fn = self._embed_func or _get_litellm().aembedding
        try:
            response: Any = await execute_llm_with_retry(
                func=embed_fn,
                kwargs={
                    "model": self.model,
                    "input": batch,
                },
                agent_key="rag_embeddings",
                thread_key=llm_thread_key,
                max_attempts=max_retries,
            )
        except Exception as e:
            logger.error(f"[RAG Embeddings] All {max_retries} embedding attempts failed: {e}")
            raise RuntimeError(f"Embedding generation failed: {e}") from e

        try:
            usage = getattr(response, "usage", None)
            p_toks = getattr(usage, "prompt_tokens", 0) or getattr(usage, "total_tokens", 0) or 0
            if p_toks > 0:
                if is_thread_scoped and effective_tk is not None:
                    if is_token_recorder_registered():
                        record_token_usage(
                            channel_id=effective_tk[0],
                            thread_ts=effective_tk[1],
                            model_name=self.model,
                            prompt_tokens=p_toks,
                            completion_tokens=0,
                        )
                    else:
                        from pipeline.spend_governance import spend_governance

                        spend_governance.record_usage(
                            session_id=f"{effective_tk[0]}:{effective_tk[1]}",
                            model_name=self.model,
                            prompt_tokens=p_toks,
                            completion_tokens=0,
                        )
                else:
                    from pipeline.spend_governance import spend_governance

                    spend_governance.record_usage(
                        session_id="system:embeddings",
                        model_name=self.model,
                        prompt_tokens=p_toks,
                        completion_tokens=0,
                    )
        except Exception as rec_err:  # noqa: BLE001
            logger.debug(f"[RAG Embeddings] Failed to record spend ledger: {rec_err}")

        return [item["embedding"] for item in response.data]


# Singleton instance
embedding_service = EmbeddingService()
