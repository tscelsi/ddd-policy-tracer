"""Utility functions for generating text embeddings using a sentence transformer model."""

import logging
from threading import Lock
from time import perf_counter
from typing import Literal, Protocol

from sentence_transformers import SentenceTransformer
from torch import Tensor

from ddd_policy_tracer.footprint.provider_usage import record_local_call

EMBEDDING_MODEL = "Qwen/Qwen3-Embedding-0.6B"

logger = logging.getLogger(__name__)


class AbstractEmbeddingService(Protocol):
    """Protocol for embedding service implementations."""

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Generate embeddings for a single document."""
        ...

    def embed_many(
        self,
        texts: list[str],
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[list[float]] | Tensor:
        """Generate embeddings for many documents."""
        ...

    def similarity(
        self,
        query_embedding: list[float],
        document_embedding: list[float],
    ) -> float:
        """Compute similarity between one query embedding and one document embedding."""
        ...

    def similarity_many(
        self,
        query_embeddings: list[list[float]],
        document_embeddings: list[list[float]],
    ) -> list[list[float]]:
        """Compute similarity between many query embeddings and many document embeddings."""
        ...


class EmbeddingService(AbstractEmbeddingService):
    """Service for embedding catalog entities using a sentence transformer model."""

    _instance: "EmbeddingService | None" = None
    _batch_size: int = 16

    @staticmethod
    def get_instance() -> "EmbeddingService":
        """Get a singleton instance of the EmbedService."""
        if EmbeddingService._instance is None:
            EmbeddingService._instance = EmbeddingService()
        return EmbeddingService._instance

    def __init__(self) -> None:
        """Initialize the embedding model for catalog entity representation."""
        # Two requests encoding at once crash the whole process on a Mac's GPU.
        self._encoding = Lock()
        self.model = SentenceTransformer(
            EMBEDDING_MODEL,
            # model_kwargs={"attn_implementation": "flash_attention_2", "device_map": "auto"},
            # tokenizer_kwargs={"padding_side": "left"},
        )

    def embed_one(
        self,
        text: str,
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[float] | Tensor:
        """Generate embeddings for a single document."""
        started = perf_counter()
        with self._encoding:
            embs = self.model.encode(text, prompt_name=prompt_name)  # type: ignore
        record_local_call(
            stage=f"{prompt_name}_embedding",
            model=EMBEDDING_MODEL,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if return_tensor:
            return embs
        return embs.tolist()  # type: ignore

    def embed_many(
        self,
        texts: list[str],
        prompt_name: Literal["query", "document"] = "document",
        return_tensor: bool = False,
    ) -> list[list[float]] | Tensor:
        """Generate embeddings for many documents."""
        started = perf_counter()
        with self._encoding:
            emb_tens = self.model.encode(  # type: ignore
                texts,
                prompt_name=prompt_name,
            )
        record_local_call(
            stage=f"{prompt_name}_embedding",
            model=EMBEDDING_MODEL,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if return_tensor:
            return emb_tens
        return emb_tens.tolist()  # type: ignore

    def similarity(
        self,
        query_embedding: list[float],
        document_embedding: list[float],
    ) -> float:
        """Compute similarity between one query embedding and one document embedding."""
        return self.model.similarity([query_embedding], [document_embedding])[0][0]  # type: ignore

    def similarity_many(
        self,
        query_embeddings: list[list[float]],
        document_embeddings: list[list[float]],
    ) -> list[list[float]]:
        """Compute similarity between many query embeddings and many document embeddings."""
        return self.model.similarity(query_embeddings, document_embeddings).tolist()  # type: ignore
