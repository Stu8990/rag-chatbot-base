"""In-memory vector store implementation for testing."""

import logging
from typing import Any

import numpy as np

from src.core.interfaces.embedder import Embedder
from src.core.interfaces.vector_store import VectorStore
from src.core.models.document import Chunk
from src.core.models.search import SearchQuery, SearchResult

logger = logging.getLogger(__name__)


class InMemoryVectorStore(VectorStore):
    """
    Simple in-memory vector store for testing.

    Uses numpy for cosine similarity computation.
    Not suitable for production - use ChromaVectorStore instead.
    """

    def __init__(self, embedder: Embedder | None = None):
        """
        Initialize in-memory store.

        Args:
            embedder: Embedder for generating vectors
        """
        self._embedder = embedder
        self._chunks: dict[str, Chunk] = {}
        self._embeddings: dict[str, list[float]] = {}

    def add(self, chunks: list[Chunk], overwrite: bool = False) -> int:
        """Add chunks to the store."""
        if not chunks:
            return 0

        if self._embedder is None:
            raise ValueError("Embedder required for add operation")

        added = 0
        for chunk in chunks:
            if chunk.id in self._chunks and not overwrite:
                continue

            embedding = self._embedder.embed(chunk.content)
            self._chunks[chunk.id] = chunk
            self._embeddings[chunk.id] = embedding
            added += 1

        logger.debug(f"Added {added} chunks to in-memory store")
        return added

    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert or update chunks."""
        return self.add(chunks, overwrite=True)

    def search(self, query: SearchQuery) -> list[SearchResult]:
        """Search for similar chunks using cosine similarity."""
        if not self._chunks:
            return []

        if not query.embedding:
            if self._embedder is None:
                raise ValueError("Embedder required or provide query embedding")
            query.embedding = self._embedder.embed(query.text)

        query_vec = np.array(query.embedding)
        results = []

        for chunk_id, embedding in self._embeddings.items():
            chunk = self._chunks[chunk_id]

            # Apply filters
            if query.filters:
                match = all(
                    chunk.metadata.get(k) == v for k, v in query.filters.items()
                )
                if not match:
                    continue

            # Compute cosine similarity
            chunk_vec = np.array(embedding)
            similarity = np.dot(query_vec, chunk_vec) / (
                np.linalg.norm(query_vec) * np.linalg.norm(chunk_vec)
            )

            if similarity >= query.min_score:
                results.append(
                    SearchResult(
                        chunk_id=chunk_id,
                        document_id=chunk.document_id,
                        content=chunk.content,
                        score=float(similarity),
                        metadata=chunk.metadata,
                    )
                )

        # Sort by score descending
        results.sort(key=lambda x: x.score, reverse=True)
        return results[: query.top_k]

    def delete(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        to_delete = [
            cid for cid, c in self._chunks.items() if c.document_id == document_id
        ]
        for cid in to_delete:
            del self._chunks[cid]
            del self._embeddings[cid]
        return len(to_delete) > 0

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """Delete chunks matching filter criteria."""
        to_delete = []
        for cid, chunk in self._chunks.items():
            if all(chunk.metadata.get(k) == v for k, v in filters.items()):
                to_delete.append(cid)

        for cid in to_delete:
            del self._chunks[cid]
            del self._embeddings[cid]

        return len(to_delete)

    def clear(self) -> None:
        """Clear all data."""
        self._chunks.clear()
        self._embeddings.clear()
        logger.debug("Cleared in-memory store")

    @property
    def count(self) -> int:
        """Return total chunk count."""
        return len(self._chunks)
