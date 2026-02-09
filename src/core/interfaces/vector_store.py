"""VectorStore interface for vector database operations."""

from abc import ABC, abstractmethod
from typing import Any

from ..models.document import Chunk
from ..models.search import SearchQuery, SearchResult


class VectorStore(ABC):
    """
    Abstract interface for vector database operations.

    Implementations:
        - ChromaVectorStore: Uses ChromaDB for persistence
        - InMemoryVectorStore: In-memory store for testing

    Example:
        store = ChromaVectorStore(collection_name="docs", embedder=embedder)
        store.add(chunks)
        results = store.search(query)
    """

    @abstractmethod
    def add(self, chunks: list[Chunk], overwrite: bool = False) -> int:
        """
        Add chunks to the store.

        Args:
            chunks: List of chunks to add
            overwrite: If True, replace existing chunks with same ID

        Returns:
            Number of chunks added

        Raises:
            VectorStoreError: If operation fails
        """
        pass

    @abstractmethod
    def upsert(self, chunks: list[Chunk]) -> int:
        """
        Insert or update chunks (idempotent indexing).

        Args:
            chunks: List of chunks to upsert

        Returns:
            Number of chunks upserted

        Raises:
            VectorStoreError: If operation fails
        """
        pass

    @abstractmethod
    def search(self, query: SearchQuery) -> list[SearchResult]:
        """
        Search for similar chunks.

        Args:
            query: Search query with text and parameters

        Returns:
            List of search results sorted by similarity

        Raises:
            VectorStoreError: If search fails
        """
        pass

    @abstractmethod
    def delete(self, document_id: str) -> bool:
        """
        Delete all chunks for a document.

        Args:
            document_id: ID of the document to delete

        Returns:
            True if any chunks were deleted

        Raises:
            VectorStoreError: If deletion fails
        """
        pass

    @abstractmethod
    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """
        Delete chunks matching filter criteria.

        Args:
            filters: Metadata filters for deletion

        Returns:
            Number of chunks deleted

        Raises:
            VectorStoreError: If deletion fails
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """
        Clear all data from the store.

        Raises:
            VectorStoreError: If operation fails
        """
        pass

    @property
    @abstractmethod
    def count(self) -> int:
        """
        Return total chunk count.

        Returns:
            Number of chunks in the store
        """
        pass
