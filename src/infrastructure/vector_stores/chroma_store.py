"""ChromaDB vector store implementation."""

import logging
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.core.exceptions import VectorStoreError
from src.core.interfaces.embedder import Embedder
from src.core.interfaces.vector_store import VectorStore
from src.core.models.document import Chunk
from src.core.models.search import SearchQuery, SearchResult

logger = logging.getLogger(__name__)


class ChromaVectorStore(VectorStore):
    """
    Vector store implementation using ChromaDB.

    ChromaDB provides persistent storage with automatic embedding management.
    Supports both in-memory and disk-based persistence.
    """

    def __init__(
        self,
        collection_name: str,
        persist_directory: str | None = None,
        embedder: Embedder | None = None,
    ):
        """
        Initialize ChromaDB vector store.

        Args:
            collection_name: Name of the collection
            persist_directory: Path for persistence (None for in-memory)
            embedder: Embedder for generating vectors (required for add operations)
        """
        self._collection_name = collection_name
        self._persist_directory = persist_directory
        self._embedder = embedder
        self._client: chromadb.Client | None = None
        self._collection = None

    @property
    def _chroma_client(self) -> chromadb.Client:
        """Lazy load ChromaDB client."""
        if self._client is None:
            try:
                if self._persist_directory:
                    Path(self._persist_directory).mkdir(parents=True, exist_ok=True)
                    self._client = chromadb.PersistentClient(
                        path=self._persist_directory,
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                    logger.info(f"ChromaDB initialized at {self._persist_directory}")
                else:
                    self._client = chromadb.Client(
                        settings=ChromaSettings(anonymized_telemetry=False)
                    )
                    logger.info("ChromaDB initialized in-memory")
            except Exception as e:
                raise VectorStoreError(f"Failed to initialize ChromaDB: {e}")
        return self._client

    @property
    def _coll(self):
        """Get or create the collection."""
        if self._collection is None:
            self._collection = self._chroma_client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def add(self, chunks: list[Chunk], overwrite: bool = False) -> int:
        """Add chunks to the store."""
        if not chunks:
            return 0

        if self._embedder is None:
            raise VectorStoreError("Embedder required for add operation")

        try:
            ids = [c.id for c in chunks]
            documents = [c.content for c in chunks]
            metadatas = [
                {
                    "document_id": c.document_id,
                    "index": c.index,
                    **c.metadata,
                }
                for c in chunks
            ]

            # Generate embeddings
            embeddings = self._embedder.embed_batch(documents)

            if overwrite:
                # Delete existing chunks first
                existing = self._coll.get(ids=ids)
                if existing["ids"]:
                    self._coll.delete(ids=existing["ids"])

            self._coll.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

            logger.info(f"Added {len(chunks)} chunks to collection")
            return len(chunks)

        except Exception as e:
            raise VectorStoreError(
                f"Failed to add chunks: {e}",
                details={"chunk_count": len(chunks)},
            )

    def upsert(self, chunks: list[Chunk]) -> int:
        """Insert or update chunks (idempotent)."""
        if not chunks:
            return 0

        if self._embedder is None:
            raise VectorStoreError("Embedder required for upsert operation")

        try:
            ids = [c.id for c in chunks]
            documents = [c.content for c in chunks]
            metadatas = [
                {
                    "document_id": c.document_id,
                    "index": c.index,
                    **c.metadata,
                }
                for c in chunks
            ]

            embeddings = self._embedder.embed_batch(documents)

            self._coll.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )

            logger.info(f"Upserted {len(chunks)} chunks")
            return len(chunks)

        except Exception as e:
            raise VectorStoreError(f"Failed to upsert chunks: {e}")

    def search(self, query: SearchQuery) -> list[SearchResult]:
        """Search for similar chunks."""
        if not query.embedding:
            if self._embedder is None:
                raise VectorStoreError("Embedder required or provide query embedding")
            query.embedding = self._embedder.embed(query.text)

        try:
            results = self._coll.query(
                query_embeddings=[query.embedding],
                n_results=query.top_k,
                where=query.filters if query.filters else None,
                include=["documents", "metadatas", "distances"],
            )

            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, chunk_id in enumerate(results["ids"][0]):
                    # ChromaDB returns distances, convert to similarity
                    distance = results["distances"][0][i]
                    score = 1 - distance  # Cosine distance to similarity

                    if score < query.min_score:
                        continue

                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    document_id = metadata.pop("document_id", "unknown")

                    search_results.append(
                        SearchResult(
                            chunk_id=chunk_id,
                            document_id=document_id,
                            content=results["documents"][0][i],
                            score=score,
                            metadata=metadata,
                        )
                    )

            return search_results

        except Exception as e:
            raise VectorStoreError(f"Search failed: {e}")

    def delete(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        try:
            self._coll.delete(where={"document_id": document_id})
            logger.info(f"Deleted chunks for document: {document_id}")
            return True
        except Exception as e:
            raise VectorStoreError(f"Failed to delete document: {e}")

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        """Delete chunks matching filter criteria."""
        if not filters:
            return 0

        try:
            # Get matching IDs first
            results = self._coll.get(where=filters)
            if results["ids"]:
                self._coll.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks by filter")
                return len(results["ids"])
            return 0
        except Exception as e:
            raise VectorStoreError(f"Failed to delete by filter: {e}")

    def clear(self) -> None:
        """Clear all data from the store."""
        try:
            self._chroma_client.delete_collection(self._collection_name)
            self._collection = None
            logger.info(f"Cleared collection: {self._collection_name}")
        except Exception as e:
            raise VectorStoreError(f"Failed to clear collection: {e}")

    @property
    def count(self) -> int:
        """Return total chunk count."""
        try:
            return self._coll.count()
        except Exception:
            return 0
