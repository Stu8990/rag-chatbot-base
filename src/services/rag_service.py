"""RAG (Retrieval-Augmented Generation) service implementation."""

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any

from src.core.exceptions import RAGError
from src.core.interfaces.embedder import Embedder
from src.core.interfaces.vector_store import VectorStore
from src.core.models.document import Chunk, Document
from src.core.models.search import SearchQuery, SearchResult

logger = logging.getLogger(__name__)


@dataclass
class RAGResult:
    """Consistent return type for RAG operations."""

    context: str
    sources: list[dict[str, Any]]
    top_score: float


class RAGService:
    """
    Retrieval-Augmented Generation service.

    Handles document indexing (chunking + embedding) and semantic search.
    Follows Single Responsibility Principle - only RAG operations.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_score: float = 0.3,
        enable_reranking: bool = False,
    ):
        """
        Initialize RAG service.

        Args:
            embedder: Text embedding provider
            vector_store: Vector database for storage/search
            chunk_size: Maximum characters per chunk
            chunk_overlap: Overlap between consecutive chunks
            min_score: Minimum similarity score for results
            enable_reranking: Enable reranking (placeholder for future)
        """
        self._embedder = embedder
        self._vector_store = vector_store
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._min_score = min_score
        self._enable_reranking = enable_reranking

    def index_document(self, document: Document, overwrite: bool = False) -> int:
        """
        Index a document by chunking and embedding.

        Args:
            document: Document to index
            overwrite: If True, replace existing chunks for this document

        Returns:
            Number of chunks indexed
        """
        try:
            chunks = self._create_chunks(document)

            if not chunks:
                logger.warning(f"No chunks created for document: {document.id}")
                return 0

            # Embed all chunks
            texts = [chunk.content for chunk in chunks]
            embeddings = self._embedder.embed_batch(texts)

            for chunk, embedding in zip(chunks, embeddings):
                chunk.embedding = embedding

            # Store chunks
            if overwrite:
                count = self._vector_store.upsert(chunks)
            else:
                count = self._vector_store.add(chunks)

            logger.info(f"Indexed {count} chunks for document: {document.id}")
            return count

        except Exception as e:
            logger.error(f"Failed to index document {document.id}: {e}")
            raise RAGError(f"Indexing failed: {e}", details={"document_id": document.id})

    def index_documents(
        self, documents: list[Document], overwrite: bool = False
    ) -> dict[str, int]:
        """
        Index multiple documents.

        Args:
            documents: List of documents to index
            overwrite: If True, replace existing chunks

        Returns:
            Dict mapping document_id to chunk count
        """
        results = {}
        for doc in documents:
            try:
                count = self.index_document(doc, overwrite=overwrite)
                results[doc.id] = count
            except RAGError as e:
                logger.warning(f"Skipping document {doc.id}: {e.message}")
                results[doc.id] = 0

        total = sum(results.values())
        logger.info(f"Indexed {total} chunks from {len(documents)} documents")
        return results

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        """
        Search for relevant chunks.

        Args:
            query: Search query text
            top_k: Maximum number of results

        Returns:
            List of search results sorted by score
        """
        try:
            embedding = self._embedder.embed(query)
            search_query = SearchQuery(
                text=query,
                embedding=embedding,
                top_k=top_k,
                min_score=self._min_score,
            )
            results = self._vector_store.search(search_query)

            # Apply min_score filter (in case store doesn't filter)
            results = [r for r in results if r.score >= self._min_score]

            # Placeholder for reranking (future enhancement)
            if self._enable_reranking:
                results = self._rerank(query, results)

            return results

        except Exception as e:
            logger.error(f"Search failed: {e}")
            raise RAGError(f"Search failed: {e}")

    def retrieve(self, query: str, top_k: int = 3) -> RAGResult:
        """
        Retrieve context for LLM generation.

        This is the main method used by ChatService to get relevant context.

        Args:
            query: User query
            top_k: Number of chunks to retrieve

        Returns:
            RAGResult with context string and source metadata
        """
        results = self.search(query, top_k)

        if not results:
            return RAGResult(context="", sources=[], top_score=0.0)

        # Build context from chunks
        context = "\n\n---\n\n".join(r.content for r in results)

        # Build source metadata
        sources = [
            {
                "chunk_id": r.chunk_id,
                "document_id": r.document_id,
                "content": r.content[:200] + "..." if len(r.content) > 200 else r.content,
                "score": round(r.score, 3),
                "metadata": r.metadata,
            }
            for r in results
        ]

        return RAGResult(
            context=context,
            sources=sources,
            top_score=results[0].score if results else 0.0,
        )

    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        return self._vector_store.delete(document_id)

    def clear(self) -> None:
        """Clear all indexed data."""
        self._vector_store.clear()
        logger.info("Cleared all indexed data")

    @property
    def chunk_count(self) -> int:
        """Return total number of indexed chunks."""
        return self._vector_store.count

    def _create_chunks(self, document: Document) -> list[Chunk]:
        """
        Split document into overlapping chunks.

        Uses simple character-based chunking with overlap.
        """
        content = document.content
        chunks = []

        if not content.strip():
            return chunks

        start = 0
        chunk_index = 0

        while start < len(content):
            # Calculate end position
            end = start + self._chunk_size

            # Try to break at sentence/paragraph boundary
            if end < len(content):
                # Look for paragraph break
                para_break = content.rfind("\n\n", start, end)
                if para_break > start + self._chunk_size // 2:
                    end = para_break + 2
                else:
                    # Look for sentence break
                    for sep in [". ", "! ", "? ", "\n"]:
                        sent_break = content.rfind(sep, start, end)
                        if sent_break > start + self._chunk_size // 2:
                            end = sent_break + len(sep)
                            break

            chunk_content = content[start:end].strip()

            if chunk_content:
                # Generate deterministic chunk ID
                chunk_id = hashlib.md5(
                    f"{document.id}:{chunk_index}:{chunk_content[:50]}".encode()
                ).hexdigest()[:12]

                chunks.append(
                    Chunk(
                        id=chunk_id,
                        document_id=document.id,
                        content=chunk_content,
                        index=chunk_index,
                        metadata={
                            **document.metadata,
                            "source": document.source,
                            "chunk_index": chunk_index,
                        },
                    )
                )
                chunk_index += 1

            # Move start with overlap
            start = end - self._chunk_overlap
            if start <= 0 or end >= len(content):
                break

        return chunks

    def _rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """
        Placeholder for reranking logic.

        Future enhancement: integrate cross-encoder reranker.
        """
        # TODO: Implement cross-encoder reranking
        # Example: Use sentence-transformers CrossEncoder
        return results
