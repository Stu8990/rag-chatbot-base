"""Unit tests for RAGService."""

import pytest

from src.core.models.document import Document
from src.services.rag_service import RAGResult, RAGService


class TestRAGService:
    """Test suite for RAGService."""

    def test_index_document(self, rag_service: RAGService, sample_document: Document):
        """Test indexing a single document."""
        count = rag_service.index_document(sample_document)

        assert count > 0
        assert rag_service.chunk_count > 0

    def test_index_empty_document(self, rag_service: RAGService):
        """Test indexing an empty document."""
        empty_doc = Document(id="empty", content="", source="empty.txt")
        count = rag_service.index_document(empty_doc)

        assert count == 0

    def test_index_documents(self, rag_service: RAGService, sample_documents: list[Document]):
        """Test indexing multiple documents."""
        results = rag_service.index_documents(sample_documents)

        assert len(results) == 2
        assert all(count > 0 for count in results.values())

    def test_search(self, rag_service: RAGService, sample_document: Document):
        """Test searching after indexing."""
        rag_service.index_document(sample_document)
        results = rag_service.search("artificial intelligence")

        assert len(results) > 0
        assert results[0].score >= rag_service._min_score

    def test_search_empty_store(self, rag_service: RAGService):
        """Test searching with no indexed documents."""
        results = rag_service.search("test query")

        assert len(results) == 0

    def test_retrieve(self, rag_service: RAGService, sample_document: Document):
        """Test retrieve method returns RAGResult."""
        rag_service.index_document(sample_document)
        result = rag_service.retrieve("what is AI")

        assert isinstance(result, RAGResult)
        assert result.context != ""
        assert len(result.sources) > 0
        assert result.top_score > 0

    def test_retrieve_empty_store(self, rag_service: RAGService):
        """Test retrieve with no indexed documents."""
        result = rag_service.retrieve("test query")

        assert isinstance(result, RAGResult)
        assert result.context == ""
        assert len(result.sources) == 0
        assert result.top_score == 0.0

    def test_delete_document(self, rag_service: RAGService, sample_document: Document):
        """Test deleting a document."""
        rag_service.index_document(sample_document)
        initial_count = rag_service.chunk_count

        deleted = rag_service.delete_document(sample_document.id)

        assert deleted is True
        assert rag_service.chunk_count < initial_count

    def test_clear(self, rag_service: RAGService, sample_document: Document):
        """Test clearing all documents."""
        rag_service.index_document(sample_document)
        assert rag_service.chunk_count > 0

        rag_service.clear()

        assert rag_service.chunk_count == 0

    def test_index_with_overwrite(self, rag_service: RAGService, sample_document: Document):
        """Test indexing with overwrite flag."""
        # First index
        count1 = rag_service.index_document(sample_document)

        # Modify and reindex with overwrite
        sample_document.content = "Updated content for testing."
        count2 = rag_service.index_document(sample_document, overwrite=True)

        assert count1 > 0
        assert count2 > 0

    def test_chunking(self, rag_service: RAGService):
        """Test that long documents are chunked correctly."""
        long_content = "This is a sentence. " * 100
        doc = Document(id="long-doc", content=long_content, source="long.txt")

        count = rag_service.index_document(doc)

        # Should create multiple chunks
        assert count > 1
