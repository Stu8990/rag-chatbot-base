"""Unit tests for ChatService."""

import pytest

from src.core.models.document import Document
from src.core.models.message import ChatMessage, ChatResponse
from src.services.chat_service import ChatService


class TestChatService:
    """Test suite for ChatService."""

    def test_chat_with_context(self, chat_service: ChatService, sample_document: Document):
        """Test chat with RAG context."""
        # First index a document
        chat_service._rag_service.index_document(sample_document)

        response = chat_service.chat("What is AI?")

        assert isinstance(response, ChatResponse)
        assert response.message != ""
        assert "mock" in response.metadata.get("model", "").lower()

    def test_chat_without_context(self, chat_service: ChatService):
        """Test chat when no documents are indexed."""
        response = chat_service.chat("Hello, how are you?")

        assert isinstance(response, ChatResponse)
        assert response.message != ""
        # No sources when nothing is indexed
        assert response.sources == [] or response.confidence < chat_service._confidence_threshold

    def test_chat_with_history(self, chat_service: ChatService):
        """Test chat with conversation history."""
        history = [
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!"),
        ]

        response = chat_service.chat("How are you?", history=history)

        assert isinstance(response, ChatResponse)
        assert response.message != ""

    def test_chat_with_user_id(self, chat_service: ChatService):
        """Test chat with user identifier."""
        response = chat_service.chat("Test message", user_id="user-123")

        assert isinstance(response, ChatResponse)
        assert response.message != ""

    def test_chat_without_rag(self, chat_service: ChatService):
        """Test chat_without_rag method."""
        response = chat_service.chat_without_rag("Tell me a joke")

        assert isinstance(response, ChatResponse)
        assert response.message != ""
        assert response.sources == []
        assert response.metadata.get("rag_enabled") is False

    def test_confidence_threshold(self, chat_service: ChatService, sample_document: Document):
        """Test that sources are included based on confidence threshold."""
        chat_service._rag_service.index_document(sample_document)

        # With high confidence threshold
        chat_service._confidence_threshold = 0.9
        response = chat_service.chat("What is AI?")

        # Mock returns 0.8 score, so sources should be excluded
        assert response.sources == [] or response.confidence >= 0.9

    def test_is_available(self, chat_service: ChatService):
        """Test service availability check."""
        assert chat_service.is_available is True

    def test_response_metadata(self, chat_service: ChatService, sample_document: Document):
        """Test that response includes proper metadata."""
        chat_service._rag_service.index_document(sample_document)

        response = chat_service.chat("Test query")

        assert "model" in response.metadata
        assert "chunks_retrieved" in response.metadata
