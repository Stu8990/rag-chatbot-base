"""Integration tests for API endpoints."""

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import reset_container


@pytest.fixture(autouse=True)
def reset_app():
    """Reset container before each test."""
    reset_container()
    yield
    reset_container()


@pytest.fixture
def client():
    """Create test client with mocked dependencies."""
    # Import here to avoid initialization issues
    from unittest.mock import patch

    from src.main import app

    # Mock the container creation to use test dependencies
    with patch("src.api.dependencies.get_container") as mock_get_container:
        from tests.conftest import MockEmbedder, MockLanguageModel, MockVectorStore

        from src.config import get_settings
        from src.container import Container
        from src.services.chat_service import ChatService
        from src.services.rag_service import RAGService

        settings = get_settings()
        embedder = MockEmbedder()
        vector_store = MockVectorStore()
        llm = MockLanguageModel()

        rag_service = RAGService(
            embedder=embedder,
            vector_store=vector_store,
            chunk_size=100,
            chunk_overlap=10,
        )

        chat_service = ChatService(
            rag_service=rag_service,
            llm=llm,
        )

        container = Container(
            settings=settings,
            embedder=embedder,
            vector_store=vector_store,
            llm=llm,
            message_provider=None,
            rag_service=rag_service,
            chat_service=chat_service,
            webhook_service=None,
        )

        mock_get_container.return_value = container

        with TestClient(app) as test_client:
            yield test_client


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_check(self, client: TestClient):
        """Test health endpoint returns healthy status."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "version" in data
        assert "components" in data


class TestChatEndpoint:
    """Tests for chat endpoint."""

    def test_chat_success(self, client: TestClient):
        """Test successful chat request."""
        response = client.post(
            "/api/chat",
            json={"message": "Hello, how are you?"},
        )

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "sources" in data
        assert "confidence" in data

    def test_chat_with_user_id(self, client: TestClient):
        """Test chat with user ID."""
        response = client.post(
            "/api/chat",
            json={
                "message": "Test message",
                "user_id": "test-user-123",
            },
        )

        assert response.status_code == 200

    def test_chat_with_history(self, client: TestClient):
        """Test chat with conversation history."""
        response = client.post(
            "/api/chat",
            json={
                "message": "Follow up question",
                "history": [
                    {"role": "user", "content": "First message"},
                    {"role": "assistant", "content": "First response"},
                ],
            },
        )

        assert response.status_code == 200

    def test_chat_empty_message(self, client: TestClient):
        """Test chat with empty message."""
        response = client.post(
            "/api/chat",
            json={"message": ""},
        )

        assert response.status_code == 422  # Validation error

    def test_chat_message_too_long(self, client: TestClient):
        """Test chat with message exceeding limit."""
        response = client.post(
            "/api/chat",
            json={"message": "x" * 5000},
        )

        assert response.status_code == 422  # Validation error


class TestDocumentsEndpoint:
    """Tests for documents endpoints."""

    def test_get_stats_empty(self, client: TestClient):
        """Test getting stats with no documents."""
        response = client.get("/api/documents/stats")

        assert response.status_code == 200
        data = response.json()
        assert "total_chunks" in data
        assert data["total_chunks"] == 0

    def test_clear_documents(self, client: TestClient):
        """Test clearing documents."""
        response = client.delete("/api/documents")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
