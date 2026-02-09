"""Pytest fixtures and test configuration."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from src.core.interfaces.embedder import Embedder
from src.core.interfaces.llm import LanguageModel
from src.core.interfaces.vector_store import VectorStore
from src.core.models.document import Chunk, Document
from src.core.models.message import ChatMessage
from src.core.models.search import SearchQuery, SearchResult
from src.services.chat_service import ChatService
from src.services.rag_service import RAGService


class MockEmbedder(Embedder):
    """Mock embedder for testing."""

    def __init__(self, dimension: int = 384):
        self._dimension = dimension

    def embed(self, text: str) -> list[float]:
        # Return deterministic embedding based on text hash
        import hashlib
        hash_val = int(hashlib.md5(text.encode()).hexdigest()[:8], 16)
        return [(hash_val + i) % 100 / 100.0 for i in range(self._dimension)]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def model_name(self) -> str:
        return "mock-embedder"


class MockVectorStore(VectorStore):
    """In-memory mock vector store for testing."""

    def __init__(self):
        self._chunks: dict[str, Chunk] = {}

    def add(self, chunks: list[Chunk], overwrite: bool = False) -> int:
        added = 0
        for chunk in chunks:
            if chunk.id not in self._chunks or overwrite:
                self._chunks[chunk.id] = chunk
                added += 1
        return added

    def upsert(self, chunks: list[Chunk]) -> int:
        return self.add(chunks, overwrite=True)

    def search(self, query: SearchQuery) -> list[SearchResult]:
        # Simple mock search - return all chunks with fake scores
        results = []
        for chunk in list(self._chunks.values())[:query.top_k]:
            results.append(
                SearchResult(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    content=chunk.content,
                    score=0.8,  # Fixed score for testing
                    metadata=chunk.metadata,
                )
            )
        return results

    def delete(self, document_id: str) -> bool:
        to_delete = [k for k, v in self._chunks.items() if v.document_id == document_id]
        for key in to_delete:
            del self._chunks[key]
        return len(to_delete) > 0

    def delete_by_filter(self, filters: dict[str, Any]) -> int:
        # Simple filter implementation for testing
        return 0

    def clear(self) -> None:
        self._chunks.clear()

    @property
    def count(self) -> int:
        return len(self._chunks)


class MockLanguageModel(LanguageModel):
    """Mock LLM for testing."""

    def __init__(self, response: str = "This is a mock response."):
        self._response = response

    def generate(
        self,
        prompt: str,
        context: str | None = None,
        history: list[ChatMessage] | None = None,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> str:
        return self._response

    @property
    def model_name(self) -> str:
        return "mock-llm"

    @property
    def is_available(self) -> bool:
        return True


@pytest.fixture
def mock_embedder() -> MockEmbedder:
    """Provide a mock embedder."""
    return MockEmbedder()


@pytest.fixture
def mock_vector_store() -> MockVectorStore:
    """Provide a mock vector store."""
    return MockVectorStore()


@pytest.fixture
def mock_llm() -> MockLanguageModel:
    """Provide a mock LLM."""
    return MockLanguageModel()


@pytest.fixture
def rag_service(mock_embedder: MockEmbedder, mock_vector_store: MockVectorStore) -> RAGService:
    """Provide a RAGService with mock dependencies."""
    return RAGService(
        embedder=mock_embedder,
        vector_store=mock_vector_store,
        chunk_size=100,
        chunk_overlap=10,
        min_score=0.3,
    )


@pytest.fixture
def chat_service(rag_service: RAGService, mock_llm: MockLanguageModel) -> ChatService:
    """Provide a ChatService with mock dependencies."""
    return ChatService(
        rag_service=rag_service,
        llm=mock_llm,
        confidence_threshold=0.7,
    )


@pytest.fixture
def sample_document() -> Document:
    """Provide a sample document for testing."""
    return Document(
        id="test-doc-1",
        content="This is a test document about artificial intelligence. "
        "AI is transforming many industries. Machine learning is a subset of AI. "
        "Deep learning uses neural networks for complex tasks.",
        source="test.md",
        metadata={"type": "test"},
    )


@pytest.fixture
def sample_documents() -> list[Document]:
    """Provide multiple sample documents for testing."""
    return [
        Document(
            id="doc-1",
            content="Python is a programming language. It is widely used for web development.",
            source="python.md",
            metadata={"topic": "programming"},
        ),
        Document(
            id="doc-2",
            content="FastAPI is a modern web framework. It is built on Starlette and Pydantic.",
            source="fastapi.md",
            metadata={"topic": "frameworks"},
        ),
    ]
