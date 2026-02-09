"""Search query and result data models."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SearchQuery:
    """
    Query for vector search operations.

    Attributes:
        text: Original query text
        embedding: Query embedding vector (populated by RAGService)
        top_k: Number of results to return
        min_score: Minimum similarity score threshold
        filters: Metadata filters for search
    """

    text: str
    embedding: list[float] = field(default_factory=list)
    top_k: int = 5
    min_score: float = 0.0
    filters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate query after initialization."""
        if not self.text:
            raise ValueError("Query text cannot be empty")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.min_score < 0.0 or self.min_score > 1.0:
            raise ValueError("min_score must be between 0.0 and 1.0")


@dataclass
class SearchResult:
    """
    Result from vector search.

    Attributes:
        chunk_id: ID of the matched chunk
        document_id: ID of the parent document
        content: Text content of the chunk
        score: Similarity score (0.0 to 1.0)
        metadata: Chunk metadata
    """

    chunk_id: str
    document_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert result to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "content": self.content,
            "score": round(self.score, 3),
            "metadata": self.metadata,
        }
