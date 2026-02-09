"""Document and Chunk data models."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class Document:
    """
    Represents a loaded document.

    Attributes:
        id: Unique document identifier
        content: Full text content of the document
        metadata: Additional document metadata (author, tags, etc.)
        source: Original file path or URL
        created_at: Timestamp when the document was loaded
    """

    id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    created_at: datetime = field(default_factory=datetime.utcnow)

    def __post_init__(self) -> None:
        """Validate document after initialization."""
        if not self.id:
            raise ValueError("Document ID cannot be empty")
        if not self.content:
            raise ValueError("Document content cannot be empty")


@dataclass
class Chunk:
    """
    Represents a document chunk for vector indexing.

    Attributes:
        id: Unique chunk identifier
        document_id: ID of the parent document
        content: Text content of the chunk
        embedding: Vector embedding (populated during indexing)
        metadata: Chunk-specific metadata
        index: Position of this chunk within the document
    """

    id: str
    document_id: str
    content: str
    embedding: list[float] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    index: int = 0

    def __post_init__(self) -> None:
        """Validate chunk after initialization."""
        if not self.id:
            raise ValueError("Chunk ID cannot be empty")
        if not self.document_id:
            raise ValueError("Document ID cannot be empty")
        if not self.content:
            raise ValueError("Chunk content cannot be empty")

    def to_dict(self) -> dict[str, Any]:
        """Convert chunk to dictionary (excluding embedding for serialization)."""
        return {
            "id": self.id,
            "document_id": self.document_id,
            "content": self.content,
            "metadata": self.metadata,
            "index": self.index,
        }
