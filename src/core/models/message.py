"""Chat message and response data models."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal


@dataclass
class ChatMessage:
    """
    Represents a single chat message.

    Attributes:
        role: Message sender role ("user" or "assistant")
        content: Message text content
        timestamp: When the message was created
        metadata: Additional message metadata
    """

    role: Literal["user", "assistant"]
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert message to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


@dataclass
class ChatResponse:
    """
    Response from the chat service.

    Attributes:
        message: Response text
        sources: List of source documents used
        confidence: Confidence score (0.0 to 1.0)
        metadata: Additional response metadata
    """

    message: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate response after initialization."""
        if self.confidence < 0.0 or self.confidence > 1.0:
            raise ValueError("Confidence must be between 0.0 and 1.0")

    def to_dict(self) -> dict[str, Any]:
        """Convert response to dictionary."""
        return {
            "message": self.message,
            "sources": self.sources,
            "confidence": round(self.confidence, 3),
            "metadata": self.metadata,
        }
