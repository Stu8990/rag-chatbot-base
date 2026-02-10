"""
Custom exception hierarchy for the RAG Chatbot.

All exceptions inherit from ApplicationError for consistent handling.
"""


class ApplicationError(Exception):
    """Base exception for all application errors."""

    def __init__(self, message: str, details: dict | None = None):
        self.message = message
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> dict:
        """Convert exception to dictionary for API responses."""
        return {
            "error": self.__class__.__name__,
            "message": self.message,
            "details": self.details,
        }


class ConfigurationError(ApplicationError):
    """Raised when configuration is invalid or missing."""

    pass


class EmbeddingError(ApplicationError):
    """Raised when embedding generation fails."""

    pass


class VectorStoreError(ApplicationError):
    """Raised when vector store operations fail."""

    pass


class DocumentLoadError(ApplicationError):
    """Raised when document loading fails."""

    pass


class LLMError(ApplicationError):
    """Raised when LLM operations fail."""

    pass


class RateLimitError(ApplicationError):
    """Raised when rate limit is exceeded."""

    pass


class ValidationError(ApplicationError):
    """Raised when input validation fails."""

    pass


class RAGError(ApplicationError):
    """Raised when RAG pipeline operations fail."""

    pass


class WebhookError(ApplicationError):
    """Raised when webhook processing fails."""

    pass
