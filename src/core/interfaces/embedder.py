"""Embedder interface for text embedding providers."""

from abc import ABC, abstractmethod


class Embedder(ABC):
    """
    Abstract interface for text embedding providers.

    Implementations:
        - SentenceTransformerEmbedder: Uses sentence-transformers library
        - OpenAIEmbedder: Uses OpenAI embedding API

    Example:
        embedder = SentenceTransformerEmbedder(model_name="all-MiniLM-L6-v2")
        vector = embedder.embed("Hello, world!")
        vectors = embedder.embed_batch(["Hello", "World"])
    """

    @abstractmethod
    def embed(self, text: str) -> list[float]:
        """
        Embed a single text into a vector.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats

        Raises:
            EmbeddingError: If embedding fails
        """
        pass

    @abstractmethod
    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts efficiently.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors

        Raises:
            EmbeddingError: If embedding fails
        """
        pass

    @property
    @abstractmethod
    def dimension(self) -> int:
        """
        Return the embedding dimension.

        Returns:
            Number of dimensions in the embedding vector
        """
        pass

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Return the model identifier.

        Returns:
            Model name string
        """
        pass
