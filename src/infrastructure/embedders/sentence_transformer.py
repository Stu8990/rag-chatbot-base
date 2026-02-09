"""SentenceTransformer embedder implementation."""

import logging

from sentence_transformers import SentenceTransformer

from src.core.exceptions import EmbeddingError
from src.core.interfaces.embedder import Embedder

logger = logging.getLogger(__name__)


class SentenceTransformerEmbedder(Embedder):
    """
    Embedder using sentence-transformers library.

    This is the default embedder, suitable for most use cases.
    Uses local models that don't require API calls.

    Recommended models:
        - all-MiniLM-L6-v2: Fast, good quality (384 dimensions)
        - all-mpnet-base-v2: Higher quality, slower (768 dimensions)
        - paraphrase-multilingual-MiniLM-L12-v2: Multi-language support
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedder with a model.

        Args:
            model_name: Name of the sentence-transformers model
        """
        self._model_name = model_name
        self._model: SentenceTransformer | None = None
        self._dimension: int | None = None

    @property
    def _embedder(self) -> SentenceTransformer:
        """Lazy load the model on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self._model_name}")
            try:
                self._model = SentenceTransformer(self._model_name)
                self._dimension = self._model.get_sentence_embedding_dimension()
                logger.info(
                    f"Loaded model {self._model_name} with dimension {self._dimension}"
                )
            except Exception as e:
                raise EmbeddingError(
                    f"Failed to load embedding model: {e}",
                    details={"model": self._model_name},
                )
        return self._model

    def embed(self, text: str) -> list[float]:
        """
        Embed a single text into a vector.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        if not text or not text.strip():
            raise EmbeddingError("Cannot embed empty text")

        try:
            embedding = self._embedder.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            raise EmbeddingError(
                f"Failed to embed text: {e}",
                details={"text_length": len(text)},
            )

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Embed multiple texts efficiently.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        if not texts:
            return []

        # Filter empty texts
        valid_texts = [t for t in texts if t and t.strip()]
        if not valid_texts:
            raise EmbeddingError("All texts are empty")

        try:
            embeddings = self._embedder.encode(valid_texts, convert_to_numpy=True)
            return embeddings.tolist()
        except Exception as e:
            raise EmbeddingError(
                f"Failed to embed batch: {e}",
                details={"batch_size": len(texts)},
            )

    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        if self._dimension is None:
            # Force model loading to get dimension
            _ = self._embedder
        return self._dimension  # type: ignore

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return self._model_name
