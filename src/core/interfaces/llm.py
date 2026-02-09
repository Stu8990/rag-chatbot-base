"""LanguageModel interface for LLM providers."""

from abc import ABC, abstractmethod

from ..models.message import ChatMessage


class LanguageModel(ABC):
    """
    Abstract interface for Large Language Model providers.

    Implementations:
        - OpenAILanguageModel: Uses OpenAI API
        - GroqLanguageModel: Uses Groq API

    Example:
        llm = GroqLanguageModel(api_key="...", model="llama-3.1-8b-instant")
        response = llm.generate(prompt="Hello!", context="...")
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        context: str | None = None,
        history: list[ChatMessage] | None = None,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> str:
        """
        Generate a response using the LLM.

        Args:
            prompt: User prompt/question
            context: Additional context (e.g., from RAG)
            history: Conversation history
            max_tokens: Maximum tokens in response
            temperature: Sampling temperature (0.0-1.0)

        Returns:
            Generated response text

        Raises:
            LLMError: If generation fails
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

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check if the LLM service is available.

        Returns:
            True if the service is reachable
        """
        pass
