"""Groq LLM provider implementation."""

import logging

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.core.exceptions import LLMError
from src.core.interfaces.llm import LanguageModel
from src.core.models.message import ChatMessage

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a helpful assistant that answers questions based on the provided context.

Guidelines:
- Answer based on the context provided
- If the context doesn't contain the answer, say "I don't have that information"
- Be concise and direct
- Don't make up information

Context:
{context}
"""


class GroqLanguageModel(LanguageModel):
    """
    LLM implementation using Groq API.

    Groq provides fast inference for open-source models like Llama.
    Uses OpenAI-compatible API.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.1-8b-instant",
    ):
        """
        Initialize Groq LLM.

        Args:
            api_key: Groq API key
            model: Model identifier (e.g., llama-3.1-8b-instant)
        """
        self._api_key = api_key
        self._model = model
        self._client: OpenAI | None = None

    @property
    def _groq_client(self) -> OpenAI:
        """Lazy load Groq client."""
        if self._client is None:
            if not self._api_key:
                raise LLMError("Groq API key not configured")
            self._client = OpenAI(
                api_key=self._api_key,
                base_url="https://api.groq.com/openai/v1",
            )
            logger.info(f"Groq client initialized with model: {self._model}")
        return self._client

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
    )
    def generate(
        self,
        prompt: str,
        context: str | None = None,
        history: list[ChatMessage] | None = None,
        max_tokens: int = 500,
        temperature: float = 0.7,
    ) -> str:
        """Generate a response using Groq."""
        try:
            messages = []

            # Build system prompt with context
            system_content = SYSTEM_PROMPT.format(
                context=context if context else "No additional context provided."
            )
            messages.append({"role": "system", "content": system_content})

            # Add conversation history
            if history:
                for msg in history[-5:]:  # Last 5 messages
                    messages.append({"role": msg.role, "content": msg.content})

            # Add user prompt
            messages.append({"role": "user", "content": prompt})

            response = self._groq_client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            result = response.choices[0].message.content.strip()
            logger.debug(
                f"Groq response generated",
                extra={"model": self._model, "tokens": response.usage.total_tokens},
            )
            return result

        except Exception as e:
            logger.error(f"Groq generation error: {e}")
            raise LLMError(f"Failed to generate response: {e}")

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return self._model

    def is_available(self) -> bool:
        """Check if Groq service is available."""
        if not self._api_key:
            return False
        try:
            self._groq_client.models.list()
            return True
        except Exception:
            return False
