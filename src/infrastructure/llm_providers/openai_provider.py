"""OpenAI LLM provider implementation."""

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


class OpenAILanguageModel(LanguageModel):
    """
    LLM implementation using OpenAI API.

    Supports GPT-4, GPT-3.5-turbo, and other OpenAI models.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
    ):
        """
        Initialize OpenAI LLM.

        Args:
            api_key: OpenAI API key
            model: Model identifier (e.g., gpt-4o-mini, gpt-4o)
        """
        self._api_key = api_key
        self._model = model
        self._client: OpenAI | None = None

    @property
    def _openai_client(self) -> OpenAI:
        """Lazy load OpenAI client."""
        if self._client is None:
            if not self._api_key:
                raise LLMError("OpenAI API key not configured")
            self._client = OpenAI(api_key=self._api_key)
            logger.info(f"OpenAI client initialized with model: {self._model}")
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
        """Generate a response using OpenAI."""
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

            response = self._openai_client.chat.completions.create(
                model=self._model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
            )

            result = response.choices[0].message.content.strip()
            logger.debug(
                f"OpenAI response generated",
                extra={"model": self._model, "tokens": response.usage.total_tokens},
            )
            return result

        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise LLMError(f"Failed to generate response: {e}")

    @property
    def model_name(self) -> str:
        """Return the model identifier."""
        return self._model

    def is_available(self) -> bool:
        """Check if OpenAI service is available."""
        if not self._api_key:
            return False
        try:
            self._openai_client.models.list()
            return True
        except Exception:
            return False
