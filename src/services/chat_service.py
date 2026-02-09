"""Chat service implementation."""

import logging
from typing import Optional

from src.core.interfaces.llm import LanguageModel
from src.core.models.message import ChatMessage, ChatResponse
from src.services.rag_service import RAGService

logger = logging.getLogger(__name__)


class ChatService:
    """
    Chat service that combines RAG retrieval with LLM generation.

    Follows Single Responsibility: orchestrates chat flow only.
    Depends on abstractions (LanguageModel interface, RAGService).
    """

    DEFAULT_SYSTEM_PROMPT = """You are a helpful assistant. Answer the user's question based on the provided context.
If the context doesn't contain relevant information, say so honestly.
Be concise and helpful."""

    def __init__(
        self,
        rag_service: RAGService,
        llm: LanguageModel,
        confidence_threshold: float = 0.7,
        system_prompt: Optional[str] = None,
        top_k: int = 3,
    ):
        """
        Initialize chat service.

        Args:
            rag_service: RAG service for context retrieval
            llm: Language model for response generation
            confidence_threshold: Minimum confidence to include sources
            system_prompt: Optional custom system prompt
            top_k: Number of context chunks to retrieve
        """
        self._rag_service = rag_service
        self._llm = llm
        self._confidence_threshold = confidence_threshold
        self._system_prompt = system_prompt or self.DEFAULT_SYSTEM_PROMPT
        self._top_k = top_k

    def chat(
        self,
        message: str,
        history: Optional[list[ChatMessage]] = None,
        user_id: Optional[str] = None,
    ) -> ChatResponse:
        """
        Process a chat message and generate a response.

        Args:
            message: User message
            history: Optional conversation history
            user_id: Optional user identifier for logging

        Returns:
            ChatResponse with message, sources, and confidence
        """
        logger.info(f"Processing chat message{f' for user {user_id}' if user_id else ''}")

        # Retrieve relevant context
        rag_result = self._rag_service.retrieve(message, top_k=self._top_k)

        # Build prompt with context
        prompt = self._build_prompt(message, rag_result.context)

        # Generate response
        response_text = self._llm.generate(
            prompt=prompt,
            context=rag_result.context if rag_result.context else None,
            history=history,
        )

        # Determine confidence based on retrieval score
        confidence = rag_result.top_score if rag_result.sources else 0.0

        # Only include sources if confidence meets threshold
        sources = []
        if confidence >= self._confidence_threshold:
            sources = rag_result.sources

        return ChatResponse(
            message=response_text,
            sources=sources,
            confidence=round(confidence, 3),
            metadata={
                "model": self._llm.model_name,
                "chunks_retrieved": len(rag_result.sources),
            },
        )

    def chat_without_rag(
        self,
        message: str,
        history: Optional[list[ChatMessage]] = None,
    ) -> ChatResponse:
        """
        Process a chat message without RAG context.

        Useful for general conversation or when RAG is not needed.

        Args:
            message: User message
            history: Optional conversation history

        Returns:
            ChatResponse without sources
        """
        response_text = self._llm.generate(
            prompt=message,
            context=None,
            history=history,
        )

        return ChatResponse(
            message=response_text,
            sources=[],
            confidence=0.0,
            metadata={"model": self._llm.model_name, "rag_enabled": False},
        )

    def _build_prompt(self, message: str, context: str) -> str:
        """Build the prompt with system instructions and context."""
        if context:
            return f"""{self._system_prompt}

Context:
{context}

User question: {message}

Answer:"""
        else:
            return f"""{self._system_prompt}

User question: {message}

Answer:"""

    @property
    def is_available(self) -> bool:
        """Check if the chat service is ready."""
        return self._llm.is_available
