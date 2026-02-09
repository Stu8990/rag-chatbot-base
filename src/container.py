"""Dependency Injection Container factory."""

import logging
from dataclasses import dataclass
from typing import Optional

from src.config import Settings
from src.core.interfaces.embedder import Embedder
from src.core.interfaces.llm import LanguageModel
from src.core.interfaces.message_provider import MessageProvider
from src.core.interfaces.vector_store import VectorStore
from src.infrastructure.embedders import SentenceTransformerEmbedder
from src.infrastructure.llm_providers import GroqLanguageModel, OpenAILanguageModel
from src.infrastructure.messaging import TwilioMessageProvider
from src.infrastructure.vector_stores import ChromaVectorStore
from src.services.chat_service import ChatService
from src.services.rag_service import RAGService
from src.services.webhook_service import WebhookService

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """
    Dependency Injection Container.

    Holds all application dependencies, created at startup.
    Follows Dependency Inversion Principle - depends on abstractions.
    """

    settings: Settings
    embedder: Embedder
    vector_store: VectorStore
    llm: LanguageModel
    message_provider: Optional[MessageProvider]
    rag_service: RAGService
    chat_service: ChatService
    webhook_service: Optional[WebhookService]


def create_container(settings: Settings) -> Container:
    """
    Factory function to create the DI container.

    Creates all dependencies based on settings configuration.
    This is the only place where concrete implementations are instantiated.
    """
    logger.info("Creating dependency container...")

    # Create embedder
    embedder = SentenceTransformerEmbedder(
        model_name=settings.vector_db.embedding_model
    )
    logger.info(f"Embedder initialized: {embedder.model_name}")

    # Create vector store
    vector_store = ChromaVectorStore(
        collection_name=settings.vector_db.collection_name,
        persist_directory=settings.vector_db.persist_dir,
        embedder=embedder,
    )
    logger.info(f"Vector store initialized: {settings.vector_db.collection_name}")

    # Create LLM based on provider setting
    llm: LanguageModel
    if settings.llm.provider == "groq":
        llm = GroqLanguageModel(
            api_key=settings.llm.groq_api_key,
            model=settings.llm.model,
            max_tokens=settings.llm.max_tokens,
            temperature=settings.llm.temperature,
        )
    else:  # openai
        llm = OpenAILanguageModel(
            api_key=settings.llm.openai_api_key,
            model=settings.llm.model,
            max_tokens=settings.llm.max_tokens,
            temperature=settings.llm.temperature,
        )
    logger.info(f"LLM initialized: {llm.model_name} ({settings.llm.provider})")

    # Create RAG service
    rag_service = RAGService(
        embedder=embedder,
        vector_store=vector_store,
        chunk_size=settings.rag.chunk_size,
        chunk_overlap=settings.rag.chunk_overlap,
        min_score=settings.rag.min_score,
        enable_reranking=settings.rag.enable_reranking,
    )
    logger.info("RAG service initialized")

    # Create chat service
    chat_service = ChatService(
        rag_service=rag_service,
        llm=llm,
        confidence_threshold=settings.rag.confidence_threshold,
        top_k=settings.rag.top_k,
    )
    logger.info("Chat service initialized")

    # Create message provider if credentials are configured
    message_provider: Optional[MessageProvider] = None
    webhook_service: Optional[WebhookService] = None

    if settings.messaging.twilio_account_sid and settings.messaging.twilio_auth_token:
        message_provider = TwilioMessageProvider(
            account_sid=settings.messaging.twilio_account_sid,
            auth_token=settings.messaging.twilio_auth_token,
            whatsapp_number=settings.messaging.twilio_whatsapp_number,
        )
        webhook_service = WebhookService(
            message_provider=message_provider,
            chat_service=chat_service,
            validate_signatures=not settings.app.debug,  # Disable in debug mode
        )
        logger.info("Twilio messaging and webhook service initialized")
    else:
        logger.warning("Twilio credentials not configured, webhook disabled")

    logger.info("Container created successfully")

    return Container(
        settings=settings,
        embedder=embedder,
        vector_store=vector_store,
        llm=llm,
        message_provider=message_provider,
        rag_service=rag_service,
        chat_service=chat_service,
        webhook_service=webhook_service,
    )
