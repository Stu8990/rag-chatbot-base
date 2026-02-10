"""
Configuration management with Pydantic Settings.
Settings are organized by section for clarity and maintainability.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppSettings(BaseSettings):
    """Application-level settings."""

    name: str = "RAG Chatbot Base"
    debug: bool = True
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = SettingsConfigDict(env_prefix="APP_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


class LLMSettings(BaseSettings):
    """LLM provider settings."""

    provider: Literal["openai", "groq"] = "groq"
    openai_api_key: str = ""
    groq_api_key: str = ""
    model: str = "llama-3.1-8b-instant"
    max_tokens: int = 500
    temperature: float = 0.7

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


class VectorDBSettings(BaseSettings):
    """Vector database settings."""

    collection_name: str = "documents"
    persist_dir: str = "./data/chroma"
    documents_dir: str = "./data/documents"
    embedding_model: str = "all-MiniLM-L6-v2"

    model_config = SettingsConfigDict(env_prefix="VECTOR_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


class RAGSettings(BaseSettings):
    """RAG pipeline settings."""

    chunk_size: int = 500
    chunk_overlap: int = 50
    top_k: int = 5
    min_score: float = 0.3
    confidence_threshold: float = 0.7
    enable_reranking: bool = False

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


class MessagingSettings(BaseSettings):
    """Messaging provider settings (Twilio)."""

    account_sid: str = ""
    auth_token: str = ""
    whatsapp_number: str = ""

    model_config = SettingsConfigDict(env_prefix="TWILIO_", env_file=".env", env_file_encoding="utf-8", extra="ignore")


class Settings(BaseSettings):
    """
    Aggregated settings with environment override support.

    Usage:
        settings = get_settings()
        print(settings.app.name)
        print(settings.llm.provider)
    """

    app: AppSettings = Field(default_factory=AppSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    vector_db: VectorDBSettings = Field(default_factory=VectorDBSettings)
    rag: RAGSettings = Field(default_factory=RAGSettings)
    messaging: MessagingSettings = Field(default_factory=MessagingSettings)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """
    Factory for settings with caching.

    Returns cached settings instance for performance.
    Use get_settings.cache_clear() to reload settings.
    """
    return Settings()
