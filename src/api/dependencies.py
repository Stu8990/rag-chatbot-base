"""FastAPI dependency injection functions."""

from functools import lru_cache
from typing import Optional

from src.config import Settings, get_settings
from src.container import Container, create_container
from src.services.chat_service import ChatService
from src.services.webhook_service import WebhookService

# Global container instance (initialized lazily)
_container: Optional[Container] = None


@lru_cache()
def get_settings_cached() -> Settings:
    """Get cached settings instance."""
    return get_settings()


def get_container() -> Container:
    """
    Get the dependency injection container.

    The container is created once and reused for all requests.
    """
    global _container
    if _container is None:
        settings = get_settings_cached()
        _container = create_container(settings)
    return _container


def get_chat_service() -> ChatService:
    """Get the chat service from the container."""
    container = get_container()
    return container.chat_service


def get_webhook_service() -> WebhookService:
    """Get the webhook service from the container."""
    container = get_container()
    return container.webhook_service


def reset_container() -> None:
    """
    Reset the container (useful for testing).

    This clears the cached container so a new one will be created
    on the next get_container() call.
    """
    global _container
    _container = None
    get_settings_cached.cache_clear()
