"""Chat endpoint."""

import logging

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_chat_service
from src.api.schemas.requests import ChatRequest
from src.api.schemas.responses import ChatResponse
from src.core.exceptions import LLMError, RAGError
from src.core.models.message import ChatMessage
from src.services.chat_service import ChatService

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """
    Process a chat message and return a response.

    Uses RAG to retrieve relevant context before generating a response.
    """
    try:
        # Convert history dicts to ChatMessage objects if provided
        history = None
        if request.history:
            history = [
                ChatMessage(
                    role=msg.get("role", "user"),
                    content=msg.get("content", ""),
                )
                for msg in request.history
            ]

        # Process the chat message
        response = chat_service.chat(
            message=request.message,
            history=history,
            user_id=request.user_id,
        )

        return ChatResponse(
            message=response.message,
            sources=response.sources,
            confidence=response.confidence,
            metadata=response.metadata,
        )

    except RAGError as e:
        logger.error(f"RAG error: {e.message}")
        raise HTTPException(status_code=500, detail=f"Retrieval error: {e.message}")

    except LLMError as e:
        logger.error(f"LLM error: {e.message}")
        raise HTTPException(status_code=503, detail=f"LLM unavailable: {e.message}")

    except Exception as e:
        logger.exception(f"Unexpected error in chat: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")
