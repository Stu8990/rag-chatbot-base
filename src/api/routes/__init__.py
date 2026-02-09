"""API routes aggregation."""

from fastapi import APIRouter

from .chat import router as chat_router
from .documents import router as documents_router
from .health import router as health_router
from .webhook import router as webhook_router

router = APIRouter()

# Include all routers
router.include_router(health_router, tags=["health"])
router.include_router(chat_router, prefix="/api", tags=["chat"])
router.include_router(documents_router, prefix="/api", tags=["documents"])
router.include_router(webhook_router, prefix="/api", tags=["webhook"])

__all__ = ["router"]
