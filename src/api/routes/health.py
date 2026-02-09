"""Health check endpoint."""

from fastapi import APIRouter, Depends

from src import __version__
from src.api.dependencies import get_container
from src.api.schemas.responses import HealthResponse
from src.container import Container

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
async def health_check(
    container: Container = Depends(get_container),
) -> HealthResponse:
    """
    Health check endpoint.

    Returns overall application health and component status.
    """
    components = {}

    # Check embedder
    try:
        _ = container.embedder.dimension
        components["embedder"] = "healthy"
    except Exception:
        components["embedder"] = "unhealthy"

    # Check vector store
    try:
        _ = container.vector_store.count
        components["vector_store"] = "healthy"
    except Exception:
        components["vector_store"] = "unhealthy"

    # Check LLM
    try:
        if container.llm.is_available:
            components["llm"] = "healthy"
        else:
            components["llm"] = "unavailable"
    except Exception:
        components["llm"] = "unhealthy"

    # Determine overall status
    all_healthy = all(v == "healthy" for v in components.values())
    status = "healthy" if all_healthy else "degraded"

    return HealthResponse(
        status=status,
        version=__version__,
        components=components,
    )
