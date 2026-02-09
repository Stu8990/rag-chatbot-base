"""Pydantic response models for API endpoints."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class ChatResponse(BaseModel):
    """Response model for chat endpoint."""

    message: str = Field(..., description="Assistant response message")
    sources: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Source documents used for response",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score based on retrieval",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Additional response metadata",
    )


class IndexResponse(BaseModel):
    """Response model for indexing endpoint."""

    indexed_documents: int = Field(..., description="Number of documents indexed")
    total_chunks: int = Field(..., description="Total chunks created")
    status: str = Field(default="success", description="Operation status")
    details: Optional[dict[str, int]] = Field(
        default=None,
        description="Per-document chunk counts",
    )


class HealthResponse(BaseModel):
    """Response model for health endpoint."""

    status: str = Field(..., description="Overall health status")
    version: str = Field(..., description="Application version")
    components: dict[str, str] = Field(
        default_factory=dict,
        description="Component health status",
    )


class WebhookResponse(BaseModel):
    """Response model for webhook endpoint."""

    success: bool = Field(..., description="Whether webhook was processed")
    message: Optional[str] = Field(default=None, description="Status message")
