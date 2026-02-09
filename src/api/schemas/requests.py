"""Pydantic request models for API endpoints."""

from typing import Optional

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """Request model for chat endpoint."""

    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User message to process",
    )
    user_id: Optional[str] = Field(
        default=None,
        pattern=r"^[a-zA-Z0-9_\-\+:]+$",
        description="Optional user identifier",
    )
    history: Optional[list[dict]] = Field(
        default_factory=list,
        description="Optional conversation history",
    )

    model_config = {"extra": "forbid"}


class IndexRequest(BaseModel):
    """Request model for document indexing endpoint."""

    directory: Optional[str] = Field(
        default=None,
        description="Directory path to index (uses default if not provided)",
    )
    force_reindex: bool = Field(
        default=False,
        description="If True, replace existing documents",
    )

    model_config = {"extra": "forbid"}
