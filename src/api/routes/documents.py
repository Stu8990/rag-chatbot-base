"""Document indexing endpoints."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_container
from src.api.schemas.requests import IndexRequest
from src.api.schemas.responses import IndexResponse
from src.container import Container
from src.core.exceptions import DocumentLoadError, RAGError
from src.infrastructure.loaders import MarkdownDocumentLoader, TextDocumentLoader

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/documents/index", response_model=IndexResponse)
async def index_documents(
    request: IndexRequest,
    container: Container = Depends(get_container),
) -> IndexResponse:
    """
    Index documents from the specified directory.

    Loads markdown and text files, chunks them, and stores embeddings.
    """
    try:
        # Determine directory to index
        if request.directory:
            doc_path = Path(request.directory)
        else:
            doc_path = Path(container.settings.vector_db.documents_dir)

        if not doc_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Directory not found: {doc_path}",
            )

        if not doc_path.is_dir():
            raise HTTPException(
                status_code=400,
                detail=f"Path is not a directory: {doc_path}",
            )

        # Load documents using all available loaders
        documents = []

        # Markdown loader
        md_loader = MarkdownDocumentLoader()
        try:
            documents.extend(md_loader.load_directory(doc_path))
        except DocumentLoadError as e:
            logger.warning(f"Markdown loading issue: {e.message}")

        # Text loader
        txt_loader = TextDocumentLoader()
        try:
            documents.extend(txt_loader.load_directory(doc_path))
        except DocumentLoadError as e:
            logger.warning(f"Text loading issue: {e.message}")

        if not documents:
            return IndexResponse(
                indexed_documents=0,
                total_chunks=0,
                status="no_documents",
                details={},
            )

        # Index documents
        results = container.rag_service.index_documents(
            documents,
            overwrite=request.force_reindex,
        )

        total_chunks = sum(results.values())
        indexed_count = len([v for v in results.values() if v > 0])

        logger.info(f"Indexed {indexed_count} documents with {total_chunks} chunks")

        return IndexResponse(
            indexed_documents=indexed_count,
            total_chunks=total_chunks,
            status="success",
            details=results,
        )

    except RAGError as e:
        logger.error(f"Indexing error: {e.message}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {e.message}")

    except Exception as e:
        logger.exception(f"Unexpected error in indexing: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.delete("/documents")
async def clear_documents(
    container: Container = Depends(get_container),
) -> dict:
    """Clear all indexed documents."""
    try:
        container.rag_service.clear()
        return {"status": "success", "message": "All documents cleared"}

    except Exception as e:
        logger.exception(f"Error clearing documents: {e}")
        raise HTTPException(status_code=500, detail="Failed to clear documents")


@router.get("/documents/stats")
async def get_document_stats(
    container: Container = Depends(get_container),
) -> dict:
    """Get document indexing statistics."""
    try:
        return {
            "total_chunks": container.rag_service.chunk_count,
            "status": "ready" if container.rag_service.chunk_count > 0 else "empty",
        }

    except Exception as e:
        logger.exception(f"Error getting stats: {e}")
        raise HTTPException(status_code=500, detail="Failed to get statistics")
