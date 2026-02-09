"""Markdown document loader implementation."""

import hashlib
import logging
from pathlib import Path

from src.core.exceptions import DocumentLoadError
from src.core.interfaces.document_loader import DocumentLoader
from src.core.models.document import Document

logger = logging.getLogger(__name__)


class MarkdownDocumentLoader(DocumentLoader):
    """
    Document loader for Markdown files.

    Supports .md and .markdown extensions.
    """

    def load(self, path: Path) -> Document:
        """Load a single markdown file."""
        if not path.exists():
            raise DocumentLoadError(f"File not found: {path}")

        if path.suffix.lower() not in self.supported_extensions:
            raise DocumentLoadError(
                f"Unsupported file type: {path.suffix}",
                details={"supported": self.supported_extensions},
            )

        try:
            content = path.read_text(encoding="utf-8")

            # Generate deterministic ID from path
            doc_id = hashlib.md5(str(path.absolute()).encode()).hexdigest()[:12]

            logger.info(f"Loaded markdown: {path.name} ({len(content)} chars)")

            return Document(
                id=doc_id,
                content=content,
                source=str(path),
                metadata={
                    "filename": path.name,
                    "extension": path.suffix,
                    "size_bytes": len(content.encode()),
                },
            )

        except UnicodeDecodeError as e:
            raise DocumentLoadError(f"Failed to decode file: {e}")
        except Exception as e:
            raise DocumentLoadError(f"Failed to load file: {e}")

    def load_directory(self, path: Path) -> list[Document]:
        """Load all markdown files from a directory."""
        if not path.exists():
            raise DocumentLoadError(f"Directory not found: {path}")

        if not path.is_dir():
            raise DocumentLoadError(f"Not a directory: {path}")

        documents = []
        for ext in self.supported_extensions:
            for file_path in path.glob(f"**/*{ext}"):
                try:
                    doc = self.load(file_path)
                    documents.append(doc)
                except DocumentLoadError as e:
                    logger.warning(f"Skipping file {file_path}: {e.message}")

        logger.info(f"Loaded {len(documents)} markdown files from {path}")
        return documents

    @property
    def supported_extensions(self) -> list[str]:
        """Return supported file extensions."""
        return [".md", ".markdown"]
