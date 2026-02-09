"""DocumentLoader interface for loading documents from various sources."""

from abc import ABC, abstractmethod
from pathlib import Path

from ..models.document import Document


class DocumentLoader(ABC):
    """
    Abstract interface for loading documents.

    Implementations:
        - MarkdownDocumentLoader: Loads .md files
        - TextDocumentLoader: Loads .txt files

    Example:
        loader = MarkdownDocumentLoader()
        doc = loader.load(Path("./readme.md"))
        docs = loader.load_directory(Path("./docs"))
    """

    @abstractmethod
    def load(self, path: Path) -> Document:
        """
        Load a single document from a file.

        Args:
            path: Path to the file

        Returns:
            Loaded Document object

        Raises:
            DocumentLoadError: If loading fails
        """
        pass

    @abstractmethod
    def load_directory(self, path: Path) -> list[Document]:
        """
        Load all supported documents from a directory.

        Args:
            path: Path to the directory

        Returns:
            List of loaded Document objects

        Raises:
            DocumentLoadError: If loading fails
        """
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> list[str]:
        """
        Return list of supported file extensions.

        Returns:
            List of extensions (e.g., [".md", ".markdown"])
        """
        pass
