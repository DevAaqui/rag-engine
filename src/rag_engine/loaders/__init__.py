"""Document loaders for PDF, Markdown, HTML and plain text."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

from rag_engine.loaders.base import Loader, file_metadata
from rag_engine.loaders.html import HTMLLoader
from rag_engine.loaders.markdown import MarkdownLoader
from rag_engine.loaders.pdf import PDFLoader
from rag_engine.loaders.text import TextLoader
from rag_engine.types import Document

_LOADERS: list[Loader] = [MarkdownLoader(), HTMLLoader(), PDFLoader(), TextLoader()]
_BY_EXTENSION: dict[str, Loader] = {ext: ld for ld in _LOADERS for ext in ld.extensions}

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(_BY_EXTENSION)


def loader_for(name: str) -> Loader:
    ext = Path(name).suffix.lower()
    try:
        return _BY_EXTENSION[ext]
    except KeyError:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file type {ext!r} for {name}. Supported: {supported}"
        ) from None


def load_bytes(data: bytes, filename: str) -> Document:
    """Load an in-memory file (e.g. an HTTP upload) using its filename to pick a loader."""
    return loader_for(filename).load_bytes(data, filename)


def load_file(path: str | Path) -> Document:
    path = Path(path)
    doc = loader_for(path.name).load_bytes(path.read_bytes(), str(path))
    doc.metadata = {**file_metadata(path), **doc.metadata}
    return doc


def iter_files(paths: Iterable[str | Path], *, recursive: bool = True) -> Iterator[Path]:
    """Expand files and directories into supported files, in a stable order."""
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            pattern = "**/*" if recursive else "*"
            for child in sorted(path.glob(pattern)):
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS:
                    yield child
        elif path.is_file():
            yield path
        else:
            raise FileNotFoundError(path)


def load_paths(paths: Iterable[str | Path], *, recursive: bool = True) -> list[Document]:
    return [load_file(p) for p in iter_files(paths, recursive=recursive)]


__all__ = [
    "SUPPORTED_EXTENSIONS",
    "HTMLLoader",
    "Loader",
    "MarkdownLoader",
    "PDFLoader",
    "TextLoader",
    "iter_files",
    "load_bytes",
    "load_file",
    "load_paths",
    "loader_for",
]
