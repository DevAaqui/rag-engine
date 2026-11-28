"""Vector indexes behind a common interface."""

from __future__ import annotations

import json
from pathlib import Path

from rag_engine.index.base import VectorIndex
from rag_engine.index.numpy_index import NumpyIndex

INDEXES = ("numpy", "faiss", "chroma")


def create_index(kind: str, dim: int, path: str | Path | None = None) -> VectorIndex:
    if kind == "numpy":
        return NumpyIndex(dim)
    if kind == "faiss":
        from rag_engine.index.faiss_index import FaissIndex

        return FaissIndex(dim)
    if kind == "chroma":
        from rag_engine.index.chroma import ChromaIndex

        return ChromaIndex(dim, path=Path(path) / "chroma" if path else None)
    raise ValueError(f"Unknown index {kind!r}; choose from {', '.join(INDEXES)}")


def load_index(path: str | Path) -> VectorIndex:
    """Load whichever index type was saved at ``path``."""
    directory = Path(path)
    meta = json.loads((directory / "index.json").read_text())
    kind = meta["kind"]
    if kind == "numpy":
        return NumpyIndex.load(directory)
    if kind == "faiss":
        from rag_engine.index.faiss_index import FaissIndex

        return FaissIndex.load(directory)
    if kind == "chroma":
        from rag_engine.index.chroma import ChromaIndex

        return ChromaIndex(int(meta["dim"]), path=directory / "chroma")
    raise ValueError(f"Unknown index kind {kind!r} in {directory}")


__all__ = ["INDEXES", "NumpyIndex", "VectorIndex", "create_index", "load_index"]
