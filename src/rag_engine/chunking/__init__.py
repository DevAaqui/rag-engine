"""Swappable chunking strategies."""

from __future__ import annotations

from rag_engine.chunking.base import Chunker
from rag_engine.chunking.fixed import FixedSizeChunker
from rag_engine.chunking.recursive import RecursiveChunker
from rag_engine.chunking.semantic import SemanticChunker
from rag_engine.chunking.sentence import SentenceChunker
from rag_engine.embeddings.base import Embedder

CHUNKERS = ("fixed", "recursive", "sentence", "semantic")


def get_chunker(
    name: str,
    *,
    chunk_size: int = 800,
    overlap: int = 100,
    embedder: Embedder | None = None,
) -> Chunker:
    """Build a chunker by name. ``semantic`` requires an ``embedder``."""
    if name == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if name == "recursive":
        return RecursiveChunker(chunk_size=chunk_size, overlap=overlap)
    if name == "sentence":
        return SentenceChunker(chunk_size=chunk_size, overlap_sentences=1 if overlap else 0)
    if name == "semantic":
        if embedder is None:
            raise ValueError("semantic chunking requires an embedder")
        return SemanticChunker(
            embedder, min_chunk_size=chunk_size // 4, max_chunk_size=int(chunk_size * 1.5)
        )
    raise ValueError(f"Unknown chunker {name!r}; choose from {', '.join(CHUNKERS)}")


__all__ = [
    "CHUNKERS",
    "Chunker",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "SentenceChunker",
    "get_chunker",
]
