"""Embedding providers behind a common interface."""

from __future__ import annotations

from typing import Any

from rag_engine.embeddings.base import Embedder, l2_normalize
from rag_engine.embeddings.hashing import HashingEmbedder

EMBEDDERS = ("hashing", "openai", "ollama", "sentence-transformers")


def get_embedder(name: str, model: str | None = None, **kwargs: Any) -> Embedder:
    """Build an embedder by provider name. Heavy providers are imported lazily."""
    if name == "hashing":
        return HashingEmbedder(**kwargs)
    if name == "openai":
        from rag_engine.embeddings.openai import OpenAIEmbedder

        return OpenAIEmbedder(model or "text-embedding-3-small", **kwargs)
    if name == "ollama":
        from rag_engine.embeddings.ollama import OllamaEmbedder

        return OllamaEmbedder(model or "nomic-embed-text", **kwargs)
    if name == "sentence-transformers":
        from rag_engine.embeddings.sentence_transformers import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(
            model or "sentence-transformers/all-MiniLM-L6-v2", **kwargs
        )
    raise ValueError(f"Unknown embedder {name!r}; choose from {', '.join(EMBEDDERS)}")


__all__ = ["EMBEDDERS", "Embedder", "HashingEmbedder", "get_embedder", "l2_normalize"]
