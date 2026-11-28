"""Reranker interface and the no-op baseline."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from rag_engine.types import ScoredChunk


class Reranker(ABC):
    """Re-scores first-stage candidates with a more expensive relevance model."""

    name: str = "reranker"

    @abstractmethod
    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]: ...


class NoOpReranker(Reranker):
    """Keeps the first-stage order; the baseline every reranker should beat."""

    name = "none"

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        return list(candidates[:top_k])
