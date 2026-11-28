"""Cross-encoder reranker (``pip install 'rag-engine[sentence-transformers]'``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from rag_engine.rerank.base import Reranker
from rag_engine.types import ScoredChunk


class CrossEncoderReranker(Reranker):
    """Jointly encodes (query, passage) pairs - slower than bi-encoders but much more precise."""

    name = "cross-encoder"

    def __init__(
        self,
        model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        *,
        batch_size: int = 32,
        device: str | None = None,
        encoder: Any | None = None,
    ) -> None:
        if encoder is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "Install the 'sentence-transformers' extra: "
                    "pip install 'rag-engine[sentence-transformers]'"
                ) from exc
            encoder = CrossEncoder(model, device=device)
        self.encoder = encoder
        self.batch_size = batch_size

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not candidates:
            return []
        pairs = [(query, c.chunk.text) for c in candidates]
        scores = self.encoder.predict(pairs, batch_size=self.batch_size)
        order = sorted(range(len(candidates)), key=lambda i: (-float(scores[i]), i))
        return [
            ScoredChunk(candidates[i].chunk, float(scores[i]), "cross-encoder")
            for i in order[:top_k]
        ]
