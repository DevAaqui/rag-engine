"""Pointwise LLM reranker: the model scores batches of passages 0-10."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from rag_engine.llm.base import LLMProvider
from rag_engine.prompts import parse_json_object, rerank_request
from rag_engine.rerank.base import Reranker
from rag_engine.types import ScoredChunk

logger = logging.getLogger(__name__)


class LLMReranker(Reranker):
    """Scores each candidate with the provider's cheap model.

    Passages are sent in batches (one call per ``batch_size``) and truncated to
    ``max_passage_chars`` to bound cost. Ties - common with a coarse 0-10 scale - are broken
    by first-stage rank, and a batch whose output cannot be parsed keeps its original order
    rather than failing the whole query.
    """

    name = "llm"

    def __init__(
        self, llm: LLMProvider, *, batch_size: int = 10, max_passage_chars: int = 1500
    ) -> None:
        self.llm = llm
        self.batch_size = batch_size
        self.max_passage_chars = max_passage_chars

    def rerank(
        self, query: str, candidates: Sequence[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        scored: list[tuple[float, int, ScoredChunk]] = []
        for start in range(0, len(candidates), self.batch_size):
            batch = candidates[start : start + self.batch_size]
            scores = self._score_batch(query, batch)
            for offset, (item, score) in enumerate(zip(batch, scores, strict=True)):
                scored.append((score, start + offset, item))
        scored.sort(key=lambda t: (-t[0], t[1]))
        return [ScoredChunk(item.chunk, score, "llm-rerank") for score, _, item in scored[:top_k]]

    def _score_batch(self, query: str, batch: Sequence[ScoredChunk]) -> list[float]:
        passages = [c.chunk.text[: self.max_passage_chars] for c in batch]
        response = self.llm.complete(rerank_request(query, passages))
        try:
            raw = parse_json_object(response.text)["scores"]
            scores = [float(s) for s in raw]
            if len(scores) != len(batch):
                raise ValueError(f"expected {len(batch)} scores, got {len(scores)}")
            return scores
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning("LLM reranker output unusable (%s); keeping first-stage order", exc)
            return [-float(i) for i in range(len(batch))]
