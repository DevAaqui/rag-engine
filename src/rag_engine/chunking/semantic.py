"""Semantic chunking: start a new chunk where adjacent sentences stop being similar."""

from __future__ import annotations

import numpy as np

from rag_engine.chunking.base import Chunker, Span
from rag_engine.chunking.sentence import group_sentences
from rag_engine.embeddings.base import Embedder
from rag_engine.text import sentence_spans


class SemanticChunker(Chunker):
    """Embedding-similarity breakpoints.

    1. Split into sentences and embed each one together with ``window`` neighbours on each
       side (smoothing reduces noise from very short sentences).
    2. Compute the cosine distance between consecutive sentence embeddings.
    3. Break wherever the distance exceeds the ``breakpoint_percentile`` of all distances in
       the document - an adaptive threshold, so it works across embedders and writing styles.
    4. Enforce ``max_chunk_size`` (re-splitting oversized groups on sentence boundaries) and
       merge groups smaller than ``min_chunk_size`` into their neighbour.
    """

    name = "semantic"

    def __init__(
        self,
        embedder: Embedder,
        breakpoint_percentile: float = 85.0,
        window: int = 1,
        min_chunk_size: int = 200,
        max_chunk_size: int = 1200,
    ) -> None:
        if not 0 < breakpoint_percentile < 100:
            raise ValueError("breakpoint_percentile must be in (0, 100)")
        self.embedder = embedder
        self.breakpoint_percentile = breakpoint_percentile
        self.window = window
        self.min_chunk_size = min_chunk_size
        self.max_chunk_size = max_chunk_size

    def split_spans(self, text: str) -> list[Span]:
        sentences = sentence_spans(text)
        if len(sentences) <= 2:
            return group_sentences(sentences, self.max_chunk_size)

        breaks = self.breakpoints(text, sentences)
        groups: list[list[Span]] = []
        current: list[Span] = []
        for i, sent in enumerate(sentences):
            current.append(sent)
            if i in breaks:
                groups.append(current)
                current = []
        if current:
            groups.append(current)

        spans: list[Span] = []
        for group in groups:
            spans.extend(group_sentences(group, self.max_chunk_size))
        return self._merge_small(spans)

    def breakpoints(self, text: str, sentences: list[Span]) -> set[int]:
        """Indices ``i`` such that a chunk boundary falls after sentence ``i``."""
        windows = []
        for i in range(len(sentences)):
            lo = max(0, i - self.window)
            hi = min(len(sentences) - 1, i + self.window)
            windows.append(text[sentences[lo][0] : sentences[hi][1]])
        vectors = self.embedder.embed_documents(windows)
        distances = cosine_distances_consecutive(vectors)
        threshold = float(np.percentile(distances, self.breakpoint_percentile))
        return {i for i, d in enumerate(distances) if d > threshold}

    def _merge_small(self, spans: list[Span]) -> list[Span]:
        merged: list[Span] = []
        for start, end in spans:
            if (
                merged
                and (
                    end - start < self.min_chunk_size
                    or merged[-1][1] - merged[-1][0] < self.min_chunk_size
                )
                and end - merged[-1][0] <= self.max_chunk_size
            ):
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        return merged


def cosine_distances_consecutive(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    sims = np.sum(unit[:-1] * unit[1:], axis=1)
    return np.asarray(1.0 - sims, dtype=np.float64)
