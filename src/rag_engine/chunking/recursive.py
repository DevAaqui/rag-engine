"""Recursive, structure-aware splitting (markdown headings -> paragraphs -> lines -> words)."""

from __future__ import annotations

import itertools
import re

from rag_engine.chunking.base import Chunker, Span, add_overlap

DEFAULT_SEPARATORS: tuple[str, ...] = (
    r"\n(?=#{1,2}\s)",  # top-level markdown sections
    r"\n(?=#{3,6}\s)",  # sub-sections
    r"\n\s*\n",  # paragraphs
    r"\n",  # lines
    r"(?<=[.!?])\s+",  # sentences
    r"\s+",  # words
)


class RecursiveChunker(Chunker):
    """Split on the coarsest separator that works, recursing into oversized pieces.

    Pieces are then greedily merged back together up to ``chunk_size`` so chunks are as large
    as allowed while still breaking on the most meaningful boundary available. Separators are
    regexes; the defaults understand markdown (and HTML, which the loader converts to it).
    """

    name = "recursive"

    def __init__(
        self,
        chunk_size: int = 800,
        overlap: int = 0,
        separators: tuple[str, ...] = DEFAULT_SEPARATORS,
        *,
        min_chunk_size: int = 60,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size
        self._separators = [re.compile(s) for s in separators]

    def split_spans(self, text: str) -> list[Span]:
        pieces = self._split(text, 0, len(text), 0)
        return add_overlap(text, self._merge(pieces), self.overlap)

    def _split(self, text: str, start: int, end: int, level: int) -> list[Span]:
        if end - start <= self.chunk_size:
            return [(start, end)]
        if level >= len(self._separators):
            # No separator left: hard-cut into fixed windows.
            return [(s, min(end, s + self.chunk_size)) for s in range(start, end, self.chunk_size)]

        cuts = [
            m.start()
            for m in self._separators[level].finditer(text, start, end)
            if m.start() > start
        ]
        if not cuts:
            return self._split(text, start, end, level + 1)

        out: list[Span] = []
        bounds = [start, *cuts, end]
        for piece_start, piece_end in itertools.pairwise(bounds):
            if piece_end - piece_start > self.chunk_size:
                out.extend(self._split(text, piece_start, piece_end, level + 1))
            elif piece_end > piece_start:
                out.append((piece_start, piece_end))
        return out

    def _merge(self, pieces: list[Span]) -> list[Span]:
        """Greedy merge up to ``chunk_size``. A fragment shorter than ``min_chunk_size`` (typically
        a lone heading) is always joined to the following piece so headings stay with their
        content, even if that slightly exceeds ``chunk_size``."""
        min_size = min(self.min_chunk_size, self.chunk_size // 4)
        merged: list[Span] = []
        for start, end in pieces:
            if merged and (
                end - merged[-1][0] <= self.chunk_size or merged[-1][1] - merged[-1][0] < min_size
            ):
                merged[-1] = (merged[-1][0], end)
            else:
                merged.append((start, end))
        return merged
