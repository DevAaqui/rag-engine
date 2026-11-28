"""Fixed-size character windows with overlap (the classic baseline)."""

from __future__ import annotations

from rag_engine.chunking.base import Chunker, Span, snap_back_to_space


class FixedSizeChunker(Chunker):
    """Sliding window of ``chunk_size`` characters, stepping by ``chunk_size - overlap``.

    Window ends are snapped back to whitespace so words are not cut in half; otherwise the
    splitter is intentionally structure-blind, which makes it a useful baseline.
    """

    name = "fixed"

    def __init__(self, chunk_size: int = 800, overlap: int = 100) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if not 0 <= overlap < chunk_size:
            raise ValueError("overlap must be in [0, chunk_size)")
        self.chunk_size = chunk_size
        self.overlap = overlap

    def split_spans(self, text: str) -> list[Span]:
        spans: list[Span] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(n, start + self.chunk_size)
            if end < n:
                end = snap_back_to_space(text, end, start + self.chunk_size // 2)
            spans.append((start, end))
            if end >= n:
                break
            next_start = max(end - self.overlap, start + 1)
            # Start the next window on a word boundary too.
            while 0 < next_start < end and not text[next_start - 1].isspace():
                next_start += 1
            start = next_start
        return spans
