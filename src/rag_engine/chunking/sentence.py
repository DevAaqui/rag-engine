"""Sentence-based chunking: pack whole sentences into chunks with sentence-level overlap."""

from __future__ import annotations

from rag_engine.chunking.base import Chunker, Span
from rag_engine.text import sentence_spans


class SentenceChunker(Chunker):
    """Groups consecutive sentences up to ``chunk_size`` characters.

    Never splits inside a sentence (unless a single sentence exceeds the limit, in which case
    it becomes its own chunk). ``overlap_sentences`` repeats trailing sentences at the start of
    the next chunk to preserve local context across boundaries.
    """

    name = "sentence"

    def __init__(self, chunk_size: int = 800, overlap_sentences: int = 1) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap_sentences < 0:
            raise ValueError("overlap_sentences must be >= 0")
        self.chunk_size = chunk_size
        self.overlap_sentences = overlap_sentences

    def split_spans(self, text: str) -> list[Span]:
        sentences = sentence_spans(text)
        return group_sentences(sentences, self.chunk_size, self.overlap_sentences)


def group_sentences(sentences: list[Span], chunk_size: int, overlap: int = 0) -> list[Span]:
    spans: list[Span] = []
    i = 0
    while i < len(sentences):
        j = i
        while j + 1 < len(sentences) and sentences[j + 1][1] - sentences[i][0] <= chunk_size:
            j += 1
        spans.append((sentences[i][0], sentences[j][1]))
        if j + 1 >= len(sentences):
            break
        # Step forward, keeping `overlap` sentences but always making progress.
        i = max(i + 1, j + 1 - overlap)
    return spans
