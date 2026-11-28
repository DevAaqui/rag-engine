"""Okapi BM25 over chunk text, implemented with an inverted index."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from rag_engine.text import terms
from rag_engine.types import Chunk, ScoredChunk


class BM25Index:
    """Classic Okapi BM25 (Robertson & Zaragoza).

    ``score(q, d) = sum_t idf(t) * tf(t,d) * (k1 + 1) / (tf(t,d) + k1 * (1 - b + b * |d| / avgdl))``

    with the non-negative idf variant ``log(1 + (N - df + 0.5) / (df + 0.5))``. Queries only
    touch the postings of their own terms, so search cost scales with matches, not corpus size.
    """

    def __init__(
        self,
        chunks: Sequence[Chunk] = (),
        *,
        k1: float = 1.5,
        b: float = 0.75,
        tokenizer: Callable[[str], list[str]] = terms,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        self._chunks: list[Chunk] = []
        self._doc_len: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self._idf: dict[str, float] = {}
        self._avgdl = 0.0
        if chunks:
            self.add(chunks)

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk]) -> None:
        for chunk in chunks:
            tf = Counter(self.tokenizer(chunk.text))
            idx = len(self._chunks)
            self._chunks.append(chunk)
            self._doc_len.append(sum(tf.values()))
            for term, count in tf.items():
                self._postings[term].append((idx, count))
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        n = len(self._chunks)
        self._avgdl = (sum(self._doc_len) / n) if n else 0.0
        self._idf = {
            term: math.log(1.0 + (n - len(posts) + 0.5) / (len(posts) + 0.5))
            for term, posts in self._postings.items()
        }

    def scores(self, query: str) -> dict[int, float]:
        acc: dict[int, float] = defaultdict(float)
        if not self._chunks:
            return acc
        k1, b, avgdl = self.k1, self.b, self._avgdl or 1.0
        for term in set(self.tokenizer(query)):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for idx, tf in self._postings[term]:
                norm = k1 * (1.0 - b + b * self._doc_len[idx] / avgdl)
                acc[idx] += idf * tf * (k1 + 1.0) / (tf + norm)
        return acc

    def search(self, query: str, k: int) -> list[ScoredChunk]:
        ranked = sorted(self.scores(query).items(), key=lambda kv: (-kv[1], kv[0]))[:k]
        return [ScoredChunk(self._chunks[i], s, "bm25") for i, s in ranked]
