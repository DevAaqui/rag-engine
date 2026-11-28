"""Deterministic feature-hashing embedder: offline, dependency-free, reproducible."""

from __future__ import annotations

import hashlib
import itertools
import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from rag_engine.embeddings.base import Embedder, Matrix, l2_normalize
from rag_engine.text import terms


class HashingEmbedder(Embedder):
    """Signed feature hashing over stemmed unigrams, word bigrams and character trigrams.

    This is *not* a semantic model - it captures lexical overlap with a little fuzziness from
    character n-grams. It exists so the whole pipeline (including semantic chunking and the
    eval harness) runs deterministically in tests, CI and offline demos. Hashing uses BLAKE2b
    rather than Python's ``hash()``, which is salted per process.
    """

    name = "hashing"

    def __init__(
        self,
        dim: int = 512,
        *,
        bigram_weight: float = 0.5,
        char_ngram_weight: float = 0.25,
        char_ngram: int = 3,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim
        self.bigram_weight = bigram_weight
        self.char_ngram_weight = char_ngram_weight
        self.char_ngram = char_ngram

    @property
    def dim(self) -> int:
        return self._dim

    def _features(self, text: str) -> dict[str, float]:
        """Feature -> weight, with sublinear term frequency: ``weight * (1 + log(tf))``."""
        toks = terms(text)
        counts: Counter[str] = Counter("w:" + tok for tok in toks)
        counts.update(f"b:{a}_{b}" for a, b in itertools.pairwise(toks))
        n = self.char_ngram
        for tok in toks:
            padded = f"<{tok}>"
            counts.update("c:" + padded[i : i + n] for i in range(len(padded) - n + 1))
        weights = {"w": 1.0, "b": self.bigram_weight, "c": self.char_ngram_weight}
        return {f: weights[f[0]] * (1.0 + math.log(tf)) for f, tf in counts.items()}

    def _embed_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self._dim, dtype=np.float32)
        for feature, weight in self._features(text).items():
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            h = int.from_bytes(digest, "little")
            sign = 1.0 if (h >> 63) & 1 else -1.0
            vec[h % self._dim] += sign * weight
        return vec

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        return l2_normalize(np.stack([self._embed_one(t) for t in texts]))
