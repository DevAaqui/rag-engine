"""Exact in-process cosine index on a numpy matrix, persisted as ``.npy`` + JSONL."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from rag_engine.embeddings.base import Matrix, Vector, l2_normalize
from rag_engine.index.base import VectorIndex, read_chunks, write_chunks
from rag_engine.types import Chunk, ScoredChunk

FORMAT_VERSION = 1


class NumpyIndex(VectorIndex):
    """Brute-force exact search. A single matrix-vector product per query is fast up to
    roughly a few hundred thousand chunks on a laptop, with zero native dependencies."""

    kind = "numpy"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._matrix: Matrix = np.zeros((0, dim), dtype=np.float32)
        self._chunks: list[Chunk] = []
        self._pos: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) == 0:
            return
        vectors = l2_normalize(vectors)
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of dim {self.dim}, got {vectors.shape[1]}")
        # Upsert: replace chunks whose id already exists.
        existing = [c.id for c in chunks if c.id in self._pos]
        if existing:
            self._delete_ids(set(existing))
        start = len(self._chunks)
        self._matrix = np.vstack([self._matrix, vectors]).astype(np.float32, copy=False)
        for offset, chunk in enumerate(chunks):
            self._pos[chunk.id] = start + offset
            self._chunks.append(chunk)

    def search(self, query: Vector, k: int) -> list[ScoredChunk]:
        if not self._chunks or k <= 0:
            return []
        scores = self._matrix @ l2_normalize(np.asarray(query, dtype=np.float32))
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [ScoredChunk(self._chunks[i], float(scores[i]), "dense") for i in top]

    def get_vectors(self, chunk_ids: Sequence[str]) -> Matrix:
        rows = [self._pos[cid] for cid in chunk_ids]
        return self._matrix[rows] if rows else np.zeros((0, self.dim), dtype=np.float32)

    def remove_documents(self, doc_ids: Iterable[str]) -> int:
        targets = set(doc_ids)
        return self._delete_ids({c.id for c in self._chunks if c.doc_id in targets})

    def _delete_ids(self, ids: set[str]) -> int:
        if not ids:
            return 0
        keep = [i for i, c in enumerate(self._chunks) if c.id not in ids]
        self._matrix = self._matrix[keep]
        self._chunks = [self._chunks[i] for i in keep]
        self._pos = {c.id: i for i, c in enumerate(self._chunks)}
        return len(ids)

    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "vectors.npy", self._matrix)
        write_chunks(directory / "chunks.jsonl", self._chunks)
        meta = {"kind": self.kind, "dim": self.dim, "count": len(self), "version": FORMAT_VERSION}
        (directory / "index.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> NumpyIndex:
        directory = Path(path)
        meta = json.loads((directory / "index.json").read_text())
        if meta.get("version") != FORMAT_VERSION:
            raise ValueError(f"Unsupported index format version {meta.get('version')}")
        index = cls(int(meta["dim"]))
        chunks = read_chunks(directory / "chunks.jsonl")
        matrix = np.load(directory / "vectors.npy").astype(np.float32)
        if len(chunks) != len(matrix):
            raise ValueError("Corrupt index: chunk and vector counts differ")
        index._matrix = matrix
        index._chunks = chunks
        index._pos = {c.id: i for i, c in enumerate(chunks)}
        return index
