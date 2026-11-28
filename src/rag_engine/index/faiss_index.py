"""FAISS-backed index (``pip install 'rag-engine[faiss]'``).

Uses ``IndexFlatIP`` (exact inner product). Swap in an IVF/HNSW factory string for
approximate search on large corpora; the interface stays the same.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rag_engine.embeddings.base import Matrix, Vector, l2_normalize
from rag_engine.index.base import VectorIndex, read_chunks, write_chunks
from rag_engine.types import Chunk, ScoredChunk


def _faiss() -> Any:
    try:
        import faiss
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise ImportError("Install the 'faiss' extra: pip install 'rag-engine[faiss]'") from exc
    return faiss


class FaissIndex(VectorIndex):
    kind = "faiss"

    def __init__(self, dim: int, factory: str = "Flat") -> None:
        self.dim = dim
        self.factory = factory
        self._faiss = _faiss()
        self._index: Any = self._faiss.index_factory(dim, factory, self._faiss.METRIC_INNER_PRODUCT)
        self._chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) == 0:
            return
        new_ids = {c.id for c in chunks}
        if any(c.id in new_ids for c in self._chunks):
            self._rebuild([c for c in self._chunks if c.id not in new_ids])
        self._index.add(np.ascontiguousarray(l2_normalize(vectors)))
        self._chunks.extend(chunks)

    def search(self, query: Vector, k: int) -> list[ScoredChunk]:
        if not self._chunks or k <= 0:
            return []
        q = np.ascontiguousarray(l2_normalize(np.asarray(query, dtype=np.float32))[None, :])
        scores, positions = self._index.search(q, min(k, len(self._chunks)))
        return [
            ScoredChunk(self._chunks[int(p)], float(s), "dense")
            for s, p in zip(scores[0], positions[0], strict=True)
            if p >= 0
        ]

    def get_vectors(self, chunk_ids: Sequence[str]) -> Matrix:
        pos = {c.id: i for i, c in enumerate(self._chunks)}
        if not chunk_ids:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._index.reconstruct(pos[cid]) for cid in chunk_ids]).astype(np.float32)

    def remove_documents(self, doc_ids: Iterable[str]) -> int:
        targets = set(doc_ids)
        keep = [c for c in self._chunks if c.doc_id not in targets]
        removed = len(self._chunks) - len(keep)
        if removed:
            self._rebuild(keep)
        return removed

    def _rebuild(self, keep: list[Chunk]) -> None:
        vectors = self.get_vectors([c.id for c in keep])
        self._index = self._faiss.index_factory(
            self.dim, self.factory, self._faiss.METRIC_INNER_PRODUCT
        )
        if len(keep):
            self._index.add(np.ascontiguousarray(vectors))
        self._chunks = keep

    def chunks(self) -> list[Chunk]:
        return list(self._chunks)

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        self._faiss.write_index(self._index, str(directory / "faiss.index"))
        write_chunks(directory / "chunks.jsonl", self._chunks)
        meta = {"kind": self.kind, "dim": self.dim, "factory": self.factory, "count": len(self)}
        (directory / "index.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> FaissIndex:
        directory = Path(path)
        meta = json.loads((directory / "index.json").read_text())
        index = cls(int(meta["dim"]), meta.get("factory", "Flat"))
        index._index = index._faiss.read_index(str(directory / "faiss.index"))
        index._chunks = read_chunks(directory / "chunks.jsonl")
        return index
