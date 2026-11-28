"""Chroma adapter (``pip install 'rag-engine[chroma]'``).

Chroma persists vectors on write, so :meth:`save` only records a small ``index.json`` that lets
:func:`rag_engine.index.load_index` re-open it. Chunk metadata is stored as JSON in a single
metadata field because Chroma only accepts scalar metadata values.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rag_engine.embeddings.base import Matrix, Vector, l2_normalize
from rag_engine.index.base import VectorIndex
from rag_engine.types import Chunk, ScoredChunk


class ChromaIndex(VectorIndex):
    kind = "chroma"

    def __init__(
        self,
        dim: int,
        *,
        path: str | Path | None = None,
        collection: str = "rag_engine",
        client: Any | None = None,
    ) -> None:
        if client is None:
            try:
                import chromadb
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "Install the 'chroma' extra: pip install 'rag-engine[chroma]'"
                ) from exc
            client = (
                chromadb.PersistentClient(path=str(path)) if path else chromadb.EphemeralClient()
            )
        self.dim = dim
        self._collection: Any = client.get_or_create_collection(
            collection, metadata={"hnsw:space": "cosine"}
        )

    def __len__(self) -> int:
        return int(self._collection.count())

    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if len(chunks) == 0:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=l2_normalize(vectors).tolist(),
            documents=[c.text for c in chunks],
            metadatas=[_to_meta(c) for c in chunks],
        )

    def search(self, query: Vector, k: int) -> list[ScoredChunk]:
        if k <= 0 or len(self) == 0:
            return []
        result = self._collection.query(
            query_embeddings=[l2_normalize(np.asarray(query, dtype=np.float32)).tolist()],
            n_results=min(k, len(self)),
            include=["documents", "metadatas", "distances"],
        )
        out: list[ScoredChunk] = []
        for cid, doc, meta, dist in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
            strict=True,
        ):
            out.append(ScoredChunk(_from_meta(cid, doc, meta), 1.0 - float(dist), "dense"))
        return out

    def get_vectors(self, chunk_ids: Sequence[str]) -> Matrix:
        if not chunk_ids:
            return np.zeros((0, self.dim), dtype=np.float32)
        result = self._collection.get(ids=list(chunk_ids), include=["embeddings"])
        by_id = dict(zip(result["ids"], result["embeddings"], strict=True))
        return np.asarray([by_id[cid] for cid in chunk_ids], dtype=np.float32)

    def remove_documents(self, doc_ids: Iterable[str]) -> int:
        removed = 0
        for doc_id in set(doc_ids):
            ids = self._collection.get(where={"doc_id": doc_id}, include=[])["ids"]
            if ids:
                self._collection.delete(ids=ids)
                removed += len(ids)
        return removed

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        meta = {"kind": self.kind, "dim": self.dim, "count": len(self)}
        (directory / "index.json").write_text(json.dumps(meta, indent=2))

    def chunks(self) -> list[Chunk]:
        result = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            _from_meta(cid, doc, meta)
            for cid, doc, meta in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            )
        ]
        return sorted(chunks, key=lambda c: (c.doc_id, c.start))


def _to_meta(chunk: Chunk) -> dict[str, Any]:
    return {
        "doc_id": chunk.doc_id,
        "start": chunk.start,
        "end": chunk.end,
        "meta_json": json.dumps(chunk.metadata, ensure_ascii=False),
    }


def _from_meta(chunk_id: str, text: str, meta: dict[str, Any]) -> Chunk:
    return Chunk(
        id=chunk_id,
        doc_id=str(meta["doc_id"]),
        text=text,
        start=int(meta["start"]),
        end=int(meta["end"]),
        metadata=json.loads(meta.get("meta_json", "{}")),
    )
