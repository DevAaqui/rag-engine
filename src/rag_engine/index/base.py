"""Vector index interface."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from pathlib import Path

from rag_engine.embeddings.base import Matrix, Vector
from rag_engine.types import Chunk, ScoredChunk


class VectorIndex(ABC):
    """Stores chunk vectors and answers cosine-similarity top-k queries.

    Vectors are expected to be L2-normalized, so inner product equals cosine similarity.
    """

    kind: str = "base"

    @abstractmethod
    def add(self, chunks: Sequence[Chunk], vectors: Matrix) -> None: ...

    @abstractmethod
    def search(self, query: Vector, k: int) -> list[ScoredChunk]: ...

    @abstractmethod
    def get_vectors(self, chunk_ids: Sequence[str]) -> Matrix: ...

    @abstractmethod
    def remove_documents(self, doc_ids: Iterable[str]) -> int:
        """Delete all chunks belonging to ``doc_ids``; returns the number removed."""

    @abstractmethod
    def chunks(self) -> list[Chunk]: ...

    @abstractmethod
    def __len__(self) -> int: ...

    def save(self, path: str | Path) -> None:  # noqa: B027 - optional for persistent backends
        """Persist to ``path``. Backends that persist on write may leave this as a no-op."""


def write_chunks(path: Path, chunks: Iterable[Chunk]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        for chunk in chunks:
            fh.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as fh:
        return [Chunk.from_dict(json.loads(line)) for line in fh if line.strip()]
