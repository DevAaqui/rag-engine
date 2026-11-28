"""Core data types shared across the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


def stable_id(*parts: str, length: int = 16) -> str:
    """Deterministic short id derived from the given string parts."""
    digest = hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()
    return digest[:length]


@dataclass(slots=True)
class Document:
    """A loaded source document: normalized text plus metadata."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    id: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            self.id = stable_id(str(self.metadata.get("source", "")), self.text)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", self.id))

    @property
    def title(self) -> str:
        return str(self.metadata.get("title", self.source))


@dataclass(slots=True)
class Chunk:
    """A contiguous span of a document, the unit of retrieval."""

    id: str
    doc_id: str
    text: str
    start: int
    end: int
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        return str(self.metadata.get("source", self.doc_id))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        return cls(
            id=data["id"],
            doc_id=data["doc_id"],
            text=data["text"],
            start=int(data["start"]),
            end=int(data["end"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass(slots=True)
class ScoredChunk:
    """A chunk with a retrieval/reranking score. Higher is better."""

    chunk: Chunk
    score: float
    retriever: str = ""

    @property
    def id(self) -> str:
        return self.chunk.id
