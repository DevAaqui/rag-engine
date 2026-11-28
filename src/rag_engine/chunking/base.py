"""Chunker base class: chunkers produce character spans; this class builds :class:`Chunk`s."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any

from rag_engine.loaders.pdf import page_for_offset
from rag_engine.types import Chunk, Document, stable_id

Span = tuple[int, int]


class Chunker(ABC):
    """Splits documents into retrievable chunks.

    Subclasses implement :meth:`split_spans`, returning ``(start, end)`` offsets into the
    document text. Working in offsets (rather than copied strings) keeps provenance exact,
    which lets us attach section headings, PDF page numbers and citation locations.
    """

    name: str = "base"

    @abstractmethod
    def split_spans(self, text: str) -> list[Span]: ...

    def chunk(self, doc: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for index, (start, end) in enumerate(_trim_spans(doc.text, self.split_spans(doc.text))):
            text = doc.text[start:end]
            metadata: dict[str, Any] = {
                "source": doc.source,
                "title": doc.title,
                "chunk_index": index,
                "chunker": self.name,
            }
            section = section_path(doc.metadata.get("headings", []), start)
            if section:
                metadata["section"] = section
            if "page_offsets" in doc.metadata:
                metadata["page"] = page_for_offset(doc.metadata["page_offsets"], start)
            chunk_id = stable_id(doc.id, self.name, str(start), str(end))
            chunks.append(Chunk(chunk_id, doc.id, text, start, end, metadata))
        return chunks

    def chunk_many(self, docs: Iterable[Document]) -> list[Chunk]:
        return [c for doc in docs for c in self.chunk(doc)]


def section_path(headings: list[dict[str, Any]], offset: int) -> str:
    """Heading breadcrumb (e.g. ``"Replication > Quorum writes"``) in effect at ``offset``."""
    stack: list[tuple[int, str]] = []
    for heading in headings:
        if heading["offset"] > offset:
            break
        level = int(heading["level"])
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, str(heading["text"])))
    return " > ".join(text for _, text in stack)


def _trim_spans(text: str, spans: Iterable[Span]) -> list[Span]:
    out: list[Span] = []
    for start, end in spans:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if end > start:
            out.append((start, end))
    return out


def snap_back_to_space(text: str, pos: int, floor: int) -> int:
    """Move ``pos`` left to the nearest whitespace (not below ``floor``) to avoid cutting words."""
    if pos >= len(text) or text[pos].isspace():
        return pos
    candidate = pos
    while candidate > floor and not text[candidate - 1].isspace():
        candidate -= 1
    return candidate if candidate > floor else pos


def snap_forward_to_space(text: str, pos: int, ceiling: int) -> int:
    """Move ``pos`` right to just after the next whitespace (not past ``ceiling``)."""
    if pos <= 0 or text[pos - 1].isspace():
        return pos
    candidate = pos
    while candidate < ceiling and not text[candidate].isspace():
        candidate += 1
    return candidate if candidate < ceiling else pos


def add_overlap(text: str, spans: list[Span], overlap: int) -> list[Span]:
    """Extend each span (after the first) backwards by up to ``overlap`` characters."""
    if overlap <= 0:
        return spans
    out = spans[:1]
    for start, end in spans[1:]:
        new_start = snap_forward_to_space(text, max(0, start - overlap), start)
        out.append((new_start, end))
    return out
