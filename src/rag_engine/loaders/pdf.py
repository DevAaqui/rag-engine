"""PDF loader (pypdf) that records per-page character offsets."""

from __future__ import annotations

import io
from pathlib import PurePath
from typing import Any

from pypdf import PdfReader

from rag_engine.loaders.base import guess_title, normalize_whitespace
from rag_engine.types import Document


class PDFLoader:
    extensions: tuple[str, ...] = (".pdf",)

    def load_bytes(self, data: bytes, source: str) -> Document:
        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        page_offsets: list[int] = []
        offset = 0
        for page in reader.pages:
            text = normalize_whitespace(page.extract_text() or "")
            page_offsets.append(offset)
            pages.append(text)
            offset += len(text) + 2  # account for the "\n\n" page separator
        text = "\n\n".join(pages)

        info = reader.metadata
        pdf_title = str(info.title) if info and info.title else ""
        metadata: dict[str, Any] = {
            "source": source,
            "title": pdf_title or guess_title(text, PurePath(source).stem),
            "format": "pdf",
            "page_count": len(reader.pages),
            "page_offsets": page_offsets,
        }
        if info and info.author:
            metadata["author"] = str(info.author)
        return Document(text=text, metadata=metadata)


def page_for_offset(page_offsets: list[int], offset: int) -> int:
    """1-based page number containing a character offset."""
    page = 1
    for i, start in enumerate(page_offsets):
        if offset >= start:
            page = i + 1
        else:
            break
    return page
