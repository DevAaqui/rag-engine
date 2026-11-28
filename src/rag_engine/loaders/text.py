"""Plain-text loader."""

from __future__ import annotations

from pathlib import PurePath

from rag_engine.loaders.base import decode_text, guess_title, normalize_whitespace
from rag_engine.types import Document


class TextLoader:
    extensions: tuple[str, ...] = (".txt", ".text", ".rst", ".log")

    def load_bytes(self, data: bytes, source: str) -> Document:
        text = normalize_whitespace(decode_text(data))
        title = guess_title(text, PurePath(source).stem)
        return Document(text=text, metadata={"source": source, "title": title, "format": "text"})
