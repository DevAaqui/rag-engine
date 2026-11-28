"""Loader protocol and shared helpers."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from rag_engine.types import Document


class Loader(Protocol):
    """Turns raw bytes from a file into a :class:`Document`."""

    extensions: tuple[str, ...]

    def load_bytes(self, data: bytes, source: str) -> Document: ...


def file_metadata(path: Path) -> dict[str, object]:
    stat = path.stat()
    return {
        "source": str(path),
        "filename": path.name,
        "extension": path.suffix.lower(),
        "size_bytes": stat.st_size,
        "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=UTC).isoformat(),
    }


def decode_text(data: bytes) -> str:
    """Decode bytes as UTF-8 (with BOM handling), falling back to latin-1."""
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("latin-1")


_MULTI_BLANK = re.compile(r"\n{3,}")
_TRAILING_WS = re.compile(r"[ \t]+\n")


def normalize_whitespace(text: str) -> str:
    """Normalize line endings and collapse runs of blank lines; keeps paragraph structure."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ")
    text = _TRAILING_WS.sub("\n", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def guess_title(text: str, fallback: str) -> str:
    for line in text.splitlines():
        stripped = line.strip().lstrip("#").strip()
        if stripped:
            return stripped[:200]
    return fallback
