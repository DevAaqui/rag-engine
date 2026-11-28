"""Markdown loader with front-matter and heading extraction."""

from __future__ import annotations

import re
from pathlib import PurePath
from typing import Any

from rag_engine.loaders.base import decode_text, normalize_whitespace
from rag_engine.types import Document

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)


def parse_front_matter(text: str) -> tuple[dict[str, Any], str]:
    """Parse a simple YAML-style front-matter block of ``key: value`` lines.

    Supports scalars and inline lists (``tags: [a, b]``). Nested YAML is intentionally
    out of scope to avoid a YAML dependency; unknown lines are ignored.
    """
    match = _FRONT_MATTER.match(text)
    if not match:
        return {}, text
    meta: dict[str, Any] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.lstrip().startswith("#"):
            continue
        key, _, raw = line.partition(":")
        value = raw.strip().strip("\"'")
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [
                v.strip().strip("\"'") for v in value[1:-1].split(",") if v.strip()
            ]
        else:
            meta[key.strip()] = value
    return meta, text[match.end() :]


def extract_headings(text: str) -> list[dict[str, Any]]:
    return [
        {"level": len(m.group(1)), "text": m.group(2).strip(), "offset": m.start()}
        for m in _HEADING.finditer(text)
    ]


class MarkdownLoader:
    extensions: tuple[str, ...] = (".md", ".markdown", ".mdx")

    def load_bytes(self, data: bytes, source: str) -> Document:
        front, body = parse_front_matter(decode_text(data))
        text = normalize_whitespace(body)
        headings = extract_headings(text)
        h1 = next((h["text"] for h in headings if h["level"] == 1), None)
        title = str(front.pop("title", None) or h1 or PurePath(source).stem)
        metadata: dict[str, Any] = {
            "source": source,
            "title": title,
            "format": "markdown",
            "headings": headings,
            **{k: v for k, v in front.items() if k not in {"source", "format"}},
        }
        return Document(text=text, metadata=metadata)
