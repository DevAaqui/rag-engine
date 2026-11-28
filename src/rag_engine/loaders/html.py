"""HTML loader built on the standard-library parser.

Converts headings to markdown-style ``#`` lines and keeps block structure as paragraphs,
so structure-aware chunkers work the same way on HTML as on Markdown.
"""

from __future__ import annotations

from html.parser import HTMLParser
from pathlib import PurePath
from typing import Any

from rag_engine.loaders.base import decode_text, normalize_whitespace
from rag_engine.loaders.markdown import extract_headings
from rag_engine.types import Document

_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head", "nav"}
_BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "ul", "ol",
    "table", "tr", "blockquote", "pre", "figure", "figcaption", "dl", "dt", "dd", "br", "hr",
}  # fmt: skip
_HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self.meta: dict[str, str] = {}
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            self._in_title = True
        elif tag == "meta":
            attr = dict(attrs)
            name = (attr.get("name") or attr.get("property") or "").lower()
            if name and attr.get("content"):
                self.meta[name] = attr["content"] or ""
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _HEADING_TAGS:
            self.parts.append("\n\n" + "#" * _HEADING_TAGS[tag] + " ")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in _HEADING_TAGS or tag in _BLOCK_TAGS:
            self.parts.append("\n\n")
        elif tag in {"td", "th"}:
            self.parts.append(" | ")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        if self._skip_depth:
            return
        self.parts.append(" ".join(data.split()) if data.strip() else " ")


class HTMLLoader:
    extensions: tuple[str, ...] = (".html", ".htm", ".xhtml")

    def load_bytes(self, data: bytes, source: str) -> Document:
        parser = _TextExtractor()
        parser.feed(decode_text(data))
        parser.close()
        lines = (line.strip() for line in "".join(parser.parts).splitlines())
        text = normalize_whitespace("\n".join(lines))
        headings = extract_headings(text)
        title = (
            parser.title.strip()
            or next((h["text"] for h in headings if h["level"] == 1), "")
            or PurePath(source).stem
        )
        metadata: dict[str, Any] = {
            "source": source,
            "title": title,
            "format": "html",
            "headings": headings,
        }
        for key in ("description", "author", "keywords", "og:title"):
            if key in parser.meta:
                metadata[key.replace("og:", "og_")] = parser.meta[key]
        return Document(text=text, metadata=metadata)
