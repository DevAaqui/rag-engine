from pathlib import Path

import pytest
from conftest import make_pdf

from rag_engine.loaders import SUPPORTED_EXTENSIONS, load_bytes, load_file, load_paths


def test_markdown_front_matter_and_headings() -> None:
    raw = b"---\ntitle: My Doc\ntags: [a, b]\n---\n# Heading One\n\nBody.\n\n## Sub\n\nMore."
    doc = load_bytes(raw, "notes.md")
    assert doc.title == "My Doc"
    assert doc.metadata["tags"] == ["a", "b"]
    assert [h["text"] for h in doc.metadata["headings"]] == ["Heading One", "Sub"]
    assert doc.text.startswith("# Heading One")
    assert "title:" not in doc.text


def test_markdown_title_falls_back_to_h1() -> None:
    assert load_bytes(b"Intro\n\n# Real Title\n", "x.md").title == "Real Title"


def test_html_strips_scripts_and_keeps_structure() -> None:
    raw = b"""<html><head><title>Page</title><meta name="description" content="Desc">
    <script>var x = 1;</script><style>p {}</style></head>
    <body><nav>Home | About</nav><h1>Main</h1><p>First &amp; para.</p><h2>Part</h2>
    <ul><li>one</li><li>two</li></ul></body></html>"""
    doc = load_bytes(raw, "page.html")
    assert doc.title == "Page"
    assert doc.metadata["description"] == "Desc"
    assert "var x" not in doc.text and "p {}" not in doc.text and "About" not in doc.text
    assert "# Main" in doc.text and "## Part" in doc.text
    assert "First & para." in doc.text
    assert "- one" in doc.text
    assert [h["text"] for h in doc.metadata["headings"]] == ["Main", "Part"]


def test_text_loader_handles_bom_and_crlf() -> None:
    doc = load_bytes("﻿Title line\r\n\r\n\r\n\r\nBody".encode(), "a.txt")
    assert doc.text == "Title line\n\nBody"
    assert doc.title == "Title line"


def test_pdf_loader_extracts_text_and_page_offsets() -> None:
    doc = load_bytes(
        make_pdf(["Hello from page one.", "Second page text."], title="Sample PDF"), "s.pdf"
    )
    assert doc.title == "Sample PDF"
    assert doc.metadata["page_count"] == 2
    assert "Hello from page one." in doc.text
    second = doc.text.index("Second page")
    assert doc.metadata["page_offsets"][1] <= second


def test_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported"):
        load_bytes(b"x", "data.xlsx")


def test_load_paths_walks_directories(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\n\nalpha")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta")
    (tmp_path / "ignored.bin").write_bytes(b"\x00")
    docs = load_paths([tmp_path])
    assert sorted(Path(d.source).name for d in docs) == ["a.md", "b.txt"]
    assert all("size_bytes" in d.metadata for d in docs)


def test_load_file_ids_are_stable(tmp_path: Path) -> None:
    path = tmp_path / "x.md"
    path.write_text("# X\n\ncontent")
    assert load_file(path).id == load_file(path).id


def test_supported_extensions() -> None:
    assert {".pdf", ".md", ".html", ".txt"} <= SUPPORTED_EXTENSIONS
