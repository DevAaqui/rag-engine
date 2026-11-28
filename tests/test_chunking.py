import itertools

import pytest
from conftest import make_pdf

from rag_engine.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
    SentenceChunker,
    get_chunker,
)
from rag_engine.embeddings import HashingEmbedder
from rag_engine.loaders import load_bytes
from rag_engine.text import sentence_spans
from rag_engine.types import Document

TEXT = (
    "# Guide\n\nIntro paragraph about the guide. It has two sentences.\n\n"
    "## Install\n\nDownload the binary. Verify the checksum. Put it on your PATH.\n\n"
    "## Configure\n\nEdit the config file. Restart the service to apply changes. " * 3
)


def _doc(text: str = TEXT) -> Document:
    return Document(text, {"source": "guide.md", "title": "Guide"})


def test_fixed_chunker_sizes_and_overlap() -> None:
    chunks = FixedSizeChunker(chunk_size=120, overlap=30).chunk(_doc())
    assert all(len(c.text) <= 120 for c in chunks)
    for a, b in itertools.pairwise(chunks):
        assert b.start < a.end, "consecutive windows should overlap"
        assert TEXT[b.start - 1].isspace(), "windows start on word boundaries"
    assert chunks[-1].end == len(TEXT.rstrip())


def test_fixed_chunker_validates_arguments() -> None:
    with pytest.raises(ValueError, match="overlap"):
        FixedSizeChunker(chunk_size=100, overlap=100)


def test_recursive_chunker_prefers_heading_boundaries() -> None:
    chunks = RecursiveChunker(chunk_size=150, overlap=0).chunk(_doc())
    assert all(len(c.text) <= 150 + 60 for c in chunks)
    starts_on_heading = [c for c in chunks if c.text.startswith("##")]
    assert len(starts_on_heading) >= 3
    # Chunks are contiguous and cover the whole document without overlap.
    for a, b in itertools.pairwise(chunks):
        assert a.end <= b.start


def test_recursive_chunker_hard_splits_unbreakable_text() -> None:
    spans = RecursiveChunker(chunk_size=10).split_spans("x" * 35)
    assert [e - s for s, e in spans] == [10, 10, 10, 5]


def test_sentence_chunker_never_cuts_sentences() -> None:
    boundaries = {e for _, e in sentence_spans(TEXT)}
    chunks = SentenceChunker(chunk_size=120, overlap_sentences=1).chunk(_doc())
    assert all(c.end in boundaries for c in chunks)
    # One sentence of overlap between consecutive chunks.
    assert all(b.start < a.end for a, b in itertools.pairwise(chunks))


def test_semantic_chunker_breaks_at_topic_shift() -> None:
    coffee = (
        "Espresso uses finely ground coffee beans. Coffee beans are roasted before grinding. "
        "Ground coffee beans brew espresso. "
    )
    space = (
        "Rockets need fuel to reach orbit. Orbit requires rocket velocity. "
        "Rocket fuel burns to reach orbit."
    )
    text = coffee + space
    chunker = SemanticChunker(
        HashingEmbedder(),
        breakpoint_percentile=85,
        window=0,
        min_chunk_size=10,
        max_chunk_size=1000,
    )
    chunks = chunker.chunk(Document(text, {"source": "s"}))
    assert len(chunks) == 2
    assert "Espresso" in chunks[0].text and "Rocket" not in chunks[0].text
    assert chunks[1].text.startswith("Rockets")


def test_chunk_metadata_includes_section_and_is_deterministic() -> None:
    doc = load_bytes(TEXT.encode(), "guide.md")
    a = get_chunker("recursive", chunk_size=150, overlap=0).chunk(doc)
    b = get_chunker("recursive", chunk_size=150, overlap=0).chunk(doc)
    assert [c.id for c in a] == [c.id for c in b]
    install = next(c for c in a if c.text.startswith("## Install"))
    assert install.metadata["section"] == "Guide > Install"
    assert install.metadata["chunker"] == "recursive"
    assert doc.text[install.start : install.end] == install.text


def test_pdf_chunks_carry_page_numbers() -> None:
    doc = load_bytes(make_pdf(["Alpha page text here.", "Beta page text here."]), "p.pdf")
    chunks = SentenceChunker(chunk_size=25, overlap_sentences=0).chunk(doc)
    pages = {c.text: c.metadata["page"] for c in chunks}
    assert pages["Alpha page text here."] == 1
    assert pages["Beta page text here."] == 2


def test_get_chunker_errors() -> None:
    with pytest.raises(ValueError, match="requires an embedder"):
        get_chunker("semantic")
    with pytest.raises(ValueError, match="Unknown chunker"):
        get_chunker("magic")
