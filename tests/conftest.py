from __future__ import annotations

import os
from pathlib import Path

import pytest

from rag_engine import PipelineConfig, RAGPipeline
from rag_engine.embeddings import HashingEmbedder
from rag_engine.eval import EvalDataset, load_bundled_dataset
from rag_engine.llm import FakeProvider
from rag_engine.types import Document


def make_pdf(pages: list[str], title: str = "") -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page."""
    objects: list[bytes] = []
    n_pages = len(pages)
    font_id = 3 + 2 * n_pages
    kids = " ".join(f"{3 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    for i, text in enumerate(pages):
        content_id = 4 + 2 * i
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    info_id = None
    if title:
        objects.append(f"<< /Title ({title}) >>".encode())
        info_id = len(objects)

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    trailer = f"<< /Size {len(objects) + 1} /Root 1 0 R"
    if info_id:
        trailer += f" /Info {info_id} 0 R"
    out += f"trailer\n{trailer} >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep tests offline and hermetic: ignore RAG_* variables and any local .env file."""
    for key in list(os.environ):
        if key.startswith("RAG_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)


@pytest.fixture(scope="session")
def dataset() -> EvalDataset:
    return load_bundled_dataset()


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder(dim=256)


@pytest.fixture
def docs() -> list[Document]:
    return [
        Document(
            "# Coffee\n\nEspresso is brewed by forcing hot water through finely ground coffee at "
            "about nine bars of pressure. A typical shot takes 25 to 30 seconds.\n\n## Milk\n\n"
            "Steamed milk for a latte should reach roughly 60 degrees Celsius.",
            {
                "source": "coffee.md",
                "title": "Coffee",
                "headings": [
                    {"level": 1, "text": "Coffee", "offset": 0},
                    {"level": 2, "text": "Milk", "offset": 153},
                ],
            },
        ),
        Document(
            "# Tea\n\nGreen tea should steep in water around 80 degrees Celsius for two to three "
            "minutes. Black tea tolerates boiling water and longer steeping.",
            {"source": "tea.md", "title": "Tea"},
        ),
        Document(
            "# Bicycles\n\nA road bike chain should be lubricated every few hundred kilometres. "
            "Tyre pressure for road bikes is usually between 80 and 100 psi.",
            {"source": "bikes.md", "title": "Bicycles"},
        ),
    ]


@pytest.fixture
def pipeline(docs: list[Document], embedder: HashingEmbedder) -> RAGPipeline:
    config = PipelineConfig(chunker="sentence", chunk_size=200, top_k=3, candidate_k=10)
    pipe = RAGPipeline(config, embedder=embedder, llm=FakeProvider())
    pipe.ingest(docs)
    return pipe
