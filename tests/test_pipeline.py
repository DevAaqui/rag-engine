from pathlib import Path

import pytest

from rag_engine import PipelineConfig, RAGPipeline
from rag_engine.embeddings import HashingEmbedder
from rag_engine.llm import FakeProvider
from rag_engine.types import Document


def test_query_end_to_end_with_citations(pipeline: RAGPipeline) -> None:
    result = pipeline.query("How many bars of pressure does espresso need?")
    assert "nine bars" in result.answer
    assert result.citations, "answer should cite at least one passage"
    assert result.citations[0]["source"] == "coffee.md"
    assert set(result.timings_ms) == {"transform", "retrieve", "rerank", "assemble", "generate"}
    payload = result.to_dict()
    assert payload["passages"] and payload["model"] == "fake-model"


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_retrieval_modes_find_the_right_document(pipeline: RAGPipeline, mode: str) -> None:
    trace = pipeline.retrieve("green tea steeping temperature", mode=mode, top_k=2)
    assert trace.reranked[0].chunk.source == "tea.md"


def test_reingesting_a_source_replaces_its_chunks(pipeline: RAGPipeline) -> None:
    before = len(pipeline.index)
    updated = Document(
        "# Tea\n\nOolong is partially oxidised.", {"source": "tea.md", "title": "Tea"}
    )
    stats = pipeline.ingest([updated])
    assert stats.replaced_chunks > 0
    assert len(pipeline.index) == before - stats.replaced_chunks + stats.chunks
    texts = " ".join(c.text for c in pipeline.index.chunks())
    assert "Oolong" in texts and "Green tea" not in texts
    # BM25 is rebuilt so lexical retrieval sees the new content.
    assert pipeline.retrieve("oolong", mode="bm25").reranked[0].chunk.source == "tea.md"


def test_query_transforms_and_llm_rerank_are_wired(
    docs: list[Document], embedder: HashingEmbedder
) -> None:
    llm = FakeProvider()
    config = PipelineConfig(
        chunker="sentence", chunk_size=200, query_transform="multi-query", reranker="llm"
    )
    pipe = RAGPipeline(config, embedder=embedder, llm=llm)
    pipe.ingest(docs)
    result = pipe.query("road bike tyre pressure")
    tasks = [c.task for c in llm.calls]
    assert tasks[0] == "multi_query" and "rerank" in tasks and tasks[-1] == "generate"
    assert len(result.queries) > 1
    assert result.citations[0]["source"] == "bikes.md"


def test_hyde_transform_is_reported(docs: list[Document], embedder: HashingEmbedder) -> None:
    pipe = RAGPipeline(
        PipelineConfig(query_transform="hyde"), embedder=embedder, llm=FakeProvider()
    )
    pipe.ingest(docs)
    assert pipe.query("chain lubrication interval").queries[0].startswith("[HyDE]")


def test_semantic_chunker_pipeline(docs: list[Document], embedder: HashingEmbedder) -> None:
    pipe = RAGPipeline(
        PipelineConfig(chunker="semantic", chunk_size=200), embedder=embedder, llm=FakeProvider()
    )
    assert pipe.ingest(docs).chunks >= len(docs)


def test_save_and_load_roundtrip(pipeline: RAGPipeline, tmp_path: Path) -> None:
    pipeline.save(tmp_path / "idx")
    assert RAGPipeline.exists(tmp_path / "idx")
    loaded = RAGPipeline.load(
        tmp_path / "idx", embedder=pipeline.embedder, llm=FakeProvider(), retrieval="bm25"
    )
    assert loaded.config.retrieval == "bm25"
    assert len(loaded.index) == len(pipeline.index)
    q = "steamed milk temperature for a latte"
    assert loaded.retrieve(q).reranked[0].id == pipeline.retrieve(q, mode="bm25").reranked[0].id


def test_load_rejects_changing_ingestion_settings(pipeline: RAGPipeline, tmp_path: Path) -> None:
    pipeline.save(tmp_path / "idx")
    with pytest.raises(ValueError, match="chunker"):
        RAGPipeline.load(tmp_path / "idx", chunker="fixed")


def test_empty_index_returns_abstention(embedder: HashingEmbedder) -> None:
    pipe = RAGPipeline(embedder=embedder, llm=FakeProvider())
    result = pipe.query("anything at all?")
    assert result.answer.startswith("I don't know")
    assert result.citations == []


@pytest.mark.parametrize("backend", ["faiss", "chroma"])
def test_optional_backends_roundtrip(
    backend: str, docs: list[Document], embedder: HashingEmbedder, tmp_path: Path
) -> None:
    pytest.importorskip({"faiss": "faiss", "chroma": "chromadb"}[backend])
    directory = tmp_path / "idx"
    pipe = RAGPipeline(PipelineConfig(index=backend), embedder=embedder, index_path=directory)
    pipe.ingest(docs)
    pipe.save(directory)
    loaded = RAGPipeline.load(directory, embedder=embedder, llm=FakeProvider())
    assert loaded.index.kind == backend
    assert len(loaded.index) == len(pipe.index)
    assert loaded.retrieve("green tea steeping").reranked[0].chunk.source == "tea.md"
