"""The end-to-end RAG pipeline: ingest -> retrieve -> rerank -> assemble -> generate."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_engine.chunking import Chunker, get_chunker
from rag_engine.config import PipelineConfig
from rag_engine.context import AssembledContext, ContextAssembler
from rag_engine.embeddings import Embedder, get_embedder
from rag_engine.index import VectorIndex, create_index, load_index
from rag_engine.llm import LLMProvider, get_provider
from rag_engine.loaders import load_paths
from rag_engine.prompts import answer_request, cited_markers
from rag_engine.query import QueryTransformer, get_query_transform
from rag_engine.rerank import Reranker, get_reranker
from rag_engine.retrieval import (
    BM25Index,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalQuery,
    Retriever,
    reciprocal_rank_fusion,
)
from rag_engine.types import Chunk, Document, ScoredChunk

logger = logging.getLogger(__name__)

# Settings baked into a saved index; changing them would make query vectors incompatible.
_LOCKED = frozenset(
    {"chunker", "chunk_size", "chunk_overlap", "embedder", "embedding_model", "index"}
)


@dataclass(slots=True)
class IngestStats:
    documents: int
    chunks: int
    replaced_chunks: int
    seconds: float


@dataclass(slots=True)
class RetrievalTrace:
    queries: list[RetrievalQuery]
    candidates: list[ScoredChunk]
    reranked: list[ScoredChunk]
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class QueryResult:
    question: str
    answer: str
    context: AssembledContext
    queries: list[str]
    model: str
    timings_ms: dict[str, float]
    usage: dict[str, int]

    @property
    def citations(self) -> list[dict[str, object]]:
        """Passages actually cited in the answer, in order of first citation."""
        out = []
        for marker in cited_markers(self.answer):
            passage = self.context.by_marker(marker)
            if passage is not None:
                out.append(passage.to_dict())
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "answer": self.answer,
            "citations": self.citations,
            "passages": [p.to_dict() for p in self.context.passages],
            "queries": self.queries,
            "model": self.model,
            "timings_ms": self.timings_ms,
            "usage": self.usage,
        }


class _Timer:
    def __init__(self, sink: dict[str, float], name: str) -> None:
        self.sink, self.name = sink, name

    def __enter__(self) -> None:
        self.start = time.perf_counter()

    def __exit__(self, *exc: object) -> None:
        self.sink[self.name] = round((time.perf_counter() - self.start) * 1000, 2)


class RAGPipeline:
    """Composable RAG pipeline. Every component can be injected or built from ``config``."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        *,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
        index: VectorIndex | None = None,
        chunker: Chunker | None = None,
        reranker: Reranker | None = None,
        query_transform: QueryTransformer | None = None,
        index_path: str | Path | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        cfg = self.config
        self.embedder = embedder or get_embedder(cfg.embedder, cfg.embedding_model)
        self._llm = llm
        # Persistent backends (Chroma) live inside the same directory that `save` writes to.
        storage = Path(index_path) / "index" if index_path else None
        self.index = index or create_index(cfg.index, self.embedder.dim, storage)
        self.chunker = chunker or get_chunker(
            cfg.chunker,
            chunk_size=cfg.chunk_size,
            overlap=cfg.chunk_overlap,
            embedder=self.embedder,
        )
        self._reranker = reranker
        self._query_transform = query_transform
        self.assembler = ContextAssembler(token_budget=cfg.token_budget, mmr_lambda=cfg.mmr_lambda)
        self._bm25: BM25Index | None = None

    # -- lazily-built components (so retrieval-only use never needs an LLM) -------------

    @property
    def llm(self) -> LLMProvider:
        if self._llm is None:
            cfg = self.config
            self._llm = get_provider(cfg.llm_provider, cfg.llm_model, cfg.llm_cheap_model)
        return self._llm

    @llm.setter
    def llm(self, provider: LLMProvider) -> None:
        self._llm = provider
        self._reranker = self._query_transform = None  # rebuilt with the new provider

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            needs_llm = self.config.reranker == "llm"
            self._reranker = get_reranker(self.config.reranker, llm=self.llm if needs_llm else None)
        return self._reranker

    @property
    def query_transform(self) -> QueryTransformer:
        if self._query_transform is None:
            name = self.config.query_transform
            self._query_transform = get_query_transform(
                name, llm=self.llm if name != "none" else None
            )
        return self._query_transform

    @property
    def bm25(self) -> BM25Index:
        if self._bm25 is None:
            self._bm25 = BM25Index(self.index.chunks())
        return self._bm25

    def retriever(self, mode: str | None = None) -> Retriever:
        mode = mode or self.config.retrieval
        dense = DenseRetriever(self.index, self.embedder)
        sparse = BM25Retriever(self.bm25)
        if mode == "dense":
            return dense
        if mode == "bm25":
            return sparse
        if mode == "hybrid":
            return HybridRetriever(
                dense, sparse, candidate_k=self.config.candidate_k, rrf_k=self.config.rrf_k
            )
        raise ValueError(f"Unknown retrieval mode {mode!r}")

    # -- ingestion -------------------------------------------------------------------------

    def ingest(self, documents: Sequence[Document], *, batch_size: int = 256) -> IngestStats:
        """Chunk, embed and index documents. Re-ingesting a document replaces its chunks."""
        start = time.perf_counter()
        replaced = self.index.remove_documents(
            {d.id for d in documents} | self._ids_for_sources(documents)
        )
        chunks: list[Chunk] = self.chunker.chunk_many(documents)
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            self.index.add(batch, self.embedder.embed_documents([c.text for c in batch]))
        self._bm25 = None  # rebuilt lazily from the index
        stats = IngestStats(
            len(documents), len(chunks), replaced, round(time.perf_counter() - start, 3)
        )
        logger.info("Ingested %s", stats)
        return stats

    def _ids_for_sources(self, documents: Sequence[Document]) -> set[str]:
        """Doc ids already indexed for the same sources (so edited files replace old versions)."""
        sources = {d.source for d in documents}
        return {c.doc_id for c in self.index.chunks() if c.source in sources}

    def ingest_paths(self, paths: Iterable[str | Path]) -> IngestStats:
        return self.ingest(load_paths(paths))

    # -- retrieval -------------------------------------------------------------------------

    def retrieve(
        self, question: str, *, top_k: int | None = None, mode: str | None = None
    ) -> RetrievalTrace:
        cfg = self.config
        timings: dict[str, float] = {}
        with _Timer(timings, "transform"):
            queries = self.query_transform.transform(question)
        retriever = self.retriever(mode)
        with _Timer(timings, "retrieve"):
            rankings = [retriever.retrieve(q, cfg.candidate_k) for q in queries]
            fused = (
                rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings, k=cfg.rrf_k)
            )
        candidates = fused[: max(cfg.rerank_candidates, top_k or cfg.top_k)]
        with _Timer(timings, "rerank"):
            reranked = self.reranker.rerank(question, candidates, top_k or cfg.top_k)
        return RetrievalTrace(queries, candidates, reranked, timings)

    # -- generation ------------------------------------------------------------------------

    def assemble(self, ranked: Sequence[ScoredChunk]) -> AssembledContext:
        vectors = self.index.get_vectors([c.id for c in ranked]) if ranked else None
        return self.assembler.assemble(ranked, vectors)

    def query(self, question: str, *, top_k: int | None = None) -> QueryResult:
        """Retrieve, rerank, assemble context and generate a cited answer."""
        return self.answer(question, self.retrieve(question, top_k=top_k))

    def answer(self, question: str, trace: RetrievalTrace) -> QueryResult:
        """Generate an answer from an existing retrieval trace."""
        timings = dict(trace.timings_ms)
        with _Timer(timings, "assemble"):
            context = self.assemble(trace.reranked)
        with _Timer(timings, "generate"):
            response = self.llm.complete(answer_request(question, context.texts))
        return QueryResult(
            question=question,
            answer=response.text,
            context=context,
            queries=[
                q.text if q.dense_text is None else f"[HyDE] {q.dense_text}" for q in trace.queries
            ],
            model=response.model,
            timings_ms=timings,
            usage={"input_tokens": response.input_tokens, "output_tokens": response.output_tokens},
        )

    # -- persistence -----------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        self.index.save(directory / "index")
        meta = {"config": self.config.model_dump(), "embedding_dim": self.embedder.dim}
        (directory / "pipeline.json").write_text(json.dumps(meta, indent=2))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        embedder: Embedder | None = None,
        llm: LLMProvider | None = None,
        **overrides: Any,
    ) -> RAGPipeline:
        """Re-open a saved pipeline.

        Query-time settings (retrieval mode, reranker, LLM, ...) may be overridden. Ingestion
        settings (chunker, embedder, index) are locked to the saved values so query vectors
        stay compatible with the indexed ones.
        """
        directory = Path(path)
        meta = json.loads((directory / "pipeline.json").read_text())
        saved = PipelineConfig.model_validate(meta["config"])
        overrides = {k: v for k, v in overrides.items() if v is not None}
        conflicts = sorted(
            k for k, v in overrides.items() if k in _LOCKED and v != getattr(saved, k)
        )
        if conflicts:
            raise ValueError(f"Cannot change ingestion settings of a saved index: {conflicts}")
        config = PipelineConfig.model_validate({**saved.model_dump(), **overrides})
        index = load_index(directory / "index")
        return cls(config, embedder=embedder, llm=llm, index=index)

    @classmethod
    def exists(cls, path: str | Path) -> bool:
        return (Path(path) / "pipeline.json").is_file()
