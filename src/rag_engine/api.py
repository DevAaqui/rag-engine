"""FastAPI service exposing ``/ingest``, ``/query`` and ``/eval`` (requires the 'api' extra)."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag_engine.config import load_config
from rag_engine.eval import build_grid, evaluate_grid, load_bundled_dataset
from rag_engine.llm import LLMError, LLMProvider
from rag_engine.loaders import load_bytes
from rag_engine.pipeline import IngestStats, RAGPipeline
from rag_engine.service import index_dir_from_env, open_pipeline
from rag_engine.types import Document


class DocumentIn(BaseModel):
    text: str = Field(min_length=1)
    source: str = Field(
        description="Stable identifier, e.g. a URL or path; re-ingesting replaces it."
    )
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[DocumentIn] = Field(min_length=1)


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    replaced_chunks: int
    total_chunks: int
    seconds: float


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, gt=0, le=50)


class EvalRequest(BaseModel):
    chunkers: list[str] = ["fixed", "recursive", "sentence", "semantic"]
    retrievals: list[str] = ["dense", "bm25", "hybrid"]
    rerankers: list[str] = ["none"]
    query_transforms: list[str] = ["none"]
    k: int = Field(default=5, gt=0, le=50)
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=50, ge=0)
    with_generation: bool = False


def create_app(
    index_dir: str | Path | None = None,
    *,
    pipeline: RAGPipeline | None = None,
    llm: LLMProvider | None = None,
    persist: bool = True,
) -> FastAPI:
    """Build the app. Pass ``pipeline`` to serve an in-memory pipeline (useful in tests);
    otherwise the index at ``index_dir`` (or ``$RAG_INDEX_DIR``) is opened or created."""
    directory = Path(index_dir) if index_dir else index_dir_from_env()
    state = pipeline or open_pipeline(directory, create=True)
    if llm is not None:
        state.llm = llm
    lock = threading.Lock()  # serialize index mutation against reads
    app = FastAPI(title="rag-engine", version="0.1.0", description=__doc__)

    def _ingest(documents: list[Document]) -> IngestResponse:
        with lock:
            stats: IngestStats = state.ingest(documents)
            if persist and pipeline is None:
                state.save(directory)
            total = len(state.index)
        return IngestResponse(
            documents=stats.documents,
            chunks=stats.chunks,
            replaced_chunks=stats.replaced_chunks,
            total_chunks=total,
            seconds=stats.seconds,
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "chunks": len(state.index), "config": state.config.model_dump()}

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(request: IngestRequest) -> IngestResponse:
        documents = [
            Document(
                text=d.text,
                metadata={
                    **d.metadata,
                    "source": d.source,
                    "title": d.title or d.source,
                    "format": "text",
                },
            )
            for d in request.documents
        ]
        return _ingest(documents)

    @app.post("/ingest/files", response_model=IngestResponse)
    def ingest_files(files: list[UploadFile] = File(...)) -> IngestResponse:
        documents = []
        for upload in files:
            try:
                documents.append(load_bytes(upload.file.read(), upload.filename or "upload.txt"))
            except ValueError as exc:
                raise HTTPException(status_code=415, detail=str(exc)) from exc
        return _ingest(documents)

    @app.post("/query")
    def query(request: QueryRequest) -> dict[str, Any]:
        if len(state.index) == 0:
            raise HTTPException(status_code=409, detail="Index is empty; POST /ingest first.")
        try:
            with lock:
                trace = state.retrieve(request.question, top_k=request.top_k)
            return state.answer(request.question, trace).to_dict()
        except LLMError as exc:
            raise HTTPException(status_code=503 if exc.retryable else 502, detail=str(exc)) from exc

    @app.post("/eval")
    def evaluate(request: EvalRequest) -> dict[str, Any]:
        """Evaluate configurations on the bundled synthetic dataset.

        CPU-bound, so it is a sync endpoint and FastAPI runs it in a worker thread.
        """
        dataset = load_bundled_dataset()
        base = load_config(chunk_size=request.chunk_size, chunk_overlap=request.chunk_overlap)
        try:
            configs = build_grid(
                request.chunkers, request.retrievals, request.rerankers, request.query_transforms
            )
            results = evaluate_grid(
                dataset,
                configs,
                k=request.k,
                base=base,
                llm=llm,
                with_generation=request.with_generation,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except LLMError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return {
            "dataset": dataset.name,
            "questions": len(dataset),
            "results": [r.summary() for r in results],
        }

    return app
