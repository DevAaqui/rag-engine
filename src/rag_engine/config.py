"""Pipeline configuration (a pydantic model, loadable from ``RAG_*`` environment variables)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ChunkerName = Literal["fixed", "recursive", "sentence", "semantic"]
EmbedderName = Literal["hashing", "openai", "ollama", "sentence-transformers"]
IndexName = Literal["numpy", "faiss", "chroma"]
RetrievalMode = Literal["dense", "bm25", "hybrid"]
TransformName = Literal["none", "multi-query", "hyde", "decompose"]
RerankerName = Literal["none", "llm", "cross-encoder"]
ProviderName = Literal["anthropic", "openai", "ollama", "fake"]


class PipelineConfig(BaseModel):
    """Every knob of the pipeline, with offline-friendly defaults."""

    # Ingestion
    chunker: ChunkerName = "recursive"
    chunk_size: int = Field(800, gt=0, description="Target chunk size in characters")
    chunk_overlap: int = Field(100, ge=0, description="Overlap in characters (fixed/recursive)")

    # Embeddings + index
    embedder: EmbedderName = "hashing"
    embedding_model: str | None = None
    index: IndexName = "numpy"

    # Retrieval
    retrieval: RetrievalMode = "hybrid"
    candidate_k: int = Field(30, gt=0, description="Candidates per retriever before fusion")
    rrf_k: int = Field(60, gt=0)
    query_transform: TransformName = "none"
    reranker: RerankerName = "none"
    rerank_candidates: int = Field(20, gt=0, description="Fused candidates passed to the reranker")
    top_k: int = Field(6, gt=0, description="Passages kept after reranking")

    # Context assembly
    token_budget: int = Field(3000, gt=0)
    mmr_lambda: float = Field(0.7, ge=0.0, le=1.0)

    # Generation
    llm_provider: ProviderName = "fake"
    llm_model: str | None = None
    llm_cheap_model: str | None = None


class EnvPipelineConfig(BaseSettings, PipelineConfig):
    """:class:`PipelineConfig` populated from ``RAG_*`` env vars and an optional ``.env`` file."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")


def load_config(**overrides: object) -> PipelineConfig:
    """Config from the environment, with explicit (non-``None``) overrides applied on top."""
    env = EnvPipelineConfig()
    data = env.model_dump()
    data.update({k: v for k, v in overrides.items() if v is not None})
    return PipelineConfig.model_validate(data)
