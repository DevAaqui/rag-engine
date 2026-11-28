"""rag-engine: advanced Retrieval-Augmented Generation with a built-in evaluation harness."""

from rag_engine.config import PipelineConfig
from rag_engine.pipeline import QueryResult, RAGPipeline
from rag_engine.types import Chunk, Document, ScoredChunk

__all__ = [
    "Chunk",
    "Document",
    "PipelineConfig",
    "QueryResult",
    "RAGPipeline",
    "ScoredChunk",
]

__version__ = "0.1.0"
