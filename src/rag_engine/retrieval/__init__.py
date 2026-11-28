"""Sparse, dense and hybrid retrieval."""

from rag_engine.retrieval.bm25 import BM25Index
from rag_engine.retrieval.fusion import reciprocal_rank_fusion
from rag_engine.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalQuery,
    Retriever,
)

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")

__all__ = [
    "RETRIEVAL_MODES",
    "BM25Index",
    "BM25Retriever",
    "DenseRetriever",
    "HybridRetriever",
    "RetrievalQuery",
    "Retriever",
    "reciprocal_rank_fusion",
]
