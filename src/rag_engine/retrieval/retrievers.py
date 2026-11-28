"""Dense, sparse (BM25) and hybrid retrievers over a shared chunk collection."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from rag_engine.embeddings.base import Embedder
from rag_engine.index.base import VectorIndex
from rag_engine.retrieval.bm25 import BM25Index
from rag_engine.retrieval.fusion import reciprocal_rank_fusion
from rag_engine.types import ScoredChunk


@dataclass(frozen=True, slots=True)
class RetrievalQuery:
    """A query to retrieve for.

    ``dense_text`` lets dense retrieval embed something other than the literal query - this is
    how HyDE works: BM25 matches the user's words while the vector search uses a hypothetical
    answer passage.
    """

    text: str
    dense_text: str | None = None

    @property
    def for_dense(self) -> str:
        return self.dense_text or self.text


class Retriever(ABC):
    name: str = "retriever"

    @abstractmethod
    def retrieve(self, query: RetrievalQuery, k: int) -> list[ScoredChunk]: ...


class DenseRetriever(Retriever):
    name = "dense"

    def __init__(self, index: VectorIndex, embedder: Embedder) -> None:
        self.index = index
        self.embedder = embedder

    def retrieve(self, query: RetrievalQuery, k: int) -> list[ScoredChunk]:
        return self.index.search(self.embedder.embed_query(query.for_dense), k)


class BM25Retriever(Retriever):
    name = "bm25"

    def __init__(self, bm25: BM25Index) -> None:
        self.bm25 = bm25

    def retrieve(self, query: RetrievalQuery, k: int) -> list[ScoredChunk]:
        return self.bm25.search(query.text, k)


class HybridRetriever(Retriever):
    """BM25 + dense retrieval fused with Reciprocal Rank Fusion.

    Each retriever contributes its top ``candidate_k`` (deeper than the final ``k``) so that a
    chunk ranked moderately by both can overtake one ranked highly by only one.
    """

    name = "hybrid"

    def __init__(
        self,
        dense: DenseRetriever,
        sparse: BM25Retriever,
        *,
        candidate_k: int = 50,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
    ) -> None:
        self.dense = dense
        self.sparse = sparse
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k
        self.weights = (dense_weight, sparse_weight)

    def retrieve(self, query: RetrievalQuery, k: int) -> list[ScoredChunk]:
        depth = max(k, self.candidate_k)
        rankings = [self.dense.retrieve(query, depth), self.sparse.retrieve(query, depth)]
        return reciprocal_rank_fusion(rankings, k=self.rrf_k, weights=self.weights)[:k]
