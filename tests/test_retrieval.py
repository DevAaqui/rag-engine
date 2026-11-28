import pytest

from rag_engine.embeddings import HashingEmbedder
from rag_engine.index import NumpyIndex
from rag_engine.retrieval import (
    BM25Index,
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RetrievalQuery,
    reciprocal_rank_fusion,
)
from rag_engine.types import Chunk, ScoredChunk

TEXTS = [
    "The replication factor is three replicas per shard.",
    "Backups are retained for seven days.",
    "Compaction merges SSTables and discards tombstones.",
    "Replication uses the Raft protocol; replication is synchronous.",
]
CHUNKS = [Chunk(f"c{i}", f"d{i}", t, 0, len(t), {}) for i, t in enumerate(TEXTS)]


def _sc(cid: str, score: float = 0.0) -> ScoredChunk:
    return ScoredChunk(Chunk(cid, "d", cid, 0, 1, {}), score)


def test_bm25_prefers_matching_terms() -> None:
    bm25 = BM25Index(CHUNKS)
    hits = bm25.search("how long are backups retained", 2)
    assert hits[0].id == "c1"
    assert all(h.retriever == "bm25" for h in hits)


def test_bm25_saturates_term_frequency_and_normalizes_length() -> None:
    bm25 = BM25Index(CHUNKS)
    scores = bm25.scores("replication")
    # c3 mentions replication twice but tf saturation keeps the gap modest.
    assert scores[3] > scores[0] > 0
    assert scores[3] < 2 * scores[0]


def test_bm25_unknown_terms_and_empty_index() -> None:
    assert BM25Index(CHUNKS).search("zzz qqq", 3) == []
    assert BM25Index().search("anything", 3) == []


def test_rrf_matches_formula() -> None:
    a = [_sc("x"), _sc("y"), _sc("z")]
    b = [_sc("y"), _sc("w")]
    fused = reciprocal_rank_fusion([a, b], k=60)
    scores = {s.id: s.score for s in fused}
    assert fused[0].id == "y"
    assert scores["y"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["x"] == pytest.approx(1 / 61)
    assert scores["w"] == pytest.approx(1 / 62)


def test_rrf_weights() -> None:
    fused = reciprocal_rank_fusion([[_sc("a")], [_sc("b")]], weights=[1.0, 2.0])
    assert [s.id for s in fused] == ["b", "a"]
    with pytest.raises(ValueError, match="weights"):
        reciprocal_rank_fusion([[_sc("a")]], weights=[1.0, 2.0])


def test_hybrid_retriever_fuses_dense_and_sparse() -> None:
    emb = HashingEmbedder()
    index = NumpyIndex(emb.dim)
    index.add(CHUNKS, emb.embed_documents(TEXTS))
    dense = DenseRetriever(index, emb)
    hybrid = HybridRetriever(dense, BM25Retriever(BM25Index(CHUNKS)), candidate_k=4)
    hits = hybrid.retrieve(RetrievalQuery("raft replication protocol"), 2)
    assert hits[0].id == "c3"
    assert hits[0].retriever == "rrf"


def test_retrieval_query_dense_text() -> None:
    assert RetrievalQuery("q", dense_text="passage").for_dense == "passage"
    assert RetrievalQuery("q").for_dense == "q"
