from collections.abc import Sequence

import numpy as np

from rag_engine.llm import FakeProvider
from rag_engine.query import (
    DecompositionTransform,
    HyDETransform,
    MultiQueryTransform,
    get_query_transform,
)
from rag_engine.rerank import LLMReranker, NoOpReranker, get_reranker
from rag_engine.rerank.cross_encoder import CrossEncoderReranker
from rag_engine.types import Chunk, ScoredChunk


def _cands(texts: Sequence[str]) -> list[ScoredChunk]:
    return [
        ScoredChunk(Chunk(f"c{i}", "d", t, 0, len(t), {}), 1.0 / (i + 1))
        for i, t in enumerate(texts)
    ]


CANDS = _cands(["bicycle tyre pressure", "espresso shot pressure nine bars", "tea steeping"])


def test_noop_reranker_truncates() -> None:
    assert [c.id for c in NoOpReranker().rerank("q", CANDS, 2)] == ["c0", "c1"]


def test_llm_reranker_reorders_by_llm_scores_in_batches() -> None:
    llm = FakeProvider()
    out = LLMReranker(llm, batch_size=2).rerank("espresso pressure bars", CANDS, 3)
    assert out[0].id == "c1"
    assert out[0].retriever == "llm-rerank"
    assert len([c for c in llm.calls if c.task == "rerank"]) == 2


def test_llm_reranker_falls_back_on_bad_output() -> None:
    llm = FakeProvider({"rerank": "I cannot score these"})
    assert [c.id for c in LLMReranker(llm).rerank("q", CANDS, 3)] == ["c0", "c1", "c2"]


def test_llm_reranker_rejects_wrong_score_count() -> None:
    llm = FakeProvider({"rerank": '{"scores": [10]}'})
    assert [c.id for c in LLMReranker(llm).rerank("q", CANDS, 3)] == ["c0", "c1", "c2"]


def test_cross_encoder_reranker_with_injected_encoder() -> None:
    class Encoder:
        def predict(self, pairs: list[tuple[str, str]], batch_size: int) -> np.ndarray:
            return np.array([len(p[1]) for p in pairs], dtype=float)

    out = CrossEncoderReranker(encoder=Encoder()).rerank("q", CANDS, 2)
    assert [c.id for c in out] == ["c1", "c0"]


def test_get_reranker_requires_llm() -> None:
    import pytest

    with pytest.raises(ValueError, match="requires an LLM"):
        get_reranker("llm")


def test_multi_query_includes_original_and_dedupes() -> None:
    llm = FakeProvider(
        {"multi_query": "1. Backup retention\n2. backup retention\n3. How long are backups kept?"}
    )
    queries = MultiQueryTransform(llm, n=3).transform("backup retention")
    assert [q.text for q in queries] == ["backup retention", "How long are backups kept?"]


def test_hyde_sets_dense_text_only() -> None:
    llm = FakeProvider({"hyde": "Backups are kept for seven days."})
    (query,) = HyDETransform(llm).transform("How long are backups kept?")
    assert query.text == "How long are backups kept?"
    assert query.dense_text == "Backups are kept for seven days."


def test_decomposition_parses_and_falls_back() -> None:
    llm = FakeProvider({"decompose": '{"sub_questions": ["What is A?", "What is B?"]}'})
    assert [q.text for q in DecompositionTransform(llm).transform("A and B?")] == [
        "A and B?",
        "What is A?",
        "What is B?",
    ]
    broken = FakeProvider({"decompose": "not json"})
    assert [q.text for q in DecompositionTransform(broken).transform("A and B?")] == ["A and B?"]


def test_fake_decomposition_splits_compound_questions() -> None:
    queries = get_query_transform("decompose", llm=FakeProvider()).transform(
        "Which release added Raft and what is the replication factor?"
    )
    assert len(queries) == 3
