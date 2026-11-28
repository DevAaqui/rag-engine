import json

import pytest

from rag_engine.config import PipelineConfig
from rag_engine.eval import (
    EvalConfig,
    EvalDataset,
    build_grid,
    evaluate_config,
    judge_faithfulness,
    judge_relevance,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
    results_markdown,
    results_table,
)
from rag_engine.llm import FakeProvider

EVIDENCE = ["replication factor is 3", "two out of three"]
RANKED = [
    "unrelated text",
    "The default Replication   Factor is 3 here.",
    "also says replication factor is 3",
    "acknowledged by two out of three replicas",
]


def test_recall_at_k() -> None:
    assert recall_at_k(RANKED, EVIDENCE, 1) == 0.0
    assert recall_at_k(RANKED, EVIDENCE, 2) == 0.5
    assert recall_at_k(RANKED, EVIDENCE, 4) == 1.0


def test_mrr_at_k() -> None:
    assert mrr_at_k(RANKED, EVIDENCE, 4) == 0.5
    assert mrr_at_k(RANKED, EVIDENCE, 1) == 0.0


def test_ndcg_rewards_novel_evidence_only() -> None:
    import math

    ideal = 1 + 1 / math.log2(3)
    expected = (1 / math.log2(3) + 1 / math.log2(5)) / ideal  # rank 3 is redundant
    assert ndcg_at_k(RANKED, EVIDENCE, 4) == pytest.approx(expected)
    assert ndcg_at_k(["two out of three; replication factor is 3"], EVIDENCE, 1) == 1.0


def test_bundled_dataset_is_consistent(dataset: EvalDataset) -> None:
    assert len(dataset.documents) == 10
    assert len(dataset) == 34
    assert {d.metadata["format"] for d in dataset.documents} == {"markdown", "html", "text"}
    assert dataset.missing_evidence() == []
    assert len({ex.id for ex in dataset.examples}) == len(dataset)


def test_evaluate_config_retrieval_quality(dataset: EvalDataset) -> None:
    result = evaluate_config(
        dataset,
        EvalConfig("recursive", "hybrid"),
        k=5,
        base=PipelineConfig(chunk_size=500, chunk_overlap=50),
    )
    assert result.num_chunks > 20
    assert len(result.questions) == len(dataset)
    assert result.recall > 0.9 and result.mrr > 0.8
    assert set(result.recall_by_type()) == {"factoid", "multi-hop", "paraphrase"}
    assert result.faithfulness is None


def test_evaluate_with_generation_is_deterministic(dataset: EvalDataset) -> None:
    small = EvalDataset(dataset.name, dataset.documents, dataset.examples[:5])
    runs = [
        evaluate_config(
            small, EvalConfig("sentence", "bm25"), k=3, llm=FakeProvider(), with_generation=True
        )
        for _ in range(2)
    ]
    assert runs[0].summary() | {"latency_p50_ms": 0} == runs[1].summary() | {"latency_p50_ms": 0}
    assert runs[0].faithfulness is not None and 0 <= runs[0].faithfulness <= 1
    assert runs[0].relevance is not None and 0 <= runs[0].relevance <= 1


def test_judges_parse_verdicts() -> None:
    llm = FakeProvider(
        {
            "judge_faithfulness": json.dumps(
                {"claims": [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]}
            ),
            "judge_relevance": '{"score": 4, "reason": "mostly"}',
        }
    )
    assert judge_faithfulness(llm, "a. b.", ["ctx"]).score == 0.5
    assert judge_relevance(llm, "q", "a") == 0.75
    abstain = FakeProvider({"judge_faithfulness": '{"claims": []}', "judge_relevance": "garbage"})
    assert judge_faithfulness(abstain, "I don't know", ["ctx"]).score is None
    assert judge_relevance(abstain, "q", "a") is None


def test_fake_judges_detect_unsupported_claims() -> None:
    llm = FakeProvider()
    grounded = judge_faithfulness(
        llm, "Espresso uses nine bars of pressure [1].", ["Espresso uses nine bars of pressure."]
    )
    invented = judge_faithfulness(
        llm,
        "Espresso was invented on the moon by astronauts.",
        ["Espresso uses nine bars of pressure."],
    )
    assert grounded.score == 1.0
    assert invented.score == 0.0


def test_grid_and_tables(dataset: EvalDataset) -> None:
    configs = build_grid(["fixed", "sentence"], ["bm25"], rerankers=["none", "llm"])
    assert [c.name for c in configs] == [
        "fixed / bm25",
        "fixed / bm25 / rerank:llm",
        "sentence / bm25",
        "sentence / bm25 / rerank:llm",
    ]
    small = EvalDataset(dataset.name, dataset.documents, dataset.examples[:3])
    results = [evaluate_config(small, c, k=3, llm=FakeProvider()) for c in configs[:2]]
    assert "recall@3" in results_markdown(results)
    assert results_table(results).row_count == 2


def test_invalid_config_raises(dataset: EvalDataset) -> None:
    with pytest.raises(ValueError, match="chunker"):
        evaluate_config(dataset, EvalConfig("nonsense", "hybrid"))
