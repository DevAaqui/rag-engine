"""Evaluation harness: datasets, retrieval metrics, LLM-as-judge and a config-grid runner."""

from rag_engine.eval.dataset import EvalDataset, QAExample, load_bundled_dataset, load_dataset
from rag_engine.eval.judge import judge_faithfulness, judge_relevance
from rag_engine.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from rag_engine.eval.runner import (
    EvalConfig,
    EvalResult,
    build_grid,
    evaluate_config,
    evaluate_grid,
    results_markdown,
    results_table,
)

__all__ = [
    "EvalConfig",
    "EvalDataset",
    "EvalResult",
    "QAExample",
    "build_grid",
    "evaluate_config",
    "evaluate_grid",
    "judge_faithfulness",
    "judge_relevance",
    "load_bundled_dataset",
    "load_dataset",
    "mrr_at_k",
    "ndcg_at_k",
    "recall_at_k",
    "results_markdown",
    "results_table",
]
