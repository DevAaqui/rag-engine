"""Run retrieval (and optionally generation) evaluation across pipeline configurations."""

from __future__ import annotations

import itertools
import statistics
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from rich.table import Table

from rag_engine.config import PipelineConfig
from rag_engine.embeddings.base import Embedder
from rag_engine.eval.dataset import EvalDataset
from rag_engine.eval.judge import judge_faithfulness, judge_relevance
from rag_engine.eval.metrics import mrr_at_k, ndcg_at_k, recall_at_k
from rag_engine.llm.base import LLMProvider
from rag_engine.pipeline import RAGPipeline


@dataclass(frozen=True, slots=True)
class EvalConfig:
    chunker: str
    retrieval: str
    reranker: str = "none"
    query_transform: str = "none"

    @property
    def name(self) -> str:
        parts = [self.chunker, self.retrieval]
        if self.query_transform != "none":
            parts.append(self.query_transform)
        if self.reranker != "none":
            parts.append(f"rerank:{self.reranker}")
        return " / ".join(parts)


@dataclass(slots=True)
class QuestionResult:
    id: str
    type: str
    recall: float
    mrr: float
    ndcg: float
    latency_ms: float
    answer: str | None = None
    faithfulness: float | None = None
    relevance: float | None = None


def _mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return statistics.fmean(present) if present else None


@dataclass(slots=True)
class EvalResult:
    config: EvalConfig
    k: int
    num_chunks: int
    questions: list[QuestionResult] = field(default_factory=list)

    @property
    def recall(self) -> float:
        return statistics.fmean(q.recall for q in self.questions)

    @property
    def mrr(self) -> float:
        return statistics.fmean(q.mrr for q in self.questions)

    @property
    def ndcg(self) -> float:
        return statistics.fmean(q.ndcg for q in self.questions)

    @property
    def latency_p50_ms(self) -> float:
        return statistics.median(q.latency_ms for q in self.questions)

    @property
    def faithfulness(self) -> float | None:
        return _mean(q.faithfulness for q in self.questions)

    @property
    def relevance(self) -> float | None:
        return _mean(q.relevance for q in self.questions)

    def recall_by_type(self) -> dict[str, float]:
        groups: dict[str, list[float]] = {}
        for q in self.questions:
            groups.setdefault(q.type, []).append(q.recall)
        return {t: statistics.fmean(v) for t, v in sorted(groups.items())}

    def summary(self) -> dict[str, Any]:
        return {
            "config": self.config.name,
            **asdict(self.config),
            "k": self.k,
            "num_chunks": self.num_chunks,
            "recall": round(self.recall, 4),
            "mrr": round(self.mrr, 4),
            "ndcg": round(self.ndcg, 4),
            "latency_p50_ms": round(self.latency_p50_ms, 2),
            "faithfulness": None if self.faithfulness is None else round(self.faithfulness, 4),
            "answer_relevance": None if self.relevance is None else round(self.relevance, 4),
            "recall_by_type": {t: round(v, 4) for t, v in self.recall_by_type().items()},
        }


def build_grid(
    chunkers: Sequence[str],
    retrievals: Sequence[str],
    rerankers: Sequence[str] = ("none",),
    query_transforms: Sequence[str] = ("none",),
) -> list[EvalConfig]:
    return [
        EvalConfig(c, r, rr, qt)
        for c, r, rr, qt in itertools.product(chunkers, retrievals, rerankers, query_transforms)
    ]


def evaluate_config(
    dataset: EvalDataset,
    config: EvalConfig,
    *,
    k: int = 5,
    base: PipelineConfig | None = None,
    embedder: Embedder | None = None,
    llm: LLMProvider | None = None,
    judge: LLMProvider | None = None,
    with_generation: bool = False,
) -> EvalResult:
    """Index the dataset under ``config`` and score every question."""
    pipeline_config = PipelineConfig.model_validate(
        {
            **(base or PipelineConfig()).model_dump(),
            "chunker": config.chunker,
            "retrieval": config.retrieval,
            "reranker": config.reranker,
            "query_transform": config.query_transform,
            "index": "numpy",  # eval indexes are throwaway, in-memory
        }
    )
    pipeline = RAGPipeline(pipeline_config, embedder=embedder, llm=llm)
    stats = pipeline.ingest(dataset.documents)
    result = EvalResult(config, k, stats.chunks)
    judge = judge or (pipeline.llm if with_generation else None)

    for example in dataset.examples:
        start = time.perf_counter()
        trace = pipeline.retrieve(example.question, top_k=k)
        latency = (time.perf_counter() - start) * 1000
        texts = [c.chunk.text for c in trace.reranked]
        qr = QuestionResult(
            id=example.id,
            type=example.type,
            recall=recall_at_k(texts, example.evidence, k),
            mrr=mrr_at_k(texts, example.evidence, k),
            ndcg=ndcg_at_k(texts, example.evidence, k),
            latency_ms=latency,
        )
        if with_generation and judge is not None:
            answer = pipeline.answer(example.question, trace)
            qr.answer = answer.answer
            qr.faithfulness = judge_faithfulness(judge, answer.answer, answer.context.texts).score
            qr.relevance = judge_relevance(judge, example.question, answer.answer)
        result.questions.append(qr)
    return result


def evaluate_grid(
    dataset: EvalDataset,
    configs: Sequence[EvalConfig],
    *,
    progress: Callable[[EvalConfig], None] | None = None,
    **kwargs: Any,
) -> list[EvalResult]:
    results = []
    for config in configs:
        if progress:
            progress(config)
        results.append(evaluate_config(dataset, config, **kwargs))
    return results


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def results_table(results: Sequence[EvalResult], *, title: str | None = None) -> Table:
    """A rich table comparing configurations; the best value per metric is bolded."""
    k = results[0].k if results else 0
    with_generation = any(r.faithfulness is not None or r.relevance is not None for r in results)
    table = Table(title=title, title_justify="left")
    table.add_column("config")
    table.add_column("chunks", justify="right")
    metric_cols: list[tuple[str, Callable[[EvalResult], float | None]]] = [
        (f"recall@{k}", lambda r: r.recall),
        (f"MRR@{k}", lambda r: r.mrr),
        (f"nDCG@{k}", lambda r: r.ndcg),
    ]
    if with_generation:
        metric_cols += [
            ("faithfulness", lambda r: r.faithfulness),
            ("relevance", lambda r: r.relevance),
        ]
    for name, _ in metric_cols:
        table.add_column(name, justify="right")
    table.add_column("p50 ms", justify="right")

    best = {
        name: max((v for r in results if (v := fn(r)) is not None), default=None)
        for name, fn in metric_cols
    }
    for r in results:
        cells = [r.config.name, str(r.num_chunks)]
        for name, fn in metric_cols:
            value = fn(r)
            text = _fmt(value)
            cells.append(
                f"[bold]{text}[/bold]" if value is not None and value == best[name] else text
            )
        cells.append(f"{r.latency_p50_ms:.2f}")
        table.add_row(*cells)
    return table


def results_markdown(results: Sequence[EvalResult]) -> str:
    """Markdown version of :func:`results_table` (for READMEs and CI summaries)."""
    k = results[0].k if results else 0
    header = f"| config | chunks | recall@{k} | MRR@{k} | nDCG@{k} |"
    lines = [header, "|---|---:|---:|---:|---:|"]
    for r in results:
        lines.append(
            f"| {r.config.name} | {r.num_chunks} | {r.recall:.3f} | {r.mrr:.3f} | {r.ndcg:.3f} |"
        )
    return "\n".join(lines)
