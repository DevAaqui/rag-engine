"""Query transformations applied before retrieval."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from rag_engine.llm.base import LLMProvider
from rag_engine.prompts import (
    decompose_request,
    hyde_request,
    multi_query_request,
    parse_json_object,
    parse_lines,
)
from rag_engine.retrieval.retrievers import RetrievalQuery

logger = logging.getLogger(__name__)


class QueryTransformer(ABC):
    """Maps a user question to one or more retrieval queries (results are fused with RRF)."""

    name: str = "transform"

    @abstractmethod
    def transform(self, question: str) -> list[RetrievalQuery]: ...


class IdentityTransform(QueryTransformer):
    name = "none"

    def transform(self, question: str) -> list[RetrievalQuery]:
        return [RetrievalQuery(question)]


def _dedupe(queries: list[str]) -> list[RetrievalQuery]:
    seen: set[str] = set()
    out = []
    for q in queries:
        key = " ".join(q.lower().split())
        if key and key not in seen:
            seen.add(key)
            out.append(RetrievalQuery(q))
    return out


class MultiQueryTransform(QueryTransformer):
    """Generate paraphrases to widen recall for under-specified or oddly-worded questions."""

    name = "multi-query"

    def __init__(self, llm: LLMProvider, n: int = 3, *, include_original: bool = True) -> None:
        self.llm = llm
        self.n = n
        self.include_original = include_original

    def transform(self, question: str) -> list[RetrievalQuery]:
        response = self.llm.complete(multi_query_request(question, self.n))
        variants = parse_lines(response.text, self.n)
        return _dedupe(([question] if self.include_original else []) + variants)


class HyDETransform(QueryTransformer):
    """Hypothetical Document Embeddings (Gao et al., 2022).

    The LLM drafts a plausible answer passage; dense retrieval embeds that passage (answers look
    more like answers than questions do), while BM25 still matches the original question.
    """

    name = "hyde"

    def __init__(self, llm: LLMProvider) -> None:
        self.llm = llm

    def transform(self, question: str) -> list[RetrievalQuery]:
        hypothetical = self.llm.complete(hyde_request(question)).text.strip()
        return [RetrievalQuery(question, dense_text=hypothetical or None)]


class DecompositionTransform(QueryTransformer):
    """Split multi-hop questions into sub-questions and retrieve evidence for each."""

    name = "decompose"

    def __init__(
        self, llm: LLMProvider, max_sub_questions: int = 4, *, include_original: bool = True
    ) -> None:
        self.llm = llm
        self.max_sub_questions = max_sub_questions
        self.include_original = include_original

    def transform(self, question: str) -> list[RetrievalQuery]:
        response = self.llm.complete(decompose_request(question, self.max_sub_questions))
        try:
            subs = [str(s) for s in parse_json_object(response.text)["sub_questions"]]
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning("Could not parse decomposition (%s); using the original question", exc)
            subs = []
        subs = subs[: self.max_sub_questions]
        return _dedupe(([question] if self.include_original else []) + subs)
