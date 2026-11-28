"""Second-stage rerankers."""

from __future__ import annotations

from typing import Any

from rag_engine.llm.base import LLMProvider
from rag_engine.rerank.base import NoOpReranker, Reranker
from rag_engine.rerank.llm import LLMReranker

RERANKERS = ("none", "llm", "cross-encoder")


def get_reranker(name: str, *, llm: LLMProvider | None = None, **kwargs: Any) -> Reranker:
    if name == "none":
        return NoOpReranker()
    if name == "llm":
        if llm is None:
            raise ValueError("the llm reranker requires an LLM provider")
        return LLMReranker(llm, **kwargs)
    if name == "cross-encoder":
        from rag_engine.rerank.cross_encoder import CrossEncoderReranker

        return CrossEncoderReranker(**kwargs)
    raise ValueError(f"Unknown reranker {name!r}; choose from {', '.join(RERANKERS)}")


__all__ = ["RERANKERS", "LLMReranker", "NoOpReranker", "Reranker", "get_reranker"]
