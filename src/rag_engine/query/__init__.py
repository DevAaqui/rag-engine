"""Query transformation: multi-query expansion, HyDE and decomposition."""

from __future__ import annotations

from rag_engine.llm.base import LLMProvider
from rag_engine.query.transforms import (
    DecompositionTransform,
    HyDETransform,
    IdentityTransform,
    MultiQueryTransform,
    QueryTransformer,
)

QUERY_TRANSFORMS = ("none", "multi-query", "hyde", "decompose")


def get_query_transform(name: str, *, llm: LLMProvider | None = None) -> QueryTransformer:
    if name == "none":
        return IdentityTransform()
    if llm is None:
        raise ValueError(f"the {name!r} query transform requires an LLM provider")
    if name == "multi-query":
        return MultiQueryTransform(llm)
    if name == "hyde":
        return HyDETransform(llm)
    if name == "decompose":
        return DecompositionTransform(llm)
    raise ValueError(f"Unknown query transform {name!r}; choose from {', '.join(QUERY_TRANSFORMS)}")


__all__ = [
    "QUERY_TRANSFORMS",
    "DecompositionTransform",
    "HyDETransform",
    "IdentityTransform",
    "MultiQueryTransform",
    "QueryTransformer",
    "get_query_transform",
]
