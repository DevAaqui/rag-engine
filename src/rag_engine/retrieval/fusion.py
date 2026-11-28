"""Rank fusion."""

from __future__ import annotations

from collections.abc import Sequence

from rag_engine.types import ScoredChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[ScoredChunk]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[ScoredChunk]:
    """Reciprocal Rank Fusion (Cormack et al., 2009).

    ``score(d) = sum_i w_i / (k + rank_i(d))`` with 1-based ranks. RRF ignores raw scores,
    so it can combine retrievers whose scores live on incomparable scales (BM25 vs cosine).
    ``k`` dampens the advantage of top ranks; 60 is the value from the original paper.
    """
    if weights is not None and len(weights) != len(rankings):
        raise ValueError("weights must match the number of rankings")
    fused: dict[str, float] = {}
    first_seen: dict[str, ScoredChunk] = {}
    for i, ranking in enumerate(rankings):
        w = 1.0 if weights is None else weights[i]
        for rank, item in enumerate(ranking, start=1):
            fused[item.id] = fused.get(item.id, 0.0) + w / (k + rank)
            first_seen.setdefault(item.id, item)
    order = sorted(fused, key=lambda cid: -fused[cid])
    return [ScoredChunk(first_seen[cid].chunk, fused[cid], "rrf") for cid in order]
