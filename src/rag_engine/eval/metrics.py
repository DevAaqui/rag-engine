"""Retrieval metrics over evidence spans.

Definitions (for one question with evidence spans ``E`` and a ranked list of chunks):

* ``covers(chunk, e)``: the whitespace/case-normalized evidence span ``e`` occurs in the chunk.
* **recall@k**: fraction of ``E`` covered by at least one of the top-k chunks.
* **MRR@k**: ``1 / rank`` of the first chunk covering any evidence span (0 if none in top-k).
* **nDCG@k** with novelty gains: a chunk's gain is the number of *not yet covered* spans it
  covers, discounted by ``log2(rank + 1)``. The ideal ranking surfaces one new span per rank.
  Redundant chunks earn nothing, so the metric rewards diverse, complete evidence.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from rag_engine.eval.dataset import normalize


def coverage_matrix(chunks: Sequence[str], evidence: Sequence[str]) -> list[set[int]]:
    """For each ranked chunk, the indices of evidence spans it covers."""
    norm_evidence = [normalize(e) for e in evidence]
    out = []
    for text in chunks:
        norm = normalize(text)
        out.append({i for i, e in enumerate(norm_evidence) if e in norm})
    return out


def recall_at_k(chunks: Sequence[str], evidence: Sequence[str], k: int) -> float:
    if not evidence:
        return 0.0
    covered: set[int] = set().union(*coverage_matrix(chunks[:k], evidence)) if chunks[:k] else set()
    return len(covered) / len(evidence)


def mrr_at_k(chunks: Sequence[str], evidence: Sequence[str], k: int) -> float:
    for rank, covered in enumerate(coverage_matrix(chunks[:k], evidence), start=1):
        if covered:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(chunks: Sequence[str], evidence: Sequence[str], k: int) -> float:
    if not evidence:
        return 0.0
    seen: set[int] = set()
    dcg = 0.0
    for rank, covered in enumerate(coverage_matrix(chunks[:k], evidence), start=1):
        new = covered - seen
        if new:
            dcg += len(new) / math.log2(rank + 1)
            seen |= new
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(evidence), k) + 1))
    return min(1.0, dcg / ideal) if ideal else 0.0
