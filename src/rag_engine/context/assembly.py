"""Context assembly: dedup -> MMR diversity -> token-budget packing -> citation markers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from rag_engine.embeddings.base import Matrix
from rag_engine.text import count_tokens, jaccard, shingles
from rag_engine.types import Chunk, ScoredChunk


@dataclass(slots=True)
class CitedPassage:
    marker: int
    chunk: Chunk
    score: float

    @property
    def header(self) -> str:
        title = str(self.chunk.metadata.get("title", self.chunk.source))
        section = self.chunk.metadata.get("section")
        page = self.chunk.metadata.get("page")
        parts = [title]
        if section:
            # Section paths usually start with the document's H1, which repeats the title.
            section = str(section).removeprefix(title).removeprefix(" > ")
            if section:
                parts.append(section)
        if page:
            parts.append(f"p. {page}")
        return " > ".join(parts)

    def render(self) -> str:
        return f"({self.header})\n{self.chunk.text}"

    def to_dict(self) -> dict[str, object]:
        return {
            "marker": self.marker,
            "chunk_id": self.chunk.id,
            "doc_id": self.chunk.doc_id,
            "source": self.chunk.source,
            "title": self.chunk.metadata.get("title"),
            "section": self.chunk.metadata.get("section"),
            "location": self.header,
            "page": self.chunk.metadata.get("page"),
            "score": round(self.score, 6),
            "text": self.chunk.text,
        }


@dataclass(slots=True)
class AssembledContext:
    passages: list[CitedPassage] = field(default_factory=list)
    token_count: int = 0
    dropped_duplicates: int = 0
    dropped_for_budget: int = 0

    @property
    def texts(self) -> list[str]:
        return [p.render() for p in self.passages]

    def by_marker(self, marker: int) -> CitedPassage | None:
        return next((p for p in self.passages if p.marker == marker), None)


def deduplicate(
    candidates: Sequence[ScoredChunk], *, near_duplicate_threshold: float = 0.8
) -> tuple[list[ScoredChunk], int]:
    """Drop exact duplicates, near-duplicates (word-shingle Jaccard) and heavily overlapping
    spans of the same document (common with overlapping chunkers). Keeps the higher-ranked copy."""
    kept: list[ScoredChunk] = []
    kept_shingles: list[set[tuple[str, ...]]] = []
    seen_text: set[str] = set()
    dropped = 0
    for cand in candidates:
        normalized = " ".join(cand.chunk.text.lower().split())
        sh = shingles(normalized)
        duplicate = normalized in seen_text or any(
            _span_overlap(cand.chunk, k.chunk) > 0.5 or jaccard(sh, ks) >= near_duplicate_threshold
            for k, ks in zip(kept, kept_shingles, strict=True)
        )
        if duplicate:
            dropped += 1
            continue
        kept.append(cand)
        kept_shingles.append(sh)
        seen_text.add(normalized)
    return kept, dropped


def _span_overlap(a: Chunk, b: Chunk) -> float:
    if a.doc_id != b.doc_id:
        return 0.0
    inter = min(a.end, b.end) - max(a.start, b.start)
    if inter <= 0:
        return 0.0
    return inter / min(a.end - a.start, b.end - b.start)


def mmr(
    candidates: Sequence[ScoredChunk],
    vectors: Matrix,
    *,
    lambda_: float = 0.7,
    top_n: int | None = None,
) -> list[ScoredChunk]:
    """Maximal Marginal Relevance (Carbonell & Goldstein, 1998).

    Greedily picks ``argmax  lambda * rel(d) - (1 - lambda) * max_{s in selected} sim(d, s)``.
    Relevance is the candidate's incoming score min-max normalized to [0, 1], so MMR respects
    whatever ranked the candidates (fusion or a reranker); similarity is cosine between chunk
    embeddings. ``lambda_ = 1`` reproduces the input order.
    """
    n = len(candidates)
    if n == 0:
        return []
    top_n = n if top_n is None else min(top_n, n)
    scores = np.array([c.score for c in candidates], dtype=np.float64)
    spread = scores.max() - scores.min()
    relevance = (scores - scores.min()) / spread if spread > 0 else np.ones(n)
    unit = vectors / np.clip(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12, None)
    sim = unit @ unit.T

    selected: list[int] = []
    remaining = list(range(n))
    while remaining and len(selected) < top_n:
        if selected:
            redundancy = sim[np.ix_(remaining, selected)].max(axis=1)
        else:
            redundancy = np.zeros(len(remaining))
        objective = lambda_ * relevance[remaining] - (1 - lambda_) * redundancy
        best = remaining[int(np.argmax(objective))]
        selected.append(best)
        remaining.remove(best)
    return [candidates[i] for i in selected]


def pack_to_budget(
    candidates: Sequence[ScoredChunk], token_budget: int, *, max_passages: int | None = None
) -> tuple[list[ScoredChunk], int, int]:
    """Greedily keep candidates in order while they fit in ``token_budget``.

    A passage that does not fit is skipped (a later, shorter one may still fit) rather than
    truncated, so every cited passage is shown to the model in full.
    """
    packed: list[ScoredChunk] = []
    used = 0
    skipped = 0
    for cand in candidates:
        if max_passages is not None and len(packed) >= max_passages:
            break
        cost = count_tokens(cand.chunk.text) + 12  # header + marker overhead
        if used + cost > token_budget:
            skipped += 1
            continue
        packed.append(cand)
        used += cost
    return packed, used, skipped


class ContextAssembler:
    def __init__(
        self,
        *,
        token_budget: int = 3000,
        max_passages: int | None = 8,
        mmr_lambda: float = 0.7,
        near_duplicate_threshold: float = 0.8,
    ) -> None:
        self.token_budget = token_budget
        self.max_passages = max_passages
        self.mmr_lambda = mmr_lambda
        self.near_duplicate_threshold = near_duplicate_threshold

    def assemble(
        self, candidates: Sequence[ScoredChunk], vectors: Matrix | None = None
    ) -> AssembledContext:
        """``vectors`` (aligned with ``candidates``) enables MMR; without them order is kept."""
        unique, dropped_dupes = deduplicate(
            candidates, near_duplicate_threshold=self.near_duplicate_threshold
        )
        if vectors is not None and len(unique) > 1 and self.mmr_lambda < 1.0:
            row = {c.id: i for i, c in enumerate(candidates)}
            ordered = mmr(unique, vectors[[row[c.id] for c in unique]], lambda_=self.mmr_lambda)
        else:
            ordered = unique
        packed, used, skipped = pack_to_budget(
            ordered, self.token_budget, max_passages=self.max_passages
        )
        passages = [CitedPassage(i, c.chunk, c.score) for i, c in enumerate(packed, start=1)]
        return AssembledContext(passages, used, dropped_dupes, skipped)
