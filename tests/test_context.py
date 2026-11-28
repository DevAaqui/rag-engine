import numpy as np

from rag_engine.context import ContextAssembler, deduplicate, mmr, pack_to_budget
from rag_engine.types import Chunk, ScoredChunk


def _sc(cid: str, text: str, score: float, doc: str = "d", start: int = 0) -> ScoredChunk:
    return ScoredChunk(
        Chunk(cid, doc, text, start, start + len(text), {"title": "T", "section": "T > S"}), score
    )


def test_deduplicate_exact_near_and_overlapping_spans() -> None:
    cands = [
        _sc("a", "the quick brown fox jumps over the lazy dog", 3, doc="d1", start=0),
        _sc("b", "The quick  brown fox jumps over the lazy dog", 2, doc="d2"),  # exact (normalized)
        _sc("c", "the quick brown fox jumps over the lazy cat", 1.5, doc="d3"),  # near duplicate
        _sc(
            "d", "fox jumps over the lazy dog and runs away", 1, doc="d1", start=16
        ),  # overlapping span
        _sc("e", "an unrelated sentence about tea", 0.5, doc="d4"),
    ]
    kept, dropped = deduplicate(cands, near_duplicate_threshold=0.6)
    assert [c.id for c in kept] == ["a", "e"]
    assert dropped == 3


def test_mmr_trades_relevance_for_diversity() -> None:
    cands = [_sc("a", "a", 1.0), _sc("b", "b", 0.95), _sc("c", "c", 0.5)]
    vectors = np.array([[1, 0], [1, 0.01], [0, 1]], dtype=np.float32)
    assert [c.id for c in mmr(cands, vectors, lambda_=1.0)] == ["a", "b", "c"]
    assert [c.id for c in mmr(cands, vectors, lambda_=0.5)] == ["a", "c", "b"]


def test_pack_to_budget_skips_passages_that_do_not_fit() -> None:
    cands = [_sc("big", "word " * 200, 1), _sc("small", "tiny passage", 0.5)]
    packed, used, skipped = pack_to_budget(cands, token_budget=50)
    assert [c.id for c in packed] == ["small"]
    assert skipped == 1 and 0 < used <= 50


def test_assembler_numbers_passages_and_renders_headers() -> None:
    cands = [_sc("a", "alpha text", 2, doc="d1"), _sc("b", "beta text", 1, doc="d2")]
    ctx = ContextAssembler(token_budget=500).assemble(cands, np.eye(2, dtype=np.float32))
    assert [p.marker for p in ctx.passages] == [1, 2]
    assert ctx.texts[0] == "(T > S)\nalpha text"
    assert ctx.by_marker(2) is not None and ctx.by_marker(2).chunk.id == "b"
    assert ctx.passages[0].to_dict()["location"] == "T > S"
