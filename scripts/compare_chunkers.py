"""Compare chunking strategies on the bundled dataset.

For each chunker this reports chunk-size statistics, how many evidence spans survive intact
inside a single chunk (a split span can never be retrieved whole), and hybrid-retrieval
recall/MRR. Everything runs offline with the deterministic hashing embedder.

    uv run python scripts/compare_chunkers.py --chunk-size 500 --overlap 50 -k 5
"""

from __future__ import annotations

import argparse
import statistics

from rich.console import Console
from rich.table import Table

from rag_engine.chunking import CHUNKERS, get_chunker
from rag_engine.config import PipelineConfig
from rag_engine.embeddings import HashingEmbedder
from rag_engine.eval import EvalConfig, evaluate_config, load_bundled_dataset
from rag_engine.eval.dataset import normalize


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    dataset = load_bundled_dataset()
    embedder = HashingEmbedder()
    evidence = [normalize(e) for ex in dataset.examples for e in ex.evidence]
    base = PipelineConfig(chunk_size=args.chunk_size, chunk_overlap=args.overlap)

    table = Table(
        title=f"Chunkers on {dataset.name} (size={args.chunk_size}, overlap={args.overlap})"
    )
    for column in (
        "chunker",
        "chunks",
        "mean chars",
        "min",
        "max",
        "evidence intact",
        f"recall@{args.k}",
        f"MRR@{args.k}",
    ):
        table.add_column(column, justify="left" if column == "chunker" else "right")

    for name in CHUNKERS:
        chunker = get_chunker(
            name, chunk_size=args.chunk_size, overlap=args.overlap, embedder=embedder
        )
        chunks = chunker.chunk_many(dataset.documents)
        sizes = [len(c.text) for c in chunks]
        texts = [normalize(c.text) for c in chunks]
        intact = sum(any(e in t for t in texts) for e in evidence) / len(evidence)
        result = evaluate_config(
            dataset, EvalConfig(name, "hybrid"), k=args.k, base=base, embedder=embedder
        )
        table.add_row(
            name,
            str(len(chunks)),
            f"{statistics.fmean(sizes):.0f}",
            str(min(sizes)),
            str(max(sizes)),
            f"{intact:.1%}",
            f"{result.recall:.3f}",
            f"{result.mrr:.3f}",
        )
    Console().print(table)


if __name__ == "__main__":
    main()
