"""Typer CLI: ``rag ingest``, ``rag query``, ``rag eval`` and ``rag serve``."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from rag_engine.config import load_config
from rag_engine.eval import (
    build_grid,
    evaluate_grid,
    load_bundled_dataset,
    load_dataset,
    results_table,
)
from rag_engine.eval.runner import EvalConfig, results_markdown
from rag_engine.llm import LLMError
from rag_engine.service import DEFAULT_INDEX_DIR, open_pipeline

app = typer.Typer(
    help="Advanced RAG: ingest documents, ask questions, and evaluate configurations.",
    no_args_is_help=True,
)
console = Console()

IndexDir = Annotated[
    Path,
    typer.Option("--index-dir", "-i", envvar="RAG_INDEX_DIR", help="Where the index is stored."),
]


def _csv(value: str) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()]


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )


@app.command()
def ingest(
    paths: Annotated[
        list[Path],
        typer.Argument(help="Files or directories (PDF, Markdown, HTML, TXT).", exists=True),
    ],
    index_dir: IndexDir = Path(DEFAULT_INDEX_DIR),
    chunker: Annotated[
        str | None, typer.Option(help="fixed | recursive | sentence | semantic")
    ] = None,
    chunk_size: Annotated[int | None, typer.Option(help="Target chunk size in characters.")] = None,
    chunk_overlap: Annotated[int | None, typer.Option(help="Chunk overlap in characters.")] = None,
    embedder: Annotated[
        str | None, typer.Option(help="hashing | openai | ollama | sentence-transformers")
    ] = None,
    embedding_model: Annotated[
        str | None, typer.Option(help="Provider-specific embedding model.")
    ] = None,
    index: Annotated[str | None, typer.Option(help="numpy | faiss | chroma")] = None,
) -> None:
    """Load, chunk, embed and index documents (re-ingesting a file replaces its chunks)."""
    settings = {
        "chunker": chunker, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
        "embedder": embedder, "embedding_model": embedding_model, "index": index,
    }  # fmt: skip
    try:
        pipeline = open_pipeline(index_dir, create=True, **settings)
        stats = pipeline.ingest_paths(paths)
    except (ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    pipeline.save(index_dir)
    cfg = pipeline.config
    console.print(
        f"Indexed [bold]{stats.documents}[/] documents into [bold]{stats.chunks}[/] chunks "
        f"({cfg.chunker} chunker, {cfg.embedder} embeddings) in {stats.seconds:.2f}s "
        f"-> {index_dir} "
        f"[dim](total chunks: {len(pipeline.index)})[/]"
    )


@app.command()
def query(
    question: Annotated[str, typer.Argument(help="The question to answer.")],
    index_dir: IndexDir = Path(DEFAULT_INDEX_DIR),
    retrieval: Annotated[str | None, typer.Option(help="dense | bm25 | hybrid")] = None,
    reranker: Annotated[str | None, typer.Option(help="none | llm | cross-encoder")] = None,
    query_transform: Annotated[
        str | None, typer.Option(help="none | multi-query | hyde | decompose")
    ] = None,
    top_k: Annotated[int | None, typer.Option(help="Passages kept after reranking.")] = None,
    provider: Annotated[str | None, typer.Option(help="anthropic | openai | ollama | fake")] = None,
    model: Annotated[str | None, typer.Option(help="Generation model override.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Print the full result as JSON.")] = False,
) -> None:
    """Answer a question from the index, with citations."""
    try:
        pipeline = open_pipeline(
            index_dir, retrieval=retrieval, reranker=reranker, query_transform=query_transform,
            top_k=top_k, llm_provider=provider, llm_model=model,
        )  # fmt: skip
        result = pipeline.query(question)
    except FileNotFoundError as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1) from exc
    except LLMError as exc:
        console.print(f"[red]LLM error:[/] {exc}")
        raise typer.Exit(2) from exc

    if as_json:
        typer.echo(json.dumps(result.to_dict(), indent=2))
        return
    console.print(
        Panel(Markdown(result.answer), title=f"Answer ({result.model})", title_align="left")
    )
    for c in result.citations:
        console.print(f"  [bold]\\[{c['marker']}][/] {c['location']} [dim]{c['source']}[/]")
    if len(result.queries) > 1:
        console.print("[dim]Retrieval queries: " + " | ".join(result.queries) + "[/]")
    timing = ", ".join(f"{k} {v:.0f}ms" for k, v in result.timings_ms.items())
    console.print(f"[dim]{timing}[/]")
    if pipeline.config.llm_provider == "fake":
        console.print(
            "[yellow]Note:[/] using the offline FakeProvider (extractive answers). "
            "Set RAG_LLM_PROVIDER=anthropic (or --provider) for real generation."
        )


@app.command("eval")
def evaluate(
    chunkers: Annotated[
        str, typer.Option(help="Comma-separated chunkers to compare.")
    ] = "fixed,recursive,sentence,semantic",
    retrievals: Annotated[
        str, typer.Option(help="Comma-separated retrieval modes.")
    ] = "dense,bm25,hybrid",
    rerankers: Annotated[str, typer.Option(help="Comma-separated rerankers.")] = "none",
    query_transforms: Annotated[
        str, typer.Option(help="Comma-separated query transforms.")
    ] = "none",
    k: Annotated[int, typer.Option("-k", help="Cutoff for recall/MRR/nDCG.")] = 5,
    chunk_size: Annotated[int, typer.Option(help="Chunk size in characters.")] = 500,
    chunk_overlap: Annotated[int, typer.Option(help="Chunk overlap in characters.")] = 50,
    embedder: Annotated[
        str | None, typer.Option(help="Embedding provider (default: hashing).")
    ] = None,
    embedding_model: Annotated[str | None, typer.Option(help="Embedding model.")] = None,
    generation: Annotated[
        bool,
        typer.Option(
            "--generation/--no-generation",
            help="Also generate answers and score them with LLM-as-judge.",
        ),
    ] = False,
    provider: Annotated[
        str | None, typer.Option(help="LLM provider for generation, LLM reranking and judging.")
    ] = None,
    dataset: Annotated[
        Path | None, typer.Option(help="Dataset dir with corpus/ and qa.jsonl (default: bundled).")
    ] = None,
    json_out: Annotated[
        Path | None, typer.Option(help="Write per-config summaries to this JSON file.")
    ] = None,
    markdown: Annotated[bool, typer.Option(help="Also print a markdown table.")] = False,
) -> None:
    """Compare chunking / retrieval / reranking configurations on a QA dataset."""
    ds = load_dataset(dataset) if dataset else load_bundled_dataset()
    base = load_config(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, embedder=embedder,
        embedding_model=embedding_model, llm_provider=provider,
    )  # fmt: skip
    configs = build_grid(_csv(chunkers), _csv(retrievals), _csv(rerankers), _csv(query_transforms))
    console.print(
        f"Dataset [bold]{ds.name}[/]: {len(ds.documents)} documents, {len(ds)} questions. "
        f"Embedder: [bold]{base.embedder}[/]. LLM: [bold]{base.llm_provider}[/]. "
        f"{len(configs)} configs."
    )

    def progress(config: EvalConfig) -> None:
        console.print(f"[dim]  evaluating {config.name}...[/]")

    try:
        results = evaluate_grid(
            ds, configs, k=k, base=base, with_generation=generation, progress=progress
        )
    except (ValueError, ImportError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    except LLMError as exc:
        console.print(f"[red]LLM error:[/] {exc}")
        raise typer.Exit(2) from exc

    console.print(results_table(results, title=f"Retrieval quality on {ds.name} (k={k})"))
    if markdown:
        typer.echo(results_markdown(results))
    if generation and base.llm_provider == "fake":
        console.print(
            "[yellow]Note:[/] generation metrics come from the heuristic FakeProvider "
            "and only smoke-test the pipeline."
        )
    if json_out:
        json_out.write_text(json.dumps([r.summary() for r in results], indent=2))
        console.print(f"Wrote {json_out}")


@app.command()
def serve(
    host: Annotated[str, typer.Option(help="Bind address.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port.")] = 8000,
    index_dir: IndexDir = Path(DEFAULT_INDEX_DIR),
) -> None:
    """Run the FastAPI server (requires the 'api' extra)."""
    try:
        import uvicorn
    except ImportError as exc:
        raise typer.BadParameter("Install the 'api' extra: pip install 'rag-engine[api]'") from exc
    from rag_engine.api import create_app

    uvicorn.run(create_app(index_dir), host=host, port=port)


if __name__ == "__main__":  # pragma: no cover
    app()
