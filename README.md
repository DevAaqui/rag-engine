# rag-engine

[![CI](https://github.com/DevAaqui/rag-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/DevAaqui/rag-engine/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](pyproject.toml)

**A from-scratch Retrieval-Augmented Generation engine — library, CLI and HTTP API — with an evaluation harness that tells you which configuration actually retrieves better.**

Most RAG demos wire a vector store to an LLM and stop. This project implements the parts that decide answer quality — chunking strategy, hybrid lexical + dense retrieval, reranking, query rewriting, context assembly — as small, swappable components, and measures them with recall@k / MRR / nDCG and LLM-as-judge metrics. The core installs light (numpy, pydantic, pypdf, httpx); model providers and heavy backends are optional extras, and the whole pipeline runs offline and deterministically for tests and CI.

## Concepts demonstrated

| Concept | What is implemented | Where |
|---|---|---|
| Document loading | PDF (with per-page offsets), Markdown (front matter, heading map), HTML (stdlib parser, headings → markdown), TXT; file metadata | [`loaders/`](src/rag_engine/loaders) |
| Chunking (swappable) | Fixed-size + overlap, recursive structure-aware (headings → paragraphs → sentences → words), sentence packing, **semantic** (embedding-similarity breakpoints at a percentile threshold) | [`chunking/`](src/rag_engine/chunking) |
| Chunk provenance | Chunkers work on character spans, so every chunk knows its section breadcrumb and PDF page | [`chunking/base.py`](src/rag_engine/chunking/base.py) |
| Embeddings | Provider-agnostic interface: OpenAI, Ollama, sentence-transformers, deterministic feature-hashing embedder | [`embeddings/`](src/rag_engine/embeddings) |
| Vector index | Exact numpy cosine index with `.npy` + JSONL persistence; FAISS and Chroma adapters behind the same interface | [`index/`](src/rag_engine/index) |
| Sparse retrieval | Okapi BM25 implemented on an inverted index (no external library) | [`retrieval/bm25.py`](src/rag_engine/retrieval/bm25.py) |
| Hybrid retrieval | BM25 + dense fused with **Reciprocal Rank Fusion** (weighted, configurable `k`) | [`retrieval/fusion.py`](src/rag_engine/retrieval/fusion.py), [`retrieval/retrievers.py`](src/rag_engine/retrieval/retrievers.py) |
| Reranking | No-op baseline, pointwise **LLM reranker** (batched, robust parsing), **cross-encoder** reranker | [`rerank/`](src/rag_engine/rerank) |
| Query transformation | Multi-query expansion, **HyDE** (dense side embeds a hypothetical answer, BM25 keeps the question), query decomposition | [`query/transforms.py`](src/rag_engine/query/transforms.py) |
| Context assembly | Exact / near-duplicate / overlapping-span dedup, **MMR** diversity, token-budget packing, numbered citation markers | [`context/assembly.py`](src/rag_engine/context/assembly.py) |
| LLM layer | Provider-agnostic, per-task model routing (cheap model for rewriting, reranking, judging). Anthropic (default `claude-sonnet-5-5`, `claude-haiku-5-5` for cheap steps), OpenAI, Ollama, `FakeProvider` | [`llm/`](src/rag_engine/llm) |
| Prompts | Every prompt and its forgiving output parser in one reviewable module | [`prompts.py`](src/rag_engine/prompts.py) |
| Retrieval evaluation | recall@k, MRR@k, nDCG@k over *evidence spans*, so labels are independent of chunking | [`eval/metrics.py`](src/rag_engine/eval/metrics.py) |
| Generation evaluation | LLM-as-judge **faithfulness** (claim extraction + support check) and **answer relevance** (1–5 rubric) | [`eval/judge.py`](src/rag_engine/eval/judge.py) |
| Eval harness | Config-grid runner + comparison table; bundled synthetic QA dataset (10 docs, 34 questions) | [`eval/runner.py`](src/rag_engine/eval/runner.py), [`eval/data/`](src/rag_engine/eval/data) |
| Chunker comparison | Chunk-size stats, "evidence intact" rate, and retrieval quality per chunker | [`scripts/compare_chunkers.py`](scripts/compare_chunkers.py) |
| Service | FastAPI `/ingest`, `/ingest/files`, `/query`, `/eval`, `/health` | [`api.py`](src/rag_engine/api.py) |
| CLI | Typer `rag ingest`, `rag query`, `rag eval`, `rag serve` | [`cli.py`](src/rag_engine/cli.py) |

## Pipeline

```mermaid
flowchart LR
    subgraph Ingest
        A[PDF / MD / HTML / TXT] --> B[Loaders<br/>text + metadata]
        B --> C[Chunker<br/>fixed · recursive · sentence · semantic]
        C --> D[Embedder]
        D --> E[(Vector index<br/>numpy · FAISS · Chroma)]
        C --> F[(BM25 inverted index)]
    end
    subgraph Query
        Q[Question] --> T[Query transform<br/>multi-query · HyDE · decompose]
        T --> R1[Dense search]
        T --> R2[BM25 search]
        E -.-> R1
        F -.-> R2
        R1 --> RRF[Reciprocal Rank Fusion]
        R2 --> RRF
        RRF --> RR[Reranker<br/>LLM · cross-encoder · none]
        RR --> CA[Context assembly<br/>dedup → MMR → token budget → citations]
        CA --> G[LLM generation<br/>answer with cited passages]
    end
    G --> EV[Eval: recall@k · MRR · nDCG<br/>faithfulness · answer relevance]
```

For component interfaces, sequence diagrams, on-disk layout, design decisions and the production-scaling path, see **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11+.

```bash
git clone https://github.com/DevAaqui/rag-engine.git && cd rag-engine
uv sync --group dev                      # core + test tooling, no API keys needed
uv run pytest                            # fully offline

# Index the bundled sample corpus and ask a question (offline: hashing embedder + FakeProvider)
uv run rag ingest src/rag_engine/eval/data/corpus
uv run rag query "How long are backups kept by default?"

# Compare chunking x retrieval configurations on the bundled QA set
uv run rag eval
```

For real generation, install the Anthropic extra and set a key:

```bash
uv sync --extra anthropic
export ANTHROPIC_API_KEY=...             # or put it in .env (see .env.example)
uv run rag query "How long are backups kept by default?" --provider anthropic
```

Optional extras: `anthropic`, `openai`, `api` (FastAPI + uvicorn), `sentence-transformers` (local embeddings + cross-encoder), `faiss`, `chroma`, or `all`.

## Usage

### Library

```python
from rag_engine import PipelineConfig, RAGPipeline

config = PipelineConfig(
    chunker="recursive",
    retrieval="hybrid",  # dense | bm25 | hybrid
    query_transform="hyde",  # none | multi-query | hyde | decompose
    reranker="llm",  # none | llm | cross-encoder
    llm_provider="anthropic",  # anthropic | openai | ollama | fake
)
rag = RAGPipeline(config)
rag.ingest_paths(["docs/"])

result = rag.query("What replaced primary-backup replication?")
print(result.answer)  # answer text with [n] citation markers
for c in result.citations:  # only passages the answer actually cites
    print(c["marker"], c["location"], c["source"])

rag.save(".rag_index")  # later: RAGPipeline.load(".rag_index", reranker="none")
```

Every component can also be injected directly (`RAGPipeline(config, embedder=..., llm=..., index=..., reranker=...)`), and each stage is usable on its own — e.g. `BM25Index`, `reciprocal_rank_fusion`, `mmr`, `SemanticChunker`.

### CLI

```bash
rag ingest docs/ --chunker semantic --chunk-size 600         # re-ingesting a file replaces its chunks
rag query "How do I rotate the master key?" --retrieval hybrid --reranker llm --query-transform multi-query
rag query "..." --json                                       # full result: answer, citations, passages, timings
rag eval --chunkers recursive,sentence --retrievals bm25,hybrid --rerankers none,cross-encoder -k 3
rag eval --generation --provider anthropic                   # adds faithfulness + answer relevance
rag serve --port 8000                                        # needs the `api` extra
```

Ingestion settings (chunker, embedder, index) are locked once an index exists — the CLI refuses to mix incompatible vectors. Query-time settings can be changed per call.

### HTTP API

```bash
uv sync --extra api && uv run rag serve
```

```bash
curl -s localhost:8000/ingest -H 'content-type: application/json' \
  -d '{"documents": [{"source": "notes.md", "text": "Sourdough starters are fed daily."}]}'

curl -s localhost:8000/ingest/files -F files=@manual.pdf -F files=@faq.md

curl -s localhost:8000/query -H 'content-type: application/json' \
  -d '{"question": "How often is a starter fed?", "top_k": 4}'

curl -s localhost:8000/eval -H 'content-type: application/json' \
  -d '{"chunkers": ["recursive", "semantic"], "retrievals": ["bm25", "hybrid"], "k": 5}'
```

Interactive docs are served at `/docs`. LLM failures map to `502` (or `503` when retryable); querying an empty index returns `409`.

## Configuration

All fields of [`PipelineConfig`](src/rag_engine/config.py) can be set via `RAG_<FIELD>` environment variables or a `.env` file (see [`.env.example`](.env.example)); CLI flags override them.

| Setting | Default | Notes |
|---|---|---|
| `chunker` | `recursive` | `fixed`, `recursive`, `sentence`, `semantic` |
| `chunk_size` / `chunk_overlap` | `800` / `100` | characters |
| `embedder` / `embedding_model` | `hashing` / — | `openai` (text-embedding-3-small), `ollama` (nomic-embed-text), `sentence-transformers` (all-MiniLM-L6-v2) |
| `index` | `numpy` | `faiss`, `chroma` |
| `retrieval` | `hybrid` | `dense`, `bm25`, `hybrid` (RRF, `rrf_k=60`, `candidate_k=30` per retriever) |
| `query_transform` | `none` | `multi-query`, `hyde`, `decompose` |
| `reranker` | `none` | `llm`, `cross-encoder` (cross-encoder/ms-marco-MiniLM-L-6-v2) |
| `top_k` | `6` | passages kept after reranking |
| `token_budget` / `mmr_lambda` | `3000` / `0.7` | context packing; `mmr_lambda=1` disables diversity |
| `llm_provider` | `fake` | set to `anthropic` (or `openai` / `ollama`) for real answers |
| `llm_model` / `llm_cheap_model` | provider defaults | Anthropic: `claude-sonnet-5-5` / `claude-haiku-5-5` |

Notes on the Anthropic adapter ([`llm/anthropic.py`](src/rag_engine/llm/anthropic.py)): it uses the official SDK, routes auxiliary steps to the cheap model at `low` effort and generation at `medium` effort, enables server-side refusal fallback on models that support it, surfaces refusals as `LLMRefusalError`, and maps rate-limit / 5xx / connection errors to a retryable `LLMError`.

## Evaluation

### Dataset

[`eval/data/`](src/rag_engine/eval/data) contains documentation for **BrindleDB, a fictional key-value store** written for this project (Markdown, HTML and plain-text files), plus 34 questions in `qa.jsonl`: 25 factoid, 4 paraphrased (vocabulary differs from the docs), and 5 multi-hop (two evidence spans, often in different documents).

Each question is labelled with verbatim **evidence spans** rather than chunk IDs. A retrieved chunk is relevant if it contains a span, which makes one set of labels valid for every chunking strategy:

- **recall@k** — fraction of a question's evidence spans found in the top-k chunks
- **MRR@k** — reciprocal rank of the first chunk containing any evidence
- **nDCG@k** — each span counts once, at the first rank it appears, so redundant chunks earn nothing

### Results (offline, hashing embedder)

Real output of `uv run rag eval` (chunk size 500, overlap 50, k=5) with the deterministic hashing embedder:

| config | chunks | recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| fixed / dense | 33 | 0.956 | 0.897 | 0.901 |
| fixed / bm25 | 33 | 1.000 | 0.962 | 0.969 |
| fixed / hybrid | 33 | 0.971 | 0.941 | 0.944 |
| recursive / dense | 39 | 0.985 | 0.900 | 0.916 |
| recursive / bm25 | 39 | 1.000 | 0.985 | 0.987 |
| recursive / hybrid | 39 | 1.000 | 0.966 | 0.967 |
| sentence / dense | 38 | 0.985 | 0.897 | 0.906 |
| sentence / bm25 | 38 | 1.000 | 0.944 | 0.955 |
| sentence / hybrid | 38 | 1.000 | 0.931 | 0.943 |
| semantic / dense | 36 | 0.941 | 0.897 | 0.904 |
| semantic / bm25 | 36 | 0.941 | 0.892 | 0.902 |
| semantic / hybrid | 36 | 0.941 | 0.912 | 0.917 |

Adding a cross-encoder reranker (`rag eval --chunkers recursive --retrievals hybrid --rerankers none,cross-encoder`, hashing embedder + `cross-encoder/ms-marco-MiniLM-L-6-v2`):

| config | chunks | recall@5 | MRR@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| recursive / hybrid | 39 | 1.000 | 0.966 | 0.967 |
| recursive / hybrid / rerank:cross-encoder | 39 | 1.000 | 1.000 | 0.998 |

Chunker comparison at a tighter setting (`uv run python scripts/compare_chunkers.py --chunk-size 300 --overlap 30 -k 3`, hybrid retrieval). "Evidence intact" is the share of evidence spans that end up wholly inside a single chunk:

| chunker | chunks | mean chars | evidence intact | recall@3 | MRR@3 |
|---|---:|---:|---:|---:|---:|
| fixed | 52 | 270 | 92.3% | 0.794 | 0.779 |
| recursive | 55 | 257 | 100.0% | 0.971 | 0.941 |
| sentence | 69 | 246 | 100.0% | 0.985 | 0.931 |
| semantic | 43 | 299 | 100.0% | 0.941 | 0.912 |

**How to read these numbers.** The corpus is small (~13k characters) and most questions reuse the documents' wording, so absolute scores are high and BM25 is hard to beat; the hashing embedder is lexical by construction, so "dense" here is not a semantic model. What the harness does show reliably: structure-blind fixed windows split evidence and lose recall at small chunk sizes, and a cross-encoder fixes ranking order. Run `rag eval --embedder sentence-transformers` (or `openai`) to compare with real embeddings, and point `--dataset` at your own `corpus/` + `qa.jsonl` for numbers that matter for your data.

### Generation metrics

`rag eval --generation` generates an answer for every question and scores it with LLM-as-judge prompts ([`prompts.py`](src/rag_engine/prompts.py)):

- **Faithfulness** — the judge splits the answer into atomic claims and marks each as supported or not by the retrieved context; the score is the supported fraction. Abstentions ("I don't know...") make no claims and are excluded rather than counted as perfect.
- **Answer relevance** — a 1–5 rubric normalized to [0, 1].

With `--provider anthropic` the cheap model (`claude-haiku-5-5`) acts as judge. With the default `FakeProvider` the same code path runs on transparent lexical heuristics, which is what the tests use for deterministic results. Those scores only smoke-test the pipeline, so no generation numbers are reported here.

## Project layout

```
src/rag_engine/
  loaders/      chunking/     embeddings/    index/        retrieval/
  rerank/       query/        context/       llm/          eval/ (+ data/)
  config.py     pipeline.py   prompts.py     api.py        cli.py
scripts/compare_chunkers.py
tests/          # 100+ offline tests: unit tests per component + end-to-end CLI/API
```

## Development

```bash
uv sync --group dev --all-extras   # or pick extras; sentence-transformers pulls in torch
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run mypy src                    # strict mode
```

CI runs lint, strict mypy, and the test suite on Python 3.11–3.13 with no API keys. Tests for optional backends (FAISS, Chroma) run when the extra is installed and are skipped otherwise.

## Limitations

- The numpy index is exact brute-force search — fine up to a few hundred thousand chunks; use the FAISS adapter (or an IVF/HNSW factory string) beyond that.
- BM25 is rebuilt in memory from the stored chunks when an index is loaded.
- Token counts for budgeting are a heuristic estimate (within roughly 10–20% of BPE tokenizers on English prose), not a model tokenizer.
- The bundled dataset is small and synthetic; treat it as a regression harness, not a benchmark.

## License

[MIT](LICENSE) © 2026 Aaquib
