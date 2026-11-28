# Architecture

This document describes how `rag-engine` is put together. It is based on the code in [`src/rag_engine/`](../src/rag_engine), and every class and function named here exists there. For usage and eval results, see the [README](../README.md).

- [1. Overview](#1-overview)
- [2. Components](#2-components)
- [3. Runtime flows](#3-runtime-flows)
- [4. Extension points](#4-extension-points)
- [5. Storage layout and configuration](#5-storage-layout-and-configuration)
- [6. Design decisions](#6-design-decisions)
- [7. Path to production scale](#7-path-to-production-scale)
- [8. Known limitations](#8-known-limitations)

---

## 1. Overview

`rag-engine` is one Python package with three entry points:

- **Library**: [`RAGPipeline`](../src/rag_engine/pipeline.py) and every stage behind it, usable on its own.
- **CLI**: [`cli.py`](../src/rag_engine/cli.py) (Typer). It provides `rag ingest`, `rag query`, `rag eval` and `rag serve`.
- **HTTP service**: [`api.py`](../src/rag_engine/api.py) (FastAPI). It provides `/ingest`, `/ingest/files`, `/query`, `/eval` and `/health`.

The CLI and the API both open pipelines through [`service.py`](../src/rag_engine/service.py). That module loads a saved index directory, or creates a new pipeline from `RAG_*` configuration. External systems sit behind narrow interfaces:

- embedding providers
- LLM providers
- optional vector-store backends

Every one of these has an offline implementation (the hashing embedder, `FakeProvider` and the numpy index). As a result, the test suite and the eval harness run with no network access and no API keys.

```mermaid
flowchart LR
    user["User / script"]
    client["HTTP client"]

    subgraph pkg["rag_engine package"]
        cli["CLI (cli.py)"]
        api["FastAPI app (api.py)"]
        svc["service.open_pipeline"]
        pipe["RAGPipeline (pipeline.py)"]
        evalh["Eval harness (eval/)"]
    end

    disk[("Index directory (pipeline.json + index/)")]
    chroma[("Chroma persistent store (optional)")]
    emb["Embedding providers: hashing / OpenAI / Ollama / sentence-transformers"]
    llm["LLM providers: Anthropic / OpenAI / Ollama / Fake"]

    user --> cli
    user --> pipe
    client --> api
    cli --> svc
    api --> svc
    svc --> pipe
    cli --> evalh
    api --> evalh
    evalh --> pipe
    pipe --> disk
    pipe --> chroma
    pipe --> emb
    pipe --> llm
```

---

## 2. Components

### 2.1 Responsibilities and interfaces

| Package / module | Responsibility | Key interface (exact signature) | Implementations |
|---|---|---|---|
| [`types.py`](../src/rag_engine/types.py) | Shared data types | `Document(text, metadata, id)`, `Chunk(id, doc_id, text, start, end, metadata)`, `ScoredChunk(chunk, score, retriever)` | Dataclasses. IDs come from `stable_id()` (SHA-1). |
| [`text.py`](../src/rag_engine/text.py) | Tokenization, sentence spans, approximate token counts, shingles | `terms()`, `sentence_spans()`, `count_tokens()` | Rule-based, no dependencies |
| [`loaders/`](../src/rag_engine/loaders) | Bytes → `Document` with metadata | `Loader` protocol: `extensions: tuple[str, ...]`, `load_bytes(data: bytes, source: str) -> Document` | `MarkdownLoader`, `HTMLLoader`, `PDFLoader`, `TextLoader`, dispatched by file extension in `loaders/__init__.py` |
| [`chunking/`](../src/rag_engine/chunking) | Document → `Chunk`s with provenance | `Chunker` ABC: `split_spans(text: str) -> list[tuple[int, int]]`. The base class's `chunk()` builds `Chunk`s and adds `section` and `page` metadata. | `FixedSizeChunker`, `RecursiveChunker`, `SentenceChunker`, `SemanticChunker` |
| [`embeddings/`](../src/rag_engine/embeddings) | Text → L2-normalized float32 vectors | `Embedder` ABC: `dim` (property), `embed_documents(texts) -> Matrix`, optional `embed_query(text) -> Vector` | `HashingEmbedder`, `OpenAIEmbedder`, `OllamaEmbedder`, `SentenceTransformerEmbedder` |
| [`index/`](../src/rag_engine/index) | Vector storage + cosine top-k | `VectorIndex` ABC: `add`, `search`, `get_vectors`, `remove_documents`, `chunks`, `__len__`, optional `save` | `NumpyIndex`, `FaissIndex`, `ChromaIndex` |
| [`retrieval/`](../src/rag_engine/retrieval) | Sparse, dense and hybrid first-stage retrieval | `Retriever` ABC: `retrieve(query: RetrievalQuery, k: int) -> list[ScoredChunk]`, plus `reciprocal_rank_fusion(rankings, k=60, weights=None)` | `BM25Index`/`BM25Retriever`, `DenseRetriever`, `HybridRetriever` |
| [`query/`](../src/rag_engine/query) | Question → one or more `RetrievalQuery`s | `QueryTransformer` ABC: `transform(question: str) -> list[RetrievalQuery]` | `IdentityTransform`, `MultiQueryTransform`, `HyDETransform`, `DecompositionTransform` |
| [`rerank/`](../src/rag_engine/rerank) | Second-stage re-scoring | `Reranker` ABC: `rerank(query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]` | `NoOpReranker`, `LLMReranker`, `CrossEncoderReranker` |
| [`context/`](../src/rag_engine/context) | Ranked chunks → prompt context | `ContextAssembler.assemble(candidates, vectors=None) -> AssembledContext`, with the helpers `deduplicate`, `mmr` and `pack_to_budget` | — |
| [`llm/`](../src/rag_engine/llm) | Provider-agnostic completions with per-task routing | `LLMProvider` ABC: `complete(request: LLMRequest) -> LLMResponse`, `model_for(task)`. Errors: `LLMError(retryable)`, `LLMRefusalError` | `AnthropicProvider`, `OpenAIProvider`, `OllamaProvider`, `FakeProvider` |
| [`prompts.py`](../src/rag_engine/prompts.py) | Every prompt and its output parser | `answer_request`, `multi_query_request`, `hyde_request`, `decompose_request`, `rerank_request`, `faithfulness_request`, `relevance_request`, `parse_json_object`, `cited_markers` | — |
| [`eval/`](../src/rag_engine/eval) | Datasets, metrics, judges, grid runner | `load_dataset(path)`, `recall_at_k` / `mrr_at_k` / `ndcg_at_k`, `judge_faithfulness`, `judge_relevance`, `evaluate_config`, `evaluate_grid`, `results_table` | Bundled dataset in [`eval/data/`](../src/rag_engine/eval/data) |
| [`config.py`](../src/rag_engine/config.py) | Validated settings | `PipelineConfig` (pydantic). `EnvPipelineConfig` reads `RAG_*` variables and `.env`. `load_config(**overrides)` | — |
| [`pipeline.py`](../src/rag_engine/pipeline.py) | Wires the stages together, and handles persistence and re-ingestion | `RAGPipeline.ingest`, `retrieve`, `answer`, `query`, `save`, `load` | — |
| [`service.py`](../src/rag_engine/service.py) | Shared open-or-create logic for the CLI and the API | `open_pipeline(index_dir, *, create=False, **overrides)` | — |

Every pluggable package has a factory function: `get_chunker`, `get_embedder`, `create_index`/`load_index`, `get_reranker`, `get_query_transform` and `get_provider`. Each factory maps a config string to an instance. Heavy providers are imported lazily inside the factory branch, so the core install never imports torch, faiss, chromadb or a vendor SDK.

### 2.2 Module dependencies

Arrows point from a module to the modules it imports, as extracted from the `from rag_engine.…` import statements. `types` and `text` are imported almost everywhere, and so is `llm`, for its error and request types. Those edges are omitted where they add nothing, to keep the diagram readable.

```mermaid
flowchart TD
    cli["cli"] --> service["service"]
    api["api"] --> service
    cli -->|"serve"| api
    cli --> evalpkg["eval"]
    api --> evalpkg
    api --> loaders["loaders"]
    api --> pipeline["pipeline"]
    service --> pipeline
    service --> config["config"]
    cli --> config
    api --> config
    evalpkg --> pipeline
    evalpkg --> config
    evalpkg --> loaders
    evalpkg --> prompts["prompts"]
    pipeline --> config
    pipeline --> loaders
    pipeline --> chunking["chunking"]
    pipeline --> embeddings["embeddings"]
    pipeline --> index["index"]
    pipeline --> retrieval["retrieval"]
    pipeline --> query["query"]
    pipeline --> rerank["rerank"]
    pipeline --> context["context"]
    pipeline --> llm["llm"]
    pipeline --> prompts
    chunking --> embeddings
    chunking --> loaders
    index --> embeddings
    retrieval --> index
    retrieval --> embeddings
    query --> retrieval
    query --> llm
    query --> prompts
    rerank --> llm
    rerank --> prompts
    prompts --> llm
    context --> embeddings
```

Two dependencies may look surprising:

- **chunking → embeddings:** `SemanticChunker` embeds sentences to find breakpoints.
- **chunking → loaders:** `Chunker.chunk` uses `page_for_offset` from the PDF loader to attach page numbers.

---

## 3. Runtime flows

### 3.1 Ingestion

`rag ingest` calls `open_pipeline(..., create=True)`, then `RAGPipeline.ingest_paths()`, then `RAGPipeline.save()`. Ingestion replaces stale data: before adding new chunks, it removes every chunk whose `doc_id` matches an incoming document, or whose `source` matches an incoming document's source. An edited file therefore replaces its old version rather than duplicating it.

```mermaid
sequenceDiagram
    autonumber
    participant CLI as CLI or API
    participant P as RAGPipeline
    participant L as loaders
    participant C as Chunker
    participant E as Embedder
    participant I as VectorIndex
    participant B as BM25Index
    participant D as Disk

    CLI->>P: ingest_paths(paths)
    P->>L: load_paths(paths)
    L-->>P: list of Document (text + metadata)
    P->>I: remove_documents(doc ids + ids sharing a source)
    I-->>P: replaced count
    P->>C: chunk_many(documents)
    C-->>P: list of Chunk (spans, section, page)
    loop batches of 256 chunks
        P->>E: embed_documents(texts)
        E-->>P: normalized float32 matrix
        P->>I: add(chunks, vectors)
    end
    P->>P: drop cached BM25 (self._bm25 = None)
    P-->>CLI: IngestStats
    CLI->>P: save(index_dir)
    P->>I: save(index_dir/index)
    I->>D: index.json + vectors.npy + chunks.jsonl
    P->>D: pipeline.json (config + embedding_dim)
    Note over P,B: BM25 is rebuilt lazily from index.chunks() on the next query
```

### 3.2 Query

`RAGPipeline.query()` is `retrieve()` followed by `answer()`. The API holds its lock during `retrieve()` and releases it before generation, so a slow LLM call never blocks ingestion.

Rankings are fused at two levels. `HybridRetriever` fuses dense and BM25 results with RRF for each query. When a transform produces several queries, `retrieve()` then fuses the per-query rankings with RRF a second time. The reranker always scores candidates against the original question, not the rewritten queries.

```mermaid
sequenceDiagram
    autonumber
    participant U as Caller
    participant P as RAGPipeline
    participant T as QueryTransformer
    participant H as HybridRetriever
    participant F as RRF
    participant R as Reranker
    participant A as ContextAssembler
    participant M as LLMProvider

    U->>P: query(question)
    P->>T: transform(question)
    Note over T,M: multi-query / HyDE / decompose call the cheap model
    T-->>P: list of RetrievalQuery (text, optional dense_text)
    loop each RetrievalQuery
        P->>H: retrieve(q, candidate_k)
        H->>H: dense search on embed_query(dense_text or text)
        H->>H: BM25 search on text
        H->>F: fuse dense + BM25 rankings
        F-->>H: fused ranking
        H-->>P: ranking
    end
    P->>F: fuse across queries (only if more than one)
    F-->>P: candidates (top rerank_candidates)
    P->>R: rerank(original question, candidates, top_k)
    R-->>P: reranked top_k
    P->>A: assemble(reranked, index.get_vectors(ids))
    A->>A: dedup (exact, near-duplicate shingles, overlapping spans)
    A->>A: MMR ordering (mmr_lambda)
    A->>A: pack to token_budget, number passages 1..n
    A-->>P: AssembledContext
    P->>M: complete(answer_request(question, numbered passages))
    M-->>P: answer text with [n] markers
    P-->>U: QueryResult (answer, citations for cited markers only, timings, usage)
```

### 3.3 Eval grid run

`rag eval` and `POST /eval` both call `evaluate_grid()`. Each `EvalConfig` gets its own throwaway pipeline with an in-memory `NumpyIndex`. The run ingests the dataset, retrieves for every question and scores the ranked chunk texts against that question's evidence spans. With `--generation`, it also answers each question and calls the two judges.

```mermaid
sequenceDiagram
    autonumber
    participant CLI as rag eval
    participant G as evaluate_grid
    participant EC as evaluate_config
    participant P as RAGPipeline (numpy, in-memory)
    participant Mt as metrics
    participant J as judges

    CLI->>CLI: load_dataset or load_bundled_dataset
    CLI->>CLI: build_grid(chunkers x retrievals x rerankers x transforms)
    CLI->>G: evaluate_grid(dataset, configs, k, base)
    loop each EvalConfig
        G->>EC: evaluate_config(dataset, config)
        EC->>P: new pipeline from base config + overrides
        EC->>P: ingest(dataset.documents)
        loop each QAExample
            EC->>P: retrieve(question, top_k=k)
            P-->>EC: RetrievalTrace
            EC->>Mt: recall_at_k, mrr_at_k, ndcg_at_k (evidence containment)
            opt with_generation
                EC->>P: answer(question, trace)
                EC->>J: judge_faithfulness(answer, contexts)
                EC->>J: judge_relevance(question, answer)
            end
        end
        EC-->>G: EvalResult
    end
    G-->>CLI: list of EvalResult
    CLI->>CLI: results_table (rich), optional markdown and JSON summary
```

---

## 4. Extension points

There are two ways to add a component:

- **Inject it.** `RAGPipeline.__init__` accepts `embedder`, `llm`, `index`, `chunker`, `reranker` and `query_transform` instances directly. This needs no registration.
- **Register it by name** so config, the CLI and the API can select it. To do this:
  - add a branch to the package's factory,
  - add the name to the package's tuple constant (for example `CHUNKERS`),
  - add the name to the matching `Literal` alias in [`config.py`](../src/rag_engine/config.py) (for example `ChunkerName`).

| To add a… | Subclass / implement | Exact contract | Register in |
|---|---|---|---|
| Chunker | `rag_engine.chunking.base.Chunker` | `name: str`; `split_spans(self, text: str) -> list[tuple[int, int]]` returning ordered `(start, end)` offsets into `text`. The base class trims whitespace and builds `Chunk`s with `section`/`page` metadata. | `get_chunker` in [`chunking/__init__.py`](../src/rag_engine/chunking/__init__.py), `ChunkerName` |
| Embedder | `rag_engine.embeddings.base.Embedder` | `dim` property; `embed_documents(self, texts: Sequence[str]) -> Matrix` (float32, shape `(n, dim)`, L2-normalized, e.g. via `l2_normalize`); override `embed_query` if queries need a prefix | `get_embedder` in [`embeddings/__init__.py`](../src/rag_engine/embeddings/__init__.py), `EmbedderName` |
| Index backend | `rag_engine.index.base.VectorIndex` | `kind: str`; `add(chunks, vectors)` (upsert by chunk id); `search(query, k) -> list[ScoredChunk]` (higher = more similar); `get_vectors(chunk_ids)` (used by MMR); `remove_documents(doc_ids) -> int`; `chunks()` (used to rebuild BM25); `__len__`; `save(path)` must write an `index.json` with `kind` so `load_index` can dispatch | `create_index` + `load_index` in [`index/__init__.py`](../src/rag_engine/index/__init__.py), `IndexName` |
| Retriever | `rag_engine.retrieval.retrievers.Retriever` | `retrieve(self, query: RetrievalQuery, k: int) -> list[ScoredChunk]`; honour `query.for_dense` for vector search | `RAGPipeline.retriever()` in [`pipeline.py`](../src/rag_engine/pipeline.py), `RetrievalMode` |
| Reranker | `rag_engine.rerank.base.Reranker` | `rerank(self, query: str, candidates: Sequence[ScoredChunk], top_k: int) -> list[ScoredChunk]`; return at most `top_k`, best first | `get_reranker` in [`rerank/__init__.py`](../src/rag_engine/rerank/__init__.py), `RerankerName` |
| Query transform | `rag_engine.query.transforms.QueryTransformer` | `transform(self, question: str) -> list[RetrievalQuery]`; include the original question unless there is a reason not to | `get_query_transform` in [`query/__init__.py`](../src/rag_engine/query/__init__.py), `TransformName` |
| LLM provider | `rag_engine.llm.base.LLMProvider` | call `super().__init__(model, cheap_model)`; `complete(self, request: LLMRequest) -> LLMResponse`; use `self.model_for(request.task)` for routing; raise `LLMError(..., retryable=...)` / `LLMRefusalError` instead of SDK exceptions | `get_provider` in [`llm/__init__.py`](../src/rag_engine/llm/__init__.py), `ProviderName` |
| Loader | `rag_engine.loaders.base.Loader` protocol | `extensions: tuple[str, ...]`; `load_bytes(self, data: bytes, source: str) -> Document` (set `metadata["source"]`, `"title"`, and `"headings"` / `"page_offsets"` if available) | `_LOADERS` list in [`loaders/__init__.py`](../src/rag_engine/loaders/__init__.py) |

New provider adapters should follow the pattern in [`llm/anthropic.py`](../src/rag_engine/llm/anthropic.py):

- import the vendor SDK inside `__init__`, and raise an `ImportError` that names the extra to install,
- accept an injected `client` so tests can pass a fake,
- map the SDK's rate-limit, server and connection errors to a retryable `LLMError`.

---

## 5. Storage layout and configuration

### 5.1 On-disk layout

`RAGPipeline.save(dir)` writes `pipeline.json` and asks the index to save itself into `dir/index/`. The layouts below come from `NumpyIndex.save`, `FaissIndex.save`, `ChromaIndex.save` and `RAGPipeline.save`.

```
.rag_index/                      # default; override with --index-dir / RAG_INDEX_DIR
├── pipeline.json                # {"config": <PipelineConfig.model_dump()>, "embedding_dim": int}
└── index/
    ├── index.json               # {"kind": "numpy", "dim": int, "count": int, "version": 1}
    ├── vectors.npy              # float32 matrix, row i ↔ line i of chunks.jsonl
    └── chunks.jsonl             # one Chunk per line (see below)

# FAISS backend:   index/{index.json (kind, dim, factory, count), faiss.index, chunks.jsonl}
# Chroma backend:  index/{index.json (kind, dim, count), chroma/ (Chroma PersistentClient)}
```

Each line of `chunks.jsonl` is `Chunk.to_dict()`:

```json
{"id": "4d4800c220446ffd", "doc_id": "72d9d6bebf73db3d", "text": "# Security\n\n## Transport encryption\n...",
 "start": 0, "end": 637,
 "metadata": {"source": ".../security.md", "title": "Security", "chunk_index": 0,
              "chunker": "recursive", "section": "Security"}}
```

`page` is present for PDF chunks. Chroma stores the same metadata as a JSON string in a `meta_json` field, because Chroma metadata values must be scalars.

The IDs are deterministic:

- `Document.id` is `stable_id(source, text)`.
- `Chunk.id` is `stable_id(doc_id, chunker_name, start, end)`.

Re-ingesting unchanged content therefore produces the same IDs.

When a saved pipeline is reopened, `RAGPipeline.load` locks the ingestion settings to the values in `pipeline.json`. Those settings are `chunker`, `chunk_size`, `chunk_overlap`, `embedder`, `embedding_model` and `index`. Trying to override any of them raises `ValueError`, while query-time settings can be overridden freely.

### 5.2 Configuration

Configuration is resolved in this order:

1. `PipelineConfig` defaults
2. `RAG_<FIELD>` environment variables (via `pydantic-settings`, prefix `RAG_`, case-insensitive)
3. A `.env` file in the working directory
4. Explicit non-`None` overrides passed to `load_config()`, such as CLI flags
5. For a saved index, the stored config, with only query-time fields overridable

| Env var | Field | Default | Allowed values |
|---|---|---|---|
| `RAG_CHUNKER` | `chunker` | `recursive` | `fixed`, `recursive`, `sentence`, `semantic` |
| `RAG_CHUNK_SIZE` | `chunk_size` | `800` | int > 0 (characters) |
| `RAG_CHUNK_OVERLAP` | `chunk_overlap` | `100` | int ≥ 0 |
| `RAG_EMBEDDER` | `embedder` | `hashing` | `hashing`, `openai`, `ollama`, `sentence-transformers` |
| `RAG_EMBEDDING_MODEL` | `embedding_model` | provider default | string |
| `RAG_INDEX` | `index` | `numpy` | `numpy`, `faiss`, `chroma` |
| `RAG_RETRIEVAL` | `retrieval` | `hybrid` | `dense`, `bm25`, `hybrid` |
| `RAG_CANDIDATE_K` | `candidate_k` | `30` | candidates per retriever before fusion |
| `RAG_RRF_K` | `rrf_k` | `60` | RRF damping constant |
| `RAG_QUERY_TRANSFORM` | `query_transform` | `none` | `none`, `multi-query`, `hyde`, `decompose` |
| `RAG_RERANKER` | `reranker` | `none` | `none`, `llm`, `cross-encoder` |
| `RAG_RERANK_CANDIDATES` | `rerank_candidates` | `20` | fused candidates sent to the reranker |
| `RAG_TOP_K` | `top_k` | `6` | passages kept after reranking |
| `RAG_TOKEN_BUDGET` | `token_budget` | `3000` | approximate tokens of context |
| `RAG_MMR_LAMBDA` | `mmr_lambda` | `0.7` | 0–1, `1.0` disables diversity |
| `RAG_LLM_PROVIDER` | `llm_provider` | `fake` | `anthropic`, `openai`, `ollama`, `fake` |
| `RAG_LLM_MODEL` | `llm_model` | provider default | Anthropic default `claude-sonnet-5-5` |
| `RAG_LLM_CHEAP_MODEL` | `llm_cheap_model` | provider default | Anthropic default `claude-haiku-5-5` |
| `RAG_INDEX_DIR` | — (read in `service.py` and as a CLI `envvar`) | `.rag_index` | path |

Provider credentials are not read by `rag-engine`. The vendor SDKs read them themselves, for example `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. See [`.env.example`](../.env.example).

---

## 6. Design decisions

Each record below gives the context, the decision and its consequences.

### ADR-1: Implement BM25 from scratch

- **Context:** Hybrid retrieval needs a lexical scorer. `rank-bm25` is the usual dependency. It scores every document for every query, and it hides the formula, which this project is meant to demonstrate.
- **Decision:** Write Okapi BM25 in [`retrieval/bm25.py`](../src/rag_engine/retrieval/bm25.py) on an inverted index (term → postings), with the non-negative idf variant and `k1=1.5`, `b=0.75`. It uses the same `terms()` tokenizer as the hashing embedder.
- **Consequences:**
  - There is no extra dependency.
  - Query cost scales with the postings of the query's terms, not with corpus size.
  - The formula is readable and covered by unit tests.
  - The index is not persisted. It is rebuilt from `VectorIndex.chunks()` after load and after every ingest, which is O(total tokens) (see §8).

### ADR-2: Fuse with Reciprocal Rank Fusion, not score normalization

- **Context:** BM25 scores are unbounded and depend on the corpus. Cosine scores lie in [-1, 1]. Min-max or z-score normalization is sensitive to outliers and to how many candidates are returned, and weighted score sums need per-corpus tuning.
- **Decision:** Use `reciprocal_rank_fusion` (`score = Σ w_i / (k + rank_i)`, `k=60`), with optional weights per retriever. Use the same function to fuse rankings across multiple transformed queries.
- **Consequences:**
  - Fusion works on rankings only, with no calibration step.
  - Score magnitude is thrown away. A very confident dense hit counts the same as a marginal one at the same rank.
  - Fused scores are not probabilities. The LLM reranker replaces them with 0–10 scores, and the cross-encoder with its logits. `mmr()` min-max normalizes whatever scores it receives.

### ADR-3: numpy as the default index, with FAISS and Chroma behind `VectorIndex`

- **Context:** The core install must stay light and work offline. Exact search is also the right baseline for evaluation.
- **Decision:** `NumpyIndex` does brute-force inner product on a float32 matrix, persisted as `.npy` + JSONL. `FaissIndex` (exact inner-product `"Flat"` via `faiss.index_factory` by default, with any factory string accepted) and `ChromaIndex` implement the same ABC, are optional extras, and are imported lazily.
- **Consequences:**
  - Results are exact and need no native dependencies.
  - Search is O(n·d) per query, and deletion rebuilds the matrix.
  - Swapping backends is a config change. The interface requires `get_vectors` (for MMR) and `chunks()` (for BM25), which a remote store has to support.

### ADR-4: Chroma rather than pgvector as the external store adapter

- **Context:** The plan called for "pgvector or Chroma". pgvector needs a running Postgres server in development and in CI.
- **Decision:** Ship a Chroma adapter. It runs embedded via `PersistentClient`, with no server, and its contract test runs anywhere the extra is installed.
- **Consequences:**
  - It is easy to try out and test.
  - A pgvector adapter is not included. Section 7 describes what one would need.
  - Chroma metadata must be scalar, so chunk metadata is stored as a JSON string.

### ADR-5: Hashing embedder as the default

- **Context:** Tests, CI and first-run demos must be deterministic and must not download models or need keys.
- **Decision:** `HashingEmbedder` does signed feature hashing (BLAKE2b, not the salted built-in `hash()`) over stemmed unigrams, bigrams and character trigrams, with sublinear term frequency and L2 normalization.
- **Consequences:**
  - Everything, including `SemanticChunker`, runs offline and reproducibly.
  - The embedder is lexical, not semantic. "Dense" scores in the default eval measure a second lexical signal. The README says so next to its results and shows how to rerun with real embedders.

### ADR-6: Heuristic token counting

- **Context:** Token budgets are needed for context packing. Model tokenizers are provider-specific and some are heavy dependencies.
- **Decision:** `count_tokens()` counts word and punctuation pieces, multiplies by 1.3, and adds a fixed 12-token overhead per passage in `pack_to_budget`.
- **Consequences:**
  - There is no dependency, and the count is provider-agnostic.
  - The budget is approximate, so `token_budget` should keep headroom below the model's real limit.
  - Passages that do not fit are skipped whole, never truncated, so a cited passage is always complete.

### ADR-7: Route each LLM call by task

- **Context:** A RAG query can make several LLM calls: rewrite, rerank, generate, and in eval two judges. Only generation needs the strongest model.
- **Decision:** Every `LLMRequest` carries a `task` label. `LLMProvider.model_for(task)` sends the tasks in `CHEAP_TASKS` (`multi_query`, `hyde`, `decompose`, `rerank`, `judge_faithfulness`, `judge_relevance`) to `cheap_model`. `AnthropicProvider` also lowers `effort` for those tasks. Defaults are `claude-sonnet-5-5` for generation and `claude-haiku-5-5` for cheap steps.
- **Consequences:**
  - Auxiliary calls cost less and return faster.
  - The task label shows in traces.
  - `FakeProvider` uses the same label, together with `LLMRequest.inputs`, to pick a deterministic heuristic.
  - A weaker judge model can make LLM-as-judge scores noisier. The judge can be swapped by passing `judge=` to `evaluate_config`.

### ADR-8: Evaluate against evidence spans on a synthetic corpus

- **Context:** Chunk-ID labels are tied to one chunking configuration, so chunkers could not be compared with them. Real corpora with QA labels are large, or their licensing is unclear.
- **Decision:** Bundle a small, purpose-written corpus about a fictional database, with 34 questions labelled by verbatim evidence strings. A retrieved chunk counts as relevant when it contains an evidence span. nDCG uses novelty gains, so redundant chunks earn nothing. `EvalDataset.missing_evidence()` guards the labels, and a test checks it.
- **Consequences:**
  - One set of labels works for every chunker and retriever, and the dataset ships in the wheel.
  - The corpus is small (about 13k characters) and mostly reuses the documents' wording, so absolute scores are high and BM25 is a strong baseline.
  - It is a regression harness, not a benchmark. The real numbers are in the [README eval section](../README.md#evaluation).
  - An evidence span that a chunker splits across a boundary is never counted as found. This is intentional, because it is exactly the failure that fixed-size chunking produces.

### ADR-9: Chunkers return character spans

- **Context:** Citations and debugging need to know where a chunk came from: its section and its page.
- **Decision:** `Chunker.split_spans` returns `(start, end)` offsets. The base class derives `section` from the loader's heading map and `page` from the PDF `page_offsets`.
- **Consequences:**
  - Provenance is exact.
  - Overlap is just overlapping spans.
  - `deduplicate()` can detect overlapping spans from the same document.
  - Chunk text is always a literal substring of the normalized document. Chunkers cannot rewrite text, so there are no "contextual chunk headers"; the header is added at render time instead.

---

## 7. Path to production scale

These are the concrete changes, roughly in priority order.

1. **ANN or managed vector store.**
   - Option 1: use `FaissIndex(dim, factory="IVF4096,PQ64")` or an HNSW factory string. This needs a training step before `add`, which `FaissIndex` does not do yet.
   - Option 2: add a `PgVectorIndex(VectorIndex)`:
     - a table `(chunk_id pk, doc_id, text, metadata jsonb, embedding vector(d))` with an HNSW index on `embedding vector_cosine_ops`,
     - `remove_documents` implemented as `DELETE … WHERE doc_id = ANY(…)`,
     - `chunks()` replaced by a streaming cursor.
   - Option 3: a managed vector database behind the same ABC.
2. **Persistent, incremental lexical index.** Move BM25 to a store that supports incremental updates, such as Postgres full-text search, OpenSearch or Tantivy. Alternatively, persist the postings and update them incrementally, so ingest stops triggering a full rebuild and `_ids_for_sources` stops scanning every chunk.
3. **Asynchronous ingestion.**
   - `/ingest` would enqueue a job (Redis/RQ, Celery or SQS) and return a job ID.
   - Workers would load, chunk, embed in large batches and upsert.
   - Embedding calls need rate limits and retries.
   - The API would stay read-mostly, so its process-wide lock could become a reader-writer lock, or be removed once the store handles concurrency.
4. **Incremental re-indexing.** Store a content hash per source and skip unchanged documents. Deterministic chunk IDs already make upserts idempotent.
5. **Caching.**
   - an embedding cache keyed by `(embedder, model, sha(text))`,
   - a query-embedding cache and a short-TTL cache of retrieval results,
   - prompt caching on the provider side for the long, stable system prompts.
6. **Real tokenizer.** Replace `count_tokens()` with the provider's token-counting endpoint, or a local tokenizer selected by `llm_provider`.
7. **Async I/O in the API.** Provider calls are synchronous and run in FastAPI's thread pool. Async clients plus streaming of the generated answer would improve tail latency.
8. **Observability.** Per-stage timings already come back in `QueryResult.timings_ms`, and every LLM call has a `task` label and token usage. Production would also need:
   - OpenTelemetry spans per stage, with model, task and token attributes,
   - structured logs with request IDs,
   - metrics for latency, empty-context rate, abstention rate and refusal rate,
   - eval runs on a held-out set in CI, with `--json-out` artifacts to catch regressions.
9. **Multi-tenancy and security.** Per-tenant collections or namespaces, authentication on the API, limits on upload size and type, and PII handling at ingest.

---

## 8. Known limitations

- **BM25 is rebuilt in memory** from all stored chunks after load and after every ingest. Each ingest also scans all chunks to find documents with the same source. Both are O(corpus).
- **`NumpyIndex` is exact brute force.** Deletes and upserts rebuild the matrix. `FaissIndex` deletes also rebuild, and it has no ANN training step.
- **The embedding dimension is not checked on load.** `pipeline.json` records `embedding_dim`, but `RAGPipeline.load` does not compare it with the injected embedder.
- **No async ingestion and one process-wide lock in the API.** Writes are serialized, and retrieval also takes the lock.
- **Some assembly settings are not exposed.** `ContextAssembler.max_passages` (8), the near-duplicate threshold (0.8) and the `LLMReranker` batch size (10) are constructor arguments, not `PipelineConfig` fields.
- **The eval harness rebuilds the embedder for each grid config** unless one is passed in. For `sentence-transformers` that means reloading the model each time.
- **The token count is heuristic** (ADR-6).
- **The sentence splitter is rule-based.** It covers common abbreviations and decimals but not every edge case, such as unusual abbreviations or non-English punctuation.
- **The HTML loader is a stdlib parser,** not a readability extractor. It drops `script`, `style`, `nav` and similar tags, but other boilerplate can remain. PDF extraction depends on pypdf, and scanned PDFs need OCR first.
- **LLM output parsing is lenient but best-effort.** On unparseable output, the LLM reranker keeps the first-stage order and decomposition falls back to the original question. Both log a warning.
- **The real providers were tested against mocked clients only.** Tests run offline and never call Anthropic, OpenAI or Ollama for real.
- **The eval corpus is small and synthetic** (ADR-8), so its numbers are not a benchmark.
