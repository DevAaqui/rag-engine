"""Shared helpers for the CLI and HTTP API: opening/creating a persisted pipeline."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rag_engine.config import load_config
from rag_engine.pipeline import RAGPipeline

DEFAULT_INDEX_DIR = ".rag_index"


def index_dir_from_env() -> Path:
    return Path(os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR))


def open_pipeline(index_dir: str | Path, *, create: bool = False, **overrides: Any) -> RAGPipeline:
    """Load the pipeline saved at ``index_dir``; if absent and ``create``, build a new one from
    environment config plus ``overrides``."""
    if RAGPipeline.exists(index_dir):
        return RAGPipeline.load(index_dir, **overrides)
    if not create:
        raise FileNotFoundError(f"No index at {index_dir}. Run `rag ingest` first.")
    return RAGPipeline(load_config(**overrides), index_path=index_dir)
