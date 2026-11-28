"""Ollama embeddings over its local HTTP API (``/api/embed``)."""

from __future__ import annotations

from collections.abc import Sequence

import httpx
import numpy as np

from rag_engine.embeddings.base import Embedder, Matrix, batched, l2_normalize


class OllamaEmbedder(Embedder):
    name = "ollama"

    def __init__(
        self,
        model: str = "nomic-embed-text",
        *,
        base_url: str = "http://localhost:11434",
        batch_size: int = 64,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.model = model
        self.batch_size = batch_size
        self.client = client or httpx.Client(base_url=base_url, timeout=timeout)
        self._dim = 0

    @property
    def dim(self) -> int:
        if not self._dim:
            self._dim = int(self.embed_documents(["dimension probe"]).shape[1])
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        rows: list[list[float]] = []
        for batch in batched(list(texts), self.batch_size):
            response = self.client.post(
                "/api/embed", json={"model": self.model, "input": list(batch)}
            )
            response.raise_for_status()
            rows.extend(response.json()["embeddings"])
        if not rows:
            return np.zeros((0, self._dim), dtype=np.float32)
        matrix = l2_normalize(np.asarray(rows, dtype=np.float32))
        self._dim = int(matrix.shape[1])
        return matrix
