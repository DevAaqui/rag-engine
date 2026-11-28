"""OpenAI embeddings (``pip install 'rag-engine[openai]'``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_engine.embeddings.base import Embedder, Matrix, batched, l2_normalize

_KNOWN_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        *,
        dimensions: int | None = None,
        batch_size: int = 128,
        client: Any | None = None,
    ) -> None:
        if client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - depends on optional extra
                raise ImportError(
                    "Install the 'openai' extra: pip install 'rag-engine[openai]'"
                ) from exc
            client = OpenAI()
        self.client = client
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        self._dim = dimensions or _KNOWN_DIMS.get(model, 0)

    @property
    def dim(self) -> int:
        if not self._dim:
            self._dim = int(self.embed_documents(["dimension probe"]).shape[1])
        return self._dim

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        rows: list[list[float]] = []
        for batch in batched(list(texts), self.batch_size):
            kwargs: dict[str, Any] = {"model": self.model, "input": list(batch)}
            if self.dimensions:
                kwargs["dimensions"] = self.dimensions
            response = self.client.embeddings.create(**kwargs)
            rows.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        if not rows:
            return np.zeros((0, self._dim), dtype=np.float32)
        matrix = l2_normalize(np.asarray(rows, dtype=np.float32))
        self._dim = int(matrix.shape[1])
        return matrix
