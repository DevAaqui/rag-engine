"""Local sentence-transformers models (``pip install 'rag-engine[sentence-transformers]'``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_engine.embeddings.base import Embedder, Matrix, Vector


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"

    def __init__(
        self,
        model: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "Install the 'sentence-transformers' extra: "
                "pip install 'rag-engine[sentence-transformers]'"
            ) from exc
        self.model_name = model
        self._model: Any = SentenceTransformer(model, device=device)
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        self.batch_size = batch_size

    @property
    def dim(self) -> int:
        return int(self._model.get_sentence_embedding_dimension())

    def _encode(self, texts: Sequence[str]) -> Matrix:
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)

    def embed_documents(self, texts: Sequence[str]) -> Matrix:
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self._encode([self.query_prefix + text])[0]
        return vector
