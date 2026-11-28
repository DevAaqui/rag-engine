"""Provider-agnostic embedding interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float32]
Matrix = NDArray[np.float32]


class Embedder(ABC):
    """Maps text to dense vectors.

    ``embed_documents`` and ``embed_query`` are separate because several models (e.g. E5,
    nomic-embed) use different instructions/prefixes for queries vs passages.
    """

    name: str = "embedder"

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Vector:
        vector: Vector = self.embed_documents([text])[0]
        return vector


def l2_normalize(matrix: NDArray[np.floating]) -> Matrix:
    """Scale vectors (a 1-D vector or the rows of a 2-D matrix) to unit length."""
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    out: Matrix = (arr / np.clip(norms, 1e-12, None)).astype(np.float32, copy=False)
    return out


def batched(items: Sequence[str], size: int) -> list[Sequence[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]
