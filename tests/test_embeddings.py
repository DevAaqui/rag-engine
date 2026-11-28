from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from rag_engine.embeddings import HashingEmbedder, get_embedder
from rag_engine.embeddings.ollama import OllamaEmbedder
from rag_engine.embeddings.openai import OpenAIEmbedder


def test_hashing_embedder_is_deterministic_and_normalized() -> None:
    a = HashingEmbedder(dim=128).embed_documents(["replication factor", "backup retention"])
    b = HashingEmbedder(dim=128).embed_documents(["replication factor", "backup retention"])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(np.linalg.norm(a, axis=1), 1.0, rtol=1e-6)
    assert a.dtype == np.float32 and a.shape == (2, 128)


def test_hashing_embedder_captures_lexical_similarity() -> None:
    emb = HashingEmbedder()
    q = emb.embed_query("default replication factor")
    near, far = emb.embed_documents(
        ["The replication factor defaults to three", "Bloom filters use bits per key"]
    )
    assert float(q @ near) > float(q @ far)


def test_hashing_embedder_empty_input() -> None:
    assert HashingEmbedder(dim=8).embed_documents([]).shape == (0, 8)


def test_ollama_embedder_uses_embed_endpoint() -> None:
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        body = json.loads(request.content)
        seen.append(body)
        assert request.url.path == "/api/embed"
        return httpx.Response(200, json={"embeddings": [[3.0, 4.0]] * len(body["input"])})

    client = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(handler))
    emb = OllamaEmbedder("nomic-embed-text", client=client, batch_size=2)
    vectors = emb.embed_documents(["a", "b", "c"])
    assert vectors.shape == (3, 2)
    np.testing.assert_allclose(vectors[0], [0.6, 0.8])
    assert [len(b["input"]) for b in seen] == [2, 1]
    assert emb.dim == 2


def test_openai_embedder_orders_by_index_and_normalizes() -> None:
    class FakeEmbeddings:
        def create(self, **kwargs: Any) -> Any:
            data = [
                SimpleNamespace(index=i, embedding=[float(i + 1), 0.0])
                for i in range(len(kwargs["input"]))
            ]
            return SimpleNamespace(data=list(reversed(data)))

    emb = OpenAIEmbedder(
        "text-embedding-3-small", client=SimpleNamespace(embeddings=FakeEmbeddings())
    )
    vectors = emb.embed_documents(["x", "y"])
    np.testing.assert_allclose(vectors, [[1.0, 0.0], [1.0, 0.0]])
    assert emb.dim == 2


def test_get_embedder_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown embedder"):
        get_embedder("word2vec")
