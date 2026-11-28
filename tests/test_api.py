from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from rag_engine import RAGPipeline
from rag_engine.api import create_app
from rag_engine.llm import FakeProvider


@pytest.fixture
def client(pipeline: RAGPipeline) -> TestClient:
    return TestClient(create_app(pipeline=pipeline))


def test_health(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks"] > 0


def test_ingest_and_query(client: TestClient) -> None:
    resp = client.post(
        "/ingest",
        json={
            "documents": [
                {
                    "text": "Sourdough needs a starter fed with flour and water daily.",
                    "source": "bread.md",
                }
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.json()["chunks"] == 1

    resp = client.post(
        "/query", json={"question": "How often is a sourdough starter fed?", "top_k": 2}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert "starter" in body["answer"]
    assert body["citations"][0]["source"] == "bread.md"


def test_ingest_files_upload(client: TestClient) -> None:
    files = [
        (
            "files",
            ("notes.md", b"# Notes\n\nKombucha ferments for about ten days.", "text/markdown"),
        )
    ]
    assert client.post("/ingest/files", files=files).json()["documents"] == 1
    bad = client.post(
        "/ingest/files", files=[("files", ("x.xlsx", b"zz", "application/octet-stream"))]
    )
    assert bad.status_code == 415


def test_validation_errors(client: TestClient) -> None:
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert client.post("/ingest", json={"documents": []}).status_code == 422


def test_query_on_empty_index_is_conflict(tmp_path: Path) -> None:
    app = create_app(tmp_path / "idx", llm=FakeProvider())
    assert TestClient(app).post("/query", json={"question": "hi"}).status_code == 409


def test_persistent_app_saves_index(tmp_path: Path) -> None:
    app = create_app(tmp_path / "idx", llm=FakeProvider())
    TestClient(app).post(
        "/ingest", json={"documents": [{"text": "Persist me please.", "source": "p.md"}]}
    )
    assert RAGPipeline.exists(tmp_path / "idx")


def test_eval_endpoint(client: TestClient) -> None:
    resp = client.post(
        "/eval", json={"chunkers": ["recursive"], "retrievals": ["bm25", "hybrid"], "k": 3}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["questions"] == 34
    assert [r["config"] for r in body["results"]] == ["recursive / bm25", "recursive / hybrid"]
    assert client.post("/eval", json={"chunkers": ["bogus"]}).status_code == 400
