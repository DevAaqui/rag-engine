import json
from pathlib import Path

from typer.testing import CliRunner

from rag_engine.cli import app
from rag_engine.eval.dataset import BUNDLED_DATA_DIR

runner = CliRunner()
CORPUS = str(BUNDLED_DATA_DIR / "corpus")


def test_ingest_then_query(tmp_path: Path) -> None:
    idx = str(tmp_path / "idx")
    result = runner.invoke(
        app, ["ingest", CORPUS, "--index-dir", idx, "--chunker", "sentence", "--chunk-size", "400"]
    )
    assert result.exit_code == 0, result.output
    assert "Indexed 10 documents" in result.output

    result = runner.invoke(
        app, ["query", "What is the default replication factor?", "--index-dir", idx, "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "replication factor is 3" in payload["answer"]
    assert any(c["source"].endswith("replication.md") for c in payload["citations"])

    result = runner.invoke(
        app, ["query", "What is the default replication factor?", "--index-dir", idx]
    )
    assert result.exit_code == 0
    assert "FakeProvider" in result.output


def test_query_without_index_fails_cleanly(tmp_path: Path) -> None:
    result = runner.invoke(app, ["query", "hello", "--index-dir", str(tmp_path / "missing")])
    assert result.exit_code == 1
    assert "No index" in result.output


def test_ingest_rejects_changed_settings(tmp_path: Path) -> None:
    idx = str(tmp_path / "idx")
    assert runner.invoke(app, ["ingest", CORPUS, "--index-dir", idx]).exit_code == 0
    result = runner.invoke(app, ["ingest", CORPUS, "--index-dir", idx, "--chunker", "fixed"])
    assert result.exit_code != 0


def test_eval_prints_table_and_writes_json(tmp_path: Path) -> None:
    out = tmp_path / "eval.json"
    result = runner.invoke(
        app,
        [
            "eval",
            "--chunkers",
            "recursive,sentence",
            "--retrievals",
            "bm25,hybrid",
            "-k",
            "3",
            "--json-out",
            str(out),
            "--markdown",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "recall@3" in result.output
    summaries = json.loads(out.read_text())
    assert [s["config"] for s in summaries] == [
        "recursive / bm25",
        "recursive / hybrid",
        "sentence / bm25",
        "sentence / hybrid",
    ]
    assert all(0 <= s["recall"] <= 1 for s in summaries)
