from pathlib import Path

import numpy as np
import pytest

from rag_engine.index import NumpyIndex, VectorIndex, create_index, load_index
from rag_engine.types import Chunk


def _chunks(n: int, doc: str = "d1") -> list[Chunk]:
    return [
        Chunk(f"{doc}-c{i}", doc, f"text {i}", i * 10, i * 10 + 5, {"source": doc})
        for i in range(n)
    ]


def _unit(rows: list[list[float]]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    return m / np.linalg.norm(m, axis=1, keepdims=True)


VECTORS = _unit([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0, 1]])


def _check_index_contract(index: VectorIndex) -> None:
    index.add(_chunks(4), VECTORS)
    hits = index.search(np.array([1, 0, 0], dtype=np.float32), k=2)
    assert [h.id for h in hits] == ["d1-c0", "d1-c1"]
    assert hits[0].score == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(index.get_vectors(["d1-c2"]), VECTORS[[2]], atol=1e-6)

    # Upsert keeps the count stable.
    index.add(_chunks(1), _unit([[0, 0, 1]]))
    assert len(index) == 4
    assert index.search(np.array([0, 0, 1], dtype=np.float32), k=1)[0].score == pytest.approx(
        1.0, abs=1e-5
    )

    index.add(_chunks(2, doc="d2"), VECTORS[:2])
    assert index.remove_documents(["d1"]) == 4
    assert {c.doc_id for c in index.chunks()} == {"d2"}


def test_numpy_index_contract() -> None:
    _check_index_contract(NumpyIndex(3))


def test_numpy_index_roundtrip(tmp_path: Path) -> None:
    index = NumpyIndex(3)
    index.add(_chunks(4), VECTORS)
    index.save(tmp_path / "idx")
    loaded = load_index(tmp_path / "idx")
    assert isinstance(loaded, NumpyIndex)
    assert [c.id for c in loaded.chunks()] == [c.id for c in index.chunks()]
    q = np.array([0, 1, 0], dtype=np.float32)
    assert [h.id for h in loaded.search(q, 4)] == [h.id for h in index.search(q, 4)]


def test_numpy_index_validates_input() -> None:
    index = NumpyIndex(3)
    with pytest.raises(ValueError, match="same length"):
        index.add(_chunks(2), VECTORS[:1])
    with pytest.raises(ValueError, match="dim"):
        index.add(_chunks(1), np.ones((1, 5), dtype=np.float32))
    assert index.search(np.ones(3, dtype=np.float32), 3) == []


def test_faiss_index_contract(tmp_path: Path) -> None:
    pytest.importorskip("faiss")
    index = create_index("faiss", 3)
    _check_index_contract(index)
    index.save(tmp_path / "f")
    loaded = load_index(tmp_path / "f")
    assert [c.id for c in loaded.chunks()] == [c.id for c in index.chunks()]


def test_chroma_index_contract(tmp_path: Path) -> None:
    pytest.importorskip("chromadb")
    from rag_engine.index.chroma import ChromaIndex

    _check_index_contract(ChromaIndex(3, path=tmp_path / "chroma", collection="contract"))


def test_create_index_unknown() -> None:
    with pytest.raises(ValueError, match="Unknown index"):
        create_index("annoy", 3)
