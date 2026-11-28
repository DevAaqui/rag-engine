"""Evaluation datasets: a corpus of documents plus questions with evidence spans."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from rag_engine.loaders import load_paths
from rag_engine.types import Document

BUNDLED_DATA_DIR = Path(__file__).parent / "data"


@dataclass(slots=True)
class QAExample:
    """A question whose answer is supported by one or more verbatim ``evidence`` spans.

    Relevance is defined by evidence containment rather than by chunk ids, so the same labels
    work for every chunking strategy - which is what makes chunkers comparable.
    """

    id: str
    question: str
    evidence: list[str]
    answer: str = ""
    type: str = "factoid"


@dataclass(slots=True)
class EvalDataset:
    name: str
    documents: list[Document]
    examples: list[QAExample] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.examples)

    def missing_evidence(self) -> list[tuple[str, str]]:
        """``(example_id, evidence)`` pairs not found in any document - a dataset sanity check."""
        corpus = [normalize(d.text) for d in self.documents]
        return [
            (ex.id, ev)
            for ex in self.examples
            for ev in ex.evidence
            if not any(normalize(ev) in text for text in corpus)
        ]


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def load_dataset(path: str | Path) -> EvalDataset:
    """Load ``<path>/corpus/*`` documents and ``<path>/qa.jsonl`` questions."""
    root = Path(path)
    documents = load_paths([root / "corpus"])
    examples = []
    with (root / "qa.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                examples.append(
                    QAExample(
                        id=row["id"],
                        question=row["question"],
                        evidence=list(row["evidence"]),
                        answer=row.get("answer", ""),
                        type=row.get("type", "factoid"),
                    )
                )
    return EvalDataset(root.name, documents, examples)


def load_bundled_dataset() -> EvalDataset:
    """The bundled synthetic dataset: docs for a fictional database plus 34 questions."""
    dataset = load_dataset(BUNDLED_DATA_DIR)
    dataset.name = "brindledb-synthetic"
    return dataset
