"""Deterministic offline LLM provider for tests, CI and demos.

``FakeProvider`` never calls a network. For each pipeline task it computes a simple,
transparent heuristic from the request's structured ``inputs`` (lexical overlap, sentence
extraction). The outputs are *not* intelligent - they exist so every code path, including
LLM reranking and LLM-as-judge evaluation, runs reproducibly without API keys. Tests can
also script exact responses per task.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping
from typing import Any

from rag_engine.llm.base import LLMProvider, LLMRequest, LLMResponse
from rag_engine.text import split_sentences, terms

Responder = str | Callable[[LLMRequest], str]

NO_ANSWER = "I don't know based on the provided context."
_HEADER_LINE = re.compile(r"\A\([^\n]*\)\n")


class FakeProvider(LLMProvider):
    name = "fake"

    def __init__(self, responses: Mapping[str, Responder] | None = None) -> None:
        super().__init__("fake-model", "fake-model-cheap")
        self.responses: dict[str, Responder] = dict(responses or {})
        self.calls: list[LLMRequest] = []

    def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        scripted = self.responses.get(request.task)
        if scripted is not None:
            text = scripted(request) if callable(scripted) else scripted
        else:
            handler = _HANDLERS.get(request.task, _echo)
            text = handler(request.inputs) if request.inputs else _echo({})
        prompt_text = request.system + " ".join(m.content for m in request.messages)
        return LLMResponse(
            text=text,
            model=self.model_for(request.task),
            input_tokens=len(prompt_text.split()),
            output_tokens=len(text.split()),
        )


def _overlap(query_terms: set[str], text: str) -> float:
    if not query_terms:
        return 0.0
    return len(query_terms & set(terms(text))) / len(query_terms)


def _generate(inputs: Mapping[str, Any]) -> str:
    """Extractive answer: the best-matching sentences from the contexts, with citations."""
    q = set(terms(inputs["question"]))
    candidates: list[tuple[float, int, int, str]] = []
    for ci, context in enumerate(inputs["contexts"], start=1):
        context = _HEADER_LINE.sub("", context, count=1)  # drop the "(title > section)" header
        for si, sentence in enumerate(split_sentences(context)):
            if sentence.lstrip().startswith("#"):
                continue
            score = _overlap(q, sentence)
            if score > 0:
                candidates.append((score, ci, si, sentence.strip().lstrip("-*+ ")))
    if not candidates:
        return NO_ANSWER
    candidates.sort(key=lambda c: (-c[0], c[1], c[2]))
    best: dict[
        str, int
    ] = {}  # sentence -> first passage citing it (overlapping chunks repeat text)
    for _, ci, _, sentence in candidates:
        best.setdefault(sentence, ci)
        if len(best) == 2:
            break
    return " ".join(f"{sentence} [{ci}]" for sentence, ci in best.items())


def _multi_query(inputs: Mapping[str, Any]) -> str:
    question: str = inputs["question"]
    keywords = " ".join(dict.fromkeys(terms(question)))
    variants = [
        keywords,
        f"What does the documentation say about {keywords}?",
        f"{keywords} explained",
    ]
    return "\n".join(variants[: int(inputs.get("n", 3))])


def _hyde(inputs: Mapping[str, Any]) -> str:
    question: str = inputs["question"].rstrip("?")
    return f"{question}. " + " ".join(dict.fromkeys(terms(question)))


def _decompose(inputs: Mapping[str, Any]) -> str:
    question: str = inputs["question"]
    parts = [
        p.strip(" ,;?")
        for p in re.split(
            r"\?|;|,? and (?=(?:how|what|which|when|why|who|where|does|is|can)\b)",
            question,
            flags=re.I,
        )
    ]
    subs = [p + "?" for p in parts if len(p.split()) >= 3][
        : int(inputs.get("max_sub_questions", 4))
    ]
    return json.dumps({"sub_questions": subs or [question]})


def _rerank(inputs: Mapping[str, Any]) -> str:
    q = set(terms(inputs["query"]))
    scores = [round(10 * _overlap(q, p)) for p in inputs["passages"]]
    return json.dumps({"scores": scores})


def _judge_faithfulness(inputs: Mapping[str, Any]) -> str:
    answer: str = inputs["answer"]
    if answer.strip() == NO_ANSWER:
        return json.dumps({"claims": []})
    context_terms = set(terms(" ".join(inputs["contexts"])))
    claims = []
    for sentence in split_sentences(re.sub(r"\[\d+\]", "", answer)):
        claim_terms = set(terms(sentence))
        if not claim_terms:
            continue
        supported = len(claim_terms & context_terms) / len(claim_terms) >= 0.8
        claims.append({"claim": sentence.strip(), "supported": supported})
    return json.dumps({"claims": claims})


def _judge_relevance(inputs: Mapping[str, Any]) -> str:
    answer: str = inputs["answer"]
    if answer.strip() == NO_ANSWER:
        return json.dumps({"score": 1, "reason": "declined to answer"})
    coverage = _overlap(set(terms(inputs["question"])), answer)
    score = 1 + round(4 * coverage)
    return json.dumps({"score": score, "reason": f"answer covers {coverage:.0%} of question terms"})


def _echo(inputs: Mapping[str, Any]) -> str:
    return "fake response"


_HANDLERS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "generate": _generate,
    "multi_query": _multi_query,
    "hyde": _hyde,
    "decompose": _decompose,
    "rerank": _rerank,
    "judge_faithfulness": _judge_faithfulness,
    "judge_relevance": _judge_relevance,
}
