"""LLM-as-judge generation metrics: faithfulness (groundedness) and answer relevance."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from rag_engine.llm.base import LLMProvider
from rag_engine.prompts import faithfulness_request, parse_json_object, relevance_request

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class FaithfulnessResult:
    """``score`` is the share of claims supported by the context; ``None`` when the answer made
    no factual claims (an abstention), which is neither faithful nor unfaithful."""

    score: float | None
    claims: list[dict[str, object]]


def judge_faithfulness(
    llm: LLMProvider, answer: str, contexts: Sequence[str]
) -> FaithfulnessResult:
    response = llm.complete(faithfulness_request(answer, contexts))
    try:
        claims = list(parse_json_object(response.text).get("claims", []))
    except ValueError as exc:
        logger.warning("Unparseable faithfulness verdict (%s)", exc)
        return FaithfulnessResult(None, [])
    if not claims:
        return FaithfulnessResult(None, [])
    supported = sum(1 for c in claims if isinstance(c, dict) and c.get("supported") is True)
    return FaithfulnessResult(supported / len(claims), claims)


def judge_relevance(llm: LLMProvider, question: str, answer: str) -> float | None:
    """Answer relevance on a 1-5 rubric, normalized to [0, 1]."""
    response = llm.complete(relevance_request(question, answer))
    try:
        score = float(parse_json_object(response.text)["score"])
    except (ValueError, KeyError, TypeError) as exc:
        logger.warning("Unparseable relevance verdict (%s)", exc)
        return None
    return (min(5.0, max(1.0, score)) - 1.0) / 4.0
