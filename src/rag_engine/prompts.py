"""Prompt builders and output parsers for every LLM-backed step.

Keeping prompts in one module makes them easy to review and tune, and keeps the parsing of
model output (which must be forgiving) next to the instructions that shape it.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from rag_engine.llm.base import LLMRequest

# --------------------------------------------------------------------------------------
# Answer generation
# --------------------------------------------------------------------------------------

ANSWER_SYSTEM = """You answer questions using only the numbered context passages provided.
Rules:
- Cite every factual statement with the passage number in square brackets, e.g. [2] or [1][3].
- If the passages do not contain the answer, say "I don't know based on the provided context."
- Be concise and do not add information that is not in the passages."""


def format_contexts(contexts: Sequence[str]) -> str:
    return "\n\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))


def answer_request(question: str, contexts: Sequence[str]) -> LLMRequest:
    prompt = f"Context passages:\n\n{format_contexts(contexts)}\n\nQuestion: {question}"
    return LLMRequest.from_prompt(
        prompt,
        system=ANSWER_SYSTEM,
        task="generate",
        max_tokens=1024,
        inputs={"question": question, "contexts": list(contexts)},
    )


# --------------------------------------------------------------------------------------
# Query transformation
# --------------------------------------------------------------------------------------


def multi_query_request(question: str, n: int) -> LLMRequest:
    prompt = (
        f"Write {n} alternative phrasings of the search query below. Vary vocabulary and "
        "specificity so that together they retrieve documents the original might miss. "
        "Return one query per line with no numbering or commentary.\n\n"
        f"Query: {question}"
    )
    return LLMRequest.from_prompt(
        prompt, task="multi_query", max_tokens=400, inputs={"question": question, "n": n}
    )


def hyde_request(question: str) -> LLMRequest:
    prompt = (
        "Write a short, factual-sounding passage (3-5 sentences) that would answer the "
        "question below, as it might appear in technical documentation. It is only used to "
        "improve search, so plausible details are fine.\n\n"
        f"Question: {question}"
    )
    return LLMRequest.from_prompt(
        prompt, task="hyde", max_tokens=400, inputs={"question": question}
    )


def decompose_request(question: str, max_sub_questions: int) -> LLMRequest:
    prompt = (
        "Break the question below into the minimal set of simpler, self-contained "
        f"sub-questions (at most {max_sub_questions}) whose answers together answer it. If it "
        'is already simple, return it unchanged. Respond with JSON: {"sub_questions": [...]}.'
        f"\n\nQuestion: {question}"
    )
    return LLMRequest.from_prompt(
        prompt,
        task="decompose",
        max_tokens=400,
        inputs={"question": question, "max_sub_questions": max_sub_questions},
    )


# --------------------------------------------------------------------------------------
# Reranking
# --------------------------------------------------------------------------------------


def rerank_request(query: str, passages: Sequence[str]) -> LLMRequest:
    listing = "\n\n".join(f"<passage id={i}>\n{p}\n</passage>" for i, p in enumerate(passages))
    prompt = (
        "Rate how useful each passage is for answering the query, from 0 (irrelevant) to 10 "
        "(directly answers it). Respond with JSON only: "
        f'{{"scores": [<one integer per passage, in order>]}}.\n\nQuery: {query}\n\n{listing}'
    )
    return LLMRequest.from_prompt(
        prompt, task="rerank", max_tokens=300, inputs={"query": query, "passages": list(passages)}
    )


# --------------------------------------------------------------------------------------
# LLM-as-judge evaluation
# --------------------------------------------------------------------------------------


def faithfulness_request(answer: str, contexts: Sequence[str]) -> LLMRequest:
    prompt = (
        "You are grading whether an answer is grounded in the given context.\n"
        "1. Split the answer into atomic factual claims (ignore citation markers).\n"
        "2. For each claim decide if the context explicitly supports it.\n"
        'Respond with JSON only: {"claims": [{"claim": "...", "supported": true|false}]}. '
        "If the answer makes no factual claims (e.g. it says it does not know), "
        'return {"claims": []}.'
        f"\n\nContext:\n{format_contexts(contexts)}\n\nAnswer:\n{answer}"
    )
    return LLMRequest.from_prompt(
        prompt,
        task="judge_faithfulness",
        max_tokens=800,
        inputs={"answer": answer, "contexts": list(contexts)},
    )


def relevance_request(question: str, answer: str) -> LLMRequest:
    prompt = (
        "Rate how well the answer addresses the question on a 1-5 scale: 1 = does not address "
        "it or declines, 3 = partially answers, 5 = fully and directly answers. Judge relevance "
        'only, not correctness. Respond with JSON only: {"score": <1-5>, "reason": "..."}.'
        f"\n\nQuestion: {question}\n\nAnswer: {answer}"
    )
    return LLMRequest.from_prompt(
        prompt,
        task="judge_relevance",
        max_tokens=300,
        inputs={"question": question, "answer": answer},
    )


# --------------------------------------------------------------------------------------
# Parsing helpers
# --------------------------------------------------------------------------------------

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON object from model output (tolerates prose and code fences)."""
    match = _JSON_BLOCK.search(text)
    if not match:
        raise ValueError(f"No JSON object found in model output: {text[:200]!r}")
    candidate = match.group(0)
    try:
        value = json.loads(candidate)
    except json.JSONDecodeError:
        # Retry on the shortest balanced prefix (handles trailing prose containing braces).
        value = json.loads(_balanced_prefix(candidate))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _balanced_prefix(text: str) -> str:
    depth = 0
    in_string = False
    escape = False
    for i, ch in enumerate(text):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[: i + 1]
    return text


def parse_lines(text: str, limit: int) -> list[str]:
    """Parse one-item-per-line output, stripping bullets and numbering."""
    items = []
    for line in text.splitlines():
        cleaned = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
        if cleaned:
            items.append(cleaned)
    return items[:limit]


CITATION_RE = re.compile(r"\[(\d+)\]")


def cited_markers(text: str) -> list[int]:
    """Citation numbers used in an answer, in order of first appearance."""
    seen: list[int] = []
    for match in CITATION_RE.finditer(text):
        n = int(match.group(1))
        if n not in seen:
            seen.append(n)
    return seen
