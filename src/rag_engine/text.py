"""Text utilities: tokenization, approximate token counting, sentence splitting."""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for
    from further had has have having he her here hers herself him himself his how i if in
    into is it its itself just me more most my myself no nor not now of off on once only or
    other our ours ourselves out over own same she should so some such than that the their
    theirs them themselves then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your
    yours yourself yourselves
    """.split()  # noqa: SIM905 - a word block is easier to scan than a list
)


def words(text: str) -> list[str]:
    """Lowercased word tokens (alphanumerics, keeping internal hyphens/apostrophes)."""
    return [w.lower() for w in _WORD_RE.findall(text)]


def _stem(word: str) -> str:
    """A deliberately tiny suffix stripper so 'replicas' matches 'replica'.

    Not a full Porter stemmer; it trades linguistic accuracy for zero dependencies.
    """
    for suffix in ("ingly", "edly", "ing", "ies", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            if suffix == "ies":
                return word[: -len(suffix)] + "y"
            if suffix == "es" and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
                return word[:-1]
            return word[: -len(suffix)]
    return word


def terms(text: str, *, remove_stopwords: bool = True) -> list[str]:
    """Normalized index terms: lowercased, stopword-filtered, lightly stemmed."""
    out = []
    for w in words(text):
        if remove_stopwords and w in STOPWORDS:
            continue
        out.append(_stem(w))
    return out


def count_tokens(text: str) -> int:
    """Approximate LLM token count.

    Counts word and punctuation pieces and adds ~30% for sub-word splits, which tracks
    BPE tokenizers within roughly 10-20% on English prose. Good enough for budgeting;
    use a real tokenizer if you need exact counts.
    """
    pieces = len(_TOKEN_RE.findall(text))
    return int(pieces * 1.3) + 1 if pieces else 0


_ABBREVIATIONS = frozenset(
    {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "inc", "fig", "approx", "no"}
)
_SENT_END_RE = re.compile(r"[.!?]+[\"')\]]*(?=\s+|$)")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Split text into sentence spans ``(start, end)`` over the original string.

    Rule-based: breaks on terminal punctuation followed by whitespace, on blank lines, and
    before markdown headings/list items, while skipping common abbreviations and decimals.
    """
    spans: list[tuple[int, int]] = []
    boundaries: set[int] = set()

    for match in _SENT_END_RE.finditer(text):
        end = match.end()
        prefix = text[max(0, match.start() - 6) : match.start()].split()
        last_word = prefix[-1].lower().lstrip("([\"'") if prefix else ""
        if match.group().startswith(".") and last_word in _ABBREVIATIONS:
            continue
        boundaries.add(end)

    for match in re.finditer(r"\n\s*\n|\n(?=\s*(?:#{1,6}\s|[-*+]\s|\d+\.\s))", text):
        boundaries.add(match.start())

    start = 0
    for boundary in sorted(boundaries):
        if boundary <= start:
            continue
        _append_trimmed(text, start, boundary, spans)
        start = boundary
    _append_trimmed(text, start, len(text), spans)
    return spans


def _append_trimmed(text: str, start: int, end: int, spans: list[tuple[int, int]]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end > start:
        spans.append((start, end))


def split_sentences(text: str) -> list[str]:
    return [text[s:e] for s, e in sentence_spans(text)]


def shingles(text: str, size: int = 3) -> set[tuple[str, ...]]:
    """Word n-gram shingles, used for near-duplicate detection."""
    toks = words(text)
    if len(toks) < size:
        return {tuple(toks)} if toks else set()
    return {tuple(toks[i : i + size]) for i in range(len(toks) - size + 1)}


def jaccard(a: set[tuple[str, ...]], b: set[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)
