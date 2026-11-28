from rag_engine.text import count_tokens, jaccard, sentence_spans, shingles, split_sentences, terms


def test_sentence_split_handles_abbreviations_and_decimals() -> None:
    text = "Use e.g. the default. Version 2.3 changed it! Did it work? Yes."
    assert split_sentences(text) == [
        "Use e.g. the default.",
        "Version 2.3 changed it!",
        "Did it work?",
        "Yes.",
    ]


def test_sentence_split_breaks_on_paragraphs_and_headings() -> None:
    text = "# Title\nIntro line without a period\n\nSecond paragraph.\n- item one\n- item two"
    assert split_sentences(text) == [
        "# Title\nIntro line without a period",
        "Second paragraph.",
        "- item one",
        "- item two",
    ]


def test_sentence_spans_index_original_text() -> None:
    text = "  First one.   Second one.  "
    assert [text[s:e] for s, e in sentence_spans(text)] == ["First one.", "Second one."]


def test_terms_lowercase_stem_and_drop_stopwords() -> None:
    assert terms("The Replicas are replicating queries") == ["replica", "replicat", "query"]


def test_count_tokens_is_monotonic_and_zero_for_empty() -> None:
    assert count_tokens("") == 0
    assert count_tokens("one two three") < count_tokens("one two three four five six")


def test_jaccard_of_shingles() -> None:
    a = shingles("the quick brown fox jumps")
    assert jaccard(a, a) == 1.0
    assert jaccard(a, shingles("completely different words here now")) == 0.0
