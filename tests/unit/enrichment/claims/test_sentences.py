"""Verify that sentence numbering matches how Hansard text is written."""

import pytest

from ddd_policy_tracer.enrichment.claims.sentences import split_sentences


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "I thank Mr. Bowen. Dr. Smith of St. Kilda agrees.",
            ["I thank Mr. Bowen.", "Dr. Smith of St. Kilda agrees."],
        ),
        ("It is 43.5 per cent. That is low.", ["It is 43.5 per cent.", "That is low."]),
        (
            "He said, 'We will not.' Then he did! Why?",
            ["He said, 'We will not.'", "Then he did!", "Why?"],
        ),
        (
            "That this House:\n\n(1) notes the cost;\n\n(2) condemns it.",
            ["That this House:", "(1) notes the cost;", "(2) condemns it."],
        ),
        (
            "Costs rose, e.g. power. $275 was promised.",
            ["Costs rose, e.g. power.", "$275 was promised."],
        ),
        ("So did I. No. Bill No. 2 passed.", ["So did I.", "No.", "Bill No. 2 passed."]),
        ("  \n\n ", []),
    ],
)
def test_sentences_follow_hansard_punctuation(text: str, expected: list[str]) -> None:
    """Split at sentence ends and paragraph breaks, not at titles or decimals."""
    sentences = split_sentences(text)

    assert [text[s.start : s.end] for s in sentences] == expected
