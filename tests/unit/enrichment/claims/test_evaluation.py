"""Verify how extracted claims are scored against reviewed ones."""

from __future__ import annotations

from ddd_policy_tracer.enrichment.claims.evaluation import LocatedClaim, score_speech


def claim(
    start: int,
    end: int,
    restated: str = "Net zero should go.",
    *,
    part_id: str = "part-0",
    kind: str = "position",
    voice: str = "own",
    reviewed: bool = True,
) -> LocatedClaim:
    """Build one claim at a place in a speech."""
    return LocatedClaim(
        part_id=part_id,
        start_char=start,
        end_char=end,
        quote="quote",
        restated=restated,
        kind=kind,
        voice=voice,
        reviewed=reviewed,
    )


def test_overlapping_claims_match_and_the_rest_are_missed_or_extra() -> None:
    """Match on where the words are, not on how the claim was reworded."""
    answers = [claim(0, 50), claim(60, 90), claim(0, 50, part_id="part-1")]
    extracted = [claim(10, 50, "Scrap net zero."), claim(200, 220)]

    score = score_speech(answers, extracted)

    assert [(a.start_char, e.start_char) for a, e in score.matched] == [(0, 10)]
    assert score.missed == (answers[1], answers[2])
    assert score.extra == (extracted[1],)


def test_claims_sharing_a_sentence_match_by_wording() -> None:
    """Pair each of two claims on one sentence with the closest rewording."""
    prices = claim(0, 50, "Small businesses face large energy price increases.")
    wind = claim(0, 50, "Offshore wind is economic madness.")
    found_wind = claim(0, 50, "Building offshore wind is madness.")
    found_prices = claim(0, 50, "Energy price increases are hitting small businesses.")

    score = score_speech([prices, wind], [found_wind, found_prices])

    assert set(score.matched) == {(prices, found_prices), (wind, found_wind)}


def test_a_second_claim_on_a_reviewed_passage_is_set_aside_for_reading() -> None:
    """Do not call a claim false when it may only split a reviewed one in two."""
    score = score_speech([claim(0, 100)], [claim(0, 60), claim(60, 100)])

    assert len(score.matched) == 1
    assert score.missed == score.extra == ()
    assert len(score.to_read) == 1


def test_unreviewed_answers_count_neither_way() -> None:
    """Leave claims nobody has judged out of both the hits and the misses."""
    unreviewed = claim(0, 50, reviewed=False)

    found = score_speech([unreviewed], [claim(0, 50)])
    not_found = score_speech([unreviewed], [])

    assert not found.matched
    assert found.missed == found.extra == ()
    assert len(found.to_read) == 1
    assert not_found.missed == ()
