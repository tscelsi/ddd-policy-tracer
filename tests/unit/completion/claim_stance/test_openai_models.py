"""Verify how OpenAI's stance answers are requested and checked."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from openai import OpenAI

from ddd_policy_tracer.completion.claim_stance.models import (
    ClaimToLabel,
    Stance,
    StanceStatement,
)
from ddd_policy_tracer.completion.claim_stance.openai_models import (
    OpenAIStanceLabeller,
    OpenAIStatementProposer,
)

GOAL = StanceStatement("Australia should reach net zero by 2050")
CLAIMS = [
    ClaimToLabel(claim_id=f"c{number}", quote=f"Quote {number}.", restated=f"Claim {number}.")
    for number in (1, 2, 3)
]


def _client(
    answer: object,
    *,
    finish_reason: str = "stop",
    requests: list[dict[str, Any]] | None = None,
) -> OpenAI:
    """Build a client that gives one canned answer."""

    def respond(request: httpx.Request) -> httpx.Response:
        """Record the request and answer it."""
        if requests is not None:
            requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1,
                "model": "test-model",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": finish_reason,
                        "message": {"role": "assistant", "content": json.dumps(answer)},
                    },
                ],
            },
        )

    return OpenAI(
        api_key="test-key",
        http_client=httpx.Client(transport=httpx.MockTransport(respond)),
    )


def _label(number: int, stance: str, basis: str | None, condition: str | None = None) -> object:
    """Write one label as the model would."""
    return {
        "number": number,
        "reason": "Because.",
        "stance": stance,
        "basis": basis,
        "condition": condition,
    }


def test_only_usable_labels_are_kept() -> None:
    """Drop labels for unknown claims, and ones that contradict themselves."""
    requests: list[dict[str, Any]] = []
    answer = {
        "labels": [
            _label(1, "opposes", "stated", "a condition that does not belong"),
            _label(2, "conditional", "stated"),
            _label(3, "supports", None),
            _label(9, "supports", "stated"),
        ],
    }

    labels = OpenAIStanceLabeller(
        model="test-model",
        client=_client(answer, requests=requests),
    ).label(GOAL, CLAIMS)

    assert [(label.claim_id, label.stance, label.condition) for label in labels] == [
        ("c1", Stance.OPPOSES, None),
    ]
    [request] = requests
    assert request["response_format"]["json_schema"]["strict"] is True
    assert "[3]\nQuote: Quote 3." in request["messages"][1]["content"]


def test_cut_off_answers_are_errors() -> None:
    """Fail the batch rather than save part of it."""
    labeller = OpenAIStanceLabeller(
        model="test-model",
        client=_client({"labels": []}, finish_reason="length"),
    )

    with pytest.raises(ValueError, match="cut the response off"):
        labeller.label(GOAL, CLAIMS)


def _proposer(answer: object) -> OpenAIStatementProposer:
    """Build a proposer with one canned answer."""
    return OpenAIStatementProposer(model="test-model", client=_client(answer))


def test_proposal_reuses_saved_statements_by_number() -> None:
    """Return the saved wording exactly, and add new statements once."""
    new = {"text": "Australia should build nuclear power", "context": "measure"}

    proposal = _proposer({"named": False, "saved": [1, 7], "new": [new, new]}).propose(
        "net zero",
        saved=[GOAL],
        claims=["Claim."],
    )

    assert [statement.text for statement in proposal.statements] == [GOAL.text, new["text"]]


@pytest.mark.parametrize("named", [True, False])
def test_wrong_number_of_statements_is_an_error(named: bool) -> None:
    """Hold one statement for a named context and at least two for a bare topic."""
    count = 2 if named else 1
    new = [{"text": f"Statement {number}", "context": "goal"} for number in range(count)]

    with pytest.raises(ValueError, match="statement"):
        _proposer({"named": named, "saved": [], "new": new}).propose(
            "net zero",
            saved=[],
            claims=[],
        )
