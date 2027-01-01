"""Label claims and propose statements with an OpenAI-compatible chat model."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from time import perf_counter
from typing import Any

from openai import OpenAI, omit
from pydantic import BaseModel, ConfigDict, ValidationError

from ddd_policy_tracer.enrichment.claims.openai_extractor import ReasoningEffort, ServiceTier
from ddd_policy_tracer.footprint.provider_usage import record_openai_call

from .labelling import (
    LABELLING_PROMPT,
    LABELS_SCHEMA,
    StanceLabeller,
    labeller_version,
    render_batch,
)
from .models import (
    Assessment,
    ClaimToLabel,
    ContextKind,
    Stance,
    StanceBasis,
    StanceStatement,
    StatementProposal,
)
from .proposing import (
    PROPOSAL_SCHEMA,
    PROPOSING_PROMPT,
    StatementProposer,
    proposer_version,
    render_question,
)

logger = logging.getLogger(__name__)


class _Answer(BaseModel):
    """Refuse fields the format does not have."""

    model_config = ConfigDict(extra="forbid")


class _Label(_Answer):
    """One claim's label as the model returns it."""

    number: int
    reason: str
    stance: Stance
    basis: StanceBasis | None
    condition: str | None


class _Labels(_Answer):
    """The model's whole answer for a batch."""

    labels: list[_Label]


class _NewStatement(_Answer):
    """A statement the model wrote."""

    text: str
    context: ContextKind


class _Proposal(_Answer):
    """The model's whole answer for a question."""

    named: bool
    saved: list[int]
    new: list[_NewStatement]


class _OpenAIChat:
    """Ask for one structured answer, treating anything unusable as an error."""

    def __init__(
        self,
        *,
        model: str,
        reasoning_effort: ReasoningEffort | None = None,
        service_tier: ServiceTier | None = None,
        client: OpenAI | None = None,
    ) -> None:
        """Use an injected client, or create one from the environment."""
        if not model.strip():
            raise ValueError("model must not be empty")
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._service_tier = service_tier
        self._client = client if client is not None else OpenAI(timeout=300.0, max_retries=3)

    def _ask[T: BaseModel](
        self,
        answer: type[T],
        *,
        stage: str,
        instructions: str,
        text: str,
        schema: dict[str, Any],
    ) -> T:
        """Send one request and read its answer."""
        started = perf_counter()
        response = self._client.chat.completions.create(
            model=self._model,
            reasoning_effort=omit if self._reasoning_effort is None else self._reasoning_effort,
            service_tier=omit if self._service_tier is None else self._service_tier,
            messages=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": text},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {"name": stage, "strict": True, "schema": schema},
            },
        )
        record_openai_call(
            stage=stage,
            model=self._model,
            response=response,
            duration_ms=(perf_counter() - started) * 1000,
        )
        if not response.choices:
            raise ValueError("OpenAI returned no response")
        choice = response.choices[0]
        if choice.message.refusal:
            raise ValueError(f"OpenAI refused the request: {choice.message.refusal}")
        if choice.finish_reason == "length":
            raise ValueError("OpenAI cut the response off before it finished")
        if choice.message.content is None:
            raise ValueError("OpenAI returned an empty response")
        try:
            return answer.model_validate_json(choice.message.content)
        except ValidationError as exc:
            raise ValueError("OpenAI response does not match the schema") from exc


class OpenAIStanceLabeller(_OpenAIChat, StanceLabeller):
    """Adapt OpenAI chat completions to the stance labelling port."""

    @property
    def version(self) -> str:
        """Identify the model and instructions."""
        return labeller_version(self._model, self._reasoning_effort)

    def label(
        self,
        statement: StanceStatement,
        claims: Sequence[ClaimToLabel],
    ) -> list[Assessment]:
        """Ask for a batch's labels and keep the ones that name a claim and make sense."""
        answer = self._ask(
            _Labels,
            stage="stance_labelling",
            instructions=LABELLING_PROMPT,
            text=render_batch(statement, claims),
            schema=LABELS_SCHEMA,
        )
        usable: dict[str, Assessment] = {}
        for label in answer.labels:
            if not 1 <= label.number <= len(claims):
                logger.warning("stance_label_rejected number=%s", label.number)
                continue
            claim_id = claims[label.number - 1].claim_id
            condition = (label.condition or "").strip() or None
            try:
                assessment = Assessment(
                    claim_id=claim_id,
                    stance=label.stance,
                    basis=label.basis,
                    condition=condition if label.stance is Stance.CONDITIONAL else None,
                    reason=label.reason.strip(),
                )
            except ValueError as exc:
                logger.warning("stance_label_rejected claim_id=%s error=%s", claim_id, exc)
                continue
            usable.setdefault(claim_id, assessment)
        return list(usable.values())


class OpenAIStatementProposer(_OpenAIChat, StatementProposer):
    """Adapt OpenAI chat completions to the statement proposing port."""

    @property
    def version(self) -> str:
        """Identify the model and instructions."""
        return proposer_version(self._model, self._reasoning_effort)

    def propose(
        self,
        question: str,
        *,
        saved: Sequence[StanceStatement],
        claims: Sequence[str],
    ) -> StatementProposal:
        """Ask what to judge, resolving the numbers of statements used before."""
        answer = self._ask(
            _Proposal,
            stage="stance_statements",
            instructions=PROPOSING_PROMPT,
            text=render_question(question, saved=saved, claims=claims),
            schema=PROPOSAL_SCHEMA,
        )
        chosen = [saved[number - 1] for number in answer.saved if 1 <= number <= len(saved)]
        chosen += [StanceStatement(text=new.text, context=new.context) for new in answer.new]
        unique = {statement.statement_id: statement for statement in reversed(chosen)}
        return StatementProposal(statements=tuple(reversed(unique.values())), named=answer.named)
