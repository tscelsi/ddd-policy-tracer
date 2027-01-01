"""Persist stance statements and the labels claims have against them."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from ddd_policy_tracer.enrichment.claims.sentences import split_sentences
from ddd_policy_tracer.utils.hashing import short_hash

from .models import (
    Assessment,
    ContextKind,
    Stance,
    StanceBasis,
    StanceStatement,
    StatementProposal,
)

_SCHEMA = """
    CREATE TABLE IF NOT EXISTS stance_statements (
        statement_id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        context TEXT,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS stance_questions (
        question TEXT NOT NULL,
        proposer_version TEXT NOT NULL,
        position INTEGER NOT NULL,
        statement_id TEXT NOT NULL REFERENCES stance_statements (statement_id),
        topic TEXT NOT NULL,
        named INTEGER NOT NULL,
        PRIMARY KEY (question, proposer_version, position)
    );
    CREATE INDEX IF NOT EXISTS idx_stance_questions_topic ON stance_questions (topic);
    CREATE TABLE IF NOT EXISTS claim_assessments (
        claim_id TEXT NOT NULL,
        statement_id TEXT NOT NULL REFERENCES stance_statements (statement_id),
        labeller_version TEXT NOT NULL,
        stance TEXT NOT NULL,
        basis TEXT,
        condition TEXT,
        reason TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (claim_id, statement_id, labeller_version)
    );
"""


# Hansard names a speaker who resumes, as in "Senator WATT:", which would tell a labeller who spoke.
_SPEAKER_LABEL = re.compile(r"^(?:Senator|Mrs?|Ms|Miss|Dr|The)\b[^:]{0,60}:")


# Hansard names a speaker who resumes, as in "Senator WATT:", which would tell a labeller who spoke.
_SPEAKER_LABEL = re.compile(r"^(?:Senator|Mrs?|Ms|Miss|Dr|The)\b[^:]{0,60}:")


class StanceRepository(Protocol):
    """Port for the statements in use, their labels, and the words around a claim."""

    def find_proposal(self, question: str, proposer_version: str) -> StatementProposal | None:
        """Return the statements chosen when this question was asked before."""
        ...

    def find_statements(self, topic: str) -> list[StanceStatement]:
        """Return statements already used for a topic, oldest first."""
        ...

    def save_proposal(
        self,
        question: str,
        *,
        topic: str,
        proposer_version: str,
        proposal: StatementProposal,
    ) -> None:
        """Remember which statements a question is judged on, unless it already has some."""
        ...

    def find_assessments(
        self,
        statement: StanceStatement,
        *,
        labeller_version: str,
        claim_ids: Sequence[str],
    ) -> dict[str, Assessment]:
        """Return the labels these claims already have, by claim ID."""
        ...

    def save_assessments(
        self,
        statement: StanceStatement,
        *,
        labeller_version: str,
        assessments: Sequence[Assessment],
    ) -> None:
        """Keep labels for reuse, leaving any the claims already have."""
        ...

    def load_neighbours(self, claim_ids: Sequence[str]) -> dict[str, tuple[str, str]]:
        """Return the sentences before and after each claim, where its speech still has them."""
        ...


class SQLiteStanceRepository(StanceRepository):
    """Store statements and labels beside the claims in the Hansard database."""

    def __init__(self, database_path: Path) -> None:
        """Bind the repository to a database; its tables are made when first needed."""
        self._path = database_path

    def find_proposal(self, question: str, proposer_version: str) -> StatementProposal | None:
        """Return the statements chosen when this question was asked before."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT statements.text, statements.context, questions.named
                FROM stance_questions AS questions
                JOIN stance_statements AS statements USING (statement_id)
                WHERE questions.question = ? AND questions.proposer_version = ?
                ORDER BY questions.position
                """,
                (_key(question), proposer_version),
            ).fetchall()
        if not rows:
            return None
        return StatementProposal(
            statements=tuple(_statement(row) for row in rows),
            named=bool(rows[0]["named"]),
        )

    def find_statements(self, topic: str) -> list[StanceStatement]:
        """Return statements already used for a topic, oldest first."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT text, context FROM stance_statements
                WHERE statement_id IN (SELECT statement_id FROM stance_questions WHERE topic = ?)
                ORDER BY created_at, rowid
                """,
                (_key(topic),),
            ).fetchall()
        return [_statement(row) for row in rows]

    def save_proposal(
        self,
        question: str,
        *,
        topic: str,
        proposer_version: str,
        proposal: StatementProposal,
    ) -> None:
        """Remember which statements a question is judged on, unless it already has some."""
        with self._connect() as connection, connection:
            for position, statement in enumerate(proposal.statements):
                added = connection.execute(
                    "INSERT INTO stance_questions "
                    "(question, proposer_version, position, statement_id, topic, named) "
                    "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                    (
                        _key(question),
                        proposer_version,
                        position,
                        statement.statement_id,
                        _key(topic),
                        proposal.named,
                    ),
                )
                if added.rowcount == 0:
                    # Someone else asked at the same moment; mixing two choices would break both.
                    return
                _save_statement(connection, statement)

    def find_assessments(
        self,
        statement: StanceStatement,
        *,
        labeller_version: str,
        claim_ids: Sequence[str],
    ) -> dict[str, Assessment]:
        """Return the labels these claims already have, by claim ID."""
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT claim_id, stance, basis, condition, reason FROM claim_assessments
                WHERE statement_id = ? AND labeller_version = ?
                  AND claim_id IN (SELECT value FROM json_each(?))
                """,
                (statement.statement_id, labeller_version, json.dumps(list(claim_ids))),
            ).fetchall()
        return {
            row["claim_id"]: Assessment(
                claim_id=row["claim_id"],
                stance=Stance(row["stance"]),
                basis=StanceBasis(row["basis"]) if row["basis"] else None,
                condition=row["condition"],
                reason=row["reason"],
            )
            for row in rows
        }

    def save_assessments(
        self,
        statement: StanceStatement,
        *,
        labeller_version: str,
        assessments: Sequence[Assessment],
    ) -> None:
        """Keep labels for reuse, leaving any the claims already have."""
        with self._connect() as connection, connection:
            _save_statement(connection, statement)
            connection.executemany(
                "INSERT INTO claim_assessments (claim_id, statement_id, labeller_version, "
                "stance, basis, condition, reason, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                [
                    (
                        assessment.claim_id,
                        statement.statement_id,
                        labeller_version,
                        assessment.stance,
                        assessment.basis,
                        assessment.condition,
                        assessment.reason,
                        _now(),
                    )
                    for assessment in assessments
                ],
            )

    def load_neighbours(self, claim_ids: Sequence[str]) -> dict[str, tuple[str, str]]:
        """Return the sentences before and after each claim, where its speech still has them."""
        with self._connect(prepare=False) as connection:
            rows = connection.execute(
                """
                SELECT claims.claim_id, claims.start_char, claims.end_char,
                       claims.part_checksum, parts.speech_content
                FROM claims
                JOIN hansard_speech_parts AS parts ON parts.id = claims.part_id
                WHERE claims.claim_id IN (SELECT value FROM json_each(?))
                """,
                (json.dumps(list(claim_ids)),),
            ).fetchall()
        return {
            row["claim_id"]: _neighbours(row["speech_content"], row["start_char"], row["end_char"])
            for row in rows
            # A corrected speech moves the words, so the saved positions no longer hold.
            if row["part_checksum"] == short_hash(row["speech_content"])
        }

    @contextmanager
    def _connect(self, *, prepare: bool = True) -> Iterator[sqlite3.Connection]:
        """Open a connection, by default with the stance tables in place."""
        connection = sqlite3.connect(self._path, timeout=30)
        try:
            connection.row_factory = sqlite3.Row
            found = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'claim_assessments'",
            ).fetchone()
            if prepare and found is None:
                connection.executescript(_SCHEMA)
            yield connection
        finally:
            connection.close()


def _neighbours(text: str, start: int, end: int) -> tuple[str, str]:
    """Return the sentence on each side of a quote, or blanks at the edges."""
    spans = split_sentences(text)
    before = [text[span.start : span.end] for span in spans if span.end <= start]
    after = [text[span.start : span.end] for span in spans if span.start >= end]
    return (
        _SPEAKER_LABEL.sub("", before[-1]).strip() if before else "",
        _SPEAKER_LABEL.sub("", after[0]).strip() if after else "",
    )


def _save_statement(connection: sqlite3.Connection, statement: StanceStatement) -> None:
    """Add a statement unless the same wording is already saved."""
    connection.execute(
        "INSERT INTO stance_statements (statement_id, text, context, created_at) "
        "VALUES (?, ?, ?, ?) ON CONFLICT DO NOTHING",
        (statement.statement_id, statement.text, statement.context, _now()),
    )


def _statement(row: sqlite3.Row) -> StanceStatement:
    """Rebuild a saved statement."""
    return StanceStatement(
        text=row["text"],
        context=ContextKind(row["context"]) if row["context"] else None,
    )


def _key(text: str) -> str:
    """Match questions and topics whatever their case, spacing and closing punctuation."""
    return " ".join(text.casefold().split()).rstrip("?.! ")


def _now() -> str:
    """Return the current time for a record."""
    return datetime.now(UTC).isoformat()
