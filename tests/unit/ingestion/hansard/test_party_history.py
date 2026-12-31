"""Verify the parties of members who changed party, in new and saved data."""

from __future__ import annotations

import json
import sqlite3
from datetime import date
from io import StringIO
from pathlib import Path

import pytest

from ddd_policy_tracer.ingestion.hansard.cli import run_hansard_cli
from ddd_policy_tracer.ingestion.hansard.party_history import PARTY_HISTORIES, party_on


@pytest.mark.parametrize(
    ("talker_id", "day", "party"),
    [
        ("E5D", date(2025, 11, 26), "NATS"),
        ("e5d", date(2025, 11, 27), "IND"),
        ("e5d", date(2026, 2, 4), "ON"),
        ("315170", date(2026, 5, 12), "LP"),
        ("315170", date(2026, 11, 26), "ON"),
    ],
)
def test_checked_dates_replace_the_recorded_party(talker_id: str, day: date, party: str) -> None:
    """Use the party held on the day, whatever Hansard's file says."""
    assert party_on(talker_id, day, "XX") == party


def test_members_without_a_checked_history_keep_the_recorded_party() -> None:
    """Change nothing for anyone else."""
    assert party_on("other", date(2025, 1, 1), "ALP") == "ALP"
    assert party_on(None, date(2025, 1, 1), None) is None


def test_every_history_is_in_date_order_and_covers_every_day() -> None:
    """Catch a mistake when a member is added."""
    for history in PARTY_HISTORIES.values():
        days = [since for since, _ in history]
        assert days[0] == date.min
        assert days == sorted(set(days))


@pytest.fixture
def database(tmp_path: Path) -> Path:
    """Provide saved passages and claims, some with the wrong party."""
    path = tmp_path / "hansard.db"
    metadata = json.dumps({"doc_metadata": {"talker": {"id": "e5d", "party": "ON"}}})
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TABLE document_chunks (chunk_id, talker_id, published_at, party, metadata)",
        )
        connection.execute("CREATE TABLE claims (claim_id, talker_id, date, party)")
        connection.executemany(
            "INSERT INTO document_chunks VALUES (?, ?, ?, ?, ?)",
            [
                ("early", "e5d", "2025-08-25T00:00:00+00:00", "ON", metadata),
                ("late", "e5d", "2026-02-04T00:00:00+00:00", "ON", metadata),
                ("other", "abc", "2025-08-25T00:00:00+00:00", "ON", None),
            ],
        )
        connection.execute("INSERT INTO claims VALUES ('c1', 'e5d', '2025-07-28', 'IND')")
    return path


def _run(database: Path, *options: str) -> str:
    """Run the correction command and return what it printed."""
    stdout = StringIO()
    argv = ["correct-parties", "--chunk-db", str(database), *options]
    assert run_hansard_cli(argv, stdout=stdout, fetch=lambda url, agent: "") == 0
    return stdout.getvalue()


def _parties(database: Path) -> dict[str, str]:
    """Return the saved party of every row."""
    with sqlite3.connect(database) as connection:
        return dict(
            connection.execute(
                "SELECT chunk_id, party FROM document_chunks "
                "UNION ALL SELECT claim_id, party FROM claims",
            ),
        )


def test_wrong_labels_are_only_listed_by_default(database: Path) -> None:
    """Show what would change without changing it."""
    before = _parties(database)

    output = _run(database)

    assert "claims talker_id=e5d date=2025-07-28 recorded=IND correct=NATS rows=1" in output
    assert "wrong_chunks=1 wrong_claims=1 run_status=listed_only" in output
    assert _parties(database) == before


def test_apply_corrects_only_the_wrong_labels(database: Path) -> None:
    """Correct passages, the member record inside them, and claims."""
    _run(database, "--apply")

    assert _parties(database) == {"early": "NATS", "late": "ON", "other": "ON", "c1": "NATS"}
    with sqlite3.connect(database) as connection:
        metadata = connection.execute(
            "SELECT metadata FROM document_chunks WHERE chunk_id = 'early'",
        ).fetchone()[0]
    assert json.loads(metadata)["doc_metadata"]["talker"]["party"] == "NATS"
    assert "wrong_chunks=0 wrong_claims=0" in _run(database)
