"""Verify the operator's claim extraction command."""

from __future__ import annotations

from io import StringIO
from pathlib import Path

import pytest

from ddd_policy_tracer.cli import run_cli


def test_extracting_everything_must_be_asked_for(capsys: pytest.CaptureFixture[str]) -> None:
    """Refuse a run with no scope, because it would send the whole corpus to a paid API."""
    with pytest.raises(SystemExit):
        run_cli(["claims", "extract"], stdout=StringIO())

    assert "--all" in capsys.readouterr().err


def test_missing_database_is_reported(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Do not create an empty database when the path is wrong."""
    path = tmp_path / "missing.db"

    with pytest.raises(SystemExit):
        run_cli(["claims", "extract", "--all", "--db", str(path)], stdout=StringIO())

    assert "does not exist" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        (["--service-tier", "flex"], "only with --provider openai"),
        (["--reasoning-effort", "none"], "cannot turn thinking off"),
    ],
)
def test_settings_claude_does_not_have_are_refused(
    setting: list[str],
    message: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Say so rather than quietly run with different settings."""
    database = tmp_path / "speeches.db"
    database.touch()
    command = ["claims", "extract", "--all", "--provider", "claude", "--db", str(database)]

    with pytest.raises(SystemExit):
        run_cli([*command, *setting], stdout=StringIO())

    assert message in capsys.readouterr().err
