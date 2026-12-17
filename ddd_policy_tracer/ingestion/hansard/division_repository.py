"""Repository for divisions (recorded votes) in the Hansard dataset."""

import json
from datetime import date as date_type
from pathlib import Path
from typing import Literal, Protocol

import aiosqlite

from ddd_policy_tracer.utils.db_manager import DbManager

from .models import ChamberType, DivisionPart, HouseType, PartType

SittingDay = tuple[date_type, HouseType]
Vote = Literal["aye", "no", "pair"]

DIVISIONS_TABLE = "hansard_divisions"
DIVISION_VOTES_TABLE = "hansard_division_votes"


class AbstractDivisionRepository(Protocol):
    """Port for a repository of divisions held in Parliament."""

    async def replace_sitting_day_divisions(
        self,
        sitting_days: list[SittingDay],
        divisions: list[DivisionPart],
    ) -> None:
        """Replace every stored division for the given sitting days (date and house).

        Re-parsing a proceedings record can drop or renumber divisions, so the
        sitting day's previous divisions are removed before the new ones are saved.
        """
        ...

    async def list_divisions(self) -> list[DivisionPart]:
        """List all divisions in the order they were held."""
        ...


class InMemoryDivisionRepository(AbstractDivisionRepository):
    """Hold divisions in memory, for tests."""

    def __init__(self, divisions: list[DivisionPart] | None = None) -> None:
        """Start with an optional list of divisions."""
        self.divisions = list(divisions or [])

    async def replace_sitting_day_divisions(
        self,
        sitting_days: list[SittingDay],
        divisions: list[DivisionPart],
    ) -> None:
        """Drop the covered sitting days' divisions, then keep the new ones."""
        replaced = set(sitting_days) | {(d.date, d.house) for d in divisions}
        self.divisions = [
            division
            for division in self.divisions
            if (division.date, division.house) not in replaced
        ]
        self.divisions.extend(divisions)

    async def list_divisions(self) -> list[DivisionPart]:
        """List the held divisions in the order they were held."""
        return sorted(self.divisions, key=_division_order)


class SQLiteDivisionRepository(AbstractDivisionRepository):
    """Persist and retrieve divisions, one row per division and one per recorded vote."""

    def __init__(
        self,
        database: DbManager | str | Path | aiosqlite.Connection,
    ) -> None:
        """Bind the repository to a database manager, path, or connection."""
        self._database = database

    async def _connection(self) -> aiosqlite.Connection:
        """Return the configured SQLite connection and ensure the tables exist."""
        if isinstance(self._database, aiosqlite.Connection):
            connection = self._database
        elif isinstance(self._database, DbManager):
            connection = await self._database.get_db()
        else:
            connection = await aiosqlite.connect(str(self._database))
        await connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {DIVISIONS_TABLE} (
                id TEXT PRIMARY KEY,
                date TEXT NOT NULL,
                bill_ids TEXT,
                house TEXT NOT NULL,
                chamber TEXT NOT NULL,
                debate_category TEXT NOT NULL,
                debate_seq INTEGER NOT NULL,
                subdebate_1_title TEXT NOT NULL,
                subdebate_1_info TEXT,
                subdebate_1_seq INTEGER,
                subdebate_2_title TEXT,
                subdebate_2_info TEXT,
                subdebate_2_seq INTEGER,
                speech_seq INTEGER NOT NULL,
                time TEXT,
                aye_count INTEGER NOT NULL,
                noe_count INTEGER NOT NULL,
                pair_count INTEGER NOT NULL,
                result TEXT NOT NULL,
                outcome TEXT NOT NULL,
                question TEXT
            )
            """,
        )
        cursor = await connection.execute(f"PRAGMA table_info({DIVISIONS_TABLE})")
        columns = {str(row[1]) for row in await cursor.fetchall()}
        if "question" not in columns:
            # Databases saved before questions were captured gain the column empty.
            await connection.execute(f"ALTER TABLE {DIVISIONS_TABLE} ADD COLUMN question TEXT")
        await connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {DIVISION_VOTES_TABLE} (
                division_id TEXT NOT NULL,
                vote TEXT NOT NULL,
                seq INTEGER NOT NULL,
                talker_id TEXT,
                recorded_name TEXT,
                PRIMARY KEY (division_id, vote, seq)
            )
            """,
        )
        await connection.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_hansard_divisions_sitting_day
            ON {DIVISIONS_TABLE} (date, house)
            """,
        )
        await connection.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_hansard_division_votes_talker
            ON {DIVISION_VOTES_TABLE} (talker_id)
            """,
        )
        return connection

    async def _close(self, connection: aiosqlite.Connection) -> None:
        """Close connections this repository opened itself."""
        if not isinstance(self._database, (DbManager, aiosqlite.Connection)):
            await connection.close()

    async def replace_sitting_day_divisions(
        self,
        sitting_days: list[SittingDay],
        divisions: list[DivisionPart],
    ) -> None:
        """Atomically swap the covered sitting days' stored divisions for the new ones."""
        replaced = sorted(set(sitting_days) | {(d.date, d.house) for d in divisions})
        connection = await self._connection()
        try:
            for sitting_date, house in replaced:
                params = (sitting_date.isoformat(), house.value)
                await connection.execute(
                    f"""
                    DELETE FROM {DIVISION_VOTES_TABLE} WHERE division_id IN (
                        SELECT id FROM {DIVISIONS_TABLE} WHERE date = ? AND house = ?
                    )
                    """,  # noqa: S608
                    params,
                )
                await connection.execute(
                    f"DELETE FROM {DIVISIONS_TABLE} WHERE date = ? AND house = ?",  # noqa: S608
                    params,
                )
            await connection.executemany(
                f"""
                INSERT OR REPLACE INTO {DIVISIONS_TABLE} (
                    id, date, bill_ids, house, chamber, debate_category, debate_seq,
                    subdebate_1_title, subdebate_1_info, subdebate_1_seq,
                    subdebate_2_title, subdebate_2_info, subdebate_2_seq,
                    speech_seq, time, aye_count, noe_count, pair_count, result, outcome,
                    question
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,  # noqa: S608
                [_division_parameters(division) for division in divisions],
            )
            await connection.executemany(
                f"""
                INSERT OR REPLACE INTO {DIVISION_VOTES_TABLE} (
                    division_id, vote, seq, talker_id, recorded_name
                ) VALUES (?, ?, ?, ?, ?)
                """,  # noqa: S608
                [row for division in divisions for row in _vote_rows(division)],
            )
            await connection.commit()
        except BaseException:
            await connection.rollback()
            raise
        finally:
            await self._close(connection)

    async def list_divisions(self) -> list[DivisionPart]:
        """List stored divisions, with their votes, in the order they were held."""
        connection = await self._connection()
        try:
            connection.row_factory = aiosqlite.Row
            cursor = await connection.execute(
                f"""
                SELECT * FROM {DIVISIONS_TABLE}
                ORDER BY date, house, chamber, debate_seq, subdebate_1_seq,
                         subdebate_2_seq, speech_seq
                """,  # noqa: S608
            )
            division_rows = await cursor.fetchall()
            cursor = await connection.execute(
                f"""
                SELECT division_id, vote, talker_id, recorded_name
                FROM {DIVISION_VOTES_TABLE}
                ORDER BY division_id, vote, seq
                """,  # noqa: S608
            )
            vote_rows = await cursor.fetchall()
        finally:
            await self._close(connection)
        votes: dict[str, dict[str, list[str]]] = {}
        for row in vote_rows:
            sides = votes.setdefault(str(row["division_id"]), {})
            if row["talker_id"] is not None:
                sides.setdefault(str(row["vote"]), []).append(str(row["talker_id"]))
            else:
                sides.setdefault(f"unknown_{row['vote']}", []).append(
                    str(row["recorded_name"]),
                )
        return [_division_from_row(row, votes.get(str(row["id"]), {})) for row in division_rows]


def _division_order(division: DivisionPart) -> tuple[object, ...]:
    """Order divisions by sitting day, then by their place in the proceedings."""
    return (
        division.date,
        division.house.value,
        division.chamber.value,
        division.debate_seq,
        division.subdebate_1_seq if division.subdebate_1_seq is not None else -1,
        division.subdebate_2_seq if division.subdebate_2_seq is not None else -1,
        division.speech_seq,
    )


def _division_parameters(division: DivisionPart) -> tuple[object, ...]:
    """Serialize one division's details for SQLite storage."""
    return (
        division.division_id,
        division.date.isoformat(),
        json.dumps(division.bill_ids) if division.bill_ids is not None else None,
        division.house.value,
        division.chamber.value,
        division.debate_category,
        division.debate_seq,
        division.subdebate_1_title,
        division.subdebate_1_info,
        division.subdebate_1_seq,
        division.subdebate_2_title,
        division.subdebate_2_info,
        division.subdebate_2_seq,
        division.speech_seq,
        division.time,
        division.aye_count,
        division.noe_count,
        division.pair_count,
        division.result,
        division.outcome.value,
        division.question,
    )


def _vote_rows(division: DivisionPart) -> list[tuple[object, ...]]:
    """Serialize one division's recorded votes: matched talkers, then unmatched names."""
    sides: list[tuple[Vote, list[str], list[str]]] = [
        ("aye", division.ayes, division.unknown_ayes),
        ("no", division.noes, division.unknown_noes),
        ("pair", division.pairs, division.unknown_pairs),
    ]
    rows: list[tuple[object, ...]] = []
    for vote, talker_ids, unknown_names in sides:
        seq = 0
        for talker_id in talker_ids:
            rows.append((division.division_id, vote, seq, talker_id, None))
            seq += 1
        for name in unknown_names:
            rows.append((division.division_id, vote, seq, None, name))
            seq += 1
    return rows


def _division_from_row(row: aiosqlite.Row, votes: dict[str, list[str]]) -> DivisionPart:
    """Deserialize one stored division and its votes into the domain model."""
    bill_ids = json.loads(row["bill_ids"]) if row["bill_ids"] is not None else None
    return DivisionPart(
        date=date_type.fromisoformat(str(row["date"])),
        bill_ids=bill_ids,
        house=HouseType(row["house"]),
        chamber=ChamberType(row["chamber"]),
        type=PartType.DIVISION,
        debate_category=row["debate_category"],
        debate_seq=row["debate_seq"],
        subdebate_1_title=row["subdebate_1_title"],
        subdebate_1_info=row["subdebate_1_info"],
        subdebate_1_seq=row["subdebate_1_seq"],
        subdebate_2_title=row["subdebate_2_title"],
        subdebate_2_info=row["subdebate_2_info"],
        subdebate_2_seq=row["subdebate_2_seq"],
        speech_seq=row["speech_seq"],
        time=row["time"],
        ayes=votes.get("aye", []),
        aye_count=row["aye_count"],
        noes=votes.get("no", []),
        noe_count=row["noe_count"],
        pairs=votes.get("pair", []),
        pair_count=row["pair_count"],
        unknown_ayes=votes.get("unknown_aye", []),
        unknown_noes=votes.get("unknown_no", []),
        unknown_pairs=votes.get("unknown_pair", []),
        result=row["result"],
        question=row["question"],
    )
