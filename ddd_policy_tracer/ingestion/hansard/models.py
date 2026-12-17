"""Models for the Hansard dataset."""

import datetime
import enum
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field


class Talker(BaseModel):
    """Represent one talker from the Hansard dataset.

    Looks like:
    <talker>
        <page.no>15</page.no>
        <time.stamp/>
        <name role="metadata">Plibersek, Tanya Joan MP</name>
        <name.id>83M</name.id>
        <electorate>Sydney</electorate>
        <party>ALP</party>
        <in.gov/>
        <first.speech/>
    </talker>
    """

    id: str | None
    name: str
    first_name: str
    last_name: str
    electorate: str | None
    party: str | None


class Bill(BaseModel):
    """The bill being discussed in the Hansard dataset.

    <a href="r7349" type="Bill">
        <p class="HPS-SubDebate" style="direction:ltr;unicode-bidi:normal;">
            <span class="HPS-SubDebate">Commonwealth Workplace Protection Orders Bill 2025</span>
        </p>
    </a>
    """

    id: str
    name: str


class SpeechPartType(enum.StrEnum):
    """The type of speech part.

    Can be a speech, an interjection, or a continuation after an interjection by another member.
    """

    INTERJECTION = "interjection"
    CONTINUATION = "continuation"
    SPEECH = "speech"


class ChamberType(enum.StrEnum):
    """The chamber in which the speech took place."""

    HOR_MAIN = "main"
    HOR_FEDERATION = "federation"
    UNKNOWN = "unknown"


class HouseType(enum.StrEnum):
    """The house in which the speech took place.

    Can be either the House of Representatives or the Senate.
    """

    SENATE = "senate"
    HOR = "hor"


CHAMBER_MAP = {
    "chamber.xscript": ChamberType.HOR_MAIN,
    "fedchamb.xscript": ChamberType.HOR_FEDERATION,
}


class PartType(enum.StrEnum):
    """The type of part given. Can be a speech, or a first reading."""

    SPEECH = "speech"
    FIRST_READING = "first_reading"
    DIVISION = "division"


class DivisionOutcome(enum.StrEnum):
    """Whether the question put to a division was agreed to or negatived."""

    AGREED = "agreed"
    NEGATIVED = "negatived"
    UNKNOWN = "unknown"


class Part(BaseModel):
    """A part of a speech.

    This may be a:
    a) speech: The initial speech by a member
    b) interjection: A short interjection by another member
    c) continuation: A continuation of the speech after an interjection by another member
    """

    def _get_id(self, type: Literal["part", "speech"]) -> str:
        """Full id (which is unique per-part).

        Could look like: 09102025_hor_main_3_1_none_0_0
        the speech id would then be: 09102025_hor_main_3_1_none_0 (missing the final segment)
        """

        def _none_if_none(val: Any) -> Any:  # noqa: ANN401
            """Return the string 'none' if the value is None, otherwise return the value."""
            return "none" if val is None else val

        hashable: Sequence[str | int] = [
            self.date.isoformat(),
            self.house.value,
            self.chamber.value,
            self.debate_seq,
            _none_if_none(self.subdebate_1_seq),
            _none_if_none(self.subdebate_2_seq),
            getattr(self, "speech_seq", "none"),
        ]
        if type == "part":
            hashable.append(getattr(self, "part_seq", "none"))
        return "_".join(map(str, hashable))

    @computed_field
    @property
    def part_id(self) -> str:
        """The unique identifier for this part."""
        return self._get_id("part")

    date: datetime.date = Field(
        description="The date to which the part belongs.",
    )
    bill_ids: list[str] | None = Field(
        description="""The identifier of any bills being discussed in the
                        speech. Only present if a bill is being discussed.
                        i.e. the `debate_category` must be 'BILLS'""",
    )
    house: HouseType = Field(
        description="The house in which the speech took place.",
    )
    chamber: ChamberType = Field(
        description="The chamber in which the speech took place.",
    )
    type: PartType = Field(
        description="""The type of part given. Can
                                 be a speech, or a first reading.""",
    )
    debate_category: str = Field(
        description="""The category of debate during
                                 which the speech is given. For example
                                 'BILLS' or 'STATEMENTS BY MEMBERS'""",
    )
    debate_seq: int = Field(
        description="""The sequence number of the debate within the wider
        context of the proceedings""",
    )
    subdebate_1_title: str = Field(
        description="""The title of the debate during
                              which the speech is given. For example 'Repeal
                              Net Zero Bill 2025'""",
    )
    subdebate_1_info: str | None = Field(
        description="""Any extra information regarding the debate""",
        default=None,
    )
    subdebate_1_seq: int | None = Field(
        description="""The sequence number of the subdebate within the wider
        context of the debate""",
        default=None,
    )
    subdebate_2_title: str | None = Field(
        description="""The sub-category under which the speech is given. For
        example 'Second Reading'""",
        default=None,
    )
    subdebate_2_info: str | None = Field(
        description="""Any extra information regarding the subdebate""",
        default=None,
    )
    subdebate_2_seq: int | None = Field(
        description="""The sequence number of the subsubdebate within the wider
        context of the subdebate""",
        default=None,
    )


class SpeechPart(Part):
    """A part of a speech."""

    @computed_field
    @property
    def speech_id(self) -> str:
        """The unique identifier for the speech to which this part belongs."""
        return self._get_id("speech")

    speech_seq: int = Field(
        description="""The sequence number of this within the wider
        context of the subdebate speeches.""",
    )
    part_seq: int = Field(
        description="""The sequence number of this part within the wider
        context of the speech parts. This is used to order the parts when
        reconstructing the full speech.""",
    )
    talker_id: str = Field(
        description="""The unique identifier of the talker
                           conducting this part of the speech""",
    )
    speech_content: str = Field(description="The speech part content")
    speech_part_type: SpeechPartType = Field(
        description="""The type of speech given. Can
                                 be a speech, an interjection, or a
                                 continuation after an interjection by another
                                 member.""",
    )


class DivisionPart(Part):
    """The part of a speech that represents a division (vote) in the chamber."""

    @computed_field
    @property
    def speech_id(self) -> str:
        """The unique identifier for the division to which this part belongs."""
        return self._get_id("speech")

    @property
    def division_id(self) -> str:
        """The stable identifier of this division: its place in the day's proceedings."""
        return self.speech_id

    @property
    def outcome(self) -> DivisionOutcome:
        """Whether the question was agreed to or negatived.

        The clerk's result line decides; when it says neither, the side with
        more votes carries the question and a tie leaves it unknown.
        """
        result = self.result.casefold()
        if "negative" in result:
            return DivisionOutcome.NEGATIVED
        if "agreed" in result or "affirmative" in result:
            return DivisionOutcome.AGREED
        if self.aye_count > self.noe_count:
            return DivisionOutcome.AGREED
        if self.noe_count > self.aye_count:
            return DivisionOutcome.NEGATIVED
        return DivisionOutcome.UNKNOWN

    speech_seq: int = Field(
        description="""The sequence number of this within the wider
        context of the subdebate speeches.""",
    )

    ayes: list[str] = Field(
        description="List of ids of members who voted 'Aye' in the division.",
    )
    aye_count: int = Field(
        description="The total number of 'Aye' votes in the division.",
    )
    noes: list[str] = Field(
        description="List of ids of members who voted 'No' in the division.",
    )
    noe_count: int = Field(
        description="The total number of 'No' votes in the division.",
    )
    pairs: list[str] = Field(
        description="List of ids of members who were paired in the division.",
    )
    pair_count: int = Field(
        description="The total number of paired votes in the division.",
    )
    unknown_ayes: list[str] = Field(
        default_factory=lambda: list[str](),
        description="List of aye names that could not be matched to a talker id.",
    )
    unknown_noes: list[str] = Field(
        default_factory=lambda: list[str](),
        description="List of noe names that could not be matched to a talker id.",
    )
    unknown_pairs: list[str] = Field(
        default_factory=lambda: list[str](),
        description="List of pair names that could not be matched to a talker id.",
    )
    result: str = Field(
        description="The clerk's result line, e.g. 'Question agreed to.'",
    )
    time: str | None = Field(
        default=None,
        description="The time the chamber divided, as 'HH:MM', when Hansard records it.",
    )
    question: str | None = Field(
        default=None,
        description="""The question the chamber divided on, as the chair put it,
        e.g. 'That the amendment be agreed to.' None when Hansard's text before
        the division does not state it.""",
    )


class Speech(BaseModel):
    """A speech in the Hansard dataset."""

    parts: list[SpeechPart] = Field(
        description="The parts that make up this speech.",
    )

    @property
    def id(self) -> str:
        """The unique identifier for the speech."""
        return self.parts[0].speech_id

    @property
    def title(self) -> str:
        """The title of the speech, which is the title of the first part."""
        return self.parts[0].subdebate_1_title

    @property
    def talker_id(self) -> str:
        """The unique identifier of the talker conducting this speech."""
        return self.parts[0].talker_id

    @classmethod
    def from_parts(cls, parts: list[SpeechPart]) -> "Speech":
        """Create a speech from a list of parts."""
        if len(parts) == 0:
            raise ValueError("Speech cannot be empty. Need at least one part.")
        sorted_parts = sorted(parts, key=lambda part: part.part_seq)
        return cls(parts=sorted_parts)

    def to_string(self) -> str:
        """Convert the speech to a string transcript.

        Args:
            talker_lookup (dict[str, Talker]): A map of talker IDs to their
                information.
        """
        speech_str = ""
        for part in self.parts:
            if part.talker_id != self.talker_id:
                continue
            speech_str += f"{part.speech_content}\n\n"
        return speech_str
