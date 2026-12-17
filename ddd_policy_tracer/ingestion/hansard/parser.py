"""Averagely written parser to parse hansard xml files."""

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Literal, cast

from bs4 import BeautifulSoup
from bs4.element import Tag
from pydantic import ValidationError

from ddd_policy_tracer.ingestion.hansard.models import (
    CHAMBER_MAP,
    Bill,
    ChamberType,
    DivisionPart,
    HouseType,
    Part,
    PartType,
    SpeechPart,
    SpeechPartType,
    Talker,
)
from ddd_policy_tracer.ingestion.hansard.service_layer import find_talker_id_from_name
from ddd_policy_tracer.ingestion.hansard.talker_repository import AbstractTalkerRepository

logger = logging.getLogger(__name__)

PATTERN = re.compile(r".*?(?:\(\d{2}:\d{2}\))?:")
WHITESPACE_PATTERN = re.compile(r"\s+")
BRACKETS = re.compile(r"\s*\([^)]*\)")
QUESTION_PUT_PATTERN = re.compile(r"\bQuestion(?:\s+\w+){0,2}?\s+put[:.]?\s*(.*)$", re.IGNORECASE)
QUESTION_IS_PATTERN = re.compile(
    r"\bquestion\s+(?:now\s+)?(?:before\s+the\s+(?:House|Senate|chair)\s+)?is\s+(that\b.*)$",
    re.IGNORECASE,
)
DIVISION_TIME_PATTERN = re.compile(r"\[(\d{1,2})[:.](\d{2})\]")


async def resolve_talker_names(
    names: list[str],
    talker_repo: AbstractTalkerRepository,
    fallback_talker_repo: AbstractTalkerRepository | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve division names into talker IDs and preserve unresolved original names.

    A name that matches no single talker in ``talker_repo`` is tried against
    ``fallback_talker_repo``, a wider catalog where matches are less certain.
    """
    talker_ids: list[str] = []
    unknown_names: list[str] = []
    for name in names:
        talker_id = await find_talker_id_from_name(name, talker_repo)
        if talker_id is None and fallback_talker_repo is not None:
            talker_id = await find_talker_id_from_name(name, fallback_talker_repo)
        if talker_id is None:
            unknown_names.append(name)
        else:
            talker_ids.append(talker_id)
    return talker_ids, unknown_names


def is_interjection(speech: Tag) -> str | None:
    """Check if speech is an interjection."""
    member_interjection = speech.find("a", {"type": "MemberInterjecting"})
    office_interjection = speech.find("span", {"class": "HPS-OfficeInterjecting"})
    general_interjection = speech.find(
        "span",
        {"class": "HPS-GeneralIInterjecting"},
    )
    if member_interjection:
        return "MEMBER"
    elif office_interjection:
        return "OFFICE"
    elif general_interjection:
        return "GENERAL"
    return None


def is_continuation(speech: Tag) -> bool:
    """Check if speech is a continuation part."""
    member_continuation = speech.find("a", {"type": "MemberContinuation"})
    if member_continuation:
        return True
    return False


def extract_name(line: str, house: HouseType) -> tuple[str, str]:
    """Extract talker name."""
    patterns = {
        HouseType.HOR: re.compile(
            r"(?P<last_name>.*), (?P<first_names>.*) MP",
            re.IGNORECASE,
        ),
        HouseType.SENATE: re.compile(
            r"^\s*(?P<last_name>[^,]+),\s*(?:Sen(?:ator)?\.?\s+)?(?P<first_names>[A-Za-z][A-Za-z\'\- ]*)",
            re.IGNORECASE,
        ),
    }
    cleaned = BRACKETS.sub("", line).strip()
    pattern = patterns[house]
    m = pattern.match(cleaned)
    if not m:
        return "", ""
    first = str(m.group("first_names").strip())
    last = str(m.group("last_name").strip())
    return first, last


def extract_bill(bill_tag: Tag) -> Bill | None:
    """Extract Bill object from tag.

    <a href="r7349" type="Bill">
        <p class="HPS-SubDebate" style="direction:ltr;unicode-bidi:normal;">
            <span class="HPS-SubDebate">Commonwealth Workplace Protection Orders Bill 2025</span>
        </p>
    </a>
    """
    name_tag = bill_tag.find("span", {"class": "HPS-SubDebate"})
    name = name_tag.text.strip() if name_tag else None
    id_ = bill_tag.attrs.get("href")
    if not id_ or not name:
        logger.warning(f"Bill missing required fields: {bill_tag}")
        return None
    try:
        bill = Bill(id=cast(str, id_), name=name)
    except ValidationError as e:
        logger.error(f"Validation error for bill {name}: {e}")
        raise
    return bill


def extract_talker(
    talker_tag: Tag,
    house: HouseType,
    should_raise: bool = False,
) -> Talker | None:
    """Extract talker object from tag.

    <talker>
        <page.no>30</page.no>
        <time.stamp/>
        <name role="metadata">Wilson, Tim MP</name>
        <name.id>IMW</name.id>
        <electorate>Goldstein</electorate>
        <party>LP</party>
        <in.gov/>
        <first.speech/>
    </talker>
    """
    name_tag = talker_tag.find("name")
    first_name, last_name = extract_name(name_tag.text.strip(), house) if name_tag else ("", "")
    id_tag = talker_tag.find("name.id")
    id_ = id_tag.text.strip() if id_tag else None
    electorate_tag = talker_tag.find("electorate")
    electorate = electorate_tag.text.strip() if electorate_tag else None
    party_tag = talker_tag.find("party")
    party = party_tag.text.strip() if party_tag else None
    if not id_:
        msg = "Talker missing required id field"
        logger.debug(f"talker_tag: {talker_tag}")
        if should_raise:
            raise ValueError(msg)
        else:
            logger.warning(msg)
        return None
    try:
        talker = Talker(
            id=id_,
            name=(last_name + ", " + first_name) if last_name and first_name else "",
            first_name=first_name,
            last_name=last_name,
            electorate=electorate,
            party=party,
        )
    except ValidationError as e:
        logger.error(f"Validation error for talker {talker_tag}: {e}")
        raise
    return talker


def extract_debate_category(debate_tag: Tag) -> str | None:
    """Extract debate category from tag."""
    debateinfo_tag = debate_tag.find("debateinfo")
    if not debateinfo_tag:
        return None
    title_tag = debateinfo_tag.find("title")
    if title_tag:
        return title_tag.text.strip()
    return None


def extract_debate_title(
    debate_tag: Tag,
    type: Literal["debate", "subdebate"],
) -> str | None:
    """Extract debate title from tag."""
    debateinfo_tag = debate_tag.find(
        "subdebateinfo" if type == "subdebate" else "debateinfo",
    )
    if not debateinfo_tag:
        return None
    title_tag = debateinfo_tag.find("title")
    if title_tag:
        return title_tag.text.strip()
    return None


def extract_debate_info(
    debate_tag: Tag,
    type: Literal["debate", "subdebate"],
) -> str | None:
    """Extract debate info from tag."""
    debatetext_tag = debate_tag.find(
        "subdebate.text" if type == "subdebate" else "debate.text",
    )
    if not debatetext_tag:
        return None
    text_ps = debatetext_tag.find_all("p", {"class": "HPS-Normal"})
    if text_ps:
        return "\n\n".join(p.get_text(strip=True) for p in text_ps)
    return None


def extract_division_votes(side_tag: Tag | None) -> tuple[list[str], int]:
    """Read the voter names and recorded vote count for one side of a division.

    The recorded count wins over the number of names, since Hansard counts
    votes and a name can be missing from the list.
    """
    if side_tag is None:
        return [], 0
    names = [
        WHITESPACE_PATTERN.sub(" ", name.get_text(strip=True))
        for name in side_tag.find_all("name")
        if name.get_text(strip=True)
    ]
    count_tag = side_tag.find("num.votes")
    try:
        count = int(count_tag.get_text(strip=True)) if count_tag else len(names)
    except ValueError:
        count = len(names)
    return names, count


def extract_division_time(division_tag: Tag) -> str | None:
    """Read the time the chamber divided from the preamble, e.g. '[09:11]'."""
    header = division_tag.find("division.header")
    if header is None:
        return None
    match = DIVISION_TIME_PATTERN.search(header.get_text(" ", strip=True))
    return f"{int(match.group(1)):02d}:{match.group(2)}" if match else None


def extract_division_question(division_tag: Tag, lookback: int = 12) -> str | None:
    """Find the question a division was called on in the text just before it.

    The chair puts the question before the chamber divides, either as "The
    question is that ..." or as "Question put:" followed by the motion. Only
    the last few paragraphs before the division, back to any earlier
    division, are searched; None when none of them states the question.
    """
    paragraphs: list[str] = []
    for sibling in division_tag.find_previous_siblings():
        if not isinstance(sibling, Tag):
            continue
        if sibling.name == "division":
            break
        sibling_paragraphs = (
            [sibling] if sibling.name == "p" else list(sibling.find_all("p"))
        )
        texts = [
            WHITESPACE_PATTERN.sub(" ", p.get_text(" ", strip=True)).strip()
            for p in sibling_paragraphs
        ]
        paragraphs = [text for text in texts if text] + paragraphs
        if len(paragraphs) >= lookback:
            break
    paragraphs = paragraphs[-lookback:]
    for index in range(len(paragraphs) - 1, -1, -1):
        text = paragraphs[index]
        put = QUESTION_PUT_PATTERN.search(text)
        if put:
            motion = put.group(1).strip()
            if not motion and index + 1 < len(paragraphs):
                motion = paragraphs[index + 1]
            if motion:
                return _as_question(motion)
            continue
        question = QUESTION_IS_PATTERN.search(text)
        if question:
            return _as_question(question.group(1))
    return None


def _as_question(text: str) -> str:
    """Present a question as the motion's own words, e.g. "That the bill be read."."""
    text = text.strip().strip('"\u201c\u201d').strip()
    if text[:5].casefold() == "that ":
        text = "That " + text[5:]
    if text and text[-1] not in ".?!":
        text += "."
    return text


def extract_bill_ids(debate_tag: Tag) -> list[str] | None:
    """Extact bill ids from tag."""
    a_tags = debate_tag.find_all("a", {"type": "Bill"})
    if a_tags:
        return [a_tag["href"].strip() for a_tag in a_tags]
    return None


class Parser:
    """Parser class to parse hansard xml files."""

    def __init__(
        self,
        house: HouseType,
        filepath: str | Path,
        talker_repo: AbstractTalkerRepository | None = None,
    ) -> None:
        """Initialise the Parser class."""
        self.filepath = filepath
        self.house = house
        self.soup = self._load_soup()
        self.date = datetime.fromisoformat(
            self.soup.find("session.header").find("date").text,
        )
        self.talker_repo = talker_repo
        self.fallback_talker_repo: AbstractTalkerRepository | None = None
        self.speech_ids: set[str] = set()
        self.bill_ids: list[str] | None = None
        self.chamber: ChamberType = ChamberType.UNKNOWN
        self.debate_category: str | None = None
        self.debate_seq = 0
        self.subdebate_1_title: str | None = None
        self.subdebate_1_info: str | None = None
        self.subdebate_1_seq: int | None = None
        self.subdebate_2_title: str | None = None
        self.subdebate_2_info: str | None = None
        self.subdebate_2_seq: int | None = None
        self.speech_seq: int = 0
        self.parts: list[Part] = []

    def _load_soup(self) -> Tag:
        with open(self.filepath, encoding="utf-8") as f:
            content = f.read()
        soup = BeautifulSoup(content, "xml")
        return soup

    def parse_bills(self) -> list[Bill]:
        """Extract bill ids from the xml."""
        bills: list[Bill] = []
        bill_anchors = self.soup.find_all("a", {"type": "Bill"})
        for bill_anchor in bill_anchors:
            bill = extract_bill(bill_anchor)
            if bill is not None:
                bills.append(bill)
        return bills

    def parse_talkers(self) -> list[Talker]:
        """Extract talkers from the xml."""
        talkers_by_id: dict[str, Talker] = {}
        for talker_tag in self.soup.find_all("talker"):
            talker = extract_talker(talker_tag, self.house)
            if talker is not None and talker.id is not None:
                talkers_by_id.setdefault(talker.id, talker)
        return list(talkers_by_id.values())

    async def parse(self) -> None:
        """Extract speeches from the xml."""
        logger.debug(f"[{self.filepath}] starting parse")
        chamber_tag = self.soup.find("chamber.xscript")
        fed_chamber_tag = self.soup.find("fedchamb.xscript")
        chambers: list[Tag] = []
        if chamber_tag:
            chambers.append(chamber_tag)
        if fed_chamber_tag:
            chambers.append(fed_chamber_tag)
        if len(chambers) == 0:
            logger.warning("No chamber found in hansard")
        for chamber in chambers:
            self.chamber = CHAMBER_MAP.get(chamber.name, ChamberType.UNKNOWN)
            await self.parse_chamber(chamber)
        logger.debug(f"[{self.filepath}] completed parse")

    async def parse_chamber(self, chamber: Tag) -> list[Part]:
        """Extract speeches from a chamber of government."""
        for tag in chamber.children:
            if not isinstance(tag, Tag):
                continue
            if tag.name == "debate":
                self.debate_category = extract_debate_category(tag)
                if self.debate_category is None:
                    logger.warning(f"Debate missing title or info: {tag}")
                    continue
                subdebate_1_tags = tag.find_all("subdebate.1", recursive=False)
                subdebate_1_seq = 0
                for subdebate_1_tag in subdebate_1_tags:
                    await self.parse_subdebate(
                        subdebate_1_tag,
                        subdebate_seq=subdebate_1_seq,
                        type="1",
                    )
                    subdebate_1_seq += 1
                self.debate_category = None
                self.debate_seq += 1
            elif tag.name == "business.start":
                # business start contains date, so we set date here
                date_span = tag.find("span", {"class": "HPS-MCJobDate"})
                # date is formatted like Thursday, 27 November 2025
                try:
                    self.date = datetime.strptime(
                        date_span.text.strip(),
                        "%A, %d %B %Y",
                    )
                except Exception as e:
                    # if anything goes wrong, we keep original date and skip
                    logger.error(
                        f"Error parsing date from business.start: {e}",
                    )
            else:
                logger.warning(f"Unhandled tag in chamber: {tag.name}")
        return self.parts

    async def parse_subdebate(
        self,
        subdebate_tag: Tag,
        subdebate_seq: int,
        type: Literal["1", "2"],
    ) -> None:
        """Parse the contents of a subdebate.

        Args:
            subdebate_tag (Tag): The subdebate XML
            subdebate_seq (int): The sequence number of this subdebate.
            type (Literal["1", "2"]): The type of subdebate.

        Raises:
            ValueError: When the subdebate has no title.
        """
        if type == "1":
            self.bill_ids = (
                extract_bill_ids(subdebate_tag) if self.debate_category == "BILLS" else None
            )
        # extract title and subdebate info
        title = extract_debate_title(subdebate_tag, type="subdebate")
        info = extract_debate_info(subdebate_tag, type="subdebate")
        setattr(self, f"subdebate_{type}_title", title)
        setattr(self, f"subdebate_{type}_info", info)
        setattr(self, f"subdebate_{type}_seq", subdebate_seq)
        if type == "1" and title is None:
            raise ValueError(
                f"subdebate missing title or info: {subdebate_tag}",
            )
        elif type == "2" and title == "First Reading":
            self.parts.append(
                Part(
                    date=self.date,
                    house=self.house,
                    bill_ids=self.bill_ids,
                    chamber=self.chamber,
                    type=PartType.FIRST_READING,
                    debate_category=self.debate_category,
                    debate_seq=self.debate_seq,
                    subdebate_1_title=self.subdebate_1_title,
                    subdebate_1_info=self.subdebate_1_info,
                    subdebate_1_seq=self.subdebate_1_seq,
                    subdebate_2_title=self.subdebate_2_title,
                    subdebate_2_info=self.subdebate_2_info,
                    subdebate_2_seq=self.subdebate_2_seq,
                ),
            )
            return
        seq = 0  # sequence of part within subdebate
        subdebate_2_seq = 0
        for part in subdebate_tag.children:
            if not isinstance(part, Tag) or part.name in [
                "subdebateinfo",
                "subdebate.text",
            ]:
                continue
            if part.name == "speech":
                speech_parts = self.parse_speech(seq, part)
                if not speech_parts:
                    logger.warning(
                        f"[{self.date.isoformat()}] Empty speech seq:{seq} in {title}"  # noqa
                    )
                self.parts.extend(speech_parts)
                self.speech_ids.update(
                    [part.speech_id for part in speech_parts],
                )
            elif part.name == "division":
                await self.parse_division(seq, part)
            elif part.name == "subdebate.2":
                if type == "2":
                    raise ValueError(
                        "Two levels of nesting of subdebate.2 not expected.",
                    )
                await self.parse_subdebate(part, subdebate_2_seq, type="2")
                subdebate_2_seq += 1
            else:
                # cases not yet handled - e.q. <question>, <answer>
                logger.warning(f"Tag {part.name} not yet handled.")
            seq += 1
        setattr(self, f"subdebate_{type}_title", None)
        setattr(self, f"subdebate_{type}_info", None)
        setattr(self, f"subdebate_{type}_seq", None)

    async def parse_division(self, seq: int, division_tag: Tag) -> None:
        """Parse a division tag and add a DivisionPart to self.parts.

        Voter names are matched to talker ids through the talker repository;
        names that match no single talker are kept as they were recorded.
        NOTE: will be skipped when no talker_repo available.
        """
        if self.talker_repo is None:
            logger.warning(
                f"[{self.date.isoformat()}] No talker_repo available, skipping division parsing."  # noqa
            )
            return
        data = division_tag.find("division.data")
        if data is None:
            logger.warning(f"[{self.date.isoformat()}] Division without data, skipping.")
            return
        aye_names, aye_count = extract_division_votes(data.find("ayes"))
        noe_names, noe_count = extract_division_votes(data.find("noes"))
        pair_names, pair_count = extract_division_votes(data.find("pairs"))
        aye_ids, unknown_ayes = await resolve_talker_names(
            aye_names,
            self.talker_repo,
            self.fallback_talker_repo,
        )
        noe_ids, unknown_noes = await resolve_talker_names(
            noe_names,
            self.talker_repo,
            self.fallback_talker_repo,
        )
        pair_ids, unknown_pairs = await resolve_talker_names(
            pair_names,
            self.talker_repo,
            self.fallback_talker_repo,
        )
        result_tag = division_tag.find("division.result")
        self.parts.append(
            DivisionPart(
                date=self.date,
                bill_ids=self.bill_ids,
                house=self.house,
                chamber=self.chamber,
                type=PartType.DIVISION,
                debate_category=self.debate_category,
                debate_seq=self.debate_seq,
                subdebate_1_title=self.subdebate_1_title,
                subdebate_1_info=self.subdebate_1_info,
                subdebate_1_seq=self.subdebate_1_seq,
                subdebate_2_title=self.subdebate_2_title,
                subdebate_2_info=self.subdebate_2_info,
                subdebate_2_seq=self.subdebate_2_seq,
                ayes=aye_ids,
                aye_count=aye_count,
                noes=noe_ids,
                noe_count=noe_count,
                pairs=pair_ids,
                pair_count=pair_count,
                unknown_ayes=unknown_ayes,
                unknown_noes=unknown_noes,
                unknown_pairs=unknown_pairs,
                result=result_tag.get_text(" ", strip=True) if result_tag else "",
                time=extract_division_time(division_tag),
                question=extract_division_question(division_tag),
                speech_seq=seq,
            ),
        )

    def parse_speech(self, seq: int, speech_tag: Tag) -> list[SpeechPart]:
        """Extract ordered speech parts from xml."""
        part_seq = 0
        interjections = [
            extract_talker(x.find("talker"), self.house)
            for x in speech_tag.find_all("interjection")
        ]
        interjections = [talker for talker in interjections if talker is not None]
        curr_interjection_ind = 0
        segments: list[SpeechPart] = []
        talker_tag = speech_tag.find("talk.start").find("talker")
        main_talker = extract_talker(
            talker_tag,
            self.house,
            should_raise=True,
        )
        if main_talker is None:
            raise ValueError(
                f"Main talker could not be extracted for speech: {talker_tag}",
            )
        prev_speech_part: SpeechPart | None = None
        for p in speech_tag.find_all("p"):
            if is_continuation(p):
                if prev_speech_part is None:
                    raise ValueError(
                        "Continuation found before any speech part",
                    )
                elif prev_speech_part.talker_id == main_talker.id:
                    prev_speech_part.speech_content += "\n\n" + p.get_text(
                        strip=True,
                    )
                else:
                    segments.append(prev_speech_part)
                    part_seq += 1
                    prev_speech_part = SpeechPart(
                        date=self.date,
                        house=self.house,
                        bill_ids=self.bill_ids,
                        chamber=self.chamber,
                        type=PartType.SPEECH,
                        debate_category=self.debate_category,
                        debate_seq=self.debate_seq,
                        subdebate_1_title=self.subdebate_1_title,
                        subdebate_1_info=self.subdebate_1_info,
                        subdebate_1_seq=self.subdebate_1_seq,
                        subdebate_2_title=self.subdebate_2_title,
                        subdebate_2_info=self.subdebate_2_info,
                        subdebate_2_seq=self.subdebate_2_seq,
                        talker_id=main_talker.id,
                        speech_seq=seq,
                        part_seq=part_seq,
                        speech_part_type=SpeechPartType.CONTINUATION,
                        speech_content=re.sub(
                            PATTERN,
                            "",
                            p.get_text(strip=True),
                            count=1,
                        ).strip(),
                    )
            if (interjection_type := is_interjection(p)) is not None:
                if prev_speech_part is None:
                    raise ValueError(
                        "Interjection found before any speech part",
                    )
                if interjection_type == "GENERAL":
                    segments.append(prev_speech_part)
                    part_seq += 1
                    prev_speech_part = SpeechPart(
                        date=self.date,
                        house=self.house,
                        bill_ids=self.bill_ids,
                        chamber=self.chamber,
                        type=PartType.SPEECH,
                        talker_id="",
                        debate_category=self.debate_category,
                        debate_seq=self.debate_seq,
                        subdebate_1_title=self.subdebate_1_title,
                        subdebate_1_info=self.subdebate_1_info,
                        subdebate_1_seq=self.subdebate_1_seq,
                        subdebate_2_title=self.subdebate_2_title,
                        subdebate_2_info=self.subdebate_2_info,
                        subdebate_2_seq=self.subdebate_2_seq,
                        speech_seq=seq,
                        part_seq=part_seq,
                        speech_part_type=SpeechPartType.INTERJECTION,
                        speech_content="",
                    )
                    continue
                try:
                    interjection_talker = interjections[curr_interjection_ind]
                except IndexError:
                    logger.warning(
                        f"Interjection talker index {curr_interjection_ind} out of range",
                    )
                    logger.debug(f"text:{p.text}")
                    continue
                if prev_speech_part.talker_id == interjection_talker.id:
                    prev_speech_part.speech_content += "\n\n" + p.get_text(
                        strip=True,
                    )
                    continue
                else:
                    segments.append(prev_speech_part)
                    part_seq += 1
                    prev_speech_part = SpeechPart(
                        date=self.date,
                        house=self.house,
                        bill_ids=self.bill_ids,
                        chamber=self.chamber,
                        type=PartType.SPEECH,
                        talker_id=interjection_talker.id,
                        debate_category=self.debate_category,
                        debate_seq=self.debate_seq,
                        subdebate_1_title=self.subdebate_1_title,
                        subdebate_1_info=self.subdebate_1_info,
                        subdebate_1_seq=self.subdebate_1_seq,
                        subdebate_2_title=self.subdebate_2_title,
                        subdebate_2_info=self.subdebate_2_info,
                        subdebate_2_seq=self.subdebate_2_seq,
                        speech_seq=seq,
                        part_seq=part_seq,
                        speech_part_type=SpeechPartType.INTERJECTION,
                        speech_content=re.sub(
                            PATTERN,
                            "",
                            p.get_text(strip=True),
                            count=1,
                        ).strip(),
                    )
                curr_interjection_ind += 1
            else:
                if prev_speech_part is None:
                    # is the first speech part
                    assert part_seq == 0
                    prev_speech_part = SpeechPart(
                        date=self.date,
                        house=self.house,
                        bill_ids=self.bill_ids,
                        chamber=self.chamber,
                        type=PartType.SPEECH,
                        talker_id=main_talker.id,
                        debate_category=self.debate_category,
                        debate_seq=self.debate_seq,
                        subdebate_1_title=self.subdebate_1_title,
                        subdebate_1_info=self.subdebate_1_info,
                        subdebate_1_seq=self.subdebate_1_seq,
                        subdebate_2_title=self.subdebate_2_title,
                        subdebate_2_info=self.subdebate_2_info,
                        subdebate_2_seq=self.subdebate_2_seq,
                        speech_seq=seq,
                        part_seq=part_seq,
                        speech_part_type=SpeechPartType.SPEECH,
                        speech_content=re.sub(
                            PATTERN,
                            "",
                            p.get_text(strip=True),
                            count=1,
                        ).strip(),
                    )
                elif prev_speech_part.talker_id == main_talker.id:
                    prev_speech_part.speech_content += "\n\n" + p.get_text(
                        strip=True,
                    )
                else:
                    segments.append(prev_speech_part)
                    part_seq += 1
                    prev_speech_part = SpeechPart(
                        date=self.date,
                        house=self.house,
                        bill_ids=self.bill_ids,
                        chamber=self.chamber,
                        type=PartType.SPEECH,
                        talker_id=main_talker.id,
                        debate_category=self.debate_category,
                        debate_seq=self.debate_seq,
                        subdebate_1_title=self.subdebate_1_title,
                        subdebate_1_info=self.subdebate_1_info,
                        subdebate_1_seq=self.subdebate_1_seq,
                        subdebate_2_title=self.subdebate_2_title,
                        subdebate_2_info=self.subdebate_2_info,
                        subdebate_2_seq=self.subdebate_2_seq,
                        speech_seq=seq,
                        part_seq=part_seq,
                        speech_part_type=SpeechPartType.SPEECH,
                        speech_content=re.sub(
                            PATTERN,
                            "",
                            p.get_text(strip=True),
                            count=1,
                        ).strip(),
                    )
        if prev_speech_part is not None:
            segments.append(prev_speech_part)
        return segments
