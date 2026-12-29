"""Find searched speakers and bills by matching the question against the Hansard catalogs.

A gazetteer cannot be fooled into inventing a member or a bill, because it only
returns names that are in the catalog. The hard part is deciding whether a name
is the speaker being searched or a person the question only mentions ("What did
Haines say about Peter Dutton?"), so each match passes through role gates.
Questions that need a fuller reading defer to the fallback: comparisons (the
speakers become evidence lanes), role references ("the Opposition Leader"),
described bills ("the bill to scrap net zero") and follow-up corrections.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from ddd_policy_tracer.completion.filtering.metadata_filters import MetadataFilterContext
from ddd_policy_tracer.completion.filtering.resolvers.bill_name_resolver import matching_bills
from ddd_policy_tracer.completion.page_context import PageContextPrompt
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker

_FLAGS = re.IGNORECASE
_NAME_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*")
_HONORIFICS = {"senator", "minister", "mr", "mrs", "ms", "dr", "member", "hon", "prof"}
# Nicknames that name exactly one member.
NAME_ALIASES = {"albo": "Anthony Albanese", "scomo": "Scott Morrison"}

# A person named after one of these is a mention, not the speaker searched.
_MENTION_BEFORE = re.compile(
    r"\b(?:about|of|on|against|to|regarding|at|towards?|than|like|with|for|from\s+the|"
    r"criticis\w*|attack\w*|defend\w*|praise\w*|replac\w*|other than|apart from|except|"
    r"excluding|besides|beyond|over|amendments?\s+by)\s+"
    r"(?:the\s+)?(?:(?:senator|minister|mr|mrs|ms|dr|prime minister)\s+)?$",
    flags=_FLAGS,
)
# "Apart from X" and "other than X" exclude the person; never search them.
_EXCLUSION_BEFORE = re.compile(
    r"\b(?:other than|apart from|except|excluding|besides|not)\s+(?:the\s+)?$",
    flags=_FLAGS,
)
# Possessive nouns that are a person's own speech; any other possessive noun is a topic
# ("Peter Dutton's claims", "Sussan Ley's energy policy").
_OWN_SPEECH_NOUNS = (
    r"(?:speech|speeches|remarks|comments?|statements?|description|descriptions|position|"
    r"positions|views?|stance|arguments?|criticisms?|contributions?|words|record|stated|"
    r"approach|tone|reasoning|latest|most|recent|maiden|first|second|own|response|"
    r"responses|answers?|questions?|claims? in|remarks|testimony|address|motion|"
    r"housing-policy|questioning|messages?|messaging|rhetoric|language|framing|emphasis|"
    r"priorities|concerns?|thinking|case|line|pitch|commentary)"
)
_POSSESSIVE_AFTER = re.compile(r"^(?:'s|s'|')\s+(?P<noun>[\w-]+(?:\s+in)?)", flags=_FLAGS)
_MODIFIER_BEFORE = re.compile(r"\b(?:the|a|an)\s+$", flags=_FLAGS)
_LOWER_WORD_AFTER = re.compile(r"^\s+[a-z]")
_SPEECH_AFTER = re.compile(
    r"^(?:'s|s')?\s+(?:say|said|says|spoke|speak|argue|argued|raise|raised|state|stated|"
    r"mention|mentioned|talk|talked|claim|claimed|explain|explained|describe|described|"
    r"frame|framed|give|gave|oppose|opposed|support|supported|assess|position|"
    r"characteri[sz]e|emphasi[sz]e|criticis\w*|respond\w*|ask\w*|vote|voted|think|"
    r"thinks|write|wrote|identify|identified|been|ever|explicitly|on|about)\b",
    flags=_FLAGS,
)
# Several searched speakers in a comparison become evidence lanes, not one filter.
LANE_CUE = re.compile(
    r"\b(?:compar\w*|contrast\w*|differ\w*|versus|vs\.?|each|agree\w*|disagree\w*|both|"
    r"part ways|in common|and what (?:has|have|did|does)|respond\w* to each other)\b",
    flags=_FLAGS,
)
ROLE_REFERENCE = re.compile(
    r"\bthe\s+(?:prime minister|deputy prime minister|treasurer|opposition leader|leader of "
    r"the opposition|deputy leader|minister for \w+|shadow \w+|speaker|president|"
    r"member for \w+|senator for|senators? from|independent senator|crossbench senator)\b",
    flags=_FLAGS,
)
# Who held an office from each date, for "the Opposition Leader"-style references.
# Update when an office changes hands.
OFFICE_HOLDERS: dict[str, tuple[tuple[date, str], ...]] = {
    "prime minister": ((date(2022, 5, 23), "Anthony Albanese"),),
    "deputy prime minister": ((date(2022, 5, 23), "Richard Marles"),),
    "treasurer": ((date(2022, 6, 1), "Jim Chalmers"),),
    "opposition leader": ((date(2022, 5, 30), "Peter Dutton"), (date(2025, 5, 13), "Sussan Ley")),
    "foreign minister": ((date(2022, 5, 23), "Penny Wong"),),
}
_OFFICE_ALIASES = {
    "leader of the opposition": "opposition leader",
    "minister for foreign affairs": "foreign minister",
    "foreign affairs minister": "foreign minister",
    "pm": "prime minister",
}
_OFFICE = re.compile(
    r"\bthe\s+(?P<office>"
    + "|".join(sorted((*OFFICE_HOLDERS, *_OFFICE_ALIASES), key=len, reverse=True))
    + r")\b(?!\s+(?:for|of)\b)",
    flags=_FLAGS,
)
_STATES = {
    "act": "Australian Capital Territory",
    "australian capital territory": "Australian Capital Territory",
    "nt": "Northern Territory",
    "northern territory": "Northern Territory",
    "nsw": "New South Wales",
    "new south wales": "New South Wales",
    "vic": "Victoria",
    "victoria": "Victoria",
    "qld": "Queensland",
    "queensland": "Queensland",
    "wa": "Western Australia",
    "western australia": "Western Australia",
    "sa": "South Australia",
    "south australia": "South Australia",
    "tas": "Tasmania",
    "tasmania": "Tasmania",
}
_SENATOR_FOR = re.compile(
    r"\bthe\s+(?:(?P<desc>independent|crossbench|greens?|labor|liberal|nationals?|one nation)\s+)?"
    r"senator\s+(?:for|from)\s+(?:the\s+)?(?P<state>"
    + "|".join(sorted(_STATES, key=len, reverse=True))
    + r")\b(?P<rest>[^?.;]*)",
    flags=_FLAGS,
)
_MAJOR_PARTIES = frozenset({"ALP", "LP", "LNP", "NATS", "CLP"})
_PARTY_CODES = {
    "greens": {"AG"},
    "green": {"AG"},
    "labor": {"ALP"},
    "liberal": {"LP", "LNP"},
    "nationals": {"NATS"},
    "national": {"NATS"},
    "one nation": {"ON", "PHON"},
}
_BILL_PHRASE = re.compile(
    r"\b(?:the|this|that)\s+(?P<words>(?:[\w()'\-]+\s+){1,8}?)bill\b(?:\s+(?P<year>(?:19|20)"
    r"\d{2}))?",
    flags=_FLAGS,
)
_DESCRIBED_BILL = re.compile(
    r"\bthe\s+bill\s+(?:to|for|that|which|guarantee\w*|banning|ban\w*|on|about|introduc\w*|"
    r"requir\w*|lett\w*|allow\w*|giv\w*|mak\w*|stop\w*|end\w*|creat\w*|establish\w*|"
    r"protect\w*|repeal\w*|scrap\w*|cut\w*|rais\w*|lower\w*)\b",
    flags=_FLAGS,
)
_NEGATED_BEFORE = re.compile(
    r"\b(?:not|other than|apart from|except|excluding|rather than|instead of)\s+(?:the\s+)?$",
    flags=_FLAGS,
)
# A named speech or document is a source to read, not a filter on speakers or bills.
SOURCE_DOCUMENT = re.compile(
    r"\b(?i:in|from|within)\s+(?:[A-Z][\w'\-]*\s+){1,3}?[A-Z][\w\-]*(?:'s|s')\s+(?:\w+\s+){0,2}"
    r"(?:speech|statement|remarks|contribution|address)\b|\b(?:similar to|same case as|"
    r"like)\s+(?:[A-Z][\w'\-]*\s+){0,3}[A-Z][\w\-]*(?:'s|s')\s+(?:\w+\s+){0,3}"
    r"(?:speech|statement|remarks|contribution|address)\b",
)
_GENERIC_BILL_WORDS = {"this", "that", "the", "same", "other", "new", "government", "a"}


@dataclass(frozen=True)
class _NameMatch:
    """One place a catalog member's name appears in a question."""

    start: int
    end: int
    canonical: str


class CatalogSpeakerStrategy:
    """Return the members a question asks to search, matched against the talker catalog."""

    name = "catalog_speakers"
    fields = frozenset({"speaker_names"})

    def __init__(self, talkers: Sequence[Talker]) -> None:
        """Index the catalog by surname for matching."""
        self._talkers = tuple(talkers)
        self._by_surname: dict[tuple[str, ...], list[Talker]] = defaultdict(list)
        # "Jacinta Price" for "Jacinta Nampijinpa Price": the last surname word counts only
        # after one of the member's first names.
        self._by_last_word: dict[tuple[str, ...], list[Talker]] = defaultdict(list)
        for talker in talkers:
            surname = _fold_tokens(talker.last_name)
            if surname:
                self._by_surname[surname].append(talker)
            if len(surname) > 1:
                self._by_last_word[surname[-1:]].append(talker)
        self._longest_surname = max((len(key) for key in self._by_surname), default=1)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return searched speaker names, or None when the question needs a fuller reading."""
        text = question.replace("\u2019", "'")
        if context is not None:
            return None
        if SOURCE_DOCUMENT.search(text):
            # The named speech is the scope (a document reference), not a speaker filter.
            return {"speaker_names": ()}
        described = self.described_members(text, reference_date)
        if described is None:
            return None
        names = self.find_names(text)
        speakers = described + [
            match.canonical for match in names if is_searched_speaker(text, match.start, match.end)
        ]
        speakers = list(dict.fromkeys(speakers))
        if speakers and len({match.canonical for match in names}) > 1 and LANE_CUE.search(text):
            return None
        return {"speaker_names": tuple(speakers)}

    def described_members(self, text: str, reference_date: date) -> list[str] | None:
        """Resolve offices and descriptions of members, or None when one cannot be resolved.

        "The Opposition Leader" maps to who held the office on the reference date;
        "the independent senator from the ACT" to the one member it describes.
        """
        members: list[str] = []
        remaining = text
        for match in _OFFICE.finditer(text):
            office = match["office"].casefold()
            holders = OFFICE_HOLDERS[_OFFICE_ALIASES.get(office, office)]
            held = [name for start, name in holders if start <= reference_date]
            canonical = self.canonical_name(held[-1]) if held else None
            if canonical is None:
                return None
            remaining = remaining.replace(match.group(0), " ")
            if is_searched_speaker(text, match.start(), match.end()):
                members.append(canonical)
        for match in _SENATOR_FOR.finditer(text):
            member = self._describe_senator(match)
            if member is None:
                return None
            members.append(member)
            remaining = remaining.replace(match.group(0), " ")
        if ROLE_REFERENCE.search(remaining):
            return None
        return members

    def _describe_senator(self, match: re.Match[str]) -> str | None:
        """Return the one senator for a state that the description fits, if exactly one does."""
        state = _STATES[match["state"].casefold()]
        description = " ".join(filter(None, [match["desc"], match["rest"]])).casefold()
        senators = [talker for talker in self._talkers if talker.electorate == state]
        if re.search(r"\b(?:independent|crossbench\w*)\b", description):
            senators = [talker for talker in senators if talker.party not in _MAJOR_PARTIES]
            if "independent" in description:
                senators = [talker for talker in senators if talker.party == "IND"]
        for word, codes in _PARTY_CODES.items():
            if re.search(r"\b" + word + r"\b", description):
                senators = [talker for talker in senators if talker.party in codes]
                break
        return _display_name(senators[0]) if len(senators) == 1 else None

    def canonical_name(self, written: str) -> str | None:
        """Map a written name to one catalog member, its surname if ambiguous, or None."""
        matches = self.find_names(written)
        return matches[0].canonical if len(matches) == 1 else None

    def find_names(self, text: str) -> list[_NameMatch]:
        """Find every catalog member named in the text, with honorifics and first names."""
        tokens = [
            (match.start(), _strip_possessive(match.group(0)), match.group(0))
            for match in _NAME_TOKEN.finditer(text)
        ]
        found: list[_NameMatch] = []
        index = 0
        while index < len(tokens):
            match = self._match_at(text, tokens, index)
            if match is None:
                alias = NAME_ALIASES.get(tokens[index][1].casefold())
                if alias is not None:
                    start = tokens[index][0]
                    found.append(_NameMatch(start, start + len(tokens[index][1]), alias))
                index += 1
                continue
            found.append(match[0])
            index = match[1]
        return found

    def _match_at(
        self,
        text: str,
        tokens: list[tuple[int, str, str]],
        index: int,
    ) -> tuple[_NameMatch, int] | None:
        """Match the longest catalog surname starting at a token, with any first name before."""
        for width in range(min(self._longest_surname, len(tokens) - index), 0, -1):
            words = tuple(token[1].casefold() for token in tokens[index : index + width])
            talkers = self._by_surname.get(words, [])
            first = tokens[index - 1][1].casefold() if index > 0 else ""
            with_first = [
                talker
                for talker in [*talkers, *self._by_last_word.get(words, [])]
                if first in _fold_tokens(talker.first_name)
            ]
            if not talkers and not with_first:
                continue
            written = tokens[index][1]
            if not written[:1].isupper() and not text.islower():
                return None
            start = tokens[index][0]
            end_token = tokens[index + width - 1]
            end = end_token[0] + len(end_token[1])
            honorific = first in _HONORIFICS
            if with_first:
                start = tokens[index - 1][0]
                candidates = with_first
            else:
                if index > 0 and tokens[index - 1][1][:1].isupper() and not honorific:
                    # "Black Summer" or "Murray-Darling": a capitalised word before a
                    # surname that is not one of that member's names.
                    previous_start = tokens[index - 1][0]
                    if previous_start > 0 and not re.search(r"[.?!]\s*$", text[:previous_start]):
                        return None
                candidates = talkers
            canonical = (
                _display_name(candidates[0])
                if len({talker.id for talker in candidates}) == 1
                else " ".join(token[1] for token in tokens[index : index + width])
            )
            return _NameMatch(start, end, canonical), index + width
        return None


def is_searched_speaker(text: str, start: int, end: int) -> bool:
    """Decide whether the name at text[start:end] is a speaker to search or a mention."""
    before = text[:start]
    after = text[end:]
    if _EXCLUSION_BEFORE.search(before):
        return False
    possessive = _POSSESSIVE_AFTER.match(after)
    if possessive is not None:
        own = re.fullmatch(_OWN_SPEECH_NOUNS, possessive.group("noun"), flags=_FLAGS)
        if not own:
            return False
    if _MENTION_BEFORE.search(before):
        return False
    return not (
        _MODIFIER_BEFORE.search(before)
        and _LOWER_WORD_AFTER.match(after)
        and not _SPEECH_AFTER.match(after)
    )


class CatalogBillStrategy:
    """Return the bills a question names, matched against the bill catalog."""

    name = "catalog_bills"
    fields = frozenset({"bill_names"})

    def __init__(self, bills: Sequence[Bill]) -> None:
        """Index full titles, and titles without their year, for direct matching."""
        self._bills = tuple(bills)
        titles: dict[str, set[str]] = defaultdict(set)
        for bill in bills:
            titles[_fold(bill.name)].add(bill.name)
            without_year = re.sub(
                r"\s+(?:19|20)\d{2}(?:\s+\[no\.\s*\d+\])?$",
                "",
                bill.name,
                flags=_FLAGS,
            )
            titles[_fold(without_year)].add(bill.name)
        self._titles = sorted(titles.items(), key=lambda item: len(item[0]), reverse=True)

    def extract(
        self,
        question: str,
        *,
        reference_date: date,
        context: MetadataFilterContext | None = None,
        page_context: PageContextPrompt | None = None,
    ) -> Mapping[str, Any] | None:
        """Return bill names, or None when a bill is named or described but not found."""
        if context is not None:
            return None
        if SOURCE_DOCUMENT.search(question.replace("\u2019", "'")):
            return {"bill_names": ()}
        names: list[str] = []
        if _DESCRIBED_BILL.search(question):
            candidates = self.described_bills(question)
            if not candidates:
                return None
            if len(candidates) > 1:
                # Several bills fit: the clarification question asks which one.
                return {"bill_names": ()}
            names.append(candidates[0])
        titled, taken = self._full_titles(question)
        names.extend(titled)
        for match in _BILL_PHRASE.finditer(question):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            words = match.group("words").split()
            if all(word.casefold() in _GENERIC_BILL_WORDS for word in words):
                continue
            if _NEGATED_BEFORE.search(question[: match.start()]):
                continue
            named = self._phrase_bill(words, match.group("year") or "")
            if named is None:
                return None
            names.append(named)
        return {"bill_names": tuple(dict.fromkeys(names))}

    def canonical_name(self, written: str) -> str | None:
        """Map a written bill reference to one catalog title, or None when it is unclear."""
        exact = [names for title, names in self._titles if title == _fold(written)]
        if exact and len(exact[0]) == 1:
            return next(iter(exact[0]))
        matches = sorted(set(matching_bills(written.strip(), self._bills).values()))
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        # A short name matches the principal bill and its consequential or levy bills;
        # the principal bill has the fewest words.
        by_length = sorted(matches, key=lambda name: len(_fold(name).split()))
        if len(_fold(by_length[0]).split()) < len(_fold(by_length[1]).split()):
            return by_length[0]
        return None

    def described_bills(self, question: str) -> list[str]:
        """Return the bills a description fits best: one when it is clear, several when not.

        "The bill guaranteeing three days of childcare" shares most of its words with
        one title. When the next-best title shares nearly as many ("the bill to
        scrap net zero" against Scrap Net Zero and Repeal Net Zero), every close
        title comes back, so the caller can ask which was meant.
        """
        match = _DESCRIBED_BILL.search(question)
        if match is None:
            return []
        clause = re.split(r"[?.!,;]", question[match.start() :], maxsplit=1)[0]
        wanted = _stems(clause)
        if not wanted:
            return []
        scored: dict[str, int] = {}
        for bill in self._bills:
            score = len(wanted & _stems(bill.name))
            if score:
                scored[bill.name] = max(score, scored.get(bill.name, 0))
        if not scored:
            return []
        best = max(scored.values())
        close = sorted(name for name, score in scored.items() if score >= best - 1)
        if best < 2:
            return []
        if len(close) == 1:
            return close
        return sorted(close, key=lambda name: (-scored[name], name))[:_MAX_CANDIDATES]

    def _phrase_bill(self, words: list[str], year: str) -> str | None:
        """Resolve "the ... bill" from its longest tail that names one catalog bill."""
        for start in range(len(words)):
            tail = words[start:]
            if all(word.casefold() in _GENERIC_BILL_WORDS for word in tail):
                return None
            named = self.canonical_name(" ".join([*tail, "bill", year]).strip())
            if named is not None:
                return named
        return None

    def _full_titles(self, question: str) -> tuple[list[str], list[tuple[int, int]]]:
        """Find catalog titles written out in full, skipping negated ones."""
        folded = _fold(question)
        names: list[str] = []
        taken: list[tuple[int, int]] = []
        for title, canonical in self._titles:
            for match in re.finditer(r"\b" + re.escape(title) + r"\b", folded):
                span = match.span()
                if any(span[0] < end and start < span[1] for start, end in taken):
                    continue
                taken.append(span)
                if len(canonical) != 1 or _NEGATED_BEFORE.search(folded[: span[0]]):
                    continue
                names.append(next(iter(canonical)))
        return names, taken


_MAX_CANDIDATES = 4
_DESCRIPTION_STOPWORDS = frozenset(
    {
        "the",
        "bill",
        "bills",
        "to",
        "for",
        "that",
        "which",
        "of",
        "and",
        "on",
        "about",
        "a",
        "an",
        "in",
        "act",
        "amendment",
        "amendments",
        "legislation",
        "other",
        "measures",
        "no",
        "with",
        "by",
        "is",
        "was",
        "what",
        "did",
        "members",
        "say",
        "said",
    },
)


def _stems(text: str) -> frozenset[str]:
    """Reduce text to rough word stems, so "guaranteeing" meets "Guarantee"."""
    stems = set()
    for word in re.findall(r"[a-z0-9]+", text.casefold()):
        if word in _DESCRIPTION_STOPWORDS or re.fullmatch(r"(?:19|20)\d{2}", word):
            continue
        if word.endswith("s") and len(word) > 3:
            word = word[:-1]
        stems.add(word[:5])
    return frozenset(stems)


def _display_name(talker: Talker) -> str:
    """Write a member as their first given name and surname."""
    first = talker.first_name.split()[0] if talker.first_name.strip() else ""
    return f"{first} {talker.last_name}".strip()


def _strip_possessive(token: str) -> str:
    """Drop a trailing possessive so "Haines's" matches "Haines"."""
    return re.sub(r"(?:'s|')$", "", token)


def _fold_tokens(text: str) -> tuple[str, ...]:
    """Case-fold a name into its words."""
    return tuple(word.casefold() for word in _NAME_TOKEN.findall(text.replace("\u2019", "'")))


def _fold(text: str) -> str:
    """Case-fold text and collapse whitespace, keeping positions stable for searching."""
    return text.casefold().replace("\u2019", "'")
