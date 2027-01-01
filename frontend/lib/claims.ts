import { BLOC_ORDER, partyBloc, type PartyBloc } from "./billSummary";
import {
  asArray,
  asNullableString,
  asNumber,
  asRecord,
  asString,
  asStringArray,
  queryString,
} from "./explore";

/** Claim search: response parsing and presentation logic, kept free of React. */

export interface ClaimFilters {
  talker_ids: string[];
  parties: string[];
  kind: string | null;
  date_from: string | null;
  date_to: string | null;
  include_reported: boolean;
}

export interface FoundClaim {
  claim_id: string;
  speech_id: string;
  part_id: string;
  start_char: number;
  end_char: number;
  quote: string;
  restated: string;
  kind: string;
  voice: string;
  reported_holder: string | null;
  date: string;
  talker_id: string;
  speaker_name: string | null;
  party: string | null;
  house: string;
  chamber: string;
  debate_title: string | null;
}

export interface QuarterCount {
  quarter: string;
  party: string | null;
  claim_count: number;
}

export interface ClaimSearch {
  question: string;
  topic: string;
  filters: ClaimFilters;
  notes: string[];
  sort: string;
  items: FoundClaim[];
  page: number;
  page_size: number;
  total: number;
  speech_count: number;
  timeline: QuarterCount[];
}

export interface Choice {
  value: string;
  label: string;
}

export interface ClaimOptions {
  speakers: Choice[];
  parties: Choice[];
  claim_count: number;
  speeches_read: number;
  speeches_saved: number;
}

export const KIND_OPTIONS: Choice[] = [
  { value: "commitment", label: "Commitments" },
  { value: "position", label: "Positions" },
  { value: "argument", label: "Arguments" },
];

export const SORT_OPTIONS: Choice[] = [
  { value: "relevance", label: "Best match" },
  { value: "oldest", label: "Oldest first" },
  { value: "newest", label: "Newest first" },
];

/** Validate one page of claims and how the question was read. */
export function parseClaimSearch(value: unknown): ClaimSearch {
  const search = asRecord(value, "claim search");
  const reading = asRecord(search.reading, "reading");
  const filters = asRecord(reading.filters, "filters");
  return {
    question: asString(search.question, "question"),
    topic: asString(reading.topic, "topic"),
    filters: {
      talker_ids: asStringArray(filters.talker_ids, "talker_ids"),
      parties: asStringArray(filters.parties, "parties"),
      kind: asNullableString(filters.kind, "kind"),
      date_from: asNullableString(filters.date_from, "date_from"),
      date_to: asNullableString(filters.date_to, "date_to"),
      include_reported: filters.include_reported === true,
    },
    notes: asStringArray(reading.notes, "notes"),
    sort: asString(search.sort, "sort"),
    items: asArray(search.items, "items").map(parseClaim),
    page: asNumber(search.page, "page"),
    page_size: asNumber(search.page_size, "page_size"),
    total: asNumber(search.total, "total"),
    speech_count: asNumber(search.speech_count, "speech_count"),
    timeline: asArray(search.timeline, "timeline").map((entry) => {
      const count = asRecord(entry, "timeline count");
      return {
        quarter: asString(count.quarter, "quarter"),
        party: asNullableString(count.party, "party"),
        claim_count: asNumber(count.claim_count, "claim_count"),
      };
    }),
  };
}

/** Validate one quoted claim. */
function parseClaim(value: unknown): FoundClaim {
  const claim = asRecord(value, "claim");
  return {
    claim_id: asString(claim.claim_id, "claim_id"),
    speech_id: asString(claim.speech_id, "speech_id"),
    part_id: asString(claim.part_id, "part_id"),
    start_char: asNumber(claim.start_char, "start_char"),
    end_char: asNumber(claim.end_char, "end_char"),
    quote: asString(claim.quote, "quote"),
    restated: asString(claim.restated, "restated"),
    kind: asString(claim.kind, "kind"),
    voice: asString(claim.voice, "voice"),
    reported_holder: asNullableString(claim.reported_holder, "reported_holder"),
    date: asString(claim.date, "date"),
    talker_id: asString(claim.talker_id, "talker_id"),
    speaker_name: asNullableString(claim.speaker_name, "speaker_name"),
    party: asNullableString(claim.party, "party"),
    house: asString(claim.house, "house"),
    chamber: asString(claim.chamber, "chamber"),
    debate_title: asNullableString(claim.debate_title, "debate_title"),
  };
}

/** Validate the filter values in use and how much has been read. */
export function parseClaimOptions(value: unknown): ClaimOptions {
  const options = asRecord(value, "claim options");
  return {
    speakers: asArray(options.speakers, "speakers").map(parseChoice),
    parties: asArray(options.parties, "parties").map(parseChoice),
    claim_count: asNumber(options.claim_count, "claim_count"),
    speeches_read: asNumber(options.speeches_read, "speeches_read"),
    speeches_saved: asNumber(options.speeches_saved, "speeches_saved"),
  };
}

/** Validate one filter value and its label. */
function parseChoice(value: unknown): Choice {
  const choice = asRecord(value, "filter choice");
  return {
    value: asString(choice.value, "value"),
    label: asString(choice.label, "label"),
  };
}

/** Write filters as URL values, marked so they are used instead of re-reading the question. */
export function filterValues(
  search: Pick<ClaimSearch, "question" | "filters" | "sort">,
): Record<string, string | undefined> {
  const { filters } = search;
  return {
    question: search.question,
    filtered: "1",
    speaker: filters.talker_ids.join(","),
    party: filters.parties.join(","),
    kind: filters.kind ?? undefined,
    date_from: filters.date_from ?? undefined,
    date_to: filters.date_to ?? undefined,
    reported: filters.include_reported ? "1" : undefined,
    sort: search.sort,
  };
}

/** Offer several chosen values as one extra option, because a dropdown holds only one. */
export function withChosen(choices: Choice[], chosen: string[]): Choice[] {
  const value = chosen.join(",");
  if (value === "" || choices.some((choice) => choice.value === value)) {
    return choices;
  }
  return [{ value, label: choiceLabels(choices, chosen) }, ...choices];
}

/** Name chosen values for a reader. */
export function choiceLabels(choices: Choice[], chosen: string[]): string {
  return chosen
    .map((value) => choices.find((choice) => choice.value === value)?.label ?? value)
    .join(" and ");
}

export interface Quarter {
  key: string;
  label: string;
  date_from: string;
  date_to: string;
  total: number;
  blocs: { bloc: PartyBloc; count: number }[];
}

/** Lay claims out quarter by quarter, keeping quarters with none so gaps show. */
export function quarters(timeline: QuarterCount[]): Quarter[] {
  if (timeline.length === 0) {
    return [];
  }
  const keys = timeline.map((count) => count.quarter).sort();
  const last = keys[keys.length - 1];
  const result: Quarter[] = [];
  let [year, quarter] = keys[0].split("-Q").map(Number);
  for (let key = keys[0]; key <= last; key = `${year}-Q${quarter}`) {
    const counts = timeline.filter((count) => count.quarter === key);
    const blocs = BLOC_ORDER.map((bloc) => ({
      bloc,
      count: counts
        .filter((count) => partyBloc(count.party) === bloc)
        .reduce((total, count) => total + count.claim_count, 0),
    })).filter((entry) => entry.count > 0);
    const from = new Date(Date.UTC(year, quarter * 3 - 3, 1));
    const to = new Date(Date.UTC(year, quarter * 3, 0));
    result.push({
      key,
      label: quarterLabel(key),
      date_from: from.toISOString().slice(0, 10),
      date_to: to.toISOString().slice(0, 10),
      total: blocs.reduce((total, entry) => total + entry.count, 0),
      blocs,
    });
    [year, quarter] = quarter === 4 ? [year + 1, 1] : [year, quarter + 1];
  }
  return result;
}

const QUARTER_MONTHS = ["Jan–Mar", "Apr–Jun", "Jul–Sep", "Oct–Dec"];

/** Name a quarter by its months, such as "Jul–Sep 2025". */
export function quarterLabel(key: string): string {
  const [year, quarter] = key.split("-Q");
  return `${QUARTER_MONTHS[Number(quarter) - 1]} ${year}`;
}

/** Find the quarter a day falls in. */
export function quarterOf(date: string): string {
  return `${date.slice(0, 4)}-Q${Math.ceil(Number(date.slice(5, 7)) / 3)}`;
}

/** Link to the speech, opened at the quoted words. */
export function quoteHref(claim: FoundClaim): string {
  const place = queryString({
    part: claim.part_id,
    start: claim.start_char,
    end: claim.end_char,
  });
  return `/speeches/${encodeURIComponent(claim.speech_id)}${place}#quote`;
}

export interface QuoteSplit {
  before: string;
  quote: string;
  after: string;
}

/** Split a part around a quote, or return null when the offsets don't fit it. */
export function splitQuote(content: string, start: string, end: string): QuoteSplit | null {
  // The API counts whole characters, but JavaScript counts some characters as two.
  const characters = Array.from(content);
  const from = start === "" ? NaN : Number(start);
  const to = end === "" ? NaN : Number(end);
  if (
    !Number.isInteger(from) ||
    !Number.isInteger(to) ||
    from < 0 ||
    to <= from ||
    to > characters.length
  ) {
    return null;
  }
  return {
    before: characters.slice(0, from).join(""),
    quote: characters.slice(from, to).join(""),
    after: characters.slice(to).join(""),
  };
}
