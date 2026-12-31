const DEFAULT_API_BASE_URL = "http://127.0.0.1:5000";

export interface SpeechSummary {
  speech_id: string;
  debate_id: string;
  date: string;
  house: string;
  chamber: string;
  debate_category: string;
  debate_titles: string[];
  bill_ids: string[];
  talker_id: string;
  speaker_name: string | null;
  party: string | null;
  electorate: string | null;
  opening_text: string;
  part_count: number;
  interjection_count: number;
}

export interface SpeechPart {
  part_id: string;
  part_seq: number;
  speech_part_type: string;
  talker_id: string | null;
  speaker_name: string | null;
  party: string | null;
  electorate: string | null;
  content: string;
}

export interface SpeechRecord {
  speech_id: string;
  debate_id: string;
  date: string;
  house: string;
  chamber: string;
  debate_category: string;
  debate_titles: string[];
  bill_ids: string[];
  talker_id: string;
  speaker_name: string | null;
  party: string | null;
  electorate: string | null;
  parts: SpeechPart[];
}

export interface Page<T> {
  items: T[];
  page: number;
  page_size: number;
  total: number;
}

export interface SpeakerRecord {
  talker_id: string;
  speaker_name: string;
  party: string | null;
  electorate: string | null;
  house: string | null;
  speech_count: number;
  interjection_count: number;
  latest_date: string | null;
}

export interface BillRecord {
  bill_id: string;
  associated_debate_title: string | null;
  speech_count: number;
  speaker_count: number;
  sitting_day_count: number;
  latest_date: string | null;
}

export interface PartyCount {
  party: string;
  speech_count: number;
}

export interface CorpusOverview {
  speech_count: number;
  speaker_count: number;
  sitting_day_count: number;
  bill_count: number;
  first_date: string | null;
  latest_date: string | null;
  party_counts: PartyCount[];
}

export interface FilterOptions {
  parties: string[];
  electorates: string[];
  houses: string[];
  categories: string[];
}

/** Fetch and validate one dashboard API response from the Python service. */
export async function fetchExplore<T>(
  path: string,
  parse: (value: unknown) => T,
): Promise<T> {
  return parse(await fetchPayload(`/api/explore/${path}`));
}

/** Fetch a JSON payload from the Python service, raising its message on failure. */
export async function fetchPayload(path: string): Promise<unknown> {
  const apiBaseUrl =
    process.env.COMPLETION_API_BASE_URL ?? DEFAULT_API_BASE_URL;
  const response = await fetch(new URL(path, apiBaseUrl), {
    cache: "no-store",
  });

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The speech browser returned an unreadable response.");
  }

  if (!response.ok) {
    throw new ApiError(exploreErrorMessage(payload, response.status), response.status);
  }

  return payload;
}

/** A failed request, with the status that says why. */
export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
  }
}

/** Serialize non-empty page filters into a URL query string. */
export function queryString(
  values: Record<string, string | number | undefined>,
): string {
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(values)) {
    if (value !== undefined && String(value).trim() !== "") {
      params.set(key, String(value));
    }
  }
  const query = params.toString();
  return query ? `?${query}` : "";
}

/** Validate a page of speech summaries returned by the browse API. */
export function parseSpeechPage(value: unknown): Page<SpeechSummary> {
  return parsePage(value, parseSpeechSummary);
}

/** Validate one speech summary returned by the browse API. */
export function parseSpeechSummary(value: unknown): SpeechSummary {
  const item = asRecord(value, "speech");
  return {
    ...parseSpeechHeader(item),
    opening_text: asString(item.opening_text, "opening_text"),
    part_count: asNumber(item.part_count, "part_count"),
    interjection_count: asNumber(item.interjection_count, "interjection_count"),
  };
}

/** Validate one whole speech, with its ordered parts, returned by the browse API. */
export function parseSpeech(value: unknown): SpeechRecord {
  const item = asRecord(value, "speech");
  if (!Array.isArray(item.parts)) {
    throw new Error("The speech browser returned invalid parts.");
  }
  return {
    ...parseSpeechHeader(item),
    parts: item.parts.map(parseSpeechPart),
  };
}

/** Validate one ordered speech part and the talker who said it. */
export function parseSpeechPart(value: unknown): SpeechPart {
  const item = asRecord(value, "speech part");
  return {
    part_id: asString(item.part_id, "part_id"),
    part_seq: asNumber(item.part_seq, "part_seq"),
    speech_part_type: asString(item.speech_part_type, "speech_part_type"),
    talker_id: asNullableString(item.talker_id, "talker_id"),
    speaker_name: asNullableString(item.speaker_name, "speaker_name"),
    party: asNullableString(item.party, "party"),
    electorate: asNullableString(item.electorate, "electorate"),
    content: asString(item.content, "content"),
  };
}

/** Read the speaker and debate context shared by speech summaries and whole speeches. */
function parseSpeechHeader(item: Record<string, unknown>) {
  return {
    speech_id: asString(item.speech_id, "speech_id"),
    debate_id: asString(item.debate_id, "debate_id"),
    date: asString(item.date, "date"),
    house: asString(item.house, "house"),
    chamber: asString(item.chamber, "chamber"),
    debate_category: asString(item.debate_category, "debate_category"),
    debate_titles: asStringArray(item.debate_titles, "debate_titles"),
    bill_ids: asStringArray(item.bill_ids, "bill_ids"),
    talker_id: asString(item.talker_id, "talker_id"),
    speaker_name: asNullableString(item.speaker_name, "speaker_name"),
    party: asNullableString(item.party, "party"),
    electorate: asNullableString(item.electorate, "electorate"),
  };
}

/** Validate a page of speakers returned by the browse API. */
export function parseSpeakerPage(value: unknown): Page<SpeakerRecord> {
  return parsePage(value, parseSpeaker);
}

/** Validate one speaker record returned by the browse API. */
export function parseSpeaker(value: unknown): SpeakerRecord {
  const item = asRecord(value, "speaker");
  return {
    talker_id: asString(item.talker_id, "talker_id"),
    speaker_name: asString(item.speaker_name, "speaker_name"),
    party: asNullableString(item.party, "party"),
    electorate: asNullableString(item.electorate, "electorate"),
    house: asNullableString(item.house, "house"),
    speech_count: asNumber(item.speech_count, "speech_count"),
    interjection_count: asNumber(item.interjection_count, "interjection_count"),
    latest_date: asNullableString(item.latest_date, "latest_date"),
  };
}

/** Validate a page of bills returned by the browse API. */
export function parseBillPage(value: unknown): Page<BillRecord> {
  return parsePage(value, parseBill);
}

/** Validate one bill reference returned by the browse API. */
export function parseBill(value: unknown): BillRecord {
  const item = asRecord(value, "bill");
  return {
    bill_id: asString(item.bill_id, "bill_id"),
    associated_debate_title: asNullableString(
      item.associated_debate_title,
      "associated_debate_title",
    ),
    speech_count: asNumber(item.speech_count, "speech_count"),
    speaker_count: asNumber(item.speaker_count, "speaker_count"),
    sitting_day_count: asNumber(item.sitting_day_count, "sitting_day_count"),
    latest_date: asNullableString(item.latest_date, "latest_date"),
  };
}

/** Validate the current corpus overview response. */
export function parseOverview(value: unknown): CorpusOverview {
  const item = asRecord(value, "overview");
  if (!Array.isArray(item.party_counts)) {
    throw new Error("The speech browser returned invalid party counts.");
  }
  return {
    speech_count: asNumber(item.speech_count, "speech_count"),
    speaker_count: asNumber(item.speaker_count, "speaker_count"),
    sitting_day_count: asNumber(item.sitting_day_count, "sitting_day_count"),
    bill_count: asNumber(item.bill_count, "bill_count"),
    first_date: asNullableString(item.first_date, "first_date"),
    latest_date: asNullableString(item.latest_date, "latest_date"),
    party_counts: item.party_counts.map((party) => {
      const record = asRecord(party, "party count");
      return {
        party: asString(record.party, "party"),
        speech_count: asNumber(record.speech_count, "speech_count"),
      };
    }),
  };
}

/** Validate available metadata filters. */
export function parseFilterOptions(value: unknown): FilterOptions {
  const item = asRecord(value, "filter options");
  return {
    parties: asStringArray(item.parties, "parties"),
    electorates: asStringArray(item.electorates, "electorates"),
    houses: asStringArray(item.houses, "houses"),
    categories: asStringArray(item.categories, "categories"),
  };
}

/** Validate pagination metadata and parse every item with its response parser. */
function parsePage<T>(
  value: unknown,
  parseItem: (item: unknown) => T,
): Page<T> {
  const page = asRecord(value, "page");
  if (!Array.isArray(page.items)) {
    throw new Error("The speech browser returned an invalid result page.");
  }
  return {
    items: page.items.map(parseItem),
    page: asNumber(page.page, "page"),
    page_size: asNumber(page.page_size, "page_size"),
    total: asNumber(page.total, "total"),
  };
}

/** Require a JSON object before reading a response's named fields. */
export function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`The speech browser returned an invalid ${label}.`);
  }
  return value as Record<string, unknown>;
}

/** Read one required string field from a validated API object. */
export function asString(value: unknown, field: string): string {
  if (typeof value !== "string") {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read a nullable string field from a validated API object. */
export function asNullableString(value: unknown, field: string): string | null {
  if (value !== null && typeof value !== "string") {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read one finite numeric field from a validated API object. */
export function asNumber(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read a string array field from a validated API object. */
export function asStringArray(value: unknown, field: string): string[] {
  if (!Array.isArray(value) || !value.every((item) => typeof item === "string")) {
    throw new Error(`The speech browser returned invalid ${field}.`);
  }
  return value;
}

/** Convert an API error payload into a user-facing dashboard message. */
function exploreErrorMessage(value: unknown, status: number): string {
  const payload = asRecord(value, "error response");
  if (typeof payload.detail === "string") {
    return payload.detail;
  }
  return `The speech browser request failed (HTTP ${status}).`;
}

export interface BillSitting {
  date: string;
  house: string;
  chamber: string;
  speech_count: number;
  speaker_count: number;
}

export interface BillPartyShare {
  party: string | null;
  speech_count: number;
  speaker_count: number;
  word_count: number;
}

export interface BillSpeaker {
  talker_id: string;
  speaker_name: string;
  party: string | null;
  speech_count: number;
  word_count: number;
  interjections_made: number;
  interjections_received: number;
  first_date: string;
  latest_date: string;
}

export interface BillStage {
  title: string;
  speech_count: number;
  first_date: string;
  latest_date: string;
}

export interface InterjectionFlow {
  from_party: string;
  to_party: string;
  count: number;
}

export interface BillDebateSummary {
  bill_id: string;
  word_count: number;
  interjection_count: number;
  sittings: BillSitting[];
  parties: BillPartyShare[];
  speakers: BillSpeaker[];
  stages: BillStage[];
  interjections: InterjectionFlow[];
}

/** Validate where, when, and by whom a bill was debated. */
export function parseBillDebateSummary(value: unknown): BillDebateSummary {
  const item = asRecord(value, "bill summary");
  return {
    bill_id: asString(item.bill_id, "bill_id"),
    word_count: asNumber(item.word_count, "word_count"),
    interjection_count: asNumber(item.interjection_count, "interjection_count"),
    sittings: asArray(item.sittings, "sittings").map((entry) => {
      const sitting = asRecord(entry, "sitting");
      return {
        date: asString(sitting.date, "date"),
        house: asString(sitting.house, "house"),
        chamber: asString(sitting.chamber, "chamber"),
        speech_count: asNumber(sitting.speech_count, "speech_count"),
        speaker_count: asNumber(sitting.speaker_count, "speaker_count"),
      };
    }),
    parties: asArray(item.parties, "parties").map(parsePartyShare),
    speakers: asArray(item.speakers, "speakers").map(parseSpeakerShare),
    stages: asArray(item.stages, "stages").map((entry) => {
      const stage = asRecord(entry, "debate stage");
      return {
        title: asString(stage.title, "title"),
        speech_count: asNumber(stage.speech_count, "speech_count"),
        first_date: asString(stage.first_date, "first_date"),
        latest_date: asString(stage.latest_date, "latest_date"),
      };
    }),
    interjections: asArray(item.interjections, "interjections").map(parseInterjectionFlow),
  };
}

/** Validate one party's share of a set of speeches. */
function parsePartyShare(value: unknown): BillPartyShare {
  const party = asRecord(value, "party share");
  return {
    party: asNullableString(party.party, "party"),
    speech_count: asNumber(party.speech_count, "speech_count"),
    speaker_count: asNumber(party.speaker_count, "speaker_count"),
    word_count: asNumber(party.word_count, "word_count"),
  };
}

/** Validate one member's words and interruptions in a set of speeches. */
function parseSpeakerShare(value: unknown): BillSpeaker {
  const speaker = asRecord(value, "speaker share");
  return {
    talker_id: asString(speaker.talker_id, "talker_id"),
    speaker_name: asString(speaker.speaker_name, "speaker_name"),
    party: asNullableString(speaker.party, "party"),
    speech_count: asNumber(speaker.speech_count, "speech_count"),
    word_count: asNumber(speaker.word_count, "word_count"),
    interjections_made: asNumber(speaker.interjections_made, "interjections_made"),
    interjections_received: asNumber(speaker.interjections_received, "interjections_received"),
    first_date: asString(speaker.first_date, "first_date"),
    latest_date: asString(speaker.latest_date, "latest_date"),
  };
}

/** Validate a count of interjections from one party on another's speeches. */
function parseInterjectionFlow(value: unknown): InterjectionFlow {
  const flow = asRecord(value, "interjection flow");
  return {
    from_party: asString(flow.from_party, "from_party"),
    to_party: asString(flow.to_party, "to_party"),
    count: asNumber(flow.count, "count"),
  };
}

export interface PartyWords {
  party: string | null;
  word_count: number;
}

export interface SittingSpeech {
  speech_id: string;
  house: string;
  chamber: string;
  debate_category: string;
  title: string;
  talker_id: string;
  speaker_name: string;
  party: string | null;
  word_count: number;
  interjection_count: number;
}

export interface SittingDebate {
  debate_id: string;
  house: string;
  chamber: string;
  debate_category: string;
  title: string;
  topics: string[];
  bill_ids: string[];
  speech_count: number;
  speaker_count: number;
  word_count: number;
  interjection_count: number;
  parties: PartyWords[];
  division_count: number;
}

export interface SittingChamber {
  house: string;
  chamber: string;
  debate_count: number;
  speech_count: number;
  speaker_count: number;
  word_count: number;
  interjection_count: number;
}

export interface SittingDaySummary {
  date: string;
  previous_date: string | null;
  next_date: string | null;
  speech_count: number;
  speaker_count: number;
  word_count: number;
  interjection_count: number;
  bill_ids: string[];
  chambers: SittingChamber[];
  debates: SittingDebate[];
  parties: BillPartyShare[];
  speakers: BillSpeaker[];
  interjections: InterjectionFlow[];
  liveliest_speeches: SittingSpeech[];
}

/** Validate what Parliament did on one sitting date. */
export function parseSittingDaySummary(value: unknown): SittingDaySummary {
  const item = asRecord(value, "sitting day summary");
  return {
    date: asString(item.date, "date"),
    previous_date: asNullableString(item.previous_date, "previous_date"),
    next_date: asNullableString(item.next_date, "next_date"),
    speech_count: asNumber(item.speech_count, "speech_count"),
    speaker_count: asNumber(item.speaker_count, "speaker_count"),
    word_count: asNumber(item.word_count, "word_count"),
    interjection_count: asNumber(item.interjection_count, "interjection_count"),
    bill_ids: asStringArray(item.bill_ids, "bill_ids"),
    chambers: asArray(item.chambers, "chambers").map((entry) => {
      const chamber = asRecord(entry, "chamber");
      return {
        house: asString(chamber.house, "house"),
        chamber: asString(chamber.chamber, "chamber"),
        debate_count: asNumber(chamber.debate_count, "debate_count"),
        speech_count: asNumber(chamber.speech_count, "speech_count"),
        speaker_count: asNumber(chamber.speaker_count, "speaker_count"),
        word_count: asNumber(chamber.word_count, "word_count"),
        interjection_count: asNumber(chamber.interjection_count, "interjection_count"),
      };
    }),
    debates: asArray(item.debates, "debates").map((entry) => {
      const debate = asRecord(entry, "debate");
      return {
        debate_id: asString(debate.debate_id, "debate_id"),
        house: asString(debate.house, "house"),
        chamber: asString(debate.chamber, "chamber"),
        debate_category: asString(debate.debate_category, "debate_category"),
        title: asString(debate.title, "title"),
        topics: asStringArray(debate.topics, "topics"),
        bill_ids: asStringArray(debate.bill_ids, "bill_ids"),
        speech_count: asNumber(debate.speech_count, "speech_count"),
        speaker_count: asNumber(debate.speaker_count, "speaker_count"),
        word_count: asNumber(debate.word_count, "word_count"),
        interjection_count: asNumber(debate.interjection_count, "interjection_count"),
        division_count: asNumber(debate.division_count, "division_count"),
        parties: asArray(debate.parties, "debate parties").map((partyEntry) => {
          const party = asRecord(partyEntry, "debate party");
          return {
            party: asNullableString(party.party, "party"),
            word_count: asNumber(party.word_count, "word_count"),
          };
        }),
      };
    }),
    parties: asArray(item.parties, "parties").map(parsePartyShare),
    speakers: asArray(item.speakers, "speakers").map(parseSpeakerShare),
    interjections: asArray(item.interjections, "interjections").map(parseInterjectionFlow),
    liveliest_speeches: asArray(item.liveliest_speeches, "liveliest_speeches").map((entry) => {
      const speech = asRecord(entry, "speech");
      return {
        speech_id: asString(speech.speech_id, "speech_id"),
        house: asString(speech.house, "house"),
        chamber: asString(speech.chamber, "chamber"),
        debate_category: asString(speech.debate_category, "debate_category"),
        title: asString(speech.title, "title"),
        talker_id: asString(speech.talker_id, "talker_id"),
        speaker_name: asString(speech.speaker_name, "speaker_name"),
        party: asNullableString(speech.party, "party"),
        word_count: asNumber(speech.word_count, "word_count"),
        interjection_count: asNumber(speech.interjection_count, "interjection_count"),
      };
    }),
  };
}

/** Require a JSON array before reading its entries. */
export function asArray(value: unknown, field: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new Error(`The speech browser returned invalid ${field}.`);
  }
  return value;
}

export interface SpeakingDay {
  date: string;
  house: string;
  chamber: string;
  speech_count: number;
}

export interface SpeakingTimeline {
  talker_id: string;
  sittings: SpeakingDay[];
}

/** Validate when a member gave their speeches, per sitting day and chamber. */
export function parseSpeakingTimeline(value: unknown): SpeakingTimeline {
  const item = asRecord(value, "speaking timeline");
  return {
    talker_id: asString(item.talker_id, "talker_id"),
    sittings: asArray(item.sittings, "sittings").map((entry) => {
      const sitting = asRecord(entry, "sitting");
      return {
        date: asString(sitting.date, "date"),
        house: asString(sitting.house, "house"),
        chamber: asString(sitting.chamber, "chamber"),
        speech_count: asNumber(sitting.speech_count, "speech_count"),
      };
    }),
  };
}

export type DivisionOutcome = "agreed" | "negatived" | "unknown";
export type DivisionVote = "aye" | "no" | "pair";

export interface DivisionSummary {
  division_id: string;
  debate_id: string;
  date: string;
  time: string | null;
  house: string;
  chamber: string;
  debate_category: string;
  title: string;
  stage: string | null;
  bill_ids: string[];
  aye_count: number;
  noe_count: number;
  pair_count: number;
  result: string;
  outcome: DivisionOutcome;
  question: string | null;
}

export interface PartyVote {
  party: string | null;
  aye_count: number;
  noe_count: number;
  pair_count: number;
}

export interface DivisionVoter {
  talker_id: string | null;
  name: string;
  party: string | null;
  electorate: string | null;
  vote: DivisionVote;
  against_party: boolean;
}

export interface DivisionRecord {
  division: DivisionSummary;
  parties: PartyVote[];
  voters: DivisionVoter[];
  unmatched_count: number;
}

export interface MemberVote {
  division: DivisionSummary;
  vote: DivisionVote;
  against_party: boolean;
}

export interface MemberVotingRecord extends Page<MemberVote> {
  talker_id: string;
  division_count: number;
  aye_count: number;
  noe_count: number;
  pair_count: number;
  against_party_count: number;
}

/** Validate a page of divisions returned by the browse API. */
export function parseDivisionPage(value: unknown): Page<DivisionSummary> {
  return parsePage(value, parseDivisionSummary);
}

/** Validate one division summary: what was voted on, when, and how it went. */
export function parseDivisionSummary(value: unknown): DivisionSummary {
  const item = asRecord(value, "division");
  return {
    division_id: asString(item.division_id, "division_id"),
    debate_id: asString(item.debate_id, "debate_id"),
    date: asString(item.date, "date"),
    time: asNullableString(item.time, "time"),
    house: asString(item.house, "house"),
    chamber: asString(item.chamber, "chamber"),
    debate_category: asString(item.debate_category, "debate_category"),
    title: asString(item.title, "title"),
    stage: asNullableString(item.stage, "stage"),
    bill_ids: asStringArray(item.bill_ids, "bill_ids"),
    aye_count: asNumber(item.aye_count, "aye_count"),
    noe_count: asNumber(item.noe_count, "noe_count"),
    pair_count: asNumber(item.pair_count, "pair_count"),
    result: asString(item.result, "result"),
    outcome: asOneOf(item.outcome, ["agreed", "negatived", "unknown"], "outcome"),
    question: asNullableString(item.question, "question"),
  };
}

/** Validate one division with each party's line and every recorded vote. */
export function parseDivision(value: unknown): DivisionRecord {
  const item = asRecord(value, "division");
  return {
    division: parseDivisionSummary(item.division),
    parties: asArray(item.parties, "parties").map((entry) => {
      const party = asRecord(entry, "party vote");
      return {
        party: asNullableString(party.party, "party"),
        aye_count: asNumber(party.aye_count, "aye_count"),
        noe_count: asNumber(party.noe_count, "noe_count"),
        pair_count: asNumber(party.pair_count, "pair_count"),
      };
    }),
    voters: asArray(item.voters, "voters").map((entry) => {
      const voter = asRecord(entry, "voter");
      return {
        talker_id: asNullableString(voter.talker_id, "talker_id"),
        name: asString(voter.name, "name"),
        party: asNullableString(voter.party, "party"),
        electorate: asNullableString(voter.electorate, "electorate"),
        vote: asOneOf(voter.vote, ["aye", "no", "pair"], "vote"),
        against_party: asBoolean(voter.against_party, "against_party"),
      };
    }),
    unmatched_count: asNumber(item.unmatched_count, "unmatched_count"),
  };
}

/** Validate how one member voted across divisions, with one page of their votes. */
export function parseMemberVotingRecord(value: unknown): MemberVotingRecord {
  const item = asRecord(value, "voting record");
  const page = parsePage(value, (entry) => {
    const vote = asRecord(entry, "member vote");
    return {
      division: parseDivisionSummary(vote.division),
      vote: asOneOf(vote.vote, ["aye", "no", "pair"] as const, "vote"),
      against_party: asBoolean(vote.against_party, "against_party"),
    };
  });
  return {
    ...page,
    talker_id: asString(item.talker_id, "talker_id"),
    division_count: asNumber(item.division_count, "division_count"),
    aye_count: asNumber(item.aye_count, "aye_count"),
    noe_count: asNumber(item.noe_count, "noe_count"),
    pair_count: asNumber(item.pair_count, "pair_count"),
    against_party_count: asNumber(item.against_party_count, "against_party_count"),
  };
}

/** Read a field that must be one of a fixed set of strings. */
function asOneOf<T extends string>(value: unknown, allowed: readonly T[], field: string): T {
  if (typeof value !== "string" || !(allowed as readonly string[]).includes(value)) {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value as T;
}

/** Read one required boolean field from a validated API object. */
function asBoolean(value: unknown, field: string): boolean {
  if (typeof value !== "boolean") {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

export interface MemberDay {
  date: string;
  speech_count: number;
}

export interface MemberActivityRecord {
  talker_id: string;
  speaker_name: string;
  party: string | null;
  electorate: string | null;
  speech_count: number;
  word_count: number;
  sitting_day_count: number;
  interjections_made: number;
  interjections_received: number;
  previous_speech_count: number;
  days: MemberDay[];
}

export interface BillVoice {
  talker_id: string;
  speaker_name: string;
  party: string | null;
  speech_count: number;
  word_count: number;
}

export interface ActiveBill {
  bill_id: string;
  title: string | null;
  speech_count: number;
  speaker_count: number;
  word_count: number;
  latest_date: string;
  voices: BillVoice[];
}

export interface MemberActivity {
  date_from: string | null;
  date_to: string | null;
  previous_from: string | null;
  previous_to: string | null;
  sitting_dates: string[];
  speech_count: number;
  speaker_count: number;
  word_count: number;
  interjection_count: number;
  members: MemberActivityRecord[];
  risers: MemberActivityRecord[];
  interjectors: MemberActivityRecord[];
  interrupted: MemberActivityRecord[];
  bills: ActiveBill[];
  parties: BillPartyShare[];
}

/** Validate who was most active in a period, and on which bills. */
export function parseMemberActivity(value: unknown): MemberActivity {
  const item = asRecord(value, "member activity");
  const records = (field: string) =>
    asArray(item[field], field).map(parseMemberActivityRecord);
  return {
    date_from: asNullableString(item.date_from, "date_from"),
    date_to: asNullableString(item.date_to, "date_to"),
    previous_from: asNullableString(item.previous_from, "previous_from"),
    previous_to: asNullableString(item.previous_to, "previous_to"),
    sitting_dates: asStringArray(item.sitting_dates, "sitting_dates"),
    speech_count: asNumber(item.speech_count, "speech_count"),
    speaker_count: asNumber(item.speaker_count, "speaker_count"),
    word_count: asNumber(item.word_count, "word_count"),
    interjection_count: asNumber(item.interjection_count, "interjection_count"),
    members: records("members"),
    risers: records("risers"),
    interjectors: records("interjectors"),
    interrupted: records("interrupted"),
    bills: asArray(item.bills, "bills").map((entry) => {
      const bill = asRecord(entry, "bill");
      return {
        bill_id: asString(bill.bill_id, "bill_id"),
        title: asNullableString(bill.title, "title"),
        speech_count: asNumber(bill.speech_count, "speech_count"),
        speaker_count: asNumber(bill.speaker_count, "speaker_count"),
        word_count: asNumber(bill.word_count, "word_count"),
        latest_date: asString(bill.latest_date, "latest_date"),
        voices: asArray(bill.voices, "voices").map((voiceEntry) => {
          const voice = asRecord(voiceEntry, "voice");
          return {
            talker_id: asString(voice.talker_id, "talker_id"),
            speaker_name: asString(voice.speaker_name, "speaker_name"),
            party: asNullableString(voice.party, "party"),
            speech_count: asNumber(voice.speech_count, "speech_count"),
            word_count: asNumber(voice.word_count, "word_count"),
          };
        }),
      };
    }),
    parties: asArray(item.parties, "parties").map(parsePartyShare),
  };
}

/** Validate what one member did in a period. */
function parseMemberActivityRecord(value: unknown): MemberActivityRecord {
  const member = asRecord(value, "active member");
  return {
    talker_id: asString(member.talker_id, "talker_id"),
    speaker_name: asString(member.speaker_name, "speaker_name"),
    party: asNullableString(member.party, "party"),
    electorate: asNullableString(member.electorate, "electorate"),
    speech_count: asNumber(member.speech_count, "speech_count"),
    word_count: asNumber(member.word_count, "word_count"),
    sitting_day_count: asNumber(member.sitting_day_count, "sitting_day_count"),
    interjections_made: asNumber(member.interjections_made, "interjections_made"),
    interjections_received: asNumber(member.interjections_received, "interjections_received"),
    previous_speech_count: asNumber(member.previous_speech_count, "previous_speech_count"),
    days: asArray(member.days, "days").map((entry) => {
      const day = asRecord(entry, "member day");
      return {
        date: asString(day.date, "date"),
        speech_count: asNumber(day.speech_count, "speech_count"),
      };
    }),
  };
}

export type DebateItem =
  | { kind: "speech"; topic: string | null; stage: string | null; speech: SpeechSummary }
  | { kind: "division"; topic: string | null; stage: string | null; division: DivisionRecord };

export interface DebateRecord {
  debate_id: string;
  date: string;
  house: string;
  chamber: string;
  debate_category: string;
  title: string;
  topics: string[];
  bill_ids: string[];
  speech_count: number;
  division_count: number;
  items: DebateItem[];
}

/** Validate one item of business with its speeches and divisions in running order. */
export function parseDebate(value: unknown): DebateRecord {
  const item = asRecord(value, "debate");
  return {
    debate_id: asString(item.debate_id, "debate_id"),
    date: asString(item.date, "date"),
    house: asString(item.house, "house"),
    chamber: asString(item.chamber, "chamber"),
    debate_category: asString(item.debate_category, "debate_category"),
    title: asString(item.title, "title"),
    topics: asStringArray(item.topics, "topics"),
    bill_ids: asStringArray(item.bill_ids, "bill_ids"),
    speech_count: asNumber(item.speech_count, "speech_count"),
    division_count: asNumber(item.division_count, "division_count"),
    items: asArray(item.items, "debate items").map((entry): DebateItem => {
      const step = asRecord(entry, "debate item");
      const topic = asNullableString(step.topic, "topic");
      const stage = asNullableString(step.stage, "stage");
      const kind = asOneOf(step.kind, ["speech", "division"] as const, "kind");
      return kind === "speech"
        ? { kind, topic, stage, speech: parseSpeechSummary(step.speech) }
        : { kind, topic, stage, division: parseDivision(step.division) };
    }),
  };
}

/** Split a debate id (`{date}_{house}_{chamber}_{seq}`) into its sitting date and house. */
export function parseDebateId(
  debateId: string,
): { date: string; house: string; chamber: string; seq: number } | null {
  const parts = debateId.split("_");
  if (parts.length !== 4 || !/^\d+$/.test(parts[3])) {
    return null;
  }
  return { date: parts[0], house: parts[1], chamber: parts[2], seq: Number(parts[3]) };
}

/**
 * The address of one item of business, or of a speech or division in it.
 * A bill's debates are read in the bill's proceedings, scoped to that debate;
 * other business has a page of its own.
 */
export function debateHref(
  debateId: string,
  anchor?: { speech?: string; division?: string; billIds?: string[] },
): string {
  const billId = anchor?.billIds?.[0];
  const base = billId
    ? `/bills/details/${encodeURIComponent(billId)}?debate=${encodeURIComponent(debateId)}`
    : `/debates/${encodeURIComponent(debateId)}`;
  if (anchor?.division) {
    return `${base}#division-${anchor.division}`;
  }
  if (anchor?.speech) {
    return `${base}#speech-${anchor.speech}`;
  }
  return billId ? `${base}#proceedings` : base;
}

/** Where a step of the proceedings was taken: its item of business, topic and stage. */
interface ProceedingPlace {
  debate_id: string;
  topic: string | null;
  stage: string | null;
}

export type ProceedingItem =
  | (ProceedingPlace & { kind: "speech"; speech: SpeechSummary })
  | (ProceedingPlace & { kind: "division"; division: DivisionRecord });

/** Validate one page of speeches and divisions, in the order they were taken. */
export function parseProceedingsPage(value: unknown): Page<ProceedingItem> {
  return parsePage(value, (entry): ProceedingItem => {
    const item = asRecord(entry, "proceeding");
    const place = {
      debate_id: asString(item.debate_id, "debate_id"),
      topic: asNullableString(item.topic, "topic"),
      stage: asNullableString(item.stage, "stage"),
    };
    const kind = asOneOf(item.kind, ["speech", "division"] as const, "kind");
    return kind === "speech"
      ? { ...place, kind, speech: parseSpeechSummary(item.speech) }
      : { ...place, kind, division: parseDivision(item.division) };
  });
}
