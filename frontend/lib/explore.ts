const DEFAULT_API_BASE_URL = "http://127.0.0.1:5000";

export interface SpeechSummary {
  speech_id: string;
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
  const apiBaseUrl =
    process.env.COMPLETION_API_BASE_URL ?? DEFAULT_API_BASE_URL;
  const response = await fetch(new URL(`/api/explore/${path}`, apiBaseUrl), {
    cache: "no-store",
  });

  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The speech browser returned an unreadable response.");
  }

  if (!response.ok) {
    throw new Error(exploreErrorMessage(payload, response.status));
  }

  return parse(payload);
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
function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new Error(`The speech browser returned an invalid ${label}.`);
  }
  return value as Record<string, unknown>;
}

/** Read one required string field from a validated API object. */
function asString(value: unknown, field: string): string {
  if (typeof value !== "string") {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read a nullable string field from a validated API object. */
function asNullableString(value: unknown, field: string): string | null {
  if (value !== null && typeof value !== "string") {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read one finite numeric field from a validated API object. */
function asNumber(value: unknown, field: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(`The speech browser returned an invalid ${field}.`);
  }
  return value;
}

/** Read a string array field from a validated API object. */
function asStringArray(value: unknown, field: string): string[] {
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
