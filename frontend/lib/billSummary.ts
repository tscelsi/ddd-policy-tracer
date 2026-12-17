import type { BillDebateSummary, BillPartyShare, BillSitting } from "./explore";

/**
 * Presentation logic for a bill's debate summary: which side of the chamber a
 * party sits on, which chamber a sitting was in, and where marks fall on a
 * shared date axis. Kept free of React so it can be tested directly.
 */

export type PartyBloc = "labor" | "coalition" | "greens" | "crossbench" | "unknown";

/** Blocs in the order they are drawn, so red and green never sit side by side. */
export const BLOC_ORDER: PartyBloc[] = [
  "labor",
  "coalition",
  "crossbench",
  "greens",
  "unknown",
];

export const BLOC_LABELS: Record<PartyBloc, string> = {
  labor: "Labor",
  coalition: "Coalition",
  greens: "Greens",
  crossbench: "Crossbench",
  unknown: "Party not recorded",
};

const LABOR = new Set(["ALP", "LABOR", "AUSTRALIAN LABOR PARTY"]);
const COALITION = new Set([
  "LP",
  "LIB",
  "LNP",
  "LNQ",
  "NATS",
  "NAT",
  "NP",
  "NPA",
  "CLP",
  "LIBERAL",
  "NATIONALS",
]);
const GREENS = new Set(["AG", "GRN", "GREENS", "AUSTRALIAN GREENS"]);

/** Place a Hansard party code on its side of the chamber; unknown codes join the crossbench. */
export function partyBloc(party: string | null): PartyBloc {
  if (party === null || party.trim() === "") {
    return "unknown";
  }
  const code = party.trim().toUpperCase();
  if (LABOR.has(code) || code.includes("LABOR")) {
    return "labor";
  }
  if (COALITION.has(code) || code.includes("LIBERAL") || code.includes("NATIONAL")) {
    return "coalition";
  }
  if (GREENS.has(code) || code.includes("GREEN")) {
    return "greens";
  }
  return "crossbench";
}

/** The CSS colour for a party's marks, from the theme's party tokens. */
export function partyColor(party: string | null): string {
  return `var(--party-${partyBloc(party)})`;
}

/** Name a party for a reader: its code, or a plain note when none was recorded. */
export function partyLabel(party: string | null): string {
  return party && party.trim() !== "" ? party : BLOC_LABELS.unknown;
}

export type ChamberLane = "house" | "federation" | "senate";

export const LANE_LABELS: Record<ChamberLane, string> = {
  house: "House of Representatives",
  federation: "Federation Chamber",
  senate: "Senate",
};

const LANE_ORDER: ChamberLane[] = ["house", "federation", "senate"];

/** Name the room a sitting was held in: the Senate, the House, or its Federation Chamber. */
export function chamberLane(sitting: Pick<BillSitting, "house" | "chamber">): ChamberLane {
  if (sitting.house === "senate") {
    return "senate";
  }
  return sitting.chamber === "federation" ? "federation" : "house";
}

/** Group sittings by chamber, keeping only chambers where the bill was debated. */
export function sittingLanes(
  sittings: BillSitting[],
): { lane: ChamberLane; sittings: BillSitting[]; speech_count: number }[] {
  return LANE_ORDER.map((lane) => {
    const laneSittings = sittings.filter((sitting) => chamberLane(sitting) === lane);
    return {
      lane,
      sittings: laneSittings,
      speech_count: laneSittings.reduce((total, sitting) => total + sitting.speech_count, 0),
    };
  }).filter((group) => group.sittings.length > 0);
}

const DAY_MS = 86_400_000;

/** Read a Hansard ISO date as a UTC timestamp. */
export function dayValue(date: string): number {
  return Date.parse(`${date.slice(0, 10)}T00:00:00Z`);
}

/** A linear date scale over the debate's span, padded so single-day debates still have width. */
export function dateScale(
  dates: string[],
  width: number,
): { position: (date: string) => number; start: number; end: number } {
  const values = dates.map(dayValue);
  const first = Math.min(...values);
  const last = Math.max(...values);
  const padding = Math.max((last - first) * 0.03, DAY_MS * 3);
  const start = first - padding;
  const end = last + padding;
  return {
    start,
    end,
    position: (date) => ((dayValue(date) - start) / (end - start)) * width,
  };
}

/** Pick evenly spaced month ticks that fit the axis, labelled "Mon YYYY". */
export function monthTicks(
  start: number,
  end: number,
  maxTicks = 6,
): { value: number; label: string }[] {
  const startDate = new Date(start);
  const months: number[] = [];
  const cursor = new Date(
    Date.UTC(startDate.getUTCFullYear(), startDate.getUTCMonth() + 1, 1),
  );
  while (cursor.getTime() <= end) {
    months.push(cursor.getTime());
    cursor.setUTCMonth(cursor.getUTCMonth() + 1);
  }
  const step = Math.max(1, Math.ceil(months.length / maxTicks));
  return months
    .filter((_, index) => index % step === 0)
    .map((value) => ({
      value,
      label: new Date(value).toLocaleDateString("en-AU", {
        month: "short",
        year: "numeric",
        timeZone: "UTC",
      }),
    }));
}

/** Order parties by side of the chamber, then by how much they said. */
export function orderedParties(parties: BillPartyShare[]): BillPartyShare[] {
  return [...parties].sort(
    (a, b) =>
      BLOC_ORDER.indexOf(partyBloc(a.party)) - BLOC_ORDER.indexOf(partyBloc(b.party)) ||
      b.word_count - a.word_count ||
      partyLabel(a.party).localeCompare(partyLabel(b.party)),
  );
}

/** Express a part of a whole as a whole-number percentage. */
export function percent(part: number, whole: number): number {
  return whole > 0 ? Math.round((part / whole) * 100) : 0;
}

/** Write the standfirst sentence that says where, when, and by whom the bill was debated. */
export function debateStandfirst(summary: BillDebateSummary): string {
  const sentences: string[] = [];
  const lanes = sittingLanes(summary.sittings);
  const days = new Set(summary.sittings.map((sitting) => sitting.date));
  if (days.size > 0) {
    const dates = [...days].sort();
    const span =
      dates.length === 1
        ? `on ${longDate(dates[0])}`
        : `between ${longDate(dates[0])} and ${longDate(dates[dates.length - 1])}`;
    const busiest = [...lanes].sort((a, b) => b.speech_count - a.speech_count)[0];
    const place =
      lanes.length === 1
        ? `in the ${LANE_LABELS[busiest.lane]}`
        : `across ${lanes.length} chambers, mostly the ${LANE_LABELS[busiest.lane]}`;
    sentences.push(
      `Debated on ${plural(days.size, "sitting day")} ${span}, ${place}.`,
    );
  }
  const totalWords = summary.parties.reduce((total, party) => total + party.word_count, 0);
  const lead = [...summary.parties]
    .filter((party) => party.party !== null)
    .sort((a, b) => b.word_count - a.word_count)[0];
  if (lead && totalWords > 0) {
    sentences.push(
      `${lead.party} members said ${percent(lead.word_count, totalWords)}% of the words.`,
    );
  }
  const leader = summary.speakers[0];
  if (leader && leader.word_count > 0) {
    sentences.push(
      `${leader.speaker_name} led the debate with ${leader.word_count.toLocaleString("en-AU")} words over ${plural(leader.speech_count, "speech", "speeches")}.`,
    );
  }
  return sentences.join(" ");
}

/** Format an ISO date as "12 February 2025". */
export function longDate(date: string): string {
  return new Date(dayValue(date)).toLocaleDateString("en-AU", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  });
}

/** Count a noun, choosing its singular or plural form. */
export function plural(count: number, singular: string, pluralForm = `${singular}s`): string {
  return `${count.toLocaleString("en-AU")} ${count === 1 ? singular : pluralForm}`;
}
