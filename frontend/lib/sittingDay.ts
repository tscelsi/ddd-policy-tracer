import {
  LANE_LABELS,
  chamberLane,
  dayValue,
  percent,
  plural,
  type ChamberLane,
} from "./billSummary";
import type { SittingChamber, SittingDaySummary, SittingDebate } from "./explore";

/**
 * Presentation logic for a sitting day's summary: which chambers sat, the
 * order of business in each, and the standfirst that sums up the day. Kept
 * free of React so it can be tested directly.
 */

const LANE_ORDER: ChamberLane[] = ["house", "federation", "senate"];

export interface ChamberBusiness {
  lane: ChamberLane;
  chamber: SittingChamber;
  debates: SittingDebate[];
}

/** Group the day's debates by the chamber they were taken in, keeping each chamber's running order. */
export function chamberBusiness(summary: SittingDaySummary): ChamberBusiness[] {
  return LANE_ORDER.flatMap((lane) => {
    const chamber = summary.chambers.find((entry) => chamberLane(entry) === lane);
    if (!chamber) {
      return [];
    }
    return [
      {
        lane,
        chamber,
        debates: summary.debates.filter((debate) => chamberLane(debate) === lane),
      },
    ];
  });
}

/** Turn a Hansard debate category such as "QUESTIONS WITHOUT NOTICE" into "Questions without notice". */
export function categoryLabel(category: string): string {
  const words = category.trim().replace(/\s+/g, " ").toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** Whether a debate ran over several topics and so is named by its category, as question time is. */
export function isMultiTopic(debate: SittingDebate): boolean {
  return debate.topics.length > 1;
}

/** The headline to set for one item of business. */
export function debateHeadline(debate: SittingDebate): string {
  return isMultiTopic(debate) ? categoryLabel(debate.debate_category) : debate.title;
}

/** Name a list of things the way a reader would: "a", "a and b", "a, b and c". */
export function listPhrase(items: string[]): string {
  if (items.length <= 1) {
    return items[0] ?? "";
  }
  return `${items.slice(0, -1).join(", ")} and ${items[items.length - 1]}`;
}

/** Write the standfirst that sums up what Parliament did on the day. */
export function sittingStandfirst(summary: SittingDaySummary): string {
  const sentences: string[] = [];
  const chambers = chamberBusiness(summary);
  if (chambers.length > 0) {
    const places = listPhrase(chambers.map((entry) => `the ${LANE_LABELS[entry.lane]}`));
    sentences.push(
      `Parliament heard ${plural(summary.speech_count, "speech", "speeches")} by ${plural(summary.speaker_count, "member")} across ${plural(summary.debates.length, "item", "items")} of business in ${places}.`,
    );
  }
  if (summary.bill_ids.length > 0) {
    sentences.push(
      `${plural(summary.bill_ids.length, "bill")} ${summary.bill_ids.length === 1 ? "was" : "were"} debated.`,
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
  const liveliest = summary.liveliest_speeches[0];
  if (liveliest) {
    sentences.push(
      `The most interrupted speech was ${liveliest.speaker_name}'s on ${liveliest.title}, with ${plural(liveliest.interjection_count, "interjection")}.`,
    );
  }
  return sentences.join(" ");
}

/** Format an ISO date as "Wednesday 12 February 2025". */
export function sittingDateHeadline(date: string): string {
  return new Date(dayValue(date)).toLocaleDateString("en-AU", {
    weekday: "long",
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "UTC",
  }).replace(",", "");
}
