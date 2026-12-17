import type { ProceedingItem } from "./explore";

/**
 * Presentation logic for the proceedings: where a new sitting (item of
 * business) begins and where a new topic or stage begins within it. Kept free
 * of React so it can be tested directly.
 */

export interface ProceedingDateline {
  debateId: string;
  date: string;
  house: string;
}

export interface ProceedingStep {
  key: string;
  item: ProceedingItem;
  /** Set on the first step of each item of business: when and where it was taken. */
  dateline: ProceedingDateline | null;
  /** A heading to set before this step, when it opens a new topic or stage. */
  heading: string | null;
}

/** The sitting day and house a step of proceedings was taken in. */
function sittingOf(item: ProceedingItem): { date: string; house: string } {
  const source = item.kind === "speech" ? item.speech : item.division.division;
  return { date: source.date.slice(0, 10), house: source.house };
}

/**
 * Lay out proceedings in order: a dateline where each item of business
 * begins, then a heading for each new stage (such as the second reading) and,
 * where an item of business spans several topics, each new topic.
 */
export function proceedingSteps(items: ProceedingItem[]): ProceedingStep[] {
  const topicsByDebate = new Map<string, Set<string>>();
  for (const item of items) {
    const topics = topicsByDebate.get(item.debate_id) ?? new Set<string>();
    if (item.topic) {
      topics.add(item.topic);
    }
    topicsByDebate.set(item.debate_id, topics);
  }
  let previousDebate: string | null = null;
  let previousSection: string | null = null;
  return items.map((item, index) => {
    const newDebate = item.debate_id !== previousDebate;
    const multiTopic = (topicsByDebate.get(item.debate_id)?.size ?? 0) > 1;
    const section = [multiTopic ? item.topic : null, item.stage].filter(Boolean).join(": ");
    if (newDebate) {
      previousSection = null;
    }
    const heading = section !== "" && section !== previousSection ? section : null;
    previousSection = section === "" ? previousSection : section;
    previousDebate = item.debate_id;
    return {
      key:
        item.kind === "speech"
          ? `speech-${item.speech.speech_id}`
          : `division-${item.division.division.division_id}-${index}`,
      item,
      dateline: newDebate ? { debateId: item.debate_id, ...sittingOf(item) } : null,
      heading,
    };
  });
}
