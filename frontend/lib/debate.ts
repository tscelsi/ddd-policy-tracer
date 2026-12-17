import type { DebateItem, DebateRecord, ProceedingItem } from "./explore";

/**
 * Presentation logic for a debate's running order: where a new topic or stage
 * begins, and how divisions are numbered. Kept free of React so it can be
 * tested directly.
 */

export interface RunningOrderStep {
  key: string;
  item: DebateItem;
  /** A heading to set before this step, when it opens a new topic or stage. */
  heading: string | null;
  /** The division's number within the debate, counting from 1; 0 for a speech. */
  divisionNumber: number;
}

/**
 * Lay out a debate's items in order, heading each new stage (such as the
 * second reading) and, in debates that span several topics, each new topic.
 */
export function runningOrder(debate: Pick<DebateRecord, "items" | "topics">): RunningOrderStep[] {
  const multiTopic = debate.topics.length > 1;
  let previous: string | null = null;
  let divisions = 0;
  return debate.items.map((item, index) => {
    const section = [multiTopic ? item.topic : null, item.stage].filter(Boolean).join(": ");
    const heading = section !== "" && section !== previous ? section : null;
    previous = section === "" ? previous : section;
    if (item.kind === "division") {
      divisions += 1;
    }
    return {
      key:
        item.kind === "speech"
          ? `speech-${item.speech.speech_id}`
          : `division-${item.division.division.division_id}-${index}`,
      item,
      heading,
      divisionNumber: item.kind === "division" ? divisions : 0,
    };
  });
}

/** The sitting day and house a step of proceedings belongs to, e.g. for a dateline. */
export function proceedingSitting(item: ProceedingItem): { date: string; house: string } {
  const source = item.kind === "speech" ? item.speech : item.division;
  return { date: source.date.slice(0, 10), house: source.house };
}

/**
 * Mark the steps that open a new sitting day (or move to the other house),
 * so a chronological list can carry a dateline above each day's proceedings.
 */
export function withDatelines<T extends ProceedingItem>(
  items: T[],
): { item: T; dateline: { date: string; house: string } | null }[] {
  let previous = "";
  return items.map((item) => {
    const sitting = proceedingSitting(item);
    const key = `${sitting.date}:${sitting.house}`;
    const dateline = key === previous ? null : sitting;
    previous = key;
    return { item, dateline };
  });
}
