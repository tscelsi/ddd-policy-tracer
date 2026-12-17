import type { DebateItem, DebateRecord } from "./explore";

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
