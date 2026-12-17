import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { withDatelines } from "../lib/debate";
import type { DivisionSummary, ProceedingItem, SpeechSummary } from "../lib/explore";

/** Build a speech step with only the fields the dateline logic reads. */
function speech(date: string, house: string): ProceedingItem {
  return { kind: "speech", speech: { date, house } as SpeechSummary };
}

/** Build a division step with only the fields the dateline logic reads. */
function division(date: string, house: string): ProceedingItem {
  return { kind: "division", division: { date, house } as DivisionSummary };
}

describe("withDatelines", () => {
  it("puts a dateline above the first step of each sitting day and house", () => {
    const steps = withDatelines([
      speech("2025-11-24", "hor"),
      division("2025-11-24", "hor"),
      speech("2025-11-25", "hor"),
      speech("2025-11-25", "senate"),
    ]);
    assert.deepEqual(
      steps.map(({ dateline }) => dateline),
      [
        { date: "2025-11-24", house: "hor" },
        null,
        { date: "2025-11-25", house: "hor" },
        { date: "2025-11-25", house: "senate" },
      ],
    );
  });
});
