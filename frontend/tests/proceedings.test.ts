import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { proceedingSteps } from "../lib/debate";
import type { ProceedingItem } from "../lib/explore";

/** Build a speech step with only the fields the layout reads. */
function speech(
  id: string,
  debate: string,
  topic: string,
  stage: string | null,
  house = "hor",
): ProceedingItem {
  return {
    kind: "speech",
    debate_id: debate,
    topic,
    stage,
    speech: { speech_id: id, date: debate.slice(0, 10), house } as never,
  };
}

/** Build a division step with only the fields the layout reads. */
function division(id: string, debate: string, topic: string, stage: string | null): ProceedingItem {
  return {
    kind: "division",
    debate_id: debate,
    topic,
    stage,
    division: { division: { division_id: id, date: debate.slice(0, 10), house: "hor" } } as never,
  };
}

describe("proceedingSteps", () => {
  it("datelines each item of business and heads each new stage within it", () => {
    const steps = proceedingSteps([
      speech("a", "2025-11-24_hor_main_1", "Tax Bill", "Second Reading"),
      division("d1", "2025-11-24_hor_main_1", "Tax Bill", "Second Reading"),
      speech("b", "2025-11-24_hor_main_1", "Tax Bill", "Third Reading"),
      speech("c", "2025-11-25_hor_main_2", "Tax Bill", "Third Reading"),
    ]);

    assert.deepEqual(
      steps.map((step) => [step.dateline?.date ?? null, step.heading]),
      [
        ["2025-11-24", "Second Reading"],
        [null, null],
        [null, "Third Reading"],
        ["2025-11-25", "Third Reading"],
      ],
    );
    assert.equal(steps[0].dateline?.debateId, "2025-11-24_hor_main_1");
  });

  it("names the topic only where an item of business spans several", () => {
    const steps = proceedingSteps([
      speech("a", "2025-11-24_hor_main_3", "Housing", null),
      speech("b", "2025-11-24_hor_main_3", "Defence", null),
    ]);

    assert.deepEqual(steps.map((step) => step.heading), ["Housing", "Defence"]);
  });
});
