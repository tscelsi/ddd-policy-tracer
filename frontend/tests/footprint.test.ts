import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { parseCompletionResponse } from "../lib/completion";
import {
  bulbComparison,
  impactSummary,
  isAnswerImpact,
  roughNumber,
  stageLabel,
} from "../lib/footprint";

const range = (low: number, central: number, high: number) => ({ low, central, high });

const impact = {
  energy_wh: range(0.36, 1.2, 2.4),
  water_ml: range(1.7, 5.6, 11.2),
  onsite_water_ml: range(0.1, 0.32, 0.65),
  method_version: "2026-12-21.1",
  proxy: true,
  stages: [
    {
      stage: "answer_synthesis",
      calls: 1,
      input_tokens: 6000,
      output_tokens: 400,
      energy_wh: range(0.28, 0.94, 1.9),
      water_ml: range(1.3, 4.3, 8.8),
      methods: ["token_profile"],
      proxy: true,
    },
  ],
};

const answerBody = {
  answer: "An answer.",
  citations: [],
  abstained: false,
  abstention_reason: null,
  clarification_required: false,
  clarification_question: null,
  applied_filters: { date_from: null, date_to: null, speakers: [], bills: [] },
};

describe("answer footprint", () => {
  it("keeps a valid impact object from the completion API", () => {
    const parsed = parseCompletionResponse({ ...answerBody, impact });
    assert.equal(parsed.kind, "answer");
    assert.deepEqual(parsed.kind === "answer" && parsed.impact, impact);
  });

  it("drops a malformed impact instead of failing the whole answer", () => {
    const parsed = parseCompletionResponse({
      ...answerBody,
      impact: { ...impact, energy_wh: range(-1, 0, 1) },
    });
    assert.equal(parsed.kind === "answer" && parsed.impact, null);
    assert.equal(isAnswerImpact(undefined), false);
  });

  it("rounds to two significant figures", () => {
    assert.equal(roughNumber(1.2054), "1.2");
    assert.equal(roughNumber(0.0472), "0.047");
    assert.equal(roughNumber(14.7), "15");
    assert.equal(roughNumber(0), "0");
  });

  it("summarizes energy, water and the energy range in one line", () => {
    assert.equal(
      impactSummary(impact),
      "About 1.2 Wh and 5.6 mL of water (range 0.36–2.4 Wh)",
    );
  });

  it("compares energy with a light bulb people can picture", () => {
    assert.equal(bulbComparison(1.2), "about a 10 W LED bulb for 7 minutes");
    assert.equal(bulbComparison(0.01), "about a 10 W LED bulb for 4 seconds");
  });

  it("names stages in plain words", () => {
    assert.equal(stageLabel("metadata_filter"), "Reading filters from your question");
    assert.equal(stageLabel("new_stage"), "new stage");
  });
});
