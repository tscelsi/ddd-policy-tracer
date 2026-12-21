import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import {
  answerBody,
  answerParts,
  canPresentAnotherClarification,
  completionRequestBody,
  completionErrorMessage,
  parseCompletionResponse,
} from "../lib/completion";

const citation = {
  number: 1,
  chunk_id: "chunk-1",
  source_document_id: "source-1",
  passage: "The supporting passage.",
  speaker: "Alex Example",
  date: "2025-02-12",
  house: "House of Representatives",
  chamber: "Main",
};
const appliedFilters = {
  date_from: "2025-02-01",
  date_to: "2025-02-28",
  speakers: [{ id: "talker-1", name: "Alex Example" }],
  bills: [],
};

describe("completion response", () => {
  it("allows two clarification responses and blocks a third", () => {
    assert.equal(canPresentAnotherClarification(0), true);
    assert.equal(canPresentAnotherClarification(1), true);
    assert.equal(canPresentAnotherClarification(2), false);
  });

  it("accepts the API response shape with nullable metadata", () => {
    assert.deepEqual(
      parseCompletionResponse({
        answer: "A supported answer. [1]\n\nSources:\n[1] Alex Example",
        citations: [{ ...citation, speaker: null }],
        abstained: false,
        abstention_reason: null,
        clarification_required: false,
        clarification_question: null,
        applied_filters: appliedFilters,
      }),
      {
        kind: "answer",
        answer: "A supported answer. [1]\n\nSources:\n[1] Alex Example",
        citations: [{ ...citation, speaker: null }],
        abstained: false,
        abstention_reason: null,
        applied_filters: appliedFilters,
        page_context_usage: null,
        impact: null,
      },
    );
  });

  it("parses how an answer used its page context", () => {
    const usage = {
      label: "Climate Bill · Alex Example · 2025-02-12",
      role: "seed",
      role_source: "stated",
      seed_passage_count: 3,
      passage_role: "subject",
    };
    const result = parseCompletionResponse({
      answer: "An answer. [1]",
      citations: [citation],
      abstained: false,
      abstention_reason: null,
      clarification_required: false,
      clarification_question: null,
      applied_filters: appliedFilters,
      page_context_usage: usage,
    });

    assert.equal(result.kind, "answer");
    assert.deepEqual(result.kind === "answer" && result.page_context_usage, usage);
  });

  it("rejects an unknown page context role", () => {
    assert.throws(
      () =>
        parseCompletionResponse({
          answer: "An answer",
          citations: [],
          abstained: false,
          abstention_reason: null,
          clarification_required: false,
          clarification_question: null,
          applied_filters: appliedFilters,
          page_context_usage: {
            label: "Page",
            role: "filter",
            role_source: "inferred",
            seed_passage_count: null,
            passage_role: null,
          },
        }),
      /invalid response/,
    );
  });

  it("parses a clarification response without pretending retrieval was applied", () => {
    assert.deepEqual(
      parseCompletionResponse({
        answer: null,
        citations: [],
        abstained: false,
        abstention_reason: null,
        clarification_required: true,
        clarification_question: "Which Alex did you mean?",
        applied_filters: null,
      }),
      {
        kind: "clarification",
        clarification_question: "Which Alex did you mean?",
      },
    );
  });

  it("rejects malformed success payloads", () => {
    assert.throws(
      () =>
        parseCompletionResponse({
          answer: "An answer",
          citations: [{ ...citation, number: "1" }],
          abstained: false,
          abstention_reason: null,
          clarification_required: false,
          clarification_question: null,
          applied_filters: appliedFilters,
        }),
      /invalid response/,
    );
  });

  it("rejects final answers without a structured applied-filter state", () => {
    assert.throws(
      () =>
        parseCompletionResponse({
          answer: "An answer",
          citations: [],
          abstained: false,
          abstention_reason: null,
          clarification_required: false,
          clarification_question: null,
          applied_filters: null,
        }),
      /invalid response/,
    );
  });

  it("separates the structured citations from the answer's text source list", () => {
    assert.equal(
      answerBody("An answer. [1]\n\nSources:\n[1] Alex Example | source id"),
      "An answer. [1]",
    );
  });

  it("turns only known inline citation markers into interactive parts", () => {
    assert.deepEqual(answerParts("See [1], not [2].", [citation]), [
      { kind: "text", value: "See " },
      { kind: "citation", number: 1 },
      { kind: "text", value: ", not [2]." },
    ]);
  });

  it("surfaces API validation details", () => {
    assert.equal(
      completionErrorMessage(
        {
          detail: [
            { msg: "Field required", loc: ["body", "question"] },
            { msg: "Too long", loc: ["body", "question"] },
          ],
        },
        422,
      ),
      "Field required Too long",
    );
  });

  it("sends continuation context separately from the original question", () => {
    const context = {
      applied_filters: appliedFilters,
      correction: "Use March instead.",
      clarification_history: [
        {
          question: "Which month?",
          answer: "February.",
        },
      ],
    };

    assert.deepEqual(
      completionRequestBody("What did Alex say?", context),
      {
        question: "What did Alex say?",
        context,
      },
    );
  });
});
