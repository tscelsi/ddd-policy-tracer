import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import type { CompletionAnswer, CompletionClarification } from "../lib/completion";
import {
  beginQuestion,
  beginRoleSwap,
  emptyConversation,
  receiveResult,
  restoreConversation,
  serializeConversation,
  startFilterCorrection,
  trimSelection,
  type PageContextRef,
  type PassageRef,
} from "../lib/conversation";

const speechPage: PageContextRef = {
  kind: "speech",
  id: "speech-1",
  label: "Climate Bill · Alex Example · 2025-02-12",
};
const otherPage: PageContextRef = {
  kind: "member",
  id: "talker-2",
  label: "Sam Other",
};
const passage: PassageRef = {
  part_id: "part-1",
  start: 4,
  end: 18,
  text: "climate action",
  truncated: false,
};

function answer(overrides: Partial<CompletionAnswer> = {}): CompletionAnswer {
  return {
    kind: "answer",
    answer: "An answer. [1]",
    citations: [],
    abstained: false,
    abstention_reason: null,
    applied_filters: { date_from: null, date_to: null, speakers: [], bills: [] },
    impact: null,
    page_context_usage: {
      label: speechPage.label,
      role: "scope",
      role_source: "inferred",
      seed_passage_count: null,
      passage_role: null,
    },
    ...overrides,
  };
}

const clarification: CompletionClarification = {
  kind: "clarification",
  clarification_question: "Which Alex did you mean?",
};

describe("asking from a page", () => {
  it("sends the current page and selected passage with a new question", () => {
    const pending = beginQuestion(emptyConversation(), "What did they say?", {
      page: speechPage,
      passage,
    });

    assert.deepEqual(pending.body, {
      question: "What did they say?",
      page_context: {
        kind: "speech",
        id: "speech-1",
        passage: { part_id: "part-1", start: 4, end: 18, text: "climate action" },
      },
    });
    assert.equal(pending.state.messages.length, 1);
    assert.deepEqual(pending.state.messages[0], {
      id: pending.state.messages[0].id,
      role: "user",
      text: "What did they say?",
      threadId: pending.threadId,
      askedFrom: speechPage.label,
    });
  });

  it("sends no page context when the page was dismissed", () => {
    const pending = beginQuestion(emptyConversation(), "What happened today?", {
      page: null,
      passage: null,
    });

    assert.deepEqual(pending.body, { question: "What happened today?" });
  });

  it("reruns with a stated role and the page the question was asked from", () => {
    const asked = beginQuestion(emptyConversation(), "What did they say?", {
      page: speechPage,
      passage: null,
    });
    const answered = receiveResult(asked.state, asked, answer());

    const swap = beginRoleSwap(answered, asked.threadId, "seed");

    assert.deepEqual(swap.body, {
      question: "What did they say?",
      page_context: { kind: "speech", id: "speech-1", role: "seed" },
    });
    assert.equal(swap.state.messages.length, 3);
    const rerun = swap.state.messages[2];
    assert.equal(rerun.role, "user");
    assert.ok(rerun.role === "user" && rerun.text.includes("Like"));
  });

  it("continues a clarification with the frozen page, not the current one", () => {
    const asked = beginQuestion(emptyConversation(), "What did Alex say here?", {
      page: speechPage,
      passage: null,
    });
    const clarifying = receiveResult(asked.state, asked, clarification);

    const reply = beginQuestion(clarifying, "Alex Example", {
      page: otherPage,
      passage: null,
    });

    assert.deepEqual(reply.body, {
      question: "What did Alex say here?",
      context: {
        applied_filters: null,
        correction: null,
        clarification_history: [
          { question: "Which Alex did you mean?", answer: "Alex Example" },
        ],
      },
      page_context: { kind: "speech", id: "speech-1" },
    });
  });

  it("keeps a stated role and frozen page through a filter correction", () => {
    const asked = beginQuestion(emptyConversation(), "What did they say?", {
      page: speechPage,
      passage: null,
    });
    const swapped = beginRoleSwap(receiveResult(asked.state, asked, answer()), asked.threadId, "seed");
    const answered = receiveResult(swapped.state, swapped, answer());
    const filters = { date_from: "2025-01-01", date_to: null, speakers: [], bills: [] };
    const correcting = startFilterCorrection(answered, asked.threadId, filters);

    const correction = beginQuestion(correcting, "Only March", { page: otherPage, passage: null });

    assert.deepEqual(correction.body, {
      question: "What did they say?",
      context: { applied_filters: filters, correction: "Only March", clarification_history: [] },
      page_context: { kind: "speech", id: "speech-1", role: "seed" },
    });
  });

  it("starts a new search with the newly current page after a completed answer", () => {
    const asked = beginQuestion(emptyConversation(), "First?", { page: speechPage, passage: null });
    const answered = receiveResult(asked.state, asked, answer());

    const next = beginQuestion(answered, "Second?", { page: otherPage, passage: null });

    assert.notEqual(next.threadId, asked.threadId);
    assert.deepEqual(next.body, {
      question: "Second?",
      page_context: { kind: "member", id: "talker-2" },
    });
  });
});

describe("persisting the conversation", () => {
  it("restores a serialized conversation", () => {
    const asked = beginQuestion(emptyConversation(), "What did they say?", {
      page: speechPage,
      passage,
    });
    const state = receiveResult(asked.state, asked, answer());

    assert.deepEqual(restoreConversation(serializeConversation(state)), state);
  });

  it("starts empty when stored data is missing or unreadable", () => {
    assert.deepEqual(restoreConversation(null), emptyConversation());
    assert.deepEqual(restoreConversation("{not json"), emptyConversation());
    assert.deepEqual(restoreConversation('{"version":0}'), emptyConversation());
  });
});

describe("selecting a passage", () => {
  const partText = "The climate transition must protect workers in coal regions.";

  it("keeps a selection inside one part", () => {
    assert.deepEqual(trimSelection("part-1", partText, 4, 26), {
      part_id: "part-1",
      start: 4,
      end: 26,
      text: "climate transition mus",
      truncated: false,
    });
  });

  it("trims a selection that runs past its part to the part's end", () => {
    const selection = trimSelection("part-1", partText, partText.indexOf("regions."), null);

    assert.ok(selection);
    assert.equal(selection.text, "regions.");
    assert.equal(selection.end, partText.length);
    assert.equal(selection.truncated, true);
  });

  it("caps a long selection at 2,000 characters", () => {
    const long = "a".repeat(2500);
    const selection = trimSelection("part-1", long, 0, 2500);

    assert.ok(selection);
    assert.equal(selection.text.length, 2000);
    assert.equal(selection.end, 2000);
    assert.equal(selection.truncated, true);
  });

  it("ignores an empty or whitespace-only selection", () => {
    assert.equal(trimSelection("part-1", partText, 3, 3), null);
    assert.equal(trimSelection("part-1", "a   b", 1, 4), null);
  });
});
