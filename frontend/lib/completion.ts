export interface CompletionCitation {
  number: number;
  chunk_id: string;
  source_document_id: string;
  passage: string;
  speaker: string | null;
  date: string | null;
  house: string | null;
  chamber: string | null;
}

export interface AppliedFilterValue {
  id: string;
  name: string;
}

export interface AppliedFilters {
  date_from: string | null;
  date_to: string | null;
  speakers: AppliedFilterValue[];
  bills: AppliedFilterValue[];
}

export interface ClarificationExchange {
  question: string;
  answer: string;
}

export interface CompletionRequestContext {
  applied_filters: AppliedFilters | null;
  correction: string | null;
  clarification_history: ClarificationExchange[];
}

export const MAX_CLARIFICATION_RESPONSES = 2;

export interface CompletionAnswer {
  kind: "answer";
  answer: string;
  citations: CompletionCitation[];
  abstained: boolean;
  abstention_reason: string | null;
  applied_filters: AppliedFilters;
}

export interface CompletionClarification {
  kind: "clarification";
  clarification_question: string;
}

export type CompletionResponse = CompletionAnswer | CompletionClarification;

export type AnswerPart =
  | { kind: "text"; value: string }
  | { kind: "citation"; number: number };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isNullableString(value: unknown): value is string | null {
  return typeof value === "string" || value === null;
}

function isCitation(value: unknown): value is CompletionCitation {
  return (
    isRecord(value) &&
    typeof value.number === "number" &&
    Number.isInteger(value.number) &&
    typeof value.chunk_id === "string" &&
    typeof value.source_document_id === "string" &&
    typeof value.passage === "string" &&
    isNullableString(value.speaker) &&
    isNullableString(value.date) &&
    isNullableString(value.house) &&
    isNullableString(value.chamber)
  );
}

/** Validate a canonical label and stable ID returned for one filter. */
function isAppliedFilterValue(value: unknown): value is AppliedFilterValue {
  return (
    isRecord(value) &&
    typeof value.id === "string" &&
    typeof value.name === "string"
  );
}

/** Validate the structured filter values returned for a completed search. */
function isAppliedFilters(value: unknown): value is AppliedFilters {
  return (
    isRecord(value) &&
    isNullableString(value.date_from) &&
    isNullableString(value.date_to) &&
    Array.isArray(value.speakers) &&
    value.speakers.every(isAppliedFilterValue) &&
    Array.isArray(value.bills) &&
    value.bills.every(isAppliedFilterValue)
  );
}

/** Convert the HTTP answer/clarification union into a frontend-safe result. */
export function parseCompletionResponse(value: unknown): CompletionResponse {
  if (
    !isRecord(value) ||
    typeof value.clarification_required !== "boolean" ||
    !Array.isArray(value.citations) ||
    !value.citations.every(isCitation) ||
    typeof value.abstained !== "boolean" ||
    !isNullableString(value.abstention_reason)
  ) {
    throw new Error("The completion service returned an invalid response.");
  }

  if (value.clarification_required) {
    if (
      value.answer !== null ||
      value.citations.length !== 0 ||
      value.abstained ||
      value.abstention_reason !== null ||
      typeof value.clarification_question !== "string" ||
      !value.clarification_question.trim() ||
      value.applied_filters !== null
    ) {
      throw new Error("The completion service returned an invalid response.");
    }

    return {
      kind: "clarification",
      clarification_question: value.clarification_question,
    };
  }

  if (
    typeof value.answer !== "string" ||
    value.clarification_question !== null ||
    !isAppliedFilters(value.applied_filters)
  ) {
    throw new Error("The completion service returned an invalid response.");
  }

  return {
    kind: "answer",
    answer: value.answer,
    citations: value.citations,
    abstained: value.abstained,
    abstention_reason: value.abstention_reason,
    applied_filters: value.applied_filters,
  };
}

/** Keep the original question separate from stateless continuation context. */
export function completionRequestBody(
  question: string,
  context?: CompletionRequestContext,
): { question: string; context?: CompletionRequestContext } {
  if (!context) {
    return { question };
  }
  return { question, context };
}

/** Allow two clarification prompts before requiring a fresh question. */
export function canPresentAnotherClarification(currentCount: number): boolean {
  return currentCount < MAX_CLARIFICATION_RESPONSES;
}

export function answerBody(answer: string): string {
  const sourcesStart = answer.lastIndexOf("\n\nSources:\n");
  return sourcesStart === -1 ? answer : answer.slice(0, sourcesStart);
}

export function answerParts(
  answer: string,
  citations: CompletionCitation[],
): AnswerPart[] {
  const citationNumbers = new Set(citations.map((citation) => citation.number));
  const parts: AnswerPart[] = [];
  const marker = /\[(\d+)\]/g;
  let lastIndex = 0;
  let match: RegExpExecArray | null;

  while ((match = marker.exec(answer)) !== null) {
    const number = Number(match[1]);
    if (!citationNumbers.has(number)) {
      continue;
    }

    if (match.index > lastIndex) {
      parts.push({ kind: "text", value: answer.slice(lastIndex, match.index) });
    }

    parts.push({ kind: "citation", number });
    lastIndex = match.index + match[0].length;
  }

  if (lastIndex < answer.length) {
    parts.push({ kind: "text", value: answer.slice(lastIndex) });
  }

  return parts;
}

export function completionErrorMessage(
  body: unknown,
  status: number,
): string {
  if (isRecord(body) && typeof body.detail === "string") {
    return body.detail;
  }

  if (isRecord(body) && Array.isArray(body.detail)) {
    const messages = body.detail.flatMap((item) =>
      isRecord(item) && typeof item.msg === "string" ? [item.msg] : [],
    );
    if (messages.length > 0) {
      return messages.join(" ");
    }
  }

  return `The completion request failed (HTTP ${status}).`;
}
