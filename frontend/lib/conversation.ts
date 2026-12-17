import {
  type AppliedFilters,
  type ClarificationExchange,
  type CompletionRequestBody,
  type CompletionRequestContext,
  type CompletionResponse,
  type PageContextKind,
  type PageContextRequest,
  type StatedPageContextRole,
  canPresentAnotherClarification,
  completionRequestBody,
} from "./completion";

export const SELECTED_PASSAGE_CHARACTER_LIMIT = 2000;
export const CONVERSATION_STORAGE_KEY = "ask-conversation";
const STORAGE_VERSION = 1;

/** The speech, member, or bill page a question can be asked from. */
export interface PageContextRef {
  kind: PageContextKind;
  id: string;
  label: string;
}

/** Text highlighted within one speech part, located by character offsets. */
export interface PassageRef {
  part_id: string;
  start: number;
  end: number;
  text: string;
  truncated: boolean;
}

/** The page and passage a question was sent with, kept for its reruns. */
export interface FrozenPageContext {
  page: PageContextRef;
  passage: PassageRef | null;
}

export interface SearchThread {
  id: string;
  originalQuestion: string;
  pageContext: FrozenPageContext | null;
  statedRole: StatedPageContextRole | null;
  appliedFilters: AppliedFilters | null;
  clarificationHistory: ClarificationExchange[];
  clarificationCount: number;
  pendingClarification: string | null;
  correction: string | null;
}

export type Continuation =
  | { threadId: string; kind: "clarification" }
  | { threadId: string; kind: "filter_correction" };

export type ConversationMessage =
  | {
      id: string;
      role: "user";
      text: string;
      threadId: string;
      askedFrom: string | null;
    }
  | { id: string; role: "assistant"; result: CompletionResponse; threadId: string }
  | { id: string; role: "assistant"; notice: string; threadId: string };

export interface ConversationState {
  messages: ConversationMessage[];
  threads: Record<string, SearchThread>;
  continuation: Continuation | null;
}

/** What the composer currently offers to send with a new question. */
export interface CurrentPageContext {
  page: PageContextRef | null;
  passage: PassageRef | null;
}

/** A sent request, with the thread state to apply once its result arrives. */
export interface PendingRequest {
  state: ConversationState;
  threadId: string;
  body: CompletionRequestBody;
  thread: SearchThread;
  continuationKind: Continuation["kind"] | null;
}

export function emptyConversation(): ConversationState {
  return { messages: [], threads: {}, continuation: null };
}

function newId(): string {
  return crypto.randomUUID();
}

/** Describe a stated role the way the answer's filter row does. */
export function roleLabel(role: StatedPageContextRole): string {
  return role === "scope" ? "Only from" : "Like";
}

/** Build the page context a thread sends on every request. */
function pageContextRequest(thread: SearchThread): PageContextRequest | undefined {
  if (!thread.pageContext) {
    return undefined;
  }
  const { page, passage } = thread.pageContext;
  return {
    kind: page.kind,
    id: page.id,
    ...(passage
      ? {
          passage: {
            part_id: passage.part_id,
            start: passage.start,
            end: passage.end,
            text: passage.text,
          },
        }
      : {}),
    ...(thread.statedRole ? { role: thread.statedRole } : {}),
  };
}

function userMessage(text: string, thread: SearchThread): ConversationMessage {
  return {
    id: newId(),
    role: "user",
    text,
    threadId: thread.id,
    askedFrom: thread.pageContext?.page.label ?? null,
  };
}

/**
 * Start a new search, or continue the active clarification or filter correction.
 * New searches freeze the current page; continuations reuse the thread's frozen page.
 */
export function beginQuestion(
  state: ConversationState,
  rawText: string,
  current: CurrentPageContext,
): PendingRequest {
  const text = rawText.trim();
  if (!text) {
    throw new Error("Enter a question first.");
  }
  const activeThread = state.continuation
    ? state.threads[state.continuation.threadId]
    : undefined;

  let thread: SearchThread;
  let requestContext: CompletionRequestContext | undefined;
  let continuationKind: Continuation["kind"] | null = null;

  if (state.continuation && activeThread) {
    continuationKind = state.continuation.kind;
    if (continuationKind === "clarification") {
      if (!activeThread.pendingClarification) {
        throw new Error("That clarification is no longer active. Start a new question.");
      }
      const clarificationHistory = [
        ...activeThread.clarificationHistory,
        { question: activeThread.pendingClarification, answer: text },
      ];
      thread = { ...activeThread, clarificationHistory };
      requestContext = {
        applied_filters: activeThread.appliedFilters,
        correction: activeThread.correction,
        clarification_history: clarificationHistory,
      };
    } else {
      thread = { ...activeThread, correction: text };
      requestContext = {
        applied_filters: activeThread.appliedFilters,
        correction: text,
        clarification_history: [],
      };
    }
  } else {
    thread = {
      id: newId(),
      originalQuestion: text,
      pageContext: current.page
        ? { page: current.page, passage: current.passage }
        : null,
      statedRole: null,
      appliedFilters: null,
      clarificationHistory: [],
      clarificationCount: 0,
      pendingClarification: null,
      correction: null,
    };
  }

  return {
    state: {
      ...state,
      messages: [...state.messages, userMessage(text, thread)],
      threads: { ...state.threads, [thread.id]: thread },
    },
    threadId: thread.id,
    body: completionRequestBody(
      thread.originalQuestion,
      requestContext,
      pageContextRequest(thread),
    ),
    thread,
    continuationKind,
  };
}

/** Rerun a thread's question with the page used in the role the user chose. */
export function beginRoleSwap(
  state: ConversationState,
  threadId: string,
  role: StatedPageContextRole,
): PendingRequest {
  const existing = state.threads[threadId];
  if (!existing || !existing.pageContext) {
    throw new Error("That question was not asked from a page.");
  }
  const thread: SearchThread = {
    ...existing,
    statedRole: role,
    clarificationHistory: [],
    pendingClarification: null,
    correction: null,
  };
  return {
    state: {
      ...state,
      continuation: null,
      messages: [
        ...state.messages,
        userMessage(`Rerun using this page as “${roleLabel(role)}”`, thread),
      ],
      threads: { ...state.threads, [thread.id]: thread },
    },
    threadId: thread.id,
    body: completionRequestBody(
      thread.originalQuestion,
      undefined,
      pageContextRequest(thread),
    ),
    thread,
    continuationKind: null,
  };
}

/** Append a result and move the thread into its next state. */
export function receiveResult(
  state: ConversationState,
  pending: PendingRequest,
  result: CompletionResponse,
): ConversationState {
  const thread = pending.thread;
  if (result.kind === "answer") {
    return {
      messages: [
        ...state.messages,
        { id: newId(), role: "assistant", result, threadId: thread.id },
      ],
      threads: {
        ...state.threads,
        [thread.id]: {
          ...thread,
          appliedFilters: result.applied_filters,
          clarificationHistory: [],
          pendingClarification: null,
          correction: null,
        },
      },
      continuation: null,
    };
  }

  const clarificationCount = thread.clarificationCount + 1;
  if (!canPresentAnotherClarification(thread.clarificationCount)) {
    return {
      messages: [
        ...state.messages,
        {
          id: newId(),
          role: "assistant",
          threadId: thread.id,
          notice:
            "I still need more information. Please rephrase this as a new, self-contained question.",
        },
      ],
      threads: {
        ...state.threads,
        [thread.id]: {
          ...thread,
          clarificationHistory: [],
          clarificationCount,
          correction: null,
          pendingClarification: null,
        },
      },
      continuation: null,
    };
  }

  return {
    messages: [
      ...state.messages,
      { id: newId(), role: "assistant", result, threadId: thread.id },
    ],
    threads: {
      ...state.threads,
      [thread.id]: {
        ...thread,
        clarificationHistory:
          pending.continuationKind === "clarification" ? thread.clarificationHistory : [],
        clarificationCount,
        pendingClarification: result.clarification_question,
      },
    },
    continuation: { threadId: thread.id, kind: "clarification" },
  };
}

/** Put the composer into correction mode for an answer's applied filters. */
export function startFilterCorrection(
  state: ConversationState,
  threadId: string,
  appliedFilters: AppliedFilters,
): ConversationState {
  const thread = state.threads[threadId];
  if (!thread) {
    return state;
  }
  return {
    ...state,
    threads: {
      ...state.threads,
      [threadId]: {
        ...thread,
        appliedFilters,
        clarificationHistory: [],
        correction: null,
        pendingClarification: null,
      },
    },
    continuation: { threadId, kind: "filter_correction" },
  };
}

/** Leave any clarification or correction so the next question starts fresh. */
export function startFreshQuestion(state: ConversationState): ConversationState {
  return { ...state, continuation: null };
}

export function serializeConversation(state: ConversationState): string {
  return JSON.stringify({ version: STORAGE_VERSION, state });
}

/** Restore a stored conversation, or start empty when it is missing or unreadable. */
export function restoreConversation(raw: string | null): ConversationState {
  if (!raw) {
    return emptyConversation();
  }
  try {
    const parsed: unknown = JSON.parse(raw);
    if (
      typeof parsed === "object" &&
      parsed !== null &&
      "version" in parsed &&
      parsed.version === STORAGE_VERSION &&
      "state" in parsed &&
      typeof parsed.state === "object" &&
      parsed.state !== null
    ) {
      const state = parsed.state as Partial<ConversationState>;
      if (
        Array.isArray(state.messages) &&
        typeof state.threads === "object" &&
        state.threads !== null
      ) {
        return {
          messages: state.messages,
          threads: state.threads,
          continuation: state.continuation ?? null,
        };
      }
    }
  } catch {
    // Unreadable storage starts a fresh conversation.
  }
  return emptyConversation();
}

/**
 * Turn a selection into a passage inside one speech part.
 * A null end means the selection ran past the part, so it is trimmed to the part's end.
 */
export function trimSelection(
  partId: string,
  partText: string,
  start: number,
  end: number | null,
): PassageRef | null {
  const boundedStart = Math.max(0, Math.min(start, partText.length));
  let boundedEnd = Math.min(end ?? partText.length, partText.length);
  let truncated = end === null;
  if (boundedEnd - boundedStart > SELECTED_PASSAGE_CHARACTER_LIMIT) {
    boundedEnd = boundedStart + SELECTED_PASSAGE_CHARACTER_LIMIT;
    truncated = true;
  }
  if (boundedEnd <= boundedStart) {
    return null;
  }
  const text = partText.slice(boundedStart, boundedEnd);
  if (!text.trim()) {
    return null;
  }
  return { part_id: partId, start: boundedStart, end: boundedEnd, text, truncated };
}
