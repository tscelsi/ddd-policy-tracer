"use client";

import { FormEvent, KeyboardEvent, useState } from "react";
import {
  AppliedFilters,
  answerBody,
  answerParts,
  canPresentAnotherClarification,
  ClarificationExchange,
  CompletionCitation,
  CompletionResponse,
  completionRequestBody,
  completionErrorMessage,
  parseCompletionResponse,
} from "@/lib/completion";

interface SearchThread {
  id: string;
  originalQuestion: string;
  appliedFilters: AppliedFilters | null;
  clarificationHistory: ClarificationExchange[];
  clarificationCount: number;
  pendingClarification: string | null;
  correction: string | null;
}

type ContinuationMode =
  | { threadId: string; kind: "clarification" }
  | { threadId: string; kind: "filter_correction" };

type Message =
  | { id: string; role: "user"; text: string; threadId: string }
  | {
      id: string;
      role: "assistant";
      result: CompletionResponse;
      threadId: string;
    }
  | {
      id: string;
      role: "assistant";
      notice: string;
      threadId: string;
    };

const suggestedQuestions = [
  "What did X talk about today in parliament?",
  "What bills were talked about today?",
  "Which members spoke about housing?",
];

function citationLabel(citation: CompletionCitation): string {
  return [citation.speaker, citation.date, citation.house, citation.chamber]
    .filter((value): value is string => Boolean(value))
    .join(" · ");
}

export default function Home() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [threads, setThreads] = useState<Record<string, SearchThread>>({});
  const [continuation, setContinuation] = useState<ContinuationMode | null>(null);
  const [question, setQuestion] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [openCitation, setOpenCitation] = useState<string | null>(null);

  const activeThread = continuation ? threads[continuation.threadId] : undefined;

  /** Submit a fresh question or a contextual clarification/filter correction. */
  async function submitQuestion(rawQuestion: string) {
    const submittedQuestion = rawQuestion.trim();
    if (!submittedQuestion || isLoading) {
      return;
    }

    setError(null);
    let thread: SearchThread;
    let requestContext:
      | {
          applied_filters: AppliedFilters | null;
          correction: string | null;
          clarification_history: ClarificationExchange[];
        }
      | undefined;
    let nextClarificationHistory: ClarificationExchange[] = [];

    if (continuation && activeThread) {
      thread = activeThread;
      if (continuation.kind === "clarification") {
        if (!thread.pendingClarification) {
          setError("That clarification is no longer active. Start a new question.");
          return;
        }
        nextClarificationHistory = [
          ...thread.clarificationHistory,
          {
            question: thread.pendingClarification,
            answer: submittedQuestion,
          },
        ];
        requestContext = {
          applied_filters: thread.appliedFilters,
          correction: thread.correction,
          clarification_history: nextClarificationHistory,
        };
      } else {
        requestContext = {
          applied_filters: thread.appliedFilters,
          correction: submittedQuestion,
          clarification_history: [],
        };
        thread = { ...thread, correction: submittedQuestion };
      }
    } else {
      thread = {
        id: crypto.randomUUID(),
        originalQuestion: submittedQuestion,
        appliedFilters: null,
        clarificationHistory: [],
        clarificationCount: 0,
        pendingClarification: null,
        correction: null,
      };
      setThreads((current) => ({ ...current, [thread.id]: thread }));
    }

    setMessages((current) => [
      ...current,
      {
        id: crypto.randomUUID(),
        role: "user",
        text: submittedQuestion,
        threadId: thread.id,
      },
    ]);
    setIsLoading(true);

    try {
      const response = await fetch("/api/completion", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(
          completionRequestBody(thread.originalQuestion, requestContext),
        ),
      });

      let payload: unknown;
      try {
        payload = await response.json();
      } catch {
        throw new Error("The completion service returned an unreadable response.");
      }

      if (!response.ok) {
        throw new Error(completionErrorMessage(payload, response.status));
      }

      const result = parseCompletionResponse(payload);
      if (result.kind === "clarification") {
        const clarificationCount = thread.clarificationCount + 1;
        if (!canPresentAnotherClarification(thread.clarificationCount)) {
          setMessages((current) => [
            ...current,
            {
              id: crypto.randomUUID(),
              role: "assistant",
              threadId: thread.id,
              notice:
                "I still need more information. Please rephrase this as a new, self-contained question.",
            },
          ]);
          setThreads((current) => ({
            ...current,
            [thread.id]: {
              ...thread,
              clarificationHistory: [],
              clarificationCount,
              correction: null,
              pendingClarification: null,
            },
          }));
          setContinuation(null);
        } else {
          setMessages((current) => [
            ...current,
            {
              id: crypto.randomUUID(),
              role: "assistant",
              result,
              threadId: thread.id,
            },
          ]);
          setThreads((current) => ({
            ...current,
            [thread.id]: {
              ...thread,
              clarificationHistory:
                continuation?.kind === "clarification"
                  ? nextClarificationHistory
                  : [],
              clarificationCount,
              pendingClarification: result.clarification_question,
              correction: thread.correction,
            },
          }));
          setContinuation({ threadId: thread.id, kind: "clarification" });
        }
      } else {
        setMessages((current) => [
          ...current,
          {
            id: crypto.randomUUID(),
            role: "assistant",
            result,
            threadId: thread.id,
          },
        ]);
        setThreads((current) => ({
          ...current,
          [thread.id]: {
            ...thread,
            appliedFilters: result.applied_filters,
            clarificationHistory: [],
            pendingClarification: null,
            correction: null,
          },
        }));
        setContinuation(null);
      }
      setQuestion("");
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The request failed. Please try again.",
      );
    } finally {
      setIsLoading(false);
    }
  }

  /** Submit the current composer contents without reloading the page. */
  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitQuestion(question);
  }

  /** Send on Enter while preserving Shift+Enter for multi-line questions. */
  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submitQuestion(question);
    }
  }

  /** Open a correction using the filters attached to the selected answer. */
  function startFilterCorrection(
    threadId: string,
    appliedFilters: AppliedFilters,
  ) {
    const thread = threads[threadId];
    if (!thread || isLoading || thread.clarificationCount > 2) {
      return;
    }
    setThreads((current) => ({
      ...current,
      [threadId]: {
        ...thread,
        appliedFilters,
        clarificationHistory: [],
        correction: null,
        pendingClarification: null,
      },
    }));
    setQuestion("");
    setError(null);
    setContinuation({ threadId, kind: "filter_correction" });
  }

  /** Exit a contextual exchange and prepare an independent question. */
  function startFreshQuestion() {
    setQuestion("");
    setError(null);
    setContinuation(null);
  }

  return (
    <main className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">
            P
          </span>
          <span>PARLIAMENTARY RECORD</span>
        </div>
        <nav className="top-nav" aria-label="Main navigation">
          <a className="nav-item nav-item-active" href="/ask">Ask</a>
          <a className="nav-item" href="/speeches">Speech chunks</a>
        </nav>
      </header>

      <section className="chat-frame" aria-label="Parliament question and answer">
        <div className="chat-heading">
          <div>
            <p className="eyebrow">COMPLETION</p>
            <h1>Ask Parliament</h1>
            <p className="intro">
              Explore what was said and which bills were discussed.
            </p>
          </div>
          <span className="session-note">New questions start fresh</span>
        </div>

        <div className="conversation" aria-live="polite">
          {messages.length === 0 && !isLoading ? (
            <div className="welcome">
              <span className="welcome-symbol" aria-hidden="true">
                ✳
              </span>
              <h2>What would you like to know?</h2>
              <p>
                Ask a question about parliamentary speeches. Answers include
                source excerpts so you can check the evidence.
              </p>
              <div className="suggestions" aria-label="Suggested questions">
                {suggestedQuestions.map((suggestion) => (
                  <button
                    className="suggestion"
                    key={suggestion}
                    onClick={() => void submitQuestion(suggestion)}
                    type="button"
                  >
                    {suggestion}
                    <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="message-list">
              {messages.map((message) =>
                message.role === "user" ? (
                  <article className="message message-user" key={message.id}>
                    <div className="message-label">YOU</div>
                    <p>{message.text}</p>
                  </article>
                ) : "notice" in message ? (
                  <article
                    className="message message-assistant clarification-limit"
                    key={message.id}
                  >
                    <div className="message-label">PARLIAMENTARY RECORD</div>
                    <p>{message.notice}</p>
                  </article>
                ) : (
                  <AssistantMessage
                    key={message.id}
                    messageId={message.id}
                    result={message.result}
                    thread={threads[message.threadId]}
                    onCorrectFilters={(filters) =>
                      startFilterCorrection(message.threadId, filters)
                    }
                    openCitation={openCitation}
                    onToggleCitation={(citationKey) =>
                      setOpenCitation((current) =>
                        current === citationKey ? null : citationKey,
                      )
                    }
                  />
                ),
              )}
              {isLoading && (
                <div className="message message-assistant loading-message">
                  <div className="message-label">PARLIAMENTARY RECORD</div>
                  <p>
                    <span className="loading-dot" aria-hidden="true" />
                    Checking filters, searching speeches, and preparing an answer…
                  </p>
                </div>
              )}
            </div>
          )}

          {error && (
            <div className="error-banner" role="alert">
              <strong>We couldn’t complete that request.</strong>
              <span>{error}</span>
            </div>
          )}
        </div>

        {continuation && activeThread && (
          <div className="continuation-banner" role="status">
            <div>
              <strong>
                {continuation.kind === "clarification"
                  ? "Answering a clarification"
                  : "Correcting search filters"}
              </strong>
              <span>{activeThread.originalQuestion}</span>
            </div>
            <button
              className="text-button"
              disabled={isLoading}
              onClick={startFreshQuestion}
              type="button"
            >
              Start a new question
            </button>
          </div>
        )}
        <form className="composer" onSubmit={handleSubmit}>
          <label className="visually-hidden" htmlFor="question">
            Ask a question
          </label>
          <textarea
            id="question"
            name="question"
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={
              continuation?.kind === "clarification"
                ? "Answer the clarification…"
                : continuation?.kind === "filter_correction"
                  ? "Describe the filter correction…"
                  : "Ask about a speech, member, or bill…"
            }
            rows={2}
            value={question}
          />
          <div className="composer-footer">
            <span>
              {continuation
                ? "Enter to send · Shift + Enter for a new line"
                : "Each new question is a fresh search · Shift + Enter for a new line"}
            </span>
            <button
              className="send-button"
              disabled={!question.trim() || isLoading}
              type="submit"
            >
              {isLoading
                ? "Searching…"
                : continuation?.kind === "clarification"
                  ? "Reply"
                  : continuation?.kind === "filter_correction"
                    ? "Rerun search"
                    : "Ask"}
              <span aria-hidden="true">↗</span>
            </button>
          </div>
        </form>
        <p className="privacy-note">
          Answers are based on available parliamentary records and may not cover
          every debate.
        </p>
      </section>
    </main>
  );
}

/** Render an answer, clarification, and the result's provenance controls. */
function AssistantMessage({
  messageId,
  result,
  thread,
  onCorrectFilters,
  openCitation,
  onToggleCitation,
}: {
  messageId: string;
  result: CompletionResponse;
  thread: SearchThread | undefined;
  onCorrectFilters: (filters: AppliedFilters) => void;
  openCitation: string | null;
  onToggleCitation: (citationKey: string) => void;
}) {
  if (result.kind === "clarification") {
    return (
      <article className="message message-assistant">
        <div className="message-label">CLARIFICATION NEEDED</div>
        <p className="clarification-question">{result.clarification_question}</p>
      </article>
    );
  }

  const content = answerBody(result.answer);
  const citations = result.citations;
  const parts = answerParts(content, citations);
  const filterLabels = [
    result.applied_filters.date_from || result.applied_filters.date_to
      ? `Date: ${result.applied_filters.date_from ?? "any"} to ${result.applied_filters.date_to ?? "any"}`
      : null,
    ...result.applied_filters.speakers.map((speaker) => `Speaker: ${speaker.name}`),
    ...result.applied_filters.bills.map((bill) => `Bill: ${bill.name}`),
  ].filter((label): label is string => label !== null);

  return (
    <article className="message message-assistant">
      <div className="message-label">PARLIAMENTARY RECORD</div>
      {result.abstained && (
        <div className="abstention-banner">
          <strong>Not enough evidence to answer confidently</strong>
          {result.abstention_reason && <span>{result.abstention_reason}</span>}
        </div>
      )}
      <div className="answer-text">
        {parts.map((part, index) =>
          part.kind === "citation" ? (
            <button
              aria-label={`Show source excerpt ${part.number}`}
              className="inline-citation"
              key={`${part.number}-${index}`}
              onClick={() =>
                onToggleCitation(`${messageId}-${part.number}`)
              }
              type="button"
            >
              [{part.number}]
            </button>
          ) : (
            <span key={`text-${index}`}>{part.value}</span>
          ),
        )}
      </div>

      <section className="applied-filters" aria-label="Applied search filters">
        <div className="applied-filters-heading">SEARCH FILTERS</div>
        {filterLabels.length === 0 ? (
          <p>No metadata filters applied.</p>
        ) : (
          <ul>
            {filterLabels.map((label) => (
              <li key={label}>{label}</li>
            ))}
          </ul>
        )}
        {thread && (
          <button
            className="text-button correct-filters-button"
            disabled={thread.clarificationCount > 2}
            onClick={() => onCorrectFilters(result.applied_filters)}
            type="button"
          >
            Correct filters
          </button>
        )}
      </section>

      {citations.length > 0 && (
        <section className="sources" aria-label="Sources">
          <div className="sources-heading">
            <span>SUPPORTING EXCERPTS</span>
            <span>{citations.length}</span>
          </div>
          {citations.map((citation) => {
            const citationKey = `${messageId}-${citation.number}`;
            const isOpen = openCitation === citationKey;
            const label = citationLabel(citation);

            return (
              <article className="source-card" key={citation.number}>
                <button
                  aria-controls={`excerpt-${citationKey}`}
                  aria-expanded={isOpen}
                  className="source-toggle"
                  onClick={() => onToggleCitation(citationKey)}
                  type="button"
                >
                  <span className="source-number">[{citation.number}]</span>
                  <span className="source-summary">
                    {label || "Source excerpt"}
                  </span>
                  <span className="source-action">
                    {isOpen ? "Hide excerpt" : "Read excerpt"}
                  </span>
                </button>
                <div
                  className="source-detail"
                  hidden={!isOpen}
                  id={`excerpt-${citationKey}`}
                >
                  <blockquote>{citation.passage}</blockquote>
                  <dl className="source-metadata">
                    <MetadataItem label="Speaker" value={citation.speaker} />
                    <MetadataItem label="Date" value={citation.date} />
                    <MetadataItem label="House" value={citation.house} />
                    <MetadataItem label="Chamber" value={citation.chamber} />
                  </dl>
                </div>
              </article>
            );
          })}
        </section>
      )}
    </article>
  );
}

function MetadataItem({ label, value }: { label: string; value: string | null }) {
  if (!value) {
    return null;
  }

  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}
