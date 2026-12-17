"use client";

import { FormEvent, KeyboardEvent, useState } from "react";
import {
  type AppliedFilters,
  type CompletionCitation,
  type CompletionResponse,
  type PageContextUsage,
  type StatedPageContextRole,
  answerBody,
  answerParts,
} from "@/lib/completion";
import { type SearchThread, roleLabel } from "@/lib/conversation";
import { useConversation } from "./ConversationProvider";

const suggestedQuestions = [
  "What did X talk about today in parliament?",
  "What bills were talked about today?",
  "Which members spoke about housing?",
];

const pageKindLabel = { speech: "speech", member: "member", bill: "bill" } as const;

function citationLabel(citation: CompletionCitation): string {
  return [citation.speaker, citation.date, citation.house, citation.chamber]
    .filter((value): value is string => Boolean(value))
    .join(" · ");
}

/** The shared Ask conversation, shown in the sidebar or the full-width Ask view. */
export function ConversationView({ variant }: { variant: "sidebar" | "full" }) {
  const {
    conversation,
    isLoading,
    error,
    currentPage,
    offeredPage,
    passage,
    ask,
    swapRole,
    correctFilters,
    startFresh,
    dismissPage,
    restorePage,
    removePassage,
  } = useConversation();
  const [question, setQuestion] = useState("");
  const [openCitation, setOpenCitation] = useState<string | null>(null);
  const { messages, threads, continuation } = conversation;
  const activeThread = continuation ? threads[continuation.threadId] : undefined;

  async function submit(text: string) {
    if (await ask(text)) {
      setQuestion("");
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submit(question);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void submit(question);
    }
  }

  return (
    <div className={`conversation-view conversation-view-${variant}`}>
      <div className="conversation" aria-live="polite">
        {messages.length === 0 && !isLoading ? (
          <div className="welcome">
            <span className="welcome-symbol" aria-hidden="true">
              ✳
            </span>
            <h2>What would you like to know?</h2>
            <p>
              Ask a question about parliamentary speeches. On a speech, member, or bill
              page, the page goes along with your question.
            </p>
            {variant === "full" && (
              <div className="suggestions" aria-label="Suggested questions">
                {suggestedQuestions.map((suggestion) => (
                  <button
                    className="suggestion"
                    key={suggestion}
                    onClick={() => void submit(suggestion)}
                    type="button"
                  >
                    {suggestion}
                    <span aria-hidden="true">↗</span>
                  </button>
                ))}
              </div>
            )}
          </div>
        ) : (
          <div className="message-list">
            {messages.map((message) =>
              message.role === "user" ? (
                <article className="message message-user" key={message.id}>
                  <div className="message-label">
                    YOU
                    {message.askedFrom && (
                      <span className="asked-from"> · asked from {message.askedFrom}</span>
                    )}
                  </div>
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
                  disabled={isLoading}
                  onCorrectFilters={(filters) => {
                    correctFilters(message.threadId, filters);
                    setQuestion("");
                  }}
                  onSwapRole={(role) => void swapRole(message.threadId, role)}
                  openCitation={openCitation}
                  onToggleCitation={(citationKey) =>
                    setOpenCitation((current) => (current === citationKey ? null : citationKey))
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
            onClick={() => {
              startFresh();
              setQuestion("");
            }}
            type="button"
          >
            Start a new question
          </button>
        </div>
      )}

      {!continuation && (offeredPage || currentPage) && (
        <div className="page-context-line" role="status">
          {offeredPage ? (
            <>
              <span>
                Using this {pageKindLabel[offeredPage.kind]}: <strong>{offeredPage.label}</strong>
              </span>
              <button
                aria-label="Don't include this page"
                className="text-button"
                onClick={dismissPage}
                type="button"
              >
                ✕
              </button>
            </>
          ) : currentPage ? (
            <button className="text-button" onClick={restorePage} type="button">
              Include this {pageKindLabel[currentPage.kind]} with my question
            </button>
          ) : null}
        </div>
      )}

      {!continuation && offeredPage && passage && (
        <div className="selected-passage" role="status">
          <div>
            <span className="metadata-label">SELECTED PASSAGE</span>
            <blockquote>{passage.text}</blockquote>
            {passage.truncated && (
              <span className="metadata-label">
                Trimmed to one speaker’s words and at most 2,000 characters.
              </span>
            )}
          </div>
          <button
            aria-label="Remove selected passage"
            className="text-button"
            onClick={removePassage}
            type="button"
          >
            ✕
          </button>
        </div>
      )}

      <form className="composer" onSubmit={handleSubmit}>
        <label className="visually-hidden" htmlFor={`question-${variant}`}>
          Ask a question
        </label>
        <textarea
          id={`question-${variant}`}
          name="question"
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder={
            continuation?.kind === "clarification"
              ? "Answer the clarification…"
              : continuation?.kind === "filter_correction"
                ? "Describe the filter correction…"
                : offeredPage
                  ? `Ask about this ${pageKindLabel[offeredPage.kind]}…`
                  : "Ask about a speech, member, or bill…"
          }
          rows={2}
          value={question}
        />
        <div className="composer-footer">
          <span>Enter to send · Shift + Enter for a new line</span>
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
    </div>
  );
}

/** Describe how the page was used, for the search filters row. */
function usageLabel(usage: PageContextUsage): string {
  const role =
    usage.role === "unused"
      ? "not used"
      : `used as “${roleLabel(usage.role)}”`;
  const source = usage.role_source === "stated" ? " (your choice)" : "";
  return `This page (${usage.label}): ${role}${source}`;
}

/** Render an answer, clarification, and the result's provenance controls. */
function AssistantMessage({
  messageId,
  result,
  thread,
  disabled,
  onCorrectFilters,
  onSwapRole,
  openCitation,
  onToggleCitation,
}: {
  messageId: string;
  result: CompletionResponse;
  thread: SearchThread | undefined;
  disabled: boolean;
  onCorrectFilters: (filters: AppliedFilters) => void;
  onSwapRole: (role: StatedPageContextRole) => void;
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
  const usage = result.page_context_usage;
  const filterLabels = [
    result.applied_filters.date_from || result.applied_filters.date_to
      ? `Date: ${result.applied_filters.date_from ?? "any"} to ${result.applied_filters.date_to ?? "any"}`
      : null,
    ...result.applied_filters.speakers.map((speaker) => `Speaker: ${speaker.name}`),
    ...result.applied_filters.bills.map((bill) => `Bill: ${bill.name}`),
  ].filter((label): label is string => label !== null);
  const swapRoles = usage
    ? (["scope", "seed"] as const).filter((role) => role !== usage.role)
    : [];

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
              onClick={() => onToggleCitation(`${messageId}-${part.number}`)}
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
          <p>No metadata filters applied from your wording.</p>
        ) : (
          <ul>
            {filterLabels.map((label) => (
              <li key={label}>{label}</li>
            ))}
          </ul>
        )}
        {usage && (
          <div className="page-usage">
            <p>{usageLabel(usage)}</p>
            {usage.role === "seed" && usage.seed_passage_count !== null && (
              <p>
                {usage.seed_passage_count === 0
                  ? "The page had no indexed passages to search from."
                  : `${usage.seed_passage_count} passage${
                      usage.seed_passage_count === 1 ? "" : "s"
                    } from the page guided the search.`}
              </p>
            )}
            {usage.passage_role && (
              <p>
                Selected passage:{" "}
                {usage.passage_role === "subject"
                  ? "answered about directly"
                  : "used to find similar arguments"}
              </p>
            )}
            {thread?.pageContext && (
              <div className="page-usage-actions">
                {swapRoles.map((role) => (
                  <button
                    className="text-button"
                    disabled={disabled}
                    key={role}
                    onClick={() => onSwapRole(role)}
                    type="button"
                  >
                    Use page as “{roleLabel(role)}”
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {thread && (
          <button
            className="text-button correct-filters-button"
            disabled={disabled || thread.clarificationCount > 2}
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
                  <span className="source-summary">{label || "Source excerpt"}</span>
                  <span className="source-action">
                    {isOpen ? "Hide excerpt" : "Read excerpt"}
                  </span>
                </button>
                <div className="source-detail" hidden={!isOpen} id={`excerpt-${citationKey}`}>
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
