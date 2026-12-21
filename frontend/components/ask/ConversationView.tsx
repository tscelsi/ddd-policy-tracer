"use client";

import { FormEvent, KeyboardEvent, useRef, useState } from "react";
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
import {
  type AnswerImpact,
  bulbComparison,
  impactSummary,
  roughNumber,
  stageLabel,
} from "@/lib/footprint";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { cn } from "@/lib/utils";
import { useConversation } from "./ConversationProvider";
import { useStickToBottom } from "./useStickToBottom";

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
  const inset = variant === "sidebar" ? "mx-4" : "mx-6 sm:mx-8";
  const scrollRef = useRef<HTMLDivElement>(null);
  const contentRef = useRef<HTMLDivElement>(null);
  const { stick } = useStickToBottom(scrollRef, contentRef, variant === "sidebar");

  async function submit(text: string) {
    stick();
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
    <div className="flex min-h-0 flex-1 flex-col">
      <div
        aria-live="polite"
        className={cn(
          "flex flex-1 flex-col",
          variant === "sidebar" ? "overflow-y-auto px-4" : "px-6 sm:px-8",
        )}
        ref={scrollRef}
      >
        <div className="flex flex-1 flex-col" ref={contentRef}>
          {messages.length === 0 && !isLoading ? (
            <div className="mx-auto flex max-w-xl flex-1 flex-col items-center justify-center py-12 text-center">
              <span aria-hidden="true" className="kicker">
                ✶ Inquiry desk ✶
              </span>
              <h2 className="mt-3 font-display text-3xl font-semibold tracking-[-0.01em]">
                What would you like to know?
              </h2>
              <p className="mt-2 max-w-md text-muted-foreground italic">
                Ask a question about parliamentary speeches. On a speech, member, or bill
                page, the page goes along with your question.
              </p>
              {variant === "full" && (
                <div
                  aria-label="Suggested questions"
                  className="mt-7 grid w-full max-w-lg border-t border-rule"
                >
                  {suggestedQuestions.map((suggestion) => (
                    <button
                      className="flex items-center justify-between gap-3 border-b border-border px-1 py-3 text-left transition-colors hover:bg-card hover:text-kicker"
                      key={suggestion}
                      onClick={() => void submit(suggestion)}
                      type="button"
                    >
                      {suggestion}
                      <span aria-hidden="true" className="text-kicker">
                        →
                      </span>
                    </button>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="flex flex-col gap-7 py-6">
              {messages.map((message) =>
                message.role === "user" ? (
                  <article
                    className="ml-auto w-[min(92%,600px)] border-l-2 border-rule bg-card px-4 py-3"
                    key={message.id}
                  >
                    <div className="label-caps mb-1.5">
                      You asked
                      {message.askedFrom && (
                        <span className="tracking-normal normal-case">
                          {" "}
                          · from {message.askedFrom}
                        </span>
                      )}
                    </div>
                    <p className="font-display text-lg leading-snug whitespace-pre-wrap">
                      {message.text}
                    </p>
                  </article>
                ) : "notice" in message ? (
                  <article
                    className="border-l-2 border-kicker bg-highlight/40 px-4 py-3"
                    key={message.id}
                  >
                    <div className="kicker mb-1.5">The record</div>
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
                <div>
                  <div className="kicker mb-1.5">The record</div>
                  <p className="flex items-center gap-2.5 text-muted-foreground italic">
                    <span
                      aria-hidden="true"
                      className="size-2 animate-pulse rounded-full bg-kicker"
                    />
                    Checking filters, searching speeches, and preparing an answer…
                  </p>
                </div>
              )}
            </div>
          )}

          {error && (
            <div
              className="mb-5 flex flex-col gap-1 border-y-2 border-destructive py-3 text-sm text-destructive"
              role="alert"
            >
              <strong>We couldn’t complete that request.</strong>
              <span className="text-foreground">{error}</span>
            </div>
          )}
        </div>
      </div>

      {continuation && activeThread && (
        <div
          className={cn(
            inset,
            "mb-2 flex flex-col gap-2 border border-rule bg-card px-3 py-2 text-sm sm:flex-row sm:items-center sm:justify-between",
          )}
          role="status"
        >
          <div className="flex min-w-0 flex-col">
            <strong className="kicker">
              {continuation.kind === "clarification"
                ? "Answering a clarification"
                : "Correcting search filters"}
            </strong>
            <span className="truncate italic">{activeThread.originalQuestion}</span>
          </div>
          <Button
            className="h-auto self-start p-0 font-sans text-xs"
            disabled={isLoading}
            onClick={() => {
              startFresh();
              setQuestion("");
            }}
            type="button"
            variant="link"
          >
            Start a new question
          </Button>
        </div>
      )}

      {!continuation && (offeredPage || currentPage) && (
        <div
          className={cn(
            inset,
            "mb-2 flex items-start justify-between gap-2 border-y border-border py-2 font-sans text-xs",
          )}
          role="status"
        >
          {offeredPage ? (
            <>
              <span>
                Using this {pageKindLabel[offeredPage.kind]}:{" "}
                <strong className="font-serif text-sm">{offeredPage.label}</strong>
              </span>
              <Button
                aria-label="Don't include this page"
                className="size-6 shrink-0"
                onClick={dismissPage}
                size="icon-xs"
                type="button"
                variant="ghost"
              >
                ✕
              </Button>
            </>
          ) : currentPage ? (
            <Button
              className="h-auto p-0 font-sans text-xs"
              onClick={restorePage}
              type="button"
              variant="link"
            >
              Include this {pageKindLabel[currentPage.kind]} with my question
            </Button>
          ) : null}
        </div>
      )}

      {!continuation && offeredPage && passage && (
        <div
          className={cn(inset, "mb-2 flex items-start justify-between gap-2 border border-border bg-card px-3 py-2")}
          role="status"
        >
          <div className="min-w-0">
            <span className="label-caps">Selected passage</span>
            <blockquote className="my-1 line-clamp-5 border-l-2 border-kicker pl-3 text-sm italic">
              {passage.text}
            </blockquote>
            {passage.truncated && (
              <span className="label-caps">
                Trimmed to one speaker’s words and at most 2,000 characters.
              </span>
            )}
          </div>
          <Button
            aria-label="Remove selected passage"
            className="size-6 shrink-0"
            onClick={removePassage}
            size="icon-xs"
            type="button"
            variant="ghost"
          >
            ✕
          </Button>
        </div>
      )}

      <form
        className={cn(
          inset,
          "border border-rule bg-card p-2 focus-within:ring-[3px] focus-within:ring-ring/30",
          variant === "sidebar" && "mb-4",
        )}
        onSubmit={handleSubmit}
      >
        <label className="sr-only" htmlFor={`question-${variant}`}>
          Ask a question
        </label>
        <Textarea
          className="min-h-14 resize-y border-0 bg-transparent font-serif text-base shadow-none focus-visible:ring-0 md:text-base"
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
        <div className="mt-1 flex items-center justify-between gap-3 px-1 font-sans text-[11px] text-muted-foreground">
          <span>Enter to send · Shift + Enter for a new line</span>
          <Button
            disabled={!question.trim() || isLoading}
            size="sm"
            type="submit"
          >
            {isLoading
              ? "Searching…"
              : continuation?.kind === "clarification"
                ? "Reply"
                : continuation?.kind === "filter_correction"
                  ? "Rerun search"
                  : "Ask"}
            <span aria-hidden="true">→</span>
          </Button>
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
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const citationOpenHere = openCitation?.startsWith(`${messageId}-`) ?? false;
  // Clicking a [n] marker in the answer opens its excerpt, so the list shows too.
  const sourcesShown = sourcesOpen || citationOpenHere;

  function toggleSources() {
    if (sourcesShown) {
      setSourcesOpen(false);
      if (citationOpenHere && openCitation) {
        onToggleCitation(openCitation);
      }
    } else {
      setSourcesOpen(true);
    }
  }

  if (result.kind === "clarification") {
    return (
      <article>
        <div className="kicker mb-1.5">Clarification needed</div>
        <p className="border-l-2 border-kicker bg-card px-4 py-3 font-display text-lg">
          {result.clarification_question}
        </p>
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
    <article>
      <div className="kicker mb-1.5">The record</div>
      {result.abstained && (
        <div className="mb-3 flex flex-col gap-0.5 border-l-2 border-kicker bg-highlight/40 px-3 py-2 text-sm">
          <strong>Not enough evidence to answer confidently</strong>
          {result.abstention_reason && <span>{result.abstention_reason}</span>}
        </div>
      )}
      <div className="text-[16.5px] leading-[1.75] [overflow-wrap:anywhere] whitespace-pre-wrap">
        {parts.map((part, index) =>
          part.kind === "citation" ? (
            <button
              aria-label={`Show source excerpt ${part.number}`}
              className="cursor-pointer px-0.5 align-super font-sans text-[0.7em] font-semibold text-kicker hover:underline"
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

      <section
        aria-label="Applied search filters"
        className="mt-4 border-t border-border pt-3 font-sans text-xs text-muted-foreground"
      >
        <div className="label-caps mb-1.5">Search filters</div>
        {filterLabels.length === 0 ? (
          <p className="italic">No metadata filters applied from your wording.</p>
        ) : (
          <ul className="flex flex-wrap gap-1.5">
            {filterLabels.map((label) => (
              <li key={label}>
                <Badge variant="outline">{label}</Badge>
              </li>
            ))}
          </ul>
        )}
        {usage && (
          <div className="mt-2 space-y-0.5">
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
              <div className="flex flex-wrap gap-3">
                {swapRoles.map((role) => (
                  <Button
                    className="h-auto p-0 text-xs"
                    disabled={disabled}
                    key={role}
                    onClick={() => onSwapRole(role)}
                    type="button"
                    variant="link"
                  >
                    Use page as “{roleLabel(role)}”
                  </Button>
                ))}
              </div>
            )}
          </div>
        )}
        {thread && (
          <Button
            className="mt-1 h-auto p-0 text-xs"
            disabled={disabled || thread.clarificationCount > 2}
            onClick={() => onCorrectFilters(result.applied_filters)}
            type="button"
            variant="link"
          >
            Correct filters
          </Button>
        )}
      </section>

      {result.impact && <AnswerFootprint impact={result.impact} />}

      {citations.length > 0 && (
        <section aria-label="Sources" className="mt-5 border-t-2 border-rule">
          <button
            aria-controls={`sources-${messageId}`}
            aria-expanded={sourcesShown}
            className="label-caps flex w-full cursor-pointer items-center justify-between py-2 text-left transition-colors hover:text-kicker"
            onClick={toggleSources}
            type="button"
          >
            <span>
              <span aria-hidden="true" className="mr-1.5 inline-block w-2">
                {sourcesShown ? "▾" : "▸"}
              </span>
              Supporting excerpts
            </span>
            <span>
              {citations.length} · {sourcesShown ? "Hide" : "Show"}
            </span>
          </button>
          <div hidden={!sourcesShown} id={`sources-${messageId}`}>
            {citations.map((citation) => {
              const citationKey = `${messageId}-${citation.number}`;
              const isOpen = openCitation === citationKey;
              const label = citationLabel(citation);

              return (
                <article className="border-t border-border" key={citation.number}>
                  <button
                    aria-controls={`excerpt-${citationKey}`}
                    aria-expanded={isOpen}
                    className="flex w-full cursor-pointer items-center gap-3 py-2.5 text-left transition-colors hover:bg-card"
                    onClick={() => onToggleCitation(citationKey)}
                    type="button"
                  >
                    <span className="font-sans text-xs font-semibold text-kicker">
                      [{citation.number}]
                    </span>
                    <span className="flex-1 text-sm">{label || "Source excerpt"}</span>
                    <span className="font-sans text-[11px] whitespace-nowrap text-muted-foreground">
                      {isOpen ? "Hide excerpt" : "Read excerpt"}
                    </span>
                  </button>
                  <div
                    className="pb-4 pl-8"
                    hidden={!isOpen}
                    id={`excerpt-${citationKey}`}
                  >
                    <blockquote className="mb-3 border-l-2 border-kicker pl-3 text-[15px] leading-relaxed whitespace-pre-wrap italic">
                      {citation.passage}
                    </blockquote>
                    <dl className="flex flex-wrap gap-x-5 gap-y-2">
                      <MetadataItem label="Speaker" value={citation.speaker} />
                      <MetadataItem label="Date" value={citation.date} />
                      <MetadataItem label="House" value={citation.house} />
                      <MetadataItem label="Chamber" value={citation.chamber} />
                    </dl>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}
    </article>
  );
}

/** Show the estimated energy and water behind one answer, with its per-stage split. */
function AnswerFootprint({ impact }: { impact: AnswerImpact }) {
  const usedModels = impact.stages.filter((stage) => stage.energy_wh.central > 0);
  return (
    <details
      aria-label="Energy and water used"
      className="mt-3 font-sans text-xs text-muted-foreground"
    >
      <summary className="cursor-pointer hover:text-foreground">{impactSummary(impact)}</summary>
      <div className="mt-1.5 space-y-1.5 border-l-2 border-border pl-3">
        <p>
          That is {bulbComparison(impact.energy_wh.central)}.{" "}
          {roughNumber(impact.onsite_water_ml.central)} mL of the water cools the data centre;
          the rest is used generating its electricity.
        </p>
        {usedModels.length > 0 && (
          <ul className="space-y-0.5">
            {usedModels.map((stage) => (
              <li key={stage.stage}>
                {stageLabel(stage.stage)}: {roughNumber(stage.energy_wh.central)} Wh,{" "}
                {roughNumber(stage.water_ml.central)} mL
                {stage.input_tokens + stage.output_tokens > 0 &&
                  ` · ${(stage.input_tokens + stage.output_tokens).toLocaleString()} tokens`}
              </li>
            ))}
          </ul>
        )}
        <p className="italic">
          Estimated from token counts and published per-model figures
          {impact.proxy ? ", borrowing a similar model's figures where ours has none" : ""}.
          Method {impact.method_version}.
        </p>
      </div>
    </details>
  );
}

function MetadataItem({ label, value }: { label: string; value: string | null }) {
  if (!value) {
    return null;
  }
  return (
    <div>
      <dt className="label-caps">{label}</dt>
      <dd className="text-sm">{value}</dd>
    </div>
  );
}
