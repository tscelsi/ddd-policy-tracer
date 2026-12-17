import Link from "next/link";
import { DivisionInDebate } from "@/components/Divisions";
import {
  EmptyState,
  FilterField,
  FilterForm,
  FilterInput,
  FilterSelect,
  Pagination,
  formatHouse,
  pageNumber,
  pluralize,
  searchValue,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { longDate, partyColor } from "@/lib/billSummary";
import { proceedingSteps } from "@/lib/debate";
import {
  fetchExplore,
  parseProceedingsPage,
  queryString,
  type SpeechSummary,
} from "@/lib/explore";
import { cn } from "@/lib/utils";

/** What a proceedings list covers: a bill's debates, one item of business, or both. */
export interface ProceedingsScope {
  billId?: string;
  debateId?: string;
}

/**
 * The proceedings of a bill or of one item of business: each speech in turn
 * and each division in the place it was held, with text and date search, an
 * order switch, and a button to show or hide the divisions.
 *
 * The page's own search parameters drive it, so the bill page and the debate
 * page read and link the same way. `keep` carries parameters the page owns
 * (such as which debate is in view) through searches, the toggle and paging.
 */
export async function Proceedings({
  scope,
  searchParams,
  pathname,
  keep = {},
  pageSize = 25,
  emptyMessage = "Nothing in these proceedings matches the selected filters.",
  showDatelines = true,
}: {
  scope: ProceedingsScope;
  searchParams: SearchParams;
  pathname: string;
  keep?: Record<string, string | undefined>;
  pageSize?: number;
  emptyMessage?: string;
  showDatelines?: boolean;
}) {
  const query = searchValue(searchParams, "query");
  const dateFrom = searchValue(searchParams, "date_from");
  const dateTo = searchValue(searchParams, "date_to");
  const direction = searchValue(searchParams, "direction") === "desc" ? "desc" : "asc";
  const hideDivisions = searchValue(searchParams, "divisions") === "hide";
  const page = pageNumber(searchValue(searchParams, "page"));
  const filters = {
    ...keep,
    query,
    date_from: dateFrom,
    date_to: dateTo,
    direction: direction === "desc" ? "desc" : undefined,
    divisions: hideDivisions ? "hide" : undefined,
  };
  const proceedings = await fetchExplore(
    `proceedings${queryString({
      bill_id: scope.billId,
      debate: scope.debateId,
      query,
      date_from: dateFrom,
      date_to: dateTo,
      direction,
      divisions: hideDivisions ? "false" : undefined,
      page,
      page_size: pageSize,
    })}`,
    parseProceedingsPage,
  );
  const toggleHref = `${pathname}${queryString({
    ...filters,
    divisions: hideDivisions ? undefined : "hide",
  })}#proceedings`;
  const steps = proceedingSteps(proceedings.items);

  return (
    <>
      <FilterForm clearHref={`${pathname}${queryString(keep)}#proceedings`}>
        {Object.entries(keep).map(
          ([name, value]) => value && <input key={name} name={name} type="hidden" value={value} />,
        )}
        <FilterField id="proceedings-query" label="Text search">
          <FilterInput
            defaultValue={query}
            id="proceedings-query"
            name="query"
            placeholder="Search speeches and questions..."
          />
        </FilterField>
        <FilterField id="proceedings-from" label="Earliest">
          <FilterInput defaultValue={dateFrom} id="proceedings-from" name="date_from" type="date" />
        </FilterField>
        <FilterField id="proceedings-to" label="Latest">
          <FilterInput defaultValue={dateTo} id="proceedings-to" name="date_to" type="date" />
        </FilterField>
        <FilterField id="proceedings-direction" label="Order">
          <FilterSelect
            defaultValue={direction}
            id="proceedings-direction"
            name="direction"
            options={[
              { value: "asc", label: "Earliest first" },
              { value: "desc", label: "Latest first" },
            ]}
          />
        </FilterField>
        {hideDivisions && <input name="divisions" type="hidden" value="hide" />}
      </FilterForm>
      <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
        <p className="label-caps">
          {hideDivisions
            ? pluralize(proceedings.total, "speech", "speeches")
            : pluralize(proceedings.total, "speech or division", "speeches and divisions")}
        </p>
        <Link
          aria-pressed={!hideDivisions}
          className={cn(
            "inline-flex items-center gap-2 border px-2.5 py-1 font-sans text-[12px] hover:no-underline",
            hideDivisions
              ? "border-border text-muted-foreground hover:border-rule hover:text-foreground"
              : "border-rule bg-foreground text-background",
          )}
          href={toggleHref}
          role="button"
        >
          <span
            aria-hidden="true"
            className={cn(
              "size-2.5 border",
              hideDivisions ? "border-muted-foreground" : "border-background bg-background",
            )}
          />
          {hideDivisions ? "Show divisions" : "Hide divisions"}
        </Link>
      </div>
      {steps.length > 0 ? (
        <ol className="m-0 list-none p-0">
          {steps.map((step) => (
            <li key={step.key}>
              {showDatelines && step.dateline && (
                <p className="label-caps mt-4 flex flex-wrap items-center gap-x-3 gap-y-1 border-y-2 border-rule py-2">
                  <Link
                    className="text-kicker hover:underline"
                    href={`/sittings/${step.dateline.date}`}
                  >
                    {longDate(step.dateline.date)}
                  </Link>
                  <span>{formatHouse(step.dateline.house)}</span>
                  {scope.billId && !scope.debateId && (
                    <Link
                      className="ml-auto text-muted-foreground hover:text-kicker hover:underline"
                      href={`${pathname}${queryString({ debate: step.dateline.debateId })}#proceedings`}
                    >
                      This debate alone →
                    </Link>
                  )}
                </p>
              )}
              {step.heading && (
                <h3 className="mt-5 mb-1 flex items-center gap-3 font-display text-lg font-semibold tracking-[-0.01em]">
                  {step.heading}
                  <span aria-hidden="true" className="h-px flex-1 bg-rule" />
                </h3>
              )}
              {step.item.kind === "speech" ? (
                <SpeechStep speech={step.item.speech} />
              ) : (
                <DivisionInDebate record={step.item.division} />
              )}
            </li>
          ))}
        </ol>
      ) : (
        <EmptyState>{emptyMessage}</EmptyState>
      )}
      {proceedings.total > proceedings.page_size && (
        <Pagination filters={filters} pathname={pathname} result={proceedings} />
      )}
    </>
  );
}

/** One speech in the proceedings: who gave it and how it opened. */
function SpeechStep({ speech }: { speech: SpeechSummary }) {
  return (
    <article
      className="grid scroll-mt-6 grid-cols-[3px_minmax(0,1fr)] gap-x-4 border-b border-border py-4 target:bg-card"
      id={`speech-${speech.speech_id}`}
    >
      <span
        aria-hidden="true"
        className="rounded-full"
        style={{ backgroundColor: partyColor(speech.party) }}
      />
      <div className="min-w-0">
        <p className="font-sans text-[13px]">
          <Link
            className="font-semibold hover:underline"
            href={`/members/${encodeURIComponent(speech.talker_id)}`}
          >
            {speech.speaker_name ?? "Speaker not recorded"}
          </Link>
          {speech.party && <span className="text-muted-foreground"> · {speech.party}</span>}
          {speech.electorate && (
            <span className="text-muted-foreground"> · {speech.electorate}</span>
          )}
        </p>
        <p className="mt-1.5 line-clamp-3 max-w-[72ch] text-[15.5px] leading-relaxed whitespace-pre-wrap text-foreground/85">
          {speech.opening_text}
        </p>
        <p className="mt-1.5 font-sans text-[12px] text-muted-foreground">
          {speech.interjection_count > 0 && (
            <span>{pluralize(speech.interjection_count, "interjection")} · </span>
          )}
          <Link
            className="font-semibold text-kicker hover:underline"
            href={`/speeches/${encodeURIComponent(speech.speech_id)}`}
          >
            Read the speech →
          </Link>
        </p>
      </div>
    </article>
  );
}
