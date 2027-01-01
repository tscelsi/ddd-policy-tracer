import Link from "next/link";
import { ClaimTimeline } from "@/components/ClaimTimeline";
import {
  EmptyState,
  EntryList,
  FilterField,
  FilterForm,
  FilterInput,
  FilterSelect,
  MetadataRow,
  PageHeading,
  Pagination,
  formatDate,
  formatHouse,
  pageNumber,
  pluralize,
  searchValue,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { partyColor, partyLabel } from "@/lib/billSummary";
import {
  KIND_OPTIONS,
  SORT_OPTIONS,
  choiceLabels,
  filterValues,
  parseClaimOptions,
  parseClaimSearch,
  quarterLabel,
  quarterOf,
  quarters,
  quoteHref,
  withChosen,
  type ClaimOptions,
  type ClaimSearch,
  type FoundClaim,
} from "@/lib/claims";
import { ApiError, fetchPayload, queryString } from "@/lib/explore";

export const dynamic = "force-dynamic";

const EXAMPLES = [
  "How has Labor's plan for net zero changed over time?",
  "What have the Nationals said about net zero in 2025?",
  "Who says net zero will raise power prices?",
];
const FILTER_KEYS = [
  "filtered",
  "speaker",
  "party",
  "kind",
  "date_from",
  "date_to",
  "reported",
  "sort",
];

/** Search what members have claimed, in their own words, with a plain question. */
export default async function ClaimsPage({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const question = searchValue(params, "question").trim();
  const query = queryString({
    question,
    ...Object.fromEntries(FILTER_KEYS.map((key) => [key, searchValue(params, key)])),
    page: pageNumber(searchValue(params, "page")),
    page_size: 20,
  });
  let search: ClaimSearch;
  let options: ClaimOptions;
  try {
    [search, options] = await Promise.all([
      fetchPayload(`/api/claims${query}`).then(parseClaimSearch),
      fetchPayload("/api/claims/options").then(parseClaimOptions),
    ]);
  } catch (error) {
    if (error instanceof ApiError && error.status === 503) {
      return (
        <>
          <Heading />
          <EmptyState>{error.message}</EmptyState>
        </>
      );
    }
    throw error;
  }
  const filters = filterValues(search);
  const timeline = quarters(search.timeline);

  return (
    <>
      <Heading />
      <form className="pt-5" method="get" role="search">
        <label className="label-caps" htmlFor="claim-question">
          Your question or topic
        </label>
        <div className="mt-1.5 flex gap-2">
          <FilterInput
            className="h-11 font-serif text-base"
            defaultValue={question}
            id="claim-question"
            // A link to another question doesn't reload the page, so the box is made anew.
            key={question}
            maxLength={500}
            name="question"
            placeholder={EXAMPLES[0]}
            type="search"
          />
          <Button className="h-11" type="submit">
            Search
          </Button>
        </div>
        {!question && (
          <p className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[14px] text-muted-foreground">
            Try:
            {EXAMPLES.map((example) => (
              <Link
                className="text-kicker hover:underline"
                href={`/claims${queryString({ question: example })}`}
                key={example}
              >
                {example}
              </Link>
            ))}
          </p>
        )}
      </form>
      {question && <Reading options={options} search={search} />}

      <FilterForm
        clearHref={`/claims${queryString({ question })}`}
        // Fresh inputs for each search, so they show the filters it read.
        key={JSON.stringify(filters)}
      >
        <input name="question" type="hidden" value={question} />
        <input name="filtered" type="hidden" value="1" />
        <FilterField id="claim-party" label="Party when they spoke">
          <FilterSelect
            allLabel="All parties"
            defaultValue={filters.party ?? ""}
            id="claim-party"
            name="party"
            options={withChosen(options.parties, search.filters.parties)}
          />
        </FilterField>
        <FilterField id="claim-speaker" label="Speaker">
          <FilterSelect
            allLabel="All speakers"
            defaultValue={filters.speaker ?? ""}
            id="claim-speaker"
            name="speaker"
            options={withChosen(options.speakers, search.filters.talker_ids)}
          />
        </FilterField>
        <FilterField id="claim-kind" label="Kind">
          <FilterSelect
            allLabel="All kinds"
            defaultValue={filters.kind ?? ""}
            id="claim-kind"
            name="kind"
            options={KIND_OPTIONS}
          />
        </FilterField>
        <FilterField id="claim-reported" label="Whose view">
          <FilterSelect
            allLabel="The speaker's own"
            defaultValue={filters.reported ?? ""}
            id="claim-reported"
            name="reported"
            options={[{ value: "1", label: "Include views they describe" }]}
          />
        </FilterField>
        <FilterField id="claim-from" label="From">
          <FilterInput
            defaultValue={filters.date_from}
            id="claim-from"
            name="date_from"
            type="date"
          />
        </FilterField>
        <FilterField id="claim-to" label="To">
          <FilterInput defaultValue={filters.date_to} id="claim-to" name="date_to" type="date" />
        </FilterField>
        <FilterField id="claim-sort" label="Sort by">
          <FilterSelect
            defaultValue={search.sort}
            id="claim-sort"
            name="sort"
            options={SORT_OPTIONS}
          />
        </FilterField>
      </FilterForm>

      {timeline.length > 0 && (
        <ClaimTimeline
          hrefFor={(quarter) =>
            `/claims${queryString({
              ...filters,
              date_from: quarter.date_from,
              date_to: quarter.date_to,
            })}`
          }
          quarters={timeline}
        />
      )}

      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1 py-3">
        <p className="label-caps">
          {pluralize(search.total, "claim")} from {pluralize(search.speech_count, "speech", "speeches")}
        </p>
        <p className="text-[13px] text-muted-foreground italic">
          {options.speeches_read.toLocaleString("en-AU")} of{" "}
          {options.speeches_saved.toLocaleString("en-AU")} saved speeches have been read for claims
          so far.
        </p>
      </div>
      {search.items.length > 0 ? (
        <EntryList>
          {search.items.map((claim, index) => (
            <ClaimEntry
              claim={claim}
              key={claim.claim_id}
              period={periodHeading(search, index)}
            />
          ))}
        </EntryList>
      ) : (
        <EmptyState>
          No claims match. Try fewer filters, or a broader topic.
        </EmptyState>
      )}
      <Pagination filters={filters} pathname="/claims" result={search} />
    </>
  );
}

/** Introduce the page. */
function Heading() {
  return (
    <PageHeading
      description="Ask a question to find what members committed to, supported and argued, quoted from Hansard."
      eyebrow="Hansard"
      title="Claims"
    />
  );
}

/** Say how the question was understood, so a reader can correct it with the filters. */
function Reading({ search, options }: { search: ClaimSearch; options: ClaimOptions }) {
  const { filters } = search;
  const who = [
    choiceLabels(options.speakers, filters.talker_ids),
    choiceLabels(options.parties, filters.parties),
  ].filter(Boolean);
  const details = [
    `Topic: ${search.topic || "any"}`,
    who.length > 0 && `Said by: ${who.join(", ")}`,
    filters.kind &&
      `Kind: ${KIND_OPTIONS.find((kind) => kind.value === filters.kind)?.label ?? filters.kind}`,
    filters.date_from && `From: ${filters.date_from}`,
    filters.date_to && `To: ${filters.date_to}`,
  ].filter((detail): detail is string => Boolean(detail));
  return (
    <div className="pt-3" role="status">
      <div className="flex flex-wrap items-center gap-2">
        <span className="label-caps">Searching for</span>
        {details.map((detail) => (
          <Badge className="font-sans" key={detail} variant="outline">
            {detail}
          </Badge>
        ))}
      </div>
      {search.notes.map((note) => (
        <p className="mt-2 text-[14px] text-kicker" key={note}>
          {note}
        </p>
      ))}
    </div>
  );
}

/** Name the quarter above its first claim when claims are listed by date. */
function periodHeading(search: ClaimSearch, index: number): string | null {
  if (search.sort === "relevance") {
    return null;
  }
  const quarter = quarterOf(search.items[index].date);
  return index > 0 && quarterOf(search.items[index - 1].date) === quarter
    ? null
    : quarterLabel(quarter);
}

/** Quote one claim, say who made it and when, and link to it in the speech. */
function ClaimEntry({ claim, period }: { claim: FoundClaim; period: string | null }) {
  return (
    <>
      {period && (
        <h2 className="border-b border-border pt-6 pb-2 font-display text-xl font-semibold">
          {period}
        </h2>
      )}
      <article className="border-b border-border py-5 @md:px-3">
        <MetadataRow className="text-foreground">
          <span className="font-semibold">
            <span
              aria-hidden="true"
              className="mr-1.5 inline-block size-2.5 rounded-[2px]"
              style={{ background: partyColor(claim.party) }}
            />
            <Link
              className="hover:underline"
              href={`/members/${encodeURIComponent(claim.talker_id)}`}
            >
              {claim.speaker_name ?? "Speaker not recorded"}
            </Link>
            <span className="font-normal text-muted-foreground"> · {partyLabel(claim.party)}</span>
          </span>
          <span>{formatDate(claim.date)}</span>
          <span>{formatHouse(claim.house)}</span>
          <span className="capitalize">{claim.kind}</span>
        </MetadataRow>
        {claim.voice === "reported" && (
          <p className="mt-2 font-sans text-[12px] font-semibold text-kicker">
            Describing the view of {claim.reported_holder ?? "someone else"}
          </p>
        )}
        <blockquote className="mt-2 max-w-[72ch] text-[18px] leading-relaxed whitespace-pre-line">
          “{claim.quote}”
        </blockquote>
        <p className="mt-2 max-w-[80ch] text-[14px] text-muted-foreground">
          <span className="label-caps mr-2">AI restatement</span>
          {claim.restated}
        </p>
        <MetadataRow className="mt-3">
          {claim.debate_title && <span>{claim.debate_title}</span>}
          <Link className="font-semibold text-kicker hover:underline" href={quoteHref(claim)}>
            Read it in the speech →
          </Link>
        </MetadataRow>
      </article>
    </>
  );
}
