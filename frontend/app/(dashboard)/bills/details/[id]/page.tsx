import Link from "next/link";
import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import { BillDebateSummaryView } from "@/components/BillDebateSummary";
import { DivisionCard } from "@/components/Divisions";
import {
  Breadcrumb,
  ColumnGrid,
  EmptyState,
  FilterField,
  FilterForm,
  FilterInput,
  FilterSelect,
  Section,
  StatCard,
  PageHeading,
  Pagination,
  formatDate,
  formatHouse,
  pageNumber,
  pluralize,
  searchValue,
  SpeechCard,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { longDate } from "@/lib/billSummary";
import { withDatelines } from "@/lib/debate";
import {
  fetchExplore,
  parseBill,
  parseBillDebateSummary,
  parseProceedingsPage,
  queryString,
} from "@/lib/explore";
import { cn } from "@/lib/utils";

export const dynamic = "force-dynamic";

/** Show one bill reference and the speeches given in its debates. */
export default async function BillDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<SearchParams>;
}) {
  const [{ id }, paramsValue] = await Promise.all([params, searchParams]);
  const query = searchValue(paramsValue, "query");
  const dateFrom = searchValue(paramsValue, "date_from");
  const dateTo = searchValue(paramsValue, "date_to");
  const direction = searchValue(paramsValue, "direction") === "desc" ? "desc" : "asc";
  const hideDivisions = searchValue(paramsValue, "divisions") === "hide";
  const page = pageNumber(searchValue(paramsValue, "page"));
  const pageSize = 25;
  const filters = {
    query,
    date_from: dateFrom,
    date_to: dateTo,
    direction: direction === "desc" ? "desc" : undefined,
    divisions: hideDivisions ? "hide" : undefined,
  };
  const billId = encodeURIComponent(id);
  const pathname = `/bills/details/${billId}`;
  const [bill, summary, proceedings] = await Promise.all([
    fetchExplore(`bills/${billId}`, parseBill),
    fetchExplore(`bills/${billId}/summary`, parseBillDebateSummary),
    fetchExplore(
      `bills/${billId}/proceedings${queryString({
        query,
        date_from: dateFrom,
        date_to: dateTo,
        direction,
        divisions: hideDivisions ? "false" : undefined,
        page,
        page_size: pageSize,
      })}`,
      parseProceedingsPage,
    ),
  ]);
  const toggleHref = `${pathname}${queryString({
    ...filters,
    divisions: hideDivisions ? undefined : "hide",
  })}#proceedings`;

  return (
    <>
      <RegisterPageContext
        kind="bill"
        id={bill.bill_id}
        label={bill.associated_debate_title ?? bill.bill_id}
      />
      <Breadcrumb current={bill.bill_id} href="/bills/summary" section="Bills" />
      <PageHeading
        eyebrow="Bill reference"
        title={bill.bill_id}
        description={
          bill.associated_debate_title ??
          "No related debate heading is stored for this bill reference."
        }
      />
      <Section aria-label="At a glance">
        <ColumnGrid>
          <StatCard
            label="Speeches"
            value={bill.speech_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Sitting days"
            value={bill.sitting_day_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Speakers"
            value={bill.speaker_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Latest debate"
            value={formatDate(bill.latest_date)}
          />
        </ColumnGrid>
      </Section>
      <Section aria-label="The debate in figures" title="The debate in figures">
        <BillDebateSummaryView summary={summary} />
      </Section>
      <Section className="border-b-0" id="proceedings" title="Proceedings">
        <p className="mb-1 max-w-3xl text-muted-foreground italic">
          Every speech and division in this bill&apos;s debates, in the order they were taken.
          Open a division to read it with the speeches around it.
        </p>
        <FilterForm clearHref={`${pathname}#proceedings`}>
          <FilterField id="bill-proceedings-query" label="Text search">
            <FilterInput
              defaultValue={query}
              id="bill-proceedings-query"
              name="query"
              placeholder="Search speeches and questions..."
            />
          </FilterField>
          <FilterField id="bill-proceedings-from" label="Earliest">
            <FilterInput
              defaultValue={dateFrom}
              id="bill-proceedings-from"
              name="date_from"
              type="date"
            />
          </FilterField>
          <FilterField id="bill-proceedings-to" label="Latest">
            <FilterInput
              defaultValue={dateTo}
              id="bill-proceedings-to"
              name="date_to"
              type="date"
            />
          </FilterField>
          <FilterField id="bill-proceedings-direction" label="Order">
            <FilterSelect
              defaultValue={direction}
              id="bill-proceedings-direction"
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
        {proceedings.items.length > 0 ? (
          <ol className="m-0 list-none border-t border-rule p-0">
            {withDatelines(proceedings.items).map(({ item, dateline }) => (
              <li key={item.kind === "speech" ? item.speech.speech_id : item.division.division_id}>
                {dateline && (
                  <p className="label-caps flex items-center gap-3 border-b border-border bg-card px-1 py-2 @md:px-3">
                    <Link className="text-kicker hover:underline" href={`/sittings/${dateline.date}`}>
                      {longDate(dateline.date)}
                    </Link>
                    <span>{formatHouse(dateline.house)}</span>
                  </p>
                )}
                {item.kind === "speech" ? (
                  <SpeechCard speech={item.speech} />
                ) : (
                  <DivisionCard division={item.division} />
                )}
              </li>
            ))}
          </ol>
        ) : (
          <EmptyState>Nothing in this bill&apos;s proceedings matches the selected filters.</EmptyState>
        )}
        <Pagination filters={filters} pathname={pathname} result={proceedings} />
      </Section>
    </>
  );
}
