import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import { BillDebateSummaryView } from "@/components/BillDebateSummary";
import { DivisionCard } from "@/components/Divisions";
import {
  Breadcrumb,
  ColumnGrid,
  EmptyState,
  EntryList,
  FilterField,
  FilterForm,
  FilterInput,
  Section,
  StatCard,
  PageHeading,
  Pagination,
  formatDate,
  pageNumber,
  searchValue,
  SortFields,
  SpeechCard,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseBill,
  parseBillDebateSummary,
  parseDivisionPage,
  parseSpeechPage,
  queryString,
} from "@/lib/explore";
import { SPEECH_SORT, chooseSortOrder } from "@/lib/sorting";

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
  const order = chooseSortOrder(
    SPEECH_SORT,
    searchValue(paramsValue, "sort"),
    searchValue(paramsValue, "direction"),
  );
  const page = pageNumber(searchValue(paramsValue, "page"));
  const pageSize = 20;
  const filters = {
    query,
    date_from: dateFrom,
    date_to: dateTo,
    ...order,
  };
  const billId = encodeURIComponent(id);
  const [bill, summary, divisions, speeches] = await Promise.all([
    fetchExplore(`bills/${billId}`, parseBill),
    fetchExplore(`bills/${billId}/summary`, parseBillDebateSummary),
    fetchExplore(
      `divisions${queryString({ bill_id: id, sort: "date", direction: "asc", page_size: 100 })}`,
      parseDivisionPage,
    ),
    fetchExplore(
      `speeches${queryString({
        ...filters,
        bill_id: id,
        page,
        page_size: pageSize,
      })}`,
      parseSpeechPage,
    ),
  ]);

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
      {divisions.total > 0 && (
        <Section id="divisions" title="Divisions">
          <p className="mb-3 max-w-3xl text-muted-foreground italic">
            Every recorded vote taken in this bill&apos;s debates, earliest first.
          </p>
          <EntryList>
            {divisions.items.map((division) => (
              <DivisionCard division={division} key={division.division_id} />
            ))}
          </EntryList>
        </Section>
      )}
      <Section className="border-b-0" title="Speeches">
        <FilterForm clearHref={`/bills/details/${billId}`}>
          <FilterField id="bill-speech-query" label="Text search">
            <FilterInput
              defaultValue={query}
              id="bill-speech-query"
              name="query"
              placeholder="Search speeches..."
            />
          </FilterField>
          <FilterField id="bill-speech-from" label="Earliest">
            <FilterInput
              defaultValue={dateFrom}
              id="bill-speech-from"
              name="date_from"
              type="date"
            />
          </FilterField>
          <FilterField id="bill-speech-to" label="Latest">
            <FilterInput
              defaultValue={dateTo}
              id="bill-speech-to"
              name="date_to"
              type="date"
            />
          </FilterField>
          <SortFields choices={SPEECH_SORT} idPrefix="bill-speech" order={order} />
        </FilterForm>
        {speeches.items.length > 0 ? (
          <EntryList>
            {speeches.items.map((speech) => (
              <SpeechCard key={speech.speech_id} speech={speech} />
            ))}
          </EntryList>
        ) : (
          <EmptyState>No speeches match the selected filters.</EmptyState>
        )}
        <Pagination
          filters={filters}
          pathname={`/bills/details/${billId}`}
          result={speeches}
        />
      </Section>
    </>
  );
}
