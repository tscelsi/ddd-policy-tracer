import {
  asOptions,
  EmptyState,
  Entry,
  EntryList,
  EntryTitle,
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
import {
  fetchExplore,
  parseBillPage,
  parseFilterOptions,
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

const SORT_OPTIONS = [
  { value: "speeches", label: "Number of speeches" },
  { value: "speakers", label: "Number of speakers" },
  { value: "sitting_days", label: "Sitting days" },
  { value: "latest", label: "Latest speech" },
] as const;

const DIRECTION_OPTIONS = [
  { value: "desc", label: "Highest / newest first" },
  { value: "asc", label: "Lowest / oldest first" },
] as const;

/** Keep only an order the API accepts, so a hand-edited URL falls back to the default. */
function allowedValue(
  value: string,
  options: readonly { value: string }[],
): string {
  return options.some((option) => option.value === value)
    ? value
    : options[0].value;
}

/** Browse bill identifiers referenced by the debates speeches were given in. */
export default async function BillsSummaryPage({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const query = searchValue(params, "query");
  const house = searchValue(params, "house");
  const dateFrom = searchValue(params, "date_from");
  const dateTo = searchValue(params, "date_to");
  const sort = allowedValue(searchValue(params, "sort"), SORT_OPTIONS);
  const direction = allowedValue(
    searchValue(params, "direction"),
    DIRECTION_OPTIONS,
  );
  const page = pageNumber(searchValue(params, "page"));
  const pageSize = 20;
  const filters = {
    query,
    house,
    date_from: dateFrom,
    date_to: dateTo,
    sort,
    direction,
  };
  const [results, options] = await Promise.all([
    fetchExplore(
      `bills${queryString({ ...filters, page, page_size: pageSize })}`,
      parseBillPage,
    ),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="Legislation"
        title="Bills"
        description="Bill identifiers are collected from the debates speeches were given in. Debate headings are related labels, not canonical bill titles."
      />
      <FilterForm clearHref="/bills/summary">
        <FilterField id="bill-query" label="Bill reference or passage">
          <FilterInput
            defaultValue={query}
            id="bill-query"
            name="query"
            placeholder="Search bill references..."
          />
        </FilterField>
        <FilterField id="bill-house" label="House">
          <FilterSelect
            allLabel="Both houses"
            defaultValue={house}
            id="bill-house"
            name="house"
            options={asOptions(options.houses, (value) => formatHouse(value) ?? value)}
          />
        </FilterField>
        <FilterField id="bill-from" label="Earliest">
          <FilterInput
            defaultValue={dateFrom}
            id="bill-from"
            name="date_from"
            type="date"
          />
        </FilterField>
        <FilterField id="bill-to" label="Latest">
          <FilterInput
            defaultValue={dateTo}
            id="bill-to"
            name="date_to"
            type="date"
          />
        </FilterField>
        <FilterField id="bill-sort" label="Sort by">
          <FilterSelect
            defaultValue={sort}
            id="bill-sort"
            name="sort"
            options={SORT_OPTIONS}
          />
        </FilterField>
        <FilterField id="bill-direction" label="Order">
          <FilterSelect
            defaultValue={direction}
            id="bill-direction"
            name="direction"
            options={DIRECTION_OPTIONS}
          />
        </FilterField>
      </FilterForm>

      <p className="label-caps pb-3">
        {results.total.toLocaleString("en-AU")} bill references
      </p>
      {results.items.length > 0 ? (
        <EntryList>
          {results.items.map((bill) => (
            <Entry
              href={`/bills/details/${encodeURIComponent(bill.bill_id)}`}
              key={bill.bill_id}
            >
              <p className="kicker">Bill reference</p>
              <EntryTitle>{bill.bill_id}</EntryTitle>
              <p className="max-w-[72ch] text-foreground/85 italic">
                {bill.associated_debate_title ??
                  "No related debate heading is stored."}
              </p>
              <MetadataRow className="mt-2">
                <span>{pluralize(bill.speech_count, "speech", "speeches")}</span>
                <span>{pluralize(bill.speaker_count, "speaker")}</span>
                <span>{pluralize(bill.sitting_day_count, "sitting day")}</span>
                <span>Latest: {formatDate(bill.latest_date)}</span>
              </MetadataRow>
            </Entry>
          ))}
        </EntryList>
      ) : (
        <EmptyState>No bill references match the selected filters.</EmptyState>
      )}
      <Pagination filters={filters} pathname="/bills/summary" result={results} />
    </>
  );
}
