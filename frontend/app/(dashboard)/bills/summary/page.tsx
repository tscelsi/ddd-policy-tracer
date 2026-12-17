import Link from "next/link";
import {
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
      <form className="filter-form" method="get">
        <div className="filter-field">
          <label htmlFor="bill-query">Bill reference or passage</label>
          <input
            id="bill-query"
            name="query"
            placeholder="Search bill references..."
            defaultValue={query}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="bill-house">House</label>
          <select defaultValue={house} id="bill-house" name="house">
            <option value="">Both houses</option>
            {options.houses.map((value) => (
              <option key={value} value={value}>
                {formatHouse(value) ?? value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="bill-from">Earliest</label>
          <input
            id="bill-from"
            name="date_from"
            type="date"
            defaultValue={dateFrom}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="bill-to">Latest</label>
          <input
            id="bill-to"
            name="date_to"
            type="date"
            defaultValue={dateTo}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="bill-sort">Sort by</label>
          <select defaultValue={sort} id="bill-sort" name="sort">
            {SORT_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="bill-direction">Order</label>
          <select defaultValue={direction} id="bill-direction" name="direction">
            {DIRECTION_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-actions">
          <button className="dashboard-button dashboard-button-primary" type="submit">
            Apply
          </button>
          <Link className="dashboard-button" href="/bills/summary">
            Clear
          </Link>
        </div>
      </form>

      <p className="metadata-row" style={{ padding: "12px 0" }}>
        {results.total.toLocaleString("en-AU")} bill references
      </p>
      {results.items.length > 0 ? (
        <div className="dashboard-list">
          {results.items.map((bill) => (
            <Link
              className="bill-row"
              href={`/bills/details/${encodeURIComponent(bill.bill_id)}`}
              key={bill.bill_id}
            >
              <div className="metadata-row">
                <span>{pluralize(bill.speech_count, "speech", "speeches")}</span>
                <span>{pluralize(bill.speaker_count, "speaker")}</span>
                <span>{pluralize(bill.sitting_day_count, "sitting day")}</span>
                <span>Latest: {formatDate(bill.latest_date)}</span>
              </div>
              <h2>{bill.bill_id}</h2>
              <p className="speech-excerpt">
                {bill.associated_debate_title ??
                  "No related debate heading is stored."}
              </p>
            </Link>
          ))}
        </div>
      ) : (
        <p className="empty-state">No bill references match the selected filters.</p>
      )}
      <Pagination filters={filters} pathname="/bills/summary" result={results} />
    </>
  );
}
