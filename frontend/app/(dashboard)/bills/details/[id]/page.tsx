import Link from "next/link";
import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import {
  PageHeading,
  Pagination,
  formatDate,
  pageNumber,
  searchValue,
  SpeechCard,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseBill,
  parseSpeechPage,
  queryString,
} from "@/lib/explore";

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
  const page = pageNumber(searchValue(paramsValue, "page"));
  const pageSize = 20;
  const filters = {
    query,
    date_from: dateFrom,
    date_to: dateTo,
  };
  const billId = encodeURIComponent(id);
  const [bill, speeches] = await Promise.all([
    fetchExplore(`bills/${billId}`, parseBill),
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
      <p className="metadata-row" style={{ padding: "12px 0" }}>
        <Link href="/bills/summary">Bills</Link>
        <span aria-hidden="true"> / </span>
        {bill.bill_id}
      </p>
      <PageHeading
        eyebrow="Bill reference"
        title={bill.bill_id}
        description={
          bill.associated_debate_title ??
          "No related debate heading is stored for this bill reference."
        }
      />
      <section className="dashboard-section">
        <div className="dashboard-grid">
          <article className="stat-card">
            <span className="metadata-label">Speeches</span>
            <strong>{bill.speech_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Sitting days</span>
            <strong>{bill.sitting_day_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Speakers</span>
            <strong>{bill.speaker_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Latest debate</span>
            <strong>{formatDate(bill.latest_date)}</strong>
          </article>
        </div>
      </section>
      <section className="dashboard-section">
        <h2>Speeches</h2>
        <form className="filter-form" method="get">
          <div className="filter-field">
            <label htmlFor="bill-speech-query">Text search</label>
            <input
              id="bill-speech-query"
              name="query"
              placeholder="Search speeches..."
              defaultValue={query}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="bill-speech-from">Earliest</label>
            <input
              id="bill-speech-from"
              name="date_from"
              type="date"
              defaultValue={dateFrom}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="bill-speech-to">Latest</label>
            <input
              id="bill-speech-to"
              name="date_to"
              type="date"
              defaultValue={dateTo}
            />
          </div>
          <div className="filter-actions">
            <button
              className="dashboard-button dashboard-button-primary"
              type="submit"
            >
              Apply
            </button>
            <Link
              className="dashboard-button"
              href={`/bills/details/${billId}`}
            >
              Clear
            </Link>
          </div>
        </form>
        {speeches.items.length > 0 ? (
          <div className="dashboard-list">
            {speeches.items.map((speech) => (
              <SpeechCard key={speech.speech_id} speech={speech} />
            ))}
          </div>
        ) : (
          <p className="empty-state">No speeches match the selected filters.</p>
        )}
        <Pagination
          filters={filters}
          pathname={`/bills/details/${billId}`}
          result={speeches}
        />
      </section>
    </>
  );
}
