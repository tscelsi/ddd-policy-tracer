import Link from "next/link";
import {
  ChunkCard,
  PageHeading,
  Pagination,
  formatDate,
  pageNumber,
  searchValue,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseBill,
  parseChunkPage,
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Show one bill reference and the chunks tagged with that identifier. */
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
  const [bill, chunks] = await Promise.all([
    fetchExplore(`bills/${billId}`, parseBill),
    fetchExplore(
      `chunks${queryString({
        ...filters,
        bill_id: id,
        page,
        page_size: pageSize,
      })}`,
      parseChunkPage,
    ),
  ]);

  return (
    <>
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
            <span className="metadata-label">Tagged chunks</span>
            <strong>{bill.chunk_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Source records</span>
            <strong>{bill.source_document_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Speakers</span>
            <strong>{bill.speaker_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Latest recorded chunk</span>
            <strong>{formatDate(bill.latest_date)}</strong>
          </article>
        </div>
      </section>
      <section className="dashboard-section">
        <h2>Related speech chunks</h2>
        <form className="filter-form" method="get">
          <div className="filter-field">
            <label htmlFor="bill-chunk-query">Text search</label>
            <input
              id="bill-chunk-query"
              name="query"
              placeholder="Search passages..."
              defaultValue={query}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="bill-chunk-from">Earliest</label>
            <input
              id="bill-chunk-from"
              name="date_from"
              type="date"
              defaultValue={dateFrom}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="bill-chunk-to">Latest</label>
            <input
              id="bill-chunk-to"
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
        {chunks.items.length > 0 ? (
          <div className="dashboard-list">
            {chunks.items.map((chunk) => (
              <ChunkCard chunk={chunk} key={chunk.chunk_id} />
            ))}
          </div>
        ) : (
          <p className="empty-state">No chunks match the selected filters.</p>
        )}
        <Pagination
          filters={filters}
          pathname={`/bills/details/${billId}`}
          result={chunks}
        />
      </section>
    </>
  );
}
