import Link from "next/link";
import {
  ChunkCard,
  PageHeading,
  Pagination,
  pageNumber,
  searchValue,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseChunkPage,
  parseFilterOptions,
  parseSpeaker,
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Show a speaker profile and the filtered chunks attributed to that speaker. */
export default async function MemberDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<SearchParams>;
}) {
  const [{ id }, paramsValue] = await Promise.all([params, searchParams]);
  const query = searchValue(paramsValue, "query");
  const category = searchValue(paramsValue, "category");
  const dateFrom = searchValue(paramsValue, "date_from");
  const dateTo = searchValue(paramsValue, "date_to");
  const page = pageNumber(searchValue(paramsValue, "page"));
  const pageSize = 20;
  const filters = {
    query,
    category,
    date_from: dateFrom,
    date_to: dateTo,
  };
  const memberId = encodeURIComponent(id);
  const [member, chunks, options] = await Promise.all([
    fetchExplore(`speakers/${memberId}`, parseSpeaker),
    fetchExplore(
      `chunks${queryString({
        ...filters,
        speaker_id: id,
        page,
        page_size: pageSize,
      })}`,
      parseChunkPage,
    ),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <p className="metadata-row" style={{ padding: "12px 0" }}>
        <Link href="/members">Members</Link>
        <span aria-hidden="true"> / </span>
        {member.speaker_name}
      </p>
      <PageHeading
        eyebrow="Member profile"
        title={member.speaker_name}
        description={`${member.party ?? "Party not recorded"} · ${member.electorate ?? "Electorate not recorded"} · ${member.house ?? "House not recorded"}`}
      />
      <section className="dashboard-section">
        <div className="dashboard-grid">
          <article className="stat-card">
            <span className="metadata-label">Current chunks</span>
            <strong>{member.chunk_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Distinct speech IDs</span>
            <strong>{member.speech_count.toLocaleString("en-AU")}</strong>
          </article>
        </div>
      </section>
      <section className="dashboard-section">
        <h2>Speech chunks</h2>
        <form className="filter-form" method="get">
          <div className="filter-field">
            <label htmlFor="member-chunk-query">Text search</label>
            <input
              id="member-chunk-query"
              name="query"
              placeholder="Search passages..."
              defaultValue={query}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="member-category">Category</label>
            <select
              defaultValue={category}
              id="member-category"
              name="category"
            >
              <option value="">All categories</option>
              {options.categories.map((value) => (
                <option key={value} value={value}>
                  {value}
                </option>
              ))}
            </select>
          </div>
          <div className="filter-field">
            <label htmlFor="member-chunk-from">Earliest</label>
            <input
              id="member-chunk-from"
              name="date_from"
              type="date"
              defaultValue={dateFrom}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="member-chunk-to">Latest</label>
            <input
              id="member-chunk-to"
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
            <Link className="dashboard-button" href={`/members/${memberId}`}>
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
          pathname={`/members/${memberId}`}
          result={chunks}
        />
      </section>
    </>
  );
}
