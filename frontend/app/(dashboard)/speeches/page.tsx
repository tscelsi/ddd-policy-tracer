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
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Browse and filter stored speech chunks without implying full-speech access. */
export default async function SpeechChunksPage({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const query = searchValue(params, "query");
  const party = searchValue(params, "party");
  const electorate = searchValue(params, "electorate");
  const house = searchValue(params, "house");
  const category = searchValue(params, "category");
  const sourceId = searchValue(params, "source_id");
  const dateFrom = searchValue(params, "date_from");
  const dateTo = searchValue(params, "date_to");
  const page = pageNumber(searchValue(params, "page"));
  const pageSize = 20;
  const filters = {
    query,
    party,
    electorate,
    house,
    category,
    source_id: sourceId,
    date_from: dateFrom,
    date_to: dateTo,
  };
  const apiQuery = queryString({ ...filters, page, page_size: pageSize });
  const [results, options] = await Promise.all([
    fetchExplore(`chunks${apiQuery}`, parseChunkPage),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="Evidence browser"
        title="Speech chunks"
        description="Search the indexed passages from parliamentary speech records. Each result is a stored chunk, not a complete speech."
      />
      <form className="filter-form" method="get">
        <div className="filter-field">
          <label htmlFor="speech-query">Text search</label>
          <input
            id="speech-query"
            name="query"
            placeholder="Search passages..."
            defaultValue={query}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="speech-party">Party</label>
          <select defaultValue={party} id="speech-party" name="party">
            <option value="">All parties</option>
            {options.parties.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="speech-electorate">Electorate</label>
          <select
            defaultValue={electorate}
            id="speech-electorate"
            name="electorate"
          >
            <option value="">All electorates</option>
            {options.electorates.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="speech-house">House</label>
          <select defaultValue={house} id="speech-house" name="house">
            <option value="">Both houses</option>
            {options.houses.map((value) => (
              <option key={value} value={value}>
                {value === "hor" ? "House of Representatives" : value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="speech-category">Category</label>
          <select defaultValue={category} id="speech-category" name="category">
            <option value="">All categories</option>
            {options.categories.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="speech-source">Source</label>
          <select defaultValue={sourceId} id="speech-source" name="source_id">
            <option value="">All sources</option>
            {options.sources.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="speech-from">Earliest</label>
          <input
            id="speech-from"
            name="date_from"
            type="date"
            defaultValue={dateFrom}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="speech-to">Latest</label>
          <input
            id="speech-to"
            name="date_to"
            type="date"
            defaultValue={dateTo}
          />
        </div>
        <div className="filter-actions">
          <button className="dashboard-button dashboard-button-primary" type="submit">
            Apply
          </button>
          <Link className="dashboard-button" href="/speeches">
            Clear
          </Link>
        </div>
      </form>

      <p className="metadata-row" style={{ padding: "12px 0" }}>
        {results.total.toLocaleString("en-AU")} matching chunks
      </p>
      {results.items.length > 0 ? (
        <div className="dashboard-list">
          {results.items.map((chunk) => (
            <ChunkCard chunk={chunk} key={chunk.chunk_id} />
          ))}
        </div>
      ) : (
        <p className="empty-state">No chunks match the selected filters.</p>
      )}
      <Pagination
        filters={filters}
        pathname="/speeches"
        result={results}
      />
    </>
  );
}
