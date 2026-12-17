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
  parseFilterOptions,
  parseSpeakerPage,
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Find members who gave speeches, by party, electorate, house, and date. */
export default async function MembersPage({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const query = searchValue(params, "query");
  const party = searchValue(params, "party");
  const electorate = searchValue(params, "electorate");
  const house = searchValue(params, "house");
  const dateFrom = searchValue(params, "date_from");
  const dateTo = searchValue(params, "date_to");
  const page = pageNumber(searchValue(params, "page"));
  const pageSize = 20;
  const filters = {
    query,
    party,
    electorate,
    house,
    date_from: dateFrom,
    date_to: dateTo,
  };
  const [results, options] = await Promise.all([
    fetchExplore(
      `speakers${queryString({ ...filters, page, page_size: pageSize })}`,
      parseSpeakerPage,
    ),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="People"
        title="Members"
        description="Browse members who gave speeches in the stored Hansard proceedings. Counts cover speeches they gave and interjections they made in others' speeches."
      />
      <form className="filter-form" method="get">
        <div className="filter-field">
          <label htmlFor="member-query">Name</label>
          <input
            id="member-query"
            name="query"
            placeholder="Search members..."
            defaultValue={query}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="member-party">Party</label>
          <select defaultValue={party} id="member-party" name="party">
            <option value="">All parties</option>
            {options.parties.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="member-electorate">Electorate</label>
          <select
            defaultValue={electorate}
            id="member-electorate"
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
          <label htmlFor="member-house">House</label>
          <select defaultValue={house} id="member-house" name="house">
            <option value="">Both houses</option>
            {options.houses.map((value) => (
              <option key={value} value={value}>
                {value === "hor" ? "House of Representatives" : value}
              </option>
            ))}
          </select>
        </div>
        <div className="filter-field">
          <label htmlFor="member-from">Earliest</label>
          <input
            id="member-from"
            name="date_from"
            type="date"
            defaultValue={dateFrom}
          />
        </div>
        <div className="filter-field">
          <label htmlFor="member-to">Latest</label>
          <input
            id="member-to"
            name="date_to"
            type="date"
            defaultValue={dateTo}
          />
        </div>
        <div className="filter-actions">
          <button className="dashboard-button dashboard-button-primary" type="submit">
            Apply
          </button>
          <Link className="dashboard-button" href="/members">
            Clear
          </Link>
        </div>
      </form>

      {results.items.length > 0 ? (
        <div className="dashboard-list">
          {results.items.map((member) => (
            <Link
              className="member-row"
              href={`/members/${encodeURIComponent(member.talker_id)}`}
              key={member.talker_id}
            >
              <div className="metadata-row">
                <span>{member.party ?? "Party not recorded"}</span>
                <span>{member.electorate ?? "Electorate not recorded"}</span>
                <span>{formatHouse(member.house) ?? "House not recorded"}</span>
              </div>
              <h2>{member.speaker_name}</h2>
              <div className="metadata-row">
                <span>{pluralize(member.speech_count, "speech", "speeches")}</span>
                <span>{pluralize(member.interjection_count, "interjection")}</span>
                <span>Latest: {formatDate(member.latest_date)}</span>
              </div>
            </Link>
          ))}
        </div>
      ) : (
        <p className="empty-state">No members match the selected filters.</p>
      )}
      <Pagination filters={filters} pathname="/members" result={results} />
    </>
  );
}
