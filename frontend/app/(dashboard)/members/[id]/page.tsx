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
  parseFilterOptions,
  parseSpeaker,
  parseSpeechPage,
  queryString,
} from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Show a member's profile and the speeches they gave. */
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
  const [member, speeches, options] = await Promise.all([
    fetchExplore(`speakers/${memberId}`, parseSpeaker),
    fetchExplore(
      `speeches${queryString({
        ...filters,
        speaker_id: id,
        page,
        page_size: pageSize,
      })}`,
      parseSpeechPage,
    ),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <RegisterPageContext kind="member" id={member.talker_id} label={member.speaker_name} />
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
            <span className="metadata-label">Speeches</span>
            <strong>{member.speech_count.toLocaleString("en-AU")}</strong>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Interjections</span>
            <strong>{member.interjection_count.toLocaleString("en-AU")}</strong>
            <span>In other members&apos; speeches</span>
          </article>
          <article className="stat-card">
            <span className="metadata-label">Latest appearance</span>
            <strong>{formatDate(member.latest_date)}</strong>
          </article>
        </div>
      </section>
      <section className="dashboard-section">
        <h2>Speeches</h2>
        <form className="filter-form" method="get">
          <div className="filter-field">
            <label htmlFor="member-speech-query">Text search</label>
            <input
              id="member-speech-query"
              name="query"
              placeholder="Search speeches..."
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
            <label htmlFor="member-speech-from">Earliest</label>
            <input
              id="member-speech-from"
              name="date_from"
              type="date"
              defaultValue={dateFrom}
            />
          </div>
          <div className="filter-field">
            <label htmlFor="member-speech-to">Latest</label>
            <input
              id="member-speech-to"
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
          pathname={`/members/${memberId}`}
          result={speeches}
        />
      </section>
    </>
  );
}
