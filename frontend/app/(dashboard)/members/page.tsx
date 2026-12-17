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
  SortFields,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { MemberActivityView } from "@/components/MemberActivity";
import {
  fetchExplore,
  parseFilterOptions,
  parseMemberActivity,
  parseSpeakerPage,
  queryString,
} from "@/lib/explore";
import { MEMBER_SORT, chooseSortOrder } from "@/lib/sorting";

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
  const order = chooseSortOrder(
    MEMBER_SORT,
    searchValue(params, "sort"),
    searchValue(params, "direction"),
  );
  const page = pageNumber(searchValue(params, "page"));
  const pageSize = 20;
  const filters = {
    query,
    party,
    electorate,
    house,
    date_from: dateFrom,
    date_to: dateTo,
    ...order,
  };
  const memberFilters = { query, party, electorate, house, date_from: dateFrom, date_to: dateTo };
  const [results, options, activity] = await Promise.all([
    fetchExplore(
      `speakers${queryString({ ...filters, page, page_size: pageSize })}`,
      parseSpeakerPage,
    ),
    fetchExplore("filters", parseFilterOptions),
    // Activity figures lead the first page only, and never stop the list from showing.
    page === 1
      ? fetchExplore(`activity${queryString(memberFilters)}`, parseMemberActivity).catch(
          () => null,
        )
      : Promise.resolve(null),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="People"
        title="Members"
        description="Browse members who gave speeches in the stored Hansard proceedings. Counts cover speeches they gave and interjections they made in others' speeches."
      />
      <FilterForm clearHref="/members">
        <FilterField id="member-query" label="Name">
          <FilterInput
            defaultValue={query}
            id="member-query"
            name="query"
            placeholder="Search members..."
          />
        </FilterField>
        <FilterField id="member-party" label="Party">
          <FilterSelect
            allLabel="All parties"
            defaultValue={party}
            id="member-party"
            name="party"
            options={asOptions(options.parties)}
          />
        </FilterField>
        <FilterField id="member-electorate" label="Electorate">
          <FilterSelect
            allLabel="All electorates"
            defaultValue={electorate}
            id="member-electorate"
            name="electorate"
            options={asOptions(options.electorates)}
          />
        </FilterField>
        <FilterField id="member-house" label="House">
          <FilterSelect
            allLabel="Both houses"
            defaultValue={house}
            id="member-house"
            name="house"
            options={asOptions(options.houses, (value) =>
              value === "hor" ? "House of Representatives" : value,
            )}
          />
        </FilterField>
        <FilterField id="member-from" label="Earliest">
          <FilterInput
            defaultValue={dateFrom}
            id="member-from"
            name="date_from"
            type="date"
          />
        </FilterField>
        <FilterField id="member-to" label="Latest">
          <FilterInput
            defaultValue={dateTo}
            id="member-to"
            name="date_to"
            type="date"
          />
        </FilterField>
        <SortFields choices={MEMBER_SORT} idPrefix="member" order={order} />
      </FilterForm>

      {activity && (
        <MemberActivityView
          activity={activity}
          filters={{ query, party, electorate, house, sort: order.sort, direction: order.direction }}
        />
      )}
      {activity && results.items.length > 0 && (
        <h2 className="mt-6 flex items-center gap-3 font-display text-2xl font-semibold tracking-[-0.01em]">
          All members
          <span aria-hidden="true" className="h-px flex-1 bg-rule" />
        </h2>
      )}
      {results.items.length > 0 ? (
        <EntryList>
          {results.items.map((member) => (
            <Entry
              href={`/members/${encodeURIComponent(member.talker_id)}`}
              key={member.talker_id}
            >
              <p className="kicker">
                {member.party ?? "Party not recorded"}
              </p>
              <EntryTitle>{member.speaker_name}</EntryTitle>
              <MetadataRow className="text-foreground">
                <span>{member.electorate ?? "Electorate not recorded"}</span>
                <span>{formatHouse(member.house) ?? "House not recorded"}</span>
              </MetadataRow>
              <MetadataRow className="mt-2">
                <span>{pluralize(member.speech_count, "speech", "speeches")}</span>
                <span>{pluralize(member.interjection_count, "interjection")}</span>
                <span>Latest: {formatDate(member.latest_date)}</span>
              </MetadataRow>
            </Entry>
          ))}
        </EntryList>
      ) : (
        <EmptyState>No members match the selected filters.</EmptyState>
      )}
      <Pagination filters={filters} pathname="/members" result={results} />
    </>
  );
}
