import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import {
  asOptions,
  FilterSelect,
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
import { MemberVotingRecordSection } from "@/components/MemberVotingRecord";
import { SittingTimeline } from "@/components/SittingTimeline";
import {
  fetchExplore,
  parseFilterOptions,
  parseMemberVotingRecord,
  parseSpeaker,
  parseSpeakingTimeline,
  parseSpeechPage,
  queryString,
} from "@/lib/explore";
import { unitNoun } from "@/lib/timeline";
import { MEMBER_SPEECH_SORT, chooseSortOrder } from "@/lib/sorting";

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
  const order = chooseSortOrder(
    MEMBER_SPEECH_SORT,
    searchValue(paramsValue, "sort"),
    searchValue(paramsValue, "direction"),
  );
  const page = pageNumber(searchValue(paramsValue, "page"));
  const votesPage = pageNumber(searchValue(paramsValue, "votes_page"));
  const againstPartyOnly = searchValue(paramsValue, "against_party") === "true";
  const pageSize = 20;
  const filters = {
    query,
    category,
    date_from: dateFrom,
    date_to: dateTo,
    ...order,
  };
  const memberId = encodeURIComponent(id);
  const [member, timeline, votes, speeches, options] = await Promise.all([
    fetchExplore(`speakers/${memberId}`, parseSpeaker),
    fetchExplore(`speakers/${memberId}/timeline`, parseSpeakingTimeline),
    fetchExplore(
      `speakers/${memberId}/votes${queryString({
        page: votesPage,
        page_size: 10,
        against_party: againstPartyOnly ? "true" : undefined,
      })}`,
      parseMemberVotingRecord,
    ),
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
      <Breadcrumb current={member.speaker_name} href="/members" section="Members" />
      <PageHeading
        eyebrow="Member profile"
        title={member.speaker_name}
        description={`${member.party ?? "Party not recorded"} · ${member.electorate ?? "Electorate not recorded"} · ${member.house ?? "House not recorded"}`}
      />
      <Section aria-label="At a glance">
        <ColumnGrid>
          <StatCard
            label="Speeches"
            value={member.speech_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Interjections"
            value={member.interjection_count.toLocaleString("en-AU")}
            detail="In other members’ speeches"
          />
          <StatCard
            label="Latest appearance"
            value={formatDate(member.latest_date)}
          />
        </ColumnGrid>
      </Section>
      {timeline.sittings.length > 0 && (
        <Section aria-label="When they spoke">
          <SittingTimeline
            barHref={(bar) =>
              `/members/${memberId}${queryString({ date_from: bar.from_date, date_to: bar.to_date })}#speeches`
            }
            note={(unit) =>
              `Each bar is ${unitNoun(unit)}; its height is the number of speeches ${member.speaker_name} gave in it. Select a bar to list those speeches.`
            }
            number={1}
            sittings={timeline.sittings}
            title="When they spoke"
          />
        </Section>
      )}
      {votes.division_count > 0 && (
        <MemberVotingRecordSection
          againstPartyOnly={againstPartyOnly}
          memberHref={`/members/${memberId}`}
          memberName={member.speaker_name}
          record={votes}
        />
      )}
      <Section className="border-b-0" id="speeches" title="Speeches">
        <FilterForm clearHref={`/members/${memberId}`}>
          <FilterField id="member-speech-query" label="Text search">
            <FilterInput
              defaultValue={query}
              id="member-speech-query"
              name="query"
              placeholder="Search speeches..."
            />
          </FilterField>
          <FilterField id="member-category" label="Category">
            <FilterSelect
              allLabel="All categories"
              defaultValue={category}
              id="member-category"
              name="category"
              options={asOptions(options.categories)}
            />
          </FilterField>
          <FilterField id="member-speech-from" label="Earliest">
            <FilterInput
              defaultValue={dateFrom}
              id="member-speech-from"
              name="date_from"
              type="date"
            />
          </FilterField>
          <FilterField id="member-speech-to" label="Latest">
            <FilterInput
              defaultValue={dateTo}
              id="member-speech-to"
              name="date_to"
              type="date"
            />
          </FilterField>
          <SortFields
            choices={MEMBER_SPEECH_SORT}
            idPrefix="member-speech"
            order={order}
          />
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
          pathname={`/members/${memberId}`}
          result={speeches}
        />
      </Section>
    </>
  );
}
