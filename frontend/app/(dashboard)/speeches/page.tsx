import {
  asOptions,
  EmptyState,
  EntryList,
  FilterField,
  FilterForm,
  FilterInput,
  FilterSelect,
  PageHeading,
  Pagination,
  pageNumber,
  searchValue,
  SortFields,
  SpeechCard,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseFilterOptions,
  parseSpeechPage,
  queryString,
} from "@/lib/explore";
import { SPEECH_SORT, chooseSortOrder } from "@/lib/sorting";

export const dynamic = "force-dynamic";

/** Browse and filter whole speeches rebuilt from their parsed Hansard parts. */
export default async function SpeechesPage({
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
  const dateFrom = searchValue(params, "date_from");
  const dateTo = searchValue(params, "date_to");
  const order = chooseSortOrder(
    SPEECH_SORT,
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
    category,
    date_from: dateFrom,
    date_to: dateTo,
    ...order,
  };
  const apiQuery = queryString({ ...filters, page, page_size: pageSize });
  const [results, options] = await Promise.all([
    fetchExplore(`speeches${apiQuery}`, parseSpeechPage),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="Hansard"
        title="Speeches"
        description="Search whole parliamentary speeches. Text search matches anything said in a speech, including interjections."
      />
      <FilterForm clearHref="/speeches">
        <FilterField id="speech-query" label="Text search">
          <FilterInput
            defaultValue={query}
            id="speech-query"
            name="query"
            placeholder="Search speeches..."
          />
        </FilterField>
        <FilterField id="speech-party" label="Party">
          <FilterSelect
            allLabel="All parties"
            defaultValue={party}
            id="speech-party"
            name="party"
            options={asOptions(options.parties)}
          />
        </FilterField>
        <FilterField id="speech-electorate" label="Electorate">
          <FilterSelect
            allLabel="All electorates"
            defaultValue={electorate}
            id="speech-electorate"
            name="electorate"
            options={asOptions(options.electorates)}
          />
        </FilterField>
        <FilterField id="speech-house" label="House">
          <FilterSelect
            allLabel="Both houses"
            defaultValue={house}
            id="speech-house"
            name="house"
            options={asOptions(options.houses, (value) =>
              value === "hor" ? "House of Representatives" : value,
            )}
          />
        </FilterField>
        <FilterField id="speech-category" label="Category">
          <FilterSelect
            allLabel="All categories"
            defaultValue={category}
            id="speech-category"
            name="category"
            options={asOptions(options.categories)}
          />
        </FilterField>
        <FilterField id="speech-from" label="Earliest">
          <FilterInput
            defaultValue={dateFrom}
            id="speech-from"
            name="date_from"
            type="date"
          />
        </FilterField>
        <FilterField id="speech-to" label="Latest">
          <FilterInput
            defaultValue={dateTo}
            id="speech-to"
            name="date_to"
            type="date"
          />
        </FilterField>
        <SortFields choices={SPEECH_SORT} idPrefix="speech" order={order} />
      </FilterForm>

      <p className="label-caps pb-3">
        {results.total.toLocaleString("en-AU")} matching speeches
      </p>
      {results.items.length > 0 ? (
        <EntryList>
          {results.items.map((speech) => (
            <SpeechCard key={speech.speech_id} speech={speech} />
          ))}
        </EntryList>
      ) : (
        <EmptyState>No speeches match the selected filters.</EmptyState>
      )}
      <Pagination
        filters={filters}
        pathname="/speeches"
        result={results}
      />
    </>
  );
}
