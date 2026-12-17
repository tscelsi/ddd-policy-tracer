import { DivisionCard } from "@/components/Divisions";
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
  formatHouse,
  pageNumber,
  searchValue,
  SortFields,
  type SearchParams,
} from "@/components/ExplorerComponents";
import {
  fetchExplore,
  parseDivisionPage,
  parseFilterOptions,
  queryString,
} from "@/lib/explore";
import { DIVISION_SORT, chooseSortOrder } from "@/lib/sorting";

export const dynamic = "force-dynamic";

const OUTCOME_OPTIONS = [
  { value: "agreed", label: "Agreed to" },
  { value: "negatived", label: "Negatived" },
];

/** Browse the divisions held in either house: what was voted on and how it went. */
export default async function DivisionsPage({
  searchParams,
}: {
  searchParams: Promise<SearchParams>;
}) {
  const params = await searchParams;
  const query = searchValue(params, "query");
  const house = searchValue(params, "house");
  const outcome = searchValue(params, "outcome");
  const dateFrom = searchValue(params, "date_from");
  const dateTo = searchValue(params, "date_to");
  const order = chooseSortOrder(
    DIVISION_SORT,
    searchValue(params, "sort"),
    searchValue(params, "direction"),
  );
  const page = pageNumber(searchValue(params, "page"));
  const pageSize = 20;
  const filters = {
    query,
    house,
    outcome,
    date_from: dateFrom,
    date_to: dateTo,
    ...order,
  };
  const [results, options] = await Promise.all([
    fetchExplore(
      `divisions${queryString({ ...filters, page, page_size: pageSize })}`,
      parseDivisionPage,
    ),
    fetchExplore("filters", parseFilterOptions),
  ]);

  return (
    <>
      <PageHeading
        eyebrow="Votes"
        title="Divisions"
        description="When a question is contested, the chamber divides and every member’s vote is recorded. Each division below shows the question put and the tally; open one to read it in its debate, with the speeches before and after."
      />
      <FilterForm clearHref="/divisions">
        <FilterField id="division-query" label="Debate or stage">
          <FilterInput
            defaultValue={query}
            id="division-query"
            name="query"
            placeholder="Search divisions..."
          />
        </FilterField>
        <FilterField id="division-house" label="House">
          <FilterSelect
            allLabel="Both houses"
            defaultValue={house}
            id="division-house"
            name="house"
            options={asOptions(options.houses, (value) => formatHouse(value) ?? value)}
          />
        </FilterField>
        <FilterField id="division-outcome" label="Result">
          <FilterSelect
            allLabel="Any result"
            defaultValue={outcome}
            id="division-outcome"
            name="outcome"
            options={OUTCOME_OPTIONS}
          />
        </FilterField>
        <FilterField id="division-from" label="Earliest">
          <FilterInput defaultValue={dateFrom} id="division-from" name="date_from" type="date" />
        </FilterField>
        <FilterField id="division-to" label="Latest">
          <FilterInput defaultValue={dateTo} id="division-to" name="date_to" type="date" />
        </FilterField>
        <SortFields choices={DIVISION_SORT} idPrefix="division" order={order} />
      </FilterForm>

      <p className="label-caps pb-3">{results.total.toLocaleString("en-AU")} divisions</p>
      {results.items.length > 0 ? (
        <EntryList>
          {results.items.map((division) => (
            <DivisionCard division={division} key={division.division_id} />
          ))}
        </EntryList>
      ) : (
        <EmptyState>
          No divisions match the selected filters. Divisions are saved when proceedings are
          parsed; run `ddd-policy-tracer hansard save-parts` to backfill them.
        </EmptyState>
      )}
      <Pagination filters={filters} pathname="/divisions" result={results} />
    </>
  );
}
