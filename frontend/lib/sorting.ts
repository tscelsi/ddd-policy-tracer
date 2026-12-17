/** One choice in a "Sort by" or "Order" dropdown, named by the value the API accepts. */
export interface SortOption {
  value: string;
  label: string;
}

/** The orders one browse list offers: what to sort by, which way, and the defaults. */
export interface SortChoices {
  sorts: readonly SortOption[];
  directions: readonly SortOption[];
  /** The direction used when none, or one the API would reject, is in the URL. */
  defaultDirection: "asc" | "desc";
}

/** The sort and direction a list is shown in. */
export interface SortOrder {
  sort: string;
  direction: string;
}

const DESCENDING = { value: "desc", label: "Highest / newest / Z–A first" };
const ASCENDING = { value: "asc", label: "Lowest / oldest / A–Z first" };

/** Bills are ordered by their counts or latest speech, most first by default. */
export const BILL_SORT: SortChoices = {
  sorts: [
    { value: "speeches", label: "Number of speeches" },
    { value: "speakers", label: "Number of speakers" },
    { value: "sitting_days", label: "Sitting days" },
    { value: "latest", label: "Latest speech" },
  ],
  directions: [
    { value: "desc", label: "Highest / newest first" },
    { value: "asc", label: "Lowest / oldest first" },
  ],
  defaultDirection: "desc",
};

/** Speeches are ordered by date, interruptions, or speaker, newest first by default. */
export const SPEECH_SORT: SortChoices = {
  sorts: [
    { value: "date", label: "Date" },
    { value: "interjections", label: "Number of interjections" },
    { value: "speaker", label: "Speaker surname" },
  ],
  directions: [DESCENDING, ASCENDING],
  defaultDirection: "desc",
};

/** One member's speeches all share a speaker, so speaker order is left out. */
export const MEMBER_SPEECH_SORT: SortChoices = {
  ...SPEECH_SORT,
  sorts: SPEECH_SORT.sorts.filter((option) => option.value !== "speaker"),
};

/** Members are ordered by surname, A to Z by default, or by their counts. */
export const MEMBER_SORT: SortChoices = {
  sorts: [
    { value: "name", label: "Surname" },
    { value: "speeches", label: "Number of speeches" },
    { value: "interjections", label: "Number of interjections" },
    { value: "latest", label: "Latest speech" },
  ],
  directions: [ASCENDING, DESCENDING],
  defaultDirection: "asc",
};

/** Divisions are ordered by date or by how close the vote was, newest first by default. */
export const DIVISION_SORT: SortChoices = {
  sorts: [
    { value: "date", label: "Date" },
    { value: "margin", label: "Margin of the vote" },
  ],
  directions: [
    { value: "desc", label: "Newest / widest first" },
    { value: "asc", label: "Oldest / closest first" },
  ],
  defaultDirection: "desc",
};

/** Keep only an order the API accepts, so a hand-edited URL falls back to the default. */
export function chooseSortOrder(
  choices: SortChoices,
  sort: string,
  direction: string,
): SortOrder {
  return {
    sort: choices.sorts.some((option) => option.value === sort)
      ? sort
      : choices.sorts[0].value,
    direction: choices.directions.some((option) => option.value === direction)
      ? direction
      : choices.defaultDirection,
  };
}
