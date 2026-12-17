import Link from "next/link";
import type { Page, SpeechSummary } from "@/lib/explore";
import { queryString } from "@/lib/explore";

export type SearchParams = Record<string, string | string[] | undefined>;

/** Present the title and context for one browse page. */
export function PageHeading({
  eyebrow,
  title,
  description,
}: {
  eyebrow: string;
  title: string;
  description: string;
}) {
  return (
    <section className="page-heading">
      <p className="eyebrow">{eyebrow}</p>
      <h1>{title}</h1>
      <p>{description}</p>
    </section>
  );
}

/** Present one aggregate count with its human-readable label. */
export function StatCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail?: string;
}) {
  return (
    <article className="stat-card">
      <span className="metadata-label">{label}</span>
      <strong>{value}</strong>
      {detail && <span>{detail}</span>}
    </article>
  );
}

/** Link one speech to its full transcript, showing who spoke and how it opens. */
export function SpeechCard({ speech }: { speech: SpeechSummary }) {
  const title = speechTitle(speech);
  const metadata = [
    speech.speaker_name ?? "Speaker not recorded",
    formatDate(speech.date),
    formatHouse(speech.house),
    formatChamber(speech.chamber),
  ].filter((value): value is string => Boolean(value));

  return (
    <Link
      className="speech-card"
      href={`/speeches/${encodeURIComponent(speech.speech_id)}`}
    >
      <div className="metadata-row">
        {metadata.map((value) => (
          <span key={value}>{value}</span>
        ))}
      </div>
      <h2>{title}</h2>
      <div className="chip-row">
        {speech.party && <span className="chip">{speech.party}</span>}
        <span className="chip">{speech.debate_category}</span>
        {speech.debate_titles[1] && (
          <span className="chip">{speech.debate_titles[1]}</span>
        )}
        {speech.bill_ids.map((billId) => (
          <span className="chip chip-link" key={billId}>
            Bill {billId}
          </span>
        ))}
      </div>
      <p className="speech-excerpt">{speech.opening_text}</p>
      <div className="metadata-row">
        <span>{pluralize(speech.part_count, "part")}</span>
        <span>{pluralize(speech.interjection_count, "interjection")}</span>
        <span>Read speech</span>
      </div>
    </Link>
  );
}

/** Name a speech by its debate heading, falling back to its debate category. */
export function speechTitle(speech: {
  debate_titles: string[];
  debate_category: string;
}): string {
  return speech.debate_titles[0] ?? speech.debate_category;
}

/** Show a count with its singular or plural noun. */
export function pluralize(
  count: number,
  noun: string,
  plural = `${noun}s`,
): string {
  return `${count.toLocaleString("en-AU")} ${count === 1 ? noun : plural}`;
}

/** Keep the current filters while moving between result pages. */
export function Pagination<T>({
  result,
  pathname,
  filters,
}: {
  result: Page<T>;
  pathname: string;
  filters: Record<string, string | undefined>;
}) {
  const pages = Math.max(1, Math.ceil(result.total / result.page_size));
  const href = (page: number) =>
    `${pathname}${queryString({
      ...filters,
      page: Math.max(1, page),
      page_size: result.page_size,
    })}`;
  const rangeStart = result.total === 0 ? 0 : (result.page - 1) * result.page_size + 1;
  const rangeEnd = Math.min(result.page * result.page_size, result.total);

  return (
    <nav aria-label="Pagination" className="pagination">
      <span>
        Showing {rangeStart}–{rangeEnd} of {result.total}
      </span>
      <div className="pagination-links">
        <Link aria-disabled={result.page <= 1} href={href(result.page - 1)}>
          Previous
        </Link>
        <span>
          Page {result.page} of {pages}
        </span>
        <Link
          aria-disabled={result.page >= pages}
          href={href(result.page + 1)}
        >
          Next
        </Link>
      </div>
    </nav>
  );
}

/** Normalize repeated query-string values for server-rendered filters. */
export function searchValue(
  params: SearchParams,
  key: string,
  fallback = "",
): string {
  const value = params[key];
  return Array.isArray(value) ? value[0] ?? fallback : value ?? fallback;
}

/** Restrict page values to positive integers and use a stable default otherwise. */
export function pageNumber(value: string, fallback = 1): number {
  const page = Number(value);
  return Number.isSafeInteger(page) && page >= 1 ? page : fallback;
}

/** Format the date portion without changing its stored calendar day. */
export function formatDate(value: string | null): string {
  return value ? value.slice(0, 10) : "Date not recorded";
}

/** Translate stored House of Representatives identifiers for display. */
export function formatHouse(value: string | null): string | null {
  if (value === "hor") {
    return "House of Representatives";
  }
  if (value === "senate") {
    return "Senate";
  }
  return value;
}

/** Translate stored chamber identifiers for display. */
export function formatChamber(value: string | null): string | null {
  if (value === "main") {
    return "Main chamber";
  }
  if (value === "federation") {
    return "Federation Chamber";
  }
  if (value === "unknown") {
    return null;
  }
  return formatLabel(value);
}

/** Capitalize a stored metadata label for display. */
export function formatLabel(value: string | null): string | null {
  if (!value) {
    return null;
  }
  return value.charAt(0).toUpperCase() + value.slice(1);
}
