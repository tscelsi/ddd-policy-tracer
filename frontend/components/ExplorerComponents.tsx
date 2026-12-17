import Link from "next/link";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { NativeSelect, NativeSelectOption } from "@/components/ui/native-select";
import type { Page, SpeechSummary } from "@/lib/explore";
import { queryString } from "@/lib/explore";
import type { SortChoices, SortOrder } from "@/lib/sorting";
import { cn } from "@/lib/utils";

export type SearchParams = Record<string, string | string[] | undefined>;

/** Present the kicker, headline, and standfirst for one browse page. */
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
    <section className="border-b border-rule pt-7 pb-6">
      <p className="kicker">{eyebrow}</p>
      <h1 className="mt-2 max-w-4xl font-display text-[clamp(2rem,5vw,3.4rem)] leading-[1.05] font-semibold tracking-[-0.02em] text-balance">
        {title}
      </h1>
      <p className="mt-3 max-w-3xl font-serif text-lg leading-snug text-muted-foreground italic">
        {description}
      </p>
    </section>
  );
}

/** A titled band of the page, closed by a hairline rule. */
export function Section({
  title,
  children,
  className,
  ...props
}: React.ComponentProps<"section"> & { title?: string }) {
  return (
    <section className={cn("border-b border-border py-6", className)} {...props}>
      {title && (
        <h2 className="mb-4 flex items-center gap-3 font-display text-2xl font-semibold tracking-[-0.01em]">
          {title}
          <span aria-hidden="true" className="h-px flex-1 bg-rule" />
        </h2>
      )}
      {children}
    </section>
  );
}

/** Lay out figures or teasers in ruled newspaper columns. */
export function ColumnGrid({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "grid grid-cols-1 gap-px border-y border-border bg-border @md:grid-cols-2 @3xl:grid-cols-4",
        "[&>*]:bg-background [&>*]:py-4 @md:[&>*]:px-5",
        className,
      )}
    >
      {children}
    </div>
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
    <article>
      <span className="label-caps">{label}</span>
      <strong className="mt-1 block font-display text-4xl leading-tight font-semibold tracking-[-0.02em] tabular-nums">
        {value}
      </strong>
      {detail && (
        <span className="mt-1 block text-sm text-muted-foreground italic">{detail}</span>
      )}
    </article>
  );
}

/** A small sans line of metadata items separated by thin dividers. */
export function MetadataRow({
  children,
  className,
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      className={cn(
        "flex flex-wrap items-center gap-y-1 font-sans text-[12px] text-muted-foreground",
        "[&>*:not(:last-child)]:after:mx-2 [&>*:not(:last-child)]:after:text-border [&>*:not(:last-child)]:after:content-['|']",
        className,
      )}
    >
      {children}
    </div>
  );
}

/** Show the trail from a browse list to the page being read. */
export function Breadcrumb({
  href,
  section,
  current,
}: {
  href: string;
  section: string;
  current: string;
}) {
  return (
    <nav aria-label="Breadcrumb" className="label-caps flex gap-2 pt-5">
      <Link className="text-kicker hover:underline" href={href}>
        {section}
      </Link>
      <span aria-hidden="true">/</span>
      <span className="truncate">{current}</span>
    </nav>
  );
}

/** Tell readers that nothing matched their filters. */
export function EmptyState({ children }: { children: React.ReactNode }) {
  return (
    <p className="border-b border-border py-8 text-center text-muted-foreground italic">
      {children}
    </p>
  );
}

/** A GET form of labelled filters that keeps its state in the URL. */
export function FilterForm({
  children,
  clearHref,
}: {
  children: React.ReactNode;
  clearHref: string;
}) {
  return (
    <form
      className="my-5 grid grid-cols-1 gap-x-4 gap-y-3 border border-rule bg-card p-4 @md:grid-cols-2 @3xl:grid-cols-4"
      method="get"
    >
      {children}
      <div className="flex items-end gap-2">
        <Button type="submit">Apply</Button>
        <Button asChild variant="outline">
          <Link href={clearHref}>Clear</Link>
        </Button>
      </div>
    </form>
  );
}

/** One labelled filter control. */
export function FilterField({
  id,
  label,
  children,
}: {
  id: string;
  label: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex min-w-0 flex-col gap-1.5">
      <Label
        className="font-sans text-[10.5px] font-semibold tracking-[0.12em] text-muted-foreground uppercase"
        htmlFor={id}
      >
        {label}
      </Label>
      {children}
    </div>
  );
}

/** A filter text or date box. */
export function FilterInput({ className, ...props }: React.ComponentProps<"input">) {
  return <Input className={cn("bg-background font-sans", className)} {...props} />;
}

/** A filter dropdown whose first option clears the filter. */
export function FilterSelect({
  id,
  name,
  defaultValue,
  allLabel,
  options,
}: {
  id: string;
  name: string;
  defaultValue: string;
  allLabel?: string;
  options: readonly { value: string; label: string }[];
}) {
  return (
    <NativeSelect
      className="bg-background font-sans"
      defaultValue={defaultValue}
      id={id}
      name={name}
    >
      {allLabel !== undefined && (
        <NativeSelectOption value="">{allLabel}</NativeSelectOption>
      )}
      {options.map((option) => (
        <NativeSelectOption key={option.value} value={option.value}>
          {option.label}
        </NativeSelectOption>
      ))}
    </NativeSelect>
  );
}

/** The "Sort by" and "Order" dropdowns for a browse list, submitted with its filters. */
export function SortFields({
  idPrefix,
  choices,
  order,
}: {
  idPrefix: string;
  choices: SortChoices;
  order: SortOrder;
}) {
  return (
    <>
      <FilterField id={`${idPrefix}-sort`} label="Sort by">
        <FilterSelect
          defaultValue={order.sort}
          id={`${idPrefix}-sort`}
          name="sort"
          options={choices.sorts}
        />
      </FilterField>
      <FilterField id={`${idPrefix}-direction`} label="Order">
        <FilterSelect
          defaultValue={order.direction}
          id={`${idPrefix}-direction`}
          name="direction"
          options={choices.directions}
        />
      </FilterField>
    </>
  );
}

/** Turn plain stored values into select options. */
export function asOptions(
  values: readonly string[],
  label: (value: string) => string = (value) => value,
): { value: string; label: string }[] {
  return values.map((value) => ({ value, label: label(value) }));
}

/** A newspaper-style list of entries, each closed by a hairline rule. */
export function EntryList({ children }: { children: React.ReactNode }) {
  return <div className="border-t border-rule">{children}</div>;
}

/** One linked entry in a browse list: kicker metadata, headline, and body. */
export function Entry({
  href,
  children,
}: {
  href: string;
  children: React.ReactNode;
}) {
  return (
    <Link
      className="group block border-b border-border py-5 transition-colors hover:bg-card @md:px-3"
      href={href}
    >
      {children}
    </Link>
  );
}

/** The headline of a browse entry, underlined when its entry is hovered. */
export function EntryTitle({ children }: { children: React.ReactNode }) {
  return (
    <h2 className="my-1.5 font-display text-[1.6rem] leading-tight font-semibold tracking-[-0.01em] text-balance decoration-1 underline-offset-4 group-hover:underline">
      {children}
    </h2>
  );
}

/** Link one speech to its full transcript, showing who spoke and how it opens. */
export function SpeechCard({ speech }: { speech: SpeechSummary }) {
  const title = speechTitle(speech);
  const place = [formatHouse(speech.house), formatChamber(speech.chamber)].filter(
    (value): value is string => Boolean(value),
  );

  return (
    <Entry href={`/speeches/${encodeURIComponent(speech.speech_id)}`}>
      <p className="kicker">
        {[speech.debate_category, speech.debate_titles[1]].filter(Boolean).join(" · ")}
      </p>
      <EntryTitle>{title}</EntryTitle>
      <MetadataRow className="text-foreground">
        <span className="font-semibold">
          {speech.speaker_name ?? "Speaker not recorded"}
          {speech.party && (
            <span className="font-normal text-muted-foreground"> · {speech.party}</span>
          )}
        </span>
        <span>{formatDate(speech.date)}</span>
        {place.map((value) => (
          <span key={value}>{value}</span>
        ))}
      </MetadataRow>
      <p className="mt-3 line-clamp-4 max-w-[72ch] text-[15.5px] leading-relaxed whitespace-pre-wrap text-foreground/85">
        {speech.opening_text}
      </p>
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {speech.bill_ids.map((billId) => (
          <Badge className="font-sans" key={billId} variant="outline">
            Bill {billId}
          </Badge>
        ))}
        <MetadataRow>
          <span>{pluralize(speech.part_count, "part")}</span>
          <span>{pluralize(speech.interjection_count, "interjection")}</span>
          <span className="font-semibold text-kicker">Read speech →</span>
        </MetadataRow>
      </div>
    </Entry>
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

  const previousDisabled = result.page <= 1;
  const nextDisabled = result.page >= pages;

  return (
    <nav
      aria-label="Pagination"
      className="flex flex-col gap-3 py-4 font-sans text-[12px] text-muted-foreground sm:flex-row sm:items-center sm:justify-between"
    >
      <span>
        Showing {rangeStart}–{rangeEnd} of {result.total}
      </span>
      <div className="flex items-center gap-3">
        <Button
          asChild
          className={cn(previousDisabled && "pointer-events-none opacity-40")}
          size="sm"
          variant="outline"
        >
          <Link aria-disabled={previousDisabled} href={href(result.page - 1)}>
            ← Previous
          </Link>
        </Button>
        <span>
          Page {result.page} of {pages}
        </span>
        <Button
          asChild
          className={cn(nextDisabled && "pointer-events-none opacity-40")}
          size="sm"
          variant="outline"
        >
          <Link aria-disabled={nextDisabled} href={href(result.page + 1)}>
            Next →
          </Link>
        </Button>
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
