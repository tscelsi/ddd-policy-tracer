import Link from "next/link";
import {
  ColumnGrid,
  EntryList,
  PageHeading,
  Section,
  StatCard,
} from "@/components/ExplorerComponents";
import { DivisionCard } from "@/components/Divisions";
import { SittingDaySummaryView } from "@/components/SittingDaySummary";
import { longDate } from "@/lib/billSummary";
import {
  fetchExplore,
  parseDivisionPage,
  queryString,
  type SittingDaySummary,
} from "@/lib/explore";
import { sittingDateHeadline } from "@/lib/sittingDay";

/** A sitting day's page: its date, headline counts, figures, divisions, and the days either side. */
export async function SittingDayPage({
  summary,
  isLatest,
}: {
  summary: SittingDaySummary;
  isLatest: boolean;
}) {
  const divisions = await fetchExplore(
    `divisions${queryString({
      date_from: summary.date,
      date_to: summary.date,
      sort: "date",
      direction: "asc",
      page_size: 100,
    })}`,
    parseDivisionPage,
  );
  return (
    <>
      <PageHeading
        eyebrow={isLatest ? "Latest sitting" : "Sitting day"}
        title={sittingDateHeadline(summary.date)}
        description={
          isLatest
            ? "The most recent day of proceedings in the record, in figures."
            : "One day of proceedings in the record, in figures."
        }
      />
      <SittingNavigation summary={summary} />
      <Section aria-label="At a glance">
        <ColumnGrid>
          <StatCard
            label="Speeches"
            value={summary.speech_count.toLocaleString("en-AU")}
            detail={`${summary.word_count.toLocaleString("en-AU")} words`}
          />
          <StatCard
            label="Members who spoke"
            value={summary.speaker_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Items of business"
            value={summary.debates.length.toLocaleString("en-AU")}
            detail={
              summary.bill_ids.length > 0
                ? `${summary.bill_ids.length.toLocaleString("en-AU")} on bills`
                : undefined
            }
          />
          <StatCard
            label="Interjections"
            value={summary.interjection_count.toLocaleString("en-AU")}
          />
        </ColumnGrid>
      </Section>
      <Section
        aria-label="The day in figures"
        className={divisions.total > 0 ? undefined : "border-b-0"}
        title="The day in figures"
      >
        <SittingDaySummaryView summary={summary} />
      </Section>
      {divisions.total > 0 && (
        <Section className="border-b-0" id="divisions" title="Divisions">
          <p className="mb-3 max-w-3xl text-muted-foreground italic">
            {divisions.total === 1
              ? "The one question put to a recorded vote this day."
              : `The ${divisions.total} questions put to a recorded vote this day, in the order they were taken.`}
          </p>
          <EntryList>
            {divisions.items.map((division) => (
              <DivisionCard division={division} key={division.division_id} />
            ))}
          </EntryList>
        </Section>
      )}
    </>
  );
}

/** Links to the sitting days before and after this one. */
function SittingNavigation({ summary }: { summary: SittingDaySummary }) {
  if (!summary.previous_date && !summary.next_date) {
    return null;
  }
  return (
    <nav
      aria-label="Other sitting days"
      className="label-caps flex items-center justify-between gap-4 border-b border-border py-2.5"
    >
      {summary.previous_date ? (
        <Link className="text-kicker hover:underline" href={`/sittings/${summary.previous_date}`}>
          ← {longDate(summary.previous_date)}
        </Link>
      ) : (
        <span />
      )}
      {summary.next_date ? (
        <Link className="text-kicker hover:underline" href={`/sittings/${summary.next_date}`}>
          {longDate(summary.next_date)} →
        </Link>
      ) : (
        <span>Latest in the record</span>
      )}
    </nav>
  );
}
