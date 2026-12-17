import Link from "next/link";
import {
  ColumnGrid,
  PageHeading,
  Section,
  StatCard,
} from "@/components/ExplorerComponents";
import { fetchExplore, parseOverview } from "@/lib/explore";

export const dynamic = "force-dynamic";

const desks = [
  {
    href: "/sittings",
    kicker: "Proceedings",
    title: "Latest sitting",
    dek: "See the most recent sitting day in figures: its business, voices and interruptions.",
  },
  {
    href: "/speeches",
    kicker: "Debate",
    title: "Speeches",
    dek: "Read whole speeches, interjections included.",
  },
  {
    href: "/members",
    kicker: "People",
    title: "Members",
    dek: "Browse members and the speeches they gave.",
  },
  {
    href: "/bills/summary",
    kicker: "Legislation",
    title: "Bills",
    dek: "Follow bills through the speeches made on them.",
  },
  {
    href: "/divisions",
    kicker: "Votes",
    title: "Divisions",
    dek: "See how every member voted when the chamber divided, and who crossed the floor.",
  },
  {
    href: "/ask",
    kicker: "Inquiry",
    title: "Ask",
    dek: "Put a question to the record and read the sources behind the answer.",
  },
];

/** Summarize the current corpus and link to its main browse views. */
export default async function DashboardHome() {
  const overview = await fetchExplore("overview", parseOverview);
  const largestPartyCount = Math.max(
    1,
    ...overview.party_counts.map((item) => item.speech_count),
  );

  return (
    <>
      <PageHeading
        eyebrow="Australian parliamentary proceedings"
        title="Explore the record"
        description="Read whole parliamentary speeches with their interjections, and follow the members and bills behind them."
      />
      <Section aria-label="Corpus overview" title="By the numbers">
        <ColumnGrid>
          <StatCard
            label="Speeches"
            value={overview.speech_count.toLocaleString("en-AU")}
            detail="Rebuilt from Hansard speech parts"
          />
          <StatCard
            label="Speakers"
            value={overview.speaker_count.toLocaleString("en-AU")}
            detail="Members who gave a speech"
          />
          <StatCard
            label="Sitting days"
            value={overview.sitting_day_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Bill references"
            value={overview.bill_count.toLocaleString("en-AU")}
            detail="From the debates speeches were given in"
          />
        </ColumnGrid>
        <p className="label-caps mt-3">
          Coverage: {overview.first_date?.slice(0, 10) ?? "unknown"} to{" "}
          {overview.latest_date?.slice(0, 10) ?? "unknown"}
        </p>
      </Section>

      <div className="grid grid-cols-1 @4xl:grid-cols-[minmax(0,3fr)_minmax(0,2fr)] @4xl:gap-10">
        <Section title="Explore by">
          <div className="grid grid-cols-1 gap-x-8 @md:grid-cols-2">
            {desks.map((desk) => (
              <Link
                className="group border-t border-border py-4"
                href={desk.href}
                key={desk.href}
              >
                <span className="kicker">{desk.kicker}</span>
                <strong className="mt-1 block font-display text-3xl font-semibold tracking-[-0.01em] decoration-1 underline-offset-4 group-hover:underline">
                  {desk.title}
                </strong>
                <span className="mt-1 block text-muted-foreground italic">{desk.dek}</span>
              </Link>
            ))}
          </div>
        </Section>

        {overview.party_counts.length > 0 && (
          <Section title="Speeches by party">
            <div className="grid gap-2.5">
              {overview.party_counts.slice(0, 10).map((party) => (
                <div
                  className="grid grid-cols-[minmax(90px,150px)_1fr_auto] items-center gap-3 font-sans text-[12px]"
                  key={party.party}
                >
                  <span className="truncate">{party.party}</span>
                  <div
                    aria-label={`${party.party}: ${party.speech_count} speeches`}
                    className="h-2 bg-muted"
                    role="img"
                  >
                    <div
                      className="h-full bg-foreground"
                      style={{
                        width: `${(party.speech_count / largestPartyCount) * 100}%`,
                      }}
                    />
                  </div>
                  <span className="tabular-nums">
                    {party.speech_count.toLocaleString("en-AU")}
                  </span>
                </div>
              ))}
            </div>
            <p className="mt-4 text-sm text-muted-foreground italic">
              Counts are speeches given by each party&apos;s members, using their latest recorded party.
            </p>
          </Section>
        )}
      </div>
    </>
  );
}
