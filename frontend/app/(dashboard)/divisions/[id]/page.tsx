import Link from "next/link";
import { DivisionList, OutcomeStamp, PartyLines, TallyBar } from "@/components/Divisions";
import { Figure } from "@/components/DebateFigures";
import {
  Breadcrumb,
  ColumnGrid,
  PageHeading,
  Section,
  StatCard,
  formatChamber,
  formatHouse,
} from "@/components/ExplorerComponents";
import { longDate } from "@/lib/billSummary";
import { divisionHeadline, marginLabel } from "@/lib/divisions";
import { fetchExplore, parseDivision } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** One division in full: the question, the tally, each party's line and every name. */
export default async function DivisionPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const record = await fetchExplore(`divisions/${encodeURIComponent(id)}`, parseDivision);
  const { division } = record;
  const place = [
    formatHouse(division.house),
    division.chamber === "federation" ? formatChamber(division.chamber) : null,
  ].filter(Boolean);
  const againstParty = record.voters.filter((voter) => voter.against_party);

  return (
    <>
      <Breadcrumb current={division.title} href="/divisions" section="Divisions" />
      <PageHeading
        eyebrow={[division.debate_category, ...place].join(" · ")}
        title={divisionHeadline(division)}
        description={`The ${division.house === "senate" ? "Senate" : "House"} divided${division.time ? ` at ${division.time}` : ""} on ${longDate(division.date)}. ${division.result || "No result was recorded."}`}
      />
      <Section aria-label="At a glance">
        <ColumnGrid>
          <StatCard
            label="Result"
            value={marginLabel(division)}
            detail={division.result || undefined}
          />
          <StatCard label="Ayes" value={division.aye_count.toLocaleString("en-AU")} />
          <StatCard label="Noes" value={division.noe_count.toLocaleString("en-AU")} />
          <StatCard
            label="Against their party"
            value={againstParty.length.toLocaleString("en-AU")}
            detail={
              division.pair_count > 0
                ? `${division.pair_count.toLocaleString("en-AU")} paired`
                : "Members who crossed the floor"
            }
          />
        </ColumnGrid>
      </Section>
      <Section aria-label="The vote" title="The vote">
        <div className="grid gap-10 @3xl:grid-cols-2">
          <Figure
            note="Ayes against noes. The tick marks half of the votes counted; pairs are not counted."
            number={1}
            title="The tally"
          >
            <div className="mb-4">
              <OutcomeStamp outcome={division.outcome} />
            </div>
            <TallyBar division={division} size="large" />
            <div className="mt-5 flex flex-wrap gap-2 font-sans text-[12px]">
              <Link className="text-kicker hover:underline" href={`/sittings/${division.date}`}>
                The sitting day →
              </Link>
              {division.bill_ids.map((billId) => (
                <Link
                  className="text-kicker hover:underline"
                  href={`/bills/details/${encodeURIComponent(billId)}`}
                  key={billId}
                >
                  · Bill {billId} →
                </Link>
              ))}
            </div>
          </Figure>
          <PartyLines number={2} parties={record.parties} />
        </div>
      </Section>
      <Section aria-label="The division list" className="border-b-0">
        <DivisionList
          number={3}
          unmatchedCount={record.unmatched_count}
          voters={record.voters}
        />
      </Section>
    </>
  );
}
