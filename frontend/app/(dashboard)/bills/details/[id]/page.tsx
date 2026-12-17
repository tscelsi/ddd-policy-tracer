import Link from "next/link";
import { RegisterPageContext } from "@/components/ask/RegisterPageContext";
import { BillDebateSummaryView } from "@/components/BillDebateSummary";
import {
  Breadcrumb,
  ColumnGrid,
  Section,
  StatCard,
  PageHeading,
  formatDate,
  formatHouse,
  searchValue,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { Proceedings } from "@/components/Proceedings";
import { longDate } from "@/lib/billSummary";
import { fetchExplore, parseBill, parseBillDebateSummary, parseDebateId } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Show one bill reference and the speeches given in its debates. */
export default async function BillDetailPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<SearchParams>;
}) {
  const [{ id }, paramsValue] = await Promise.all([params, searchParams]);
  const debate = searchValue(paramsValue, "debate") || undefined;
  const debatePlace = debate ? parseDebateId(debate) : null;
  const billId = encodeURIComponent(id);
  const pathname = `/bills/details/${billId}`;
  const [bill, summary] = await Promise.all([
    fetchExplore(`bills/${billId}`, parseBill),
    fetchExplore(`bills/${billId}/summary`, parseBillDebateSummary),
  ]);

  return (
    <>
      <RegisterPageContext
        kind="bill"
        id={bill.bill_id}
        label={bill.associated_debate_title ?? bill.bill_id}
      />
      <Breadcrumb current={bill.bill_id} href="/bills/summary" section="Bills" />
      <PageHeading
        eyebrow="Bill reference"
        title={bill.bill_id}
        description={
          bill.associated_debate_title ??
          "No related debate heading is stored for this bill reference."
        }
      />
      <Section aria-label="At a glance">
        <ColumnGrid>
          <StatCard
            label="Speeches"
            value={bill.speech_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Sitting days"
            value={bill.sitting_day_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Speakers"
            value={bill.speaker_count.toLocaleString("en-AU")}
          />
          <StatCard
            label="Latest debate"
            value={formatDate(bill.latest_date)}
          />
        </ColumnGrid>
      </Section>
      <Section aria-label="The debate in figures" title="The debate in figures">
        <BillDebateSummaryView summary={summary} />
      </Section>
      <Section className="border-b-0" id="proceedings" title="Proceedings">
        {debatePlace ? (
          <p className="mb-1 flex max-w-3xl flex-wrap items-baseline gap-x-3 text-muted-foreground italic">
            <span>
              The debate of {longDate(debatePlace.date)} in the {formatHouse(debatePlace.house)}, in
              the order it was taken.
            </span>
            <Link
              className="font-sans text-[12px] font-semibold text-kicker not-italic hover:underline"
              href={`${pathname}#proceedings`}
            >
              All of this bill&apos;s proceedings →
            </Link>
          </p>
        ) : (
          <p className="mb-1 max-w-3xl text-muted-foreground italic">
            Every speech and division in this bill&apos;s debates, in the order they were taken.
            Each division shows its question, the tally and how every party voted.
          </p>
        )}
        <Proceedings
          keep={{ debate }}
          pageSize={debate ? 200 : 25}
          pathname={pathname}
          scope={{ billId: id, debateId: debate }}
          searchParams={paramsValue}
        />
      </Section>
    </>
  );
}
