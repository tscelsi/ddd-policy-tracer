import { redirect } from "next/navigation";
import {
  Breadcrumb,
  PageHeading,
  Section,
  formatChamber,
  formatHouse,
  pluralize,
  type SearchParams,
} from "@/components/ExplorerComponents";
import { Proceedings } from "@/components/Proceedings";
import { longDate } from "@/lib/billSummary";
import { fetchExplore, parseDebate } from "@/lib/explore";

export const dynamic = "force-dynamic";

/**
 * One item of business as it was taken, read as proceedings: each speech in
 * turn, and each division in the place it was held.
 *
 * A bill's debate is read in that bill's proceedings, so it is sent there,
 * scoped to this debate; a link's anchor survives the redirect. Other
 * business (motions, statements and the like) is shown here the same way.
 */
export default async function DebatePage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<SearchParams>;
}) {
  const [{ id }, paramsValue] = await Promise.all([params, searchParams]);
  const debate = await fetchExplore(`debates/${encodeURIComponent(id)}`, parseDebate);
  if (debate.bill_ids.length > 0) {
    redirect(
      `/bills/details/${encodeURIComponent(debate.bill_ids[0])}?debate=${encodeURIComponent(debate.debate_id)}`,
    );
  }
  const place = [
    formatHouse(debate.house),
    debate.chamber === "federation" ? formatChamber(debate.chamber) : null,
  ].filter(Boolean);

  return (
    <>
      <Breadcrumb
        current={debate.title}
        href={`/sittings/${debate.date}`}
        section={longDate(debate.date)}
      />
      <PageHeading
        eyebrow={[debate.debate_category, ...place].join(" · ")}
        title={debate.title}
        description={`${longDate(debate.date)}. ${pluralize(debate.speech_count, "speech", "speeches")}${
          debate.division_count > 0 ? ` and ${pluralize(debate.division_count, "division")}` : ""
        }, in the order they were taken.`}
      />
      <Section className="border-b-0" id="proceedings" title="Proceedings">
        <Proceedings
          pageSize={200}
          pathname={`/debates/${encodeURIComponent(debate.debate_id)}`}
          scope={{ debateId: debate.debate_id }}
          searchParams={paramsValue}
          showDatelines={false}
        />
      </Section>
    </>
  );
}
