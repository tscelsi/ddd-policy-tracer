import { redirect } from "next/navigation";
import { debateHref, fetchExplore, parseDivision } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** A division is read in its debate, so its old address leads to its place there. */
export default async function DivisionPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const { division } = await fetchExplore(`divisions/${encodeURIComponent(id)}`, parseDivision);
  redirect(debateHref(division.debate_id, { division: division.division_id, billIds: division.bill_ids }));
}
