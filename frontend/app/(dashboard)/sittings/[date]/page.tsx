import { notFound } from "next/navigation";
import { SittingDayPage } from "@/components/SittingDayPage";
import { fetchExplore, parseSittingDaySummary } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Summarize one day of proceedings, named by its ISO date. */
export default async function SittingDatePage({
  params,
}: {
  params: Promise<{ date: string }>;
}) {
  const { date } = await params;
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) {
    notFound();
  }
  const summary = await fetchExplore(`sittings/${date}`, parseSittingDaySummary);
  return <SittingDayPage isLatest={summary.next_date === null} summary={summary} />;
}
