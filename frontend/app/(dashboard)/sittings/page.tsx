import { SittingDayPage } from "@/components/SittingDayPage";
import { fetchExplore, parseSittingDaySummary } from "@/lib/explore";

export const dynamic = "force-dynamic";

/** Summarize the most recent day of proceedings in the record. */
export default async function LatestSittingPage() {
  const summary = await fetchExplore("sittings/latest", parseSittingDaySummary);
  return <SittingDayPage isLatest summary={summary} />;
}
