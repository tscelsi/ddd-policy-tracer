import { Figure, FloorShare, InterjectionMatrix, LeadingVoices } from "@/components/DebateFigures";
import { SittingTimeline } from "@/components/SittingTimeline";
import { debateStandfirst } from "@/lib/billSummary";
import type { BillDebateSummary } from "@/lib/explore";
import { unitNoun } from "@/lib/timeline";

/**
 * A bill's debate at a glance, set as a run of newspaper figures: when and in
 * which chamber it was debated, how the floor was shared between parties, who
 * led it, and who interrupted whom. Every colour comes from theme tokens so
 * the figures follow the light and dark themes.
 */
export function BillDebateSummaryView({ summary }: { summary: BillDebateSummary }) {
  const standfirst = debateStandfirst(summary);
  return (
    <div className="flex flex-col gap-8">
      {standfirst && (
        <p className="drop-cap max-w-3xl font-serif text-[1.15rem] leading-relaxed text-pretty">
          {standfirst}
        </p>
      )}
      <DebateTimeline summary={summary} />
      <div className="grid grid-cols-1 gap-8 @3xl:grid-cols-[minmax(0,6fr)_minmax(0,5fr)] @3xl:gap-0 @3xl:divide-x @3xl:divide-border">
        <div className="@3xl:pr-6">
          <LeadingVoices
            note="Ranked by words said in their own speeches on the bill. Interjections are counted separately: those they made, and those made during their speeches."
            number={2}
            speakers={summary.speakers}
          />
        </div>
        <div className="flex flex-col gap-8 @3xl:pl-6">
          <FloorShare
            note="Share of the words said in speeches on the bill, by the speaking member's party. Labor, Coalition, crossbench and Greens left to right."
            number={3}
            parties={summary.parties}
          />
          <InterjectionMatrix
            flows={summary.interjections}
            number={4}
            scope="on the bill"
            total={summary.interjection_count}
          />
        </div>
      </div>
    </div>
  );
}

/** Sitting days per chamber on one date axis, with each debate stage's span beneath. */
function DebateTimeline({ summary }: { summary: BillDebateSummary }) {
  return (
    <SittingTimeline
      note={(unit) =>
        `Each bar is ${unitNoun(unit)}; its height is the number of speeches given on the bill in it. Lines beneath show when each stage of the debate ran.`
      }
      number={1}
      sittings={summary.sittings}
      spans={summary.stages}
      title="When and where it was debated"
    />
  );
}
