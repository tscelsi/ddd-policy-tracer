import Link from "next/link";
import { DivisionInDebate } from "@/components/Divisions";
import {
  Breadcrumb,
  PageHeading,
  Section,
  formatChamber,
  formatHouse,
  pluralize,
} from "@/components/ExplorerComponents";
import { longDate, partyColor } from "@/lib/billSummary";
import { runningOrder } from "@/lib/debate";
import { fetchExplore, parseDebate, type SpeechSummary } from "@/lib/explore";

export const dynamic = "force-dynamic";

/**
 * One item of business as it was taken: each speech in turn, and each
 * division in the place it was held, so a vote reads with the argument
 * that led to it and the speeches that followed.
 */
export default async function DebatePage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;
  const debate = await fetchExplore(`debates/${encodeURIComponent(id)}`, parseDebate);
  const place = [
    formatHouse(debate.house),
    debate.chamber === "federation" ? formatChamber(debate.chamber) : null,
  ].filter(Boolean);
  const steps = runningOrder(debate);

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
      {debate.bill_ids.length > 0 && (
        <p className="label-caps flex flex-wrap gap-x-4 gap-y-1 border-b border-border py-2.5">
          {debate.bill_ids.map((billId) => (
            <Link
              className="text-kicker hover:underline"
              href={`/bills/details/${encodeURIComponent(billId)}`}
              key={billId}
            >
              Bill {billId} →
            </Link>
          ))}
        </p>
      )}
      <Section aria-label="Running order" className="border-b-0">
        <ol className="m-0 list-none p-0">
          {steps.map((step) => (
            <li key={step.key}>
              {step.heading && (
                <h2 className="mt-8 mb-1 flex items-center gap-3 font-display text-xl font-semibold tracking-[-0.01em] first:mt-0">
                  {step.heading}
                  <span aria-hidden="true" className="h-px flex-1 bg-rule" />
                </h2>
              )}
              {step.item.kind === "speech" ? (
                <SpeechStep speech={step.item.speech} />
              ) : (
                <DivisionInDebate index={step.divisionNumber} record={step.item.division} />
              )}
            </li>
          ))}
        </ol>
      </Section>
    </>
  );
}

/** One speech in the running order: who gave it and how it opened. */
function SpeechStep({ speech }: { speech: SpeechSummary }) {
  return (
    <article
      className="grid scroll-mt-6 grid-cols-[3px_minmax(0,1fr)] gap-x-4 border-b border-border py-4 target:bg-card"
      id={`speech-${speech.speech_id}`}
    >
      <span
        aria-hidden="true"
        className="rounded-full"
        style={{ backgroundColor: partyColor(speech.party) }}
      />
      <div className="min-w-0">
        <p className="font-sans text-[13px]">
          <Link
            className="font-semibold hover:underline"
            href={`/members/${encodeURIComponent(speech.talker_id)}`}
          >
            {speech.speaker_name ?? "Speaker not recorded"}
          </Link>
          {speech.party && <span className="text-muted-foreground"> · {speech.party}</span>}
          {speech.electorate && (
            <span className="text-muted-foreground"> · {speech.electorate}</span>
          )}
        </p>
        <p className="mt-1.5 line-clamp-3 max-w-[72ch] text-[15.5px] leading-relaxed whitespace-pre-wrap text-foreground/85">
          {speech.opening_text}
        </p>
        <p className="mt-1.5 font-sans text-[12px] text-muted-foreground">
          {speech.interjection_count > 0 && (
            <span>{pluralize(speech.interjection_count, "interjection")} · </span>
          )}
          <Link
            className="font-semibold text-kicker hover:underline"
            href={`/speeches/${encodeURIComponent(speech.speech_id)}`}
          >
            Read the speech →
          </Link>
        </p>
      </div>
    </article>
  );
}
