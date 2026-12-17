import Link from "next/link";
import {
  Figure,
  FloorShare,
  InterjectionMatrix,
  LeadingVoices,
  PartySwatch,
} from "@/components/DebateFigures";
import {
  LANE_LABELS,
  chamberLane,
  orderedParties,
  partyColor,
  partyLabel,
  plural,
} from "@/lib/billSummary";
import { debateHref, type SittingDaySummary, type SittingDebate, type SittingSpeech } from "@/lib/explore";
import {
  categoryLabel,
  chamberBusiness,
  debateHeadline,
  isMultiTopic,
  sittingStandfirst,
  type ChamberBusiness,
} from "@/lib/sittingDay";

/** How many items of business each chamber shows before the rest fold away. */
const VISIBLE_DEBATES = 10;

/**
 * One sitting day at a glance, set as a run of newspaper figures: the order
 * of business in each chamber, who spoke most, how the floor was shared, who
 * interrupted whom, and the speeches interrupted most often.
 */
export function SittingDaySummaryView({ summary }: { summary: SittingDaySummary }) {
  const standfirst = sittingStandfirst(summary);
  return (
    <div className="flex flex-col gap-8">
      {standfirst && (
        <p className="drop-cap max-w-3xl font-serif text-[1.15rem] leading-relaxed text-pretty">
          {standfirst}
        </p>
      )}
      <OrderOfBusiness summary={summary} />
      <div className="grid grid-cols-1 gap-8 @3xl:grid-cols-[minmax(0,6fr)_minmax(0,5fr)] @3xl:gap-0 @3xl:divide-x @3xl:divide-border">
        <div className="flex flex-col gap-8 @3xl:pr-6">
          <LeadingVoices
            note="Ranked by words said in their own speeches that day. Interjections are counted separately: those they made, and those made during their speeches."
            number={2}
            speakers={summary.speakers}
          />
          <LiveliestSpeeches speeches={summary.liveliest_speeches} />
        </div>
        <div className="flex flex-col gap-8 @3xl:pl-6">
          <FloorShare
            note="Share of the words said in the day's speeches, by the speaking member's party. Labor, Coalition, crossbench and Greens left to right."
            number={4}
            parties={summary.parties}
          />
          <InterjectionMatrix
            flows={summary.interjections}
            number={5}
            scope="that day"
            total={summary.interjection_count}
          />
        </div>
      </div>
    </div>
  );
}

/** Each chamber's items of business in the order they were taken, sized by words spoken. */
function OrderOfBusiness({ summary }: { summary: SittingDaySummary }) {
  const chambers = chamberBusiness(summary);
  if (chambers.length === 0) {
    return null;
  }
  const most = Math.max(1, ...summary.debates.map((debate) => debate.word_count));
  return (
    <Figure
      note="Items of business in the order each chamber took them. Bar length is the words said in the item's speeches, coloured by the speaking member's party; bars share one scale across chambers."
      number={1}
      title="Order of business"
    >
      <div
        className="grid grid-cols-1 gap-8 @3xl:grid-cols-[repeat(var(--lanes),minmax(0,1fr))] @3xl:gap-0 @3xl:divide-x @3xl:divide-border"
        style={{ "--lanes": chambers.length } as React.CSSProperties}
      >
        {chambers.map((business) => (
          <ChamberColumn business={business} key={business.lane} most={most} />
        ))}
      </div>
    </Figure>
  );
}

/** One chamber's sitting: its totals, then its items of business in running order. */
function ChamberColumn({ business, most }: { business: ChamberBusiness; most: number }) {
  const { lane, chamber, debates } = business;
  const shown = debates.slice(0, VISIBLE_DEBATES);
  const folded = debates.slice(VISIBLE_DEBATES);
  return (
    <section className="min-w-0 @3xl:px-5 @3xl:first:pl-0 @3xl:last:pr-0">
      <h4 className="font-display text-lg leading-tight font-semibold">{LANE_LABELS[lane]}</h4>
      <p className="mt-0.5 mb-3 font-sans text-[12px] text-muted-foreground tabular-nums">
        {plural(chamber.debate_count, "item")} · {plural(chamber.speech_count, "speech", "speeches")} ·{" "}
        {chamber.word_count.toLocaleString("en-AU")} words
      </p>
      <ol className="flex flex-col">
        {shown.map((debate, index) => (
          <DebateRow debate={debate} index={index} key={index} most={most} />
        ))}
      </ol>
      {folded.length > 0 && (
        <details className="group mt-1">
          <summary className="label-caps cursor-pointer py-2 text-kicker hover:underline">
            <span className="group-open:hidden">
              Show {plural(folded.length, "more item", "more items")}
            </span>
            <span className="hidden group-open:inline">Show fewer</span>
          </summary>
          <ol className="flex flex-col">
            {folded.map((debate, index) => (
              <DebateRow
                debate={debate}
                index={VISIBLE_DEBATES + index}
                key={VISIBLE_DEBATES + index}
                most={most}
              />
            ))}
          </ol>
        </details>
      )}
    </section>
  );
}

/** One item of business: its place in the running order, its headline, and who spoke in it. */
function DebateRow({
  debate,
  index,
  most,
}: {
  debate: SittingDebate;
  index: number;
  most: number;
}) {
  const parties = orderedParties(
    debate.parties.map((party) => ({ ...party, speech_count: 0, speaker_count: 0 })),
  ).filter((party) => party.word_count > 0);
  const headline = debateHeadline(debate);
  const billId = debate.bill_ids.length === 1 ? debate.bill_ids[0] : null;
  const width = Math.max(1.5, (debate.word_count / most) * 100);
  return (
    <li className="grid grid-cols-[1.6rem_minmax(0,1fr)] gap-x-2 border-t border-border py-2 first:border-t-0 first:pt-0">
      <span className="pt-0.5 font-display text-lg leading-none font-semibold text-muted-foreground tabular-nums">
        {index + 1}
      </span>
      <div className="min-w-0">
        {!isMultiTopic(debate) && (
          <span className="label-caps block truncate">{categoryLabel(debate.debate_category)}</span>
        )}
        <Link
          className="block font-display text-[1rem] leading-snug font-semibold text-pretty hover:text-kicker hover:underline"
          href={debateHref(debate.debate_id, { billIds: debate.bill_ids })}
        >
          {headline}
        </Link>
        <div
          aria-label={`${plural(debate.word_count, "word")}, ${partyWordsPhrase(parties)}`}
          className="mt-1.5 flex h-2 gap-px overflow-hidden rounded-r-[3px]"
          role="img"
          style={{ width: `${width}%` }}
        >
          {parties.map((party) => (
            <span
              className="h-full"
              key={party.party ?? "unknown"}
              style={{
                backgroundColor: partyColor(party.party),
                flexGrow: party.word_count,
                flexBasis: 0,
                minWidth: "1px",
              }}
              title={`${partyLabel(party.party)}: ${party.word_count.toLocaleString("en-AU")} words`}
            />
          ))}
        </div>
        <p className="mt-1 flex flex-wrap gap-x-2 font-sans text-[11.5px] text-muted-foreground tabular-nums">
          {isMultiTopic(debate) && <span>{plural(debate.topics.length, "topic")}</span>}
          <span>{plural(debate.speech_count, "speech", "speeches")}</span>
          <span>{debate.word_count.toLocaleString("en-AU")} words</span>
          {debate.interjection_count > 0 && (
            <span>{plural(debate.interjection_count, "interjection")}</span>
          )}
          {debate.division_count > 0 && (
            <Link
              className="font-semibold text-kicker hover:underline"
              href={debateHref(debate.debate_id, { billIds: debate.bill_ids })}
            >
              {plural(debate.division_count, "division")}
            </Link>
          )}
          {billId && (
            <Link className="hover:text-kicker hover:underline" href={`/bills/details/${encodeURIComponent(billId)}`}>
              Bill {billId}
            </Link>
          )}
        </p>
        {isMultiTopic(debate) && (
          <p
            className="mt-0.5 line-clamp-2 text-[13px] leading-snug text-muted-foreground italic"
            title={debate.topics.join("; ")}
          >
            {debate.topics.join("; ")}
          </p>
        )}
      </div>
    </li>
  );
}

/** Read out each party's words in a debate bar for screen readers. */
function partyWordsPhrase(parties: { party: string | null; word_count: number }[]): string {
  return parties
    .map((party) => `${partyLabel(party.party)} ${party.word_count.toLocaleString("en-AU")}`)
    .join(", ");
}

/** The speeches interrupted most often that day. */
function LiveliestSpeeches({ speeches }: { speeches: SittingSpeech[] }) {
  if (speeches.length === 0) {
    return null;
  }
  const most = speeches[0].interjection_count;
  return (
    <Figure
      note="The speeches with the most interjections, the chair's calls to order included."
      number={3}
      title="Liveliest speeches"
    >
      <ol className="flex flex-col">
        {speeches.map((speech, index) => (
          <li
            className="grid grid-cols-[1.75rem_minmax(0,1fr)] gap-x-2 border-t border-border py-2.5 first:border-t-0 first:pt-0"
            key={speech.speech_id}
          >
            <span className="font-display text-2xl leading-none font-semibold text-muted-foreground tabular-nums">
              {index + 1}
            </span>
            <div className="min-w-0">
              <div className="flex items-baseline justify-between gap-3">
                <Link
                  className="truncate font-display text-[1.05rem] leading-tight font-semibold hover:text-kicker hover:underline"
                  href={`/speeches/${encodeURIComponent(speech.speech_id)}`}
                >
                  {speech.speaker_name}
                </Link>
                <span className="shrink-0 font-sans text-[12.5px] font-semibold tabular-nums">
                  {speech.interjection_count.toLocaleString("en-AU")}
                  <span className="ml-1 font-normal text-muted-foreground">
                    {speech.interjection_count === 1 ? "interjection" : "interjections"}
                  </span>
                </span>
              </div>
              <p className="mt-0.5 truncate text-sm text-muted-foreground italic" title={speech.title}>
                {speech.title}
              </p>
              <div aria-hidden="true" className="mt-1.5 h-2 w-full">
                <span
                  className="block h-full rounded-r-[3px] bg-[var(--chart-heat)]"
                  style={{ width: `${Math.max(1.5, (speech.interjection_count / most) * 100)}%` }}
                />
              </div>
              <p className="mt-1.5 flex flex-wrap items-center gap-x-2 font-sans text-[11.5px] text-muted-foreground">
                <span className="flex items-center gap-1.5 font-semibold text-foreground">
                  <PartySwatch party={speech.party} />
                  {partyLabel(speech.party)}
                </span>
                <span>{LANE_LABELS[chamberLane(speech)]}</span>
                <span>{speech.word_count.toLocaleString("en-AU")} words</span>
              </p>
            </div>
          </li>
        ))}
      </ol>
    </Figure>
  );
}
