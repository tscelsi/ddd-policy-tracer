import Link from "next/link";
import {
  LANE_LABELS,
  dateScale,
  debateStandfirst,
  longDate,
  monthTicks,
  orderedParties,
  partyColor,
  partyLabel,
  percent,
  plural,
  sittingLanes,
} from "@/lib/billSummary";
import type { BillDebateSummary, BillSpeaker, InterjectionFlow } from "@/lib/explore";
import { cn } from "@/lib/utils";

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
          <LeadingVoices speakers={summary.speakers} />
        </div>
        <div className="flex flex-col gap-8 @3xl:pl-6">
          <FloorShare summary={summary} />
          <InterjectionMatrix flows={summary.interjections} total={summary.interjection_count} />
        </div>
      </div>
    </div>
  );
}

/** A numbered figure with a kicker, headline and a note on how to read it. */
function Figure({
  number,
  title,
  note,
  children,
  className,
}: {
  number: number;
  title: string;
  note: string;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <figure className={cn("m-0 border-t-2 border-rule pt-3", className)}>
      <p className="kicker">Fig. {number}</p>
      <h3 className="mt-1 font-display text-xl leading-tight font-semibold tracking-[-0.01em]">
        {title}
      </h3>
      <figcaption className="mt-1 mb-4 text-sm leading-snug text-muted-foreground italic">
        {note}
      </figcaption>
      {children}
    </figure>
  );
}

/** Sitting days per chamber on one date axis, with each debate stage's span beneath. */
function DebateTimeline({ summary }: { summary: BillDebateSummary }) {
  const lanes = sittingLanes(summary.sittings);
  if (lanes.length === 0) {
    return null;
  }
  const dates = summary.sittings.map((sitting) => sitting.date);
  const scale = dateScale(dates, 100);
  const ticks = monthTicks(scale.start, scale.end, 6);
  const tallest = Math.max(...summary.sittings.map((sitting) => sitting.speech_count));
  const busiest = summary.sittings.reduce((best, sitting) =>
    sitting.speech_count > best.speech_count ? sitting : best,
  );
  const axisPosition = (value: number) =>
    ((value - scale.start) / (scale.end - scale.start)) * 100;

  return (
    <Figure
      note="Each bar is a sitting day; its height is the number of speeches given on the bill that day. Lines beneath show when each stage of the debate ran."
      number={1}
      title="When and where it was debated"
    >
      <div className="font-sans text-[12px]">
        {lanes.map(({ lane, sittings, speech_count }) => (
          <div
            className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-end gap-3 @md:grid-cols-[11rem_minmax(0,1fr)]"
            key={lane}
          >
            <div className="pb-1.5">
              <span className="block leading-tight font-semibold">{LANE_LABELS[lane]}</span>
              <span className="text-muted-foreground tabular-nums">
                {plural(speech_count, "speech", "speeches")}
              </span>
            </div>
            <div className="relative h-20 border-b border-rule">
              <TickLines positions={ticks.map((tick) => axisPosition(tick.value))} />
              {sittings.map((sitting) => {
                const height = Math.max(6, (sitting.speech_count / tallest) * 100);
                const isBusiest = sitting === busiest;
                return (
                  <div
                    aria-label={`${longDate(sitting.date)}: ${plural(sitting.speech_count, "speech", "speeches")}`}
                    className="group absolute bottom-0 flex w-3 -translate-x-1/2 justify-center"
                    key={`${sitting.date}-${sitting.house}-${sitting.chamber}`}
                    role="img"
                    style={{ left: `${scale.position(sitting.date)}%`, height: "100%" }}
                    title={`${longDate(sitting.date)} · ${LANE_LABELS[lane]}\n${plural(sitting.speech_count, "speech", "speeches")} by ${plural(sitting.speaker_count, "member")}`}
                  >
                    <span
                      className="absolute bottom-0 w-[5px] rounded-t-[2px] bg-foreground transition-colors group-hover:bg-kicker"
                      style={{ height: `${height}%` }}
                    />
                    {isBusiest && (
                      <span
                        className="absolute font-semibold whitespace-nowrap tabular-nums"
                        style={{ bottom: `calc(${height}% + 2px)` }}
                      >
                        {sitting.speech_count}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        ))}

        {summary.stages.length > 0 && (
          <div className="mt-3 flex flex-col gap-1.5 border-t border-dashed border-border pt-3">
            {summary.stages.map((stage) => {
              const from = scale.position(stage.first_date);
              const to = scale.position(stage.latest_date);
              const span =
                stage.first_date === stage.latest_date
                  ? longDate(stage.first_date)
                  : `${longDate(stage.first_date)} to ${longDate(stage.latest_date)}`;
              return (
                <div
                  className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-center gap-3 @md:grid-cols-[11rem_minmax(0,1fr)]"
                  key={stage.title}
                  title={`${stage.title}: ${span}, ${plural(stage.speech_count, "speech", "speeches")}`}
                >
                  <span className="truncate italic">{stage.title}</span>
                  <div className="relative h-4">
                    <span
                      className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-muted-foreground"
                      style={{ left: `${from}%`, width: `${Math.max(to - from, 0)}%` }}
                    />
                    <StageDot position={from} />
                    <StageDot position={to} />
                    <span
                      className="absolute top-1/2 -translate-y-1/2 pl-2 whitespace-nowrap text-muted-foreground tabular-nums"
                      style={
                        to > 70
                          ? { right: `${100 - from}%`, paddingRight: "0.5rem", paddingLeft: 0 }
                          : { left: `${to}%` }
                      }
                    >
                      {stage.speech_count}
                    </span>
                  </div>
                </div>
              );
            })}
          </div>
        )}

        <div className="grid grid-cols-[7.5rem_minmax(0,1fr)] gap-3 @md:grid-cols-[11rem_minmax(0,1fr)]">
          <span />
          <div className="relative h-6">
            {ticks.map((tick, index) => (
              <span
                className={cn(
                  "label-caps absolute top-1.5 -translate-x-1/2 whitespace-nowrap",
                  // Narrow columns show every other month so labels never collide.
                  index % 2 === 1 && "hidden @md:block",
                )}
                key={tick.value}
                style={{ left: `${axisPosition(tick.value)}%` }}
              >
                {tick.label}
              </span>
            ))}
          </div>
        </div>
      </div>
    </Figure>
  );
}

/** Faint vertical gridlines at each month tick. */
function TickLines({ positions }: { positions: number[] }) {
  return (
    <>
      {positions.map((position) => (
        <span
          aria-hidden="true"
          className="absolute top-0 bottom-0 w-px bg-[var(--chart-grid)]"
          key={position}
          style={{ left: `${position}%` }}
        />
      ))}
    </>
  );
}

/** An end marker of a debate stage's span. */
function StageDot({ position }: { position: number }) {
  return (
    <span
      aria-hidden="true"
      className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-background bg-foreground"
      style={{ left: `${position}%` }}
    />
  );
}

/** How the words spoken on the bill were shared between parties. */
function FloorShare({ summary }: { summary: BillDebateSummary }) {
  const parties = orderedParties(summary.parties).filter((party) => party.word_count > 0);
  const totalWords = parties.reduce((total, party) => total + party.word_count, 0);
  if (totalWords === 0) {
    return null;
  }
  return (
    <Figure
      note="Share of the words said in speeches on the bill, by the speaking member's party. Labor, Coalition, crossbench and Greens left to right."
      number={3}
      title="Share of the floor"
    >
      <div
        aria-hidden="true"
        className="flex h-7 w-full gap-[2px] overflow-hidden rounded-[3px]"
      >
        {parties.map((party) => (
          <span
            className="h-full first:rounded-l-[3px] last:rounded-r-[3px]"
            key={party.party ?? "unknown"}
            style={{
              backgroundColor: partyColor(party.party),
              flexGrow: party.word_count,
              flexBasis: 0,
              minWidth: "2px",
            }}
            title={`${partyLabel(party.party)}: ${percent(party.word_count, totalWords)}% of words`}
          />
        ))}
      </div>
      <table className="mt-3 w-full font-sans text-[12.5px] tabular-nums">
        <thead>
          <tr className="label-caps text-left [&>th]:pb-1 [&>th]:font-semibold">
            <th>Party</th>
            <th className="text-right">Words</th>
            <th className="text-right">Speeches</th>
            <th className="text-right">Members</th>
          </tr>
        </thead>
        <tbody>
          {parties.map((party) => (
            <tr
              className="border-t border-border [&>td]:py-1.5"
              key={party.party ?? "unknown"}
            >
              <td>
                <span className="flex items-center gap-2">
                  <PartySwatch party={party.party} />
                  <span className="font-semibold">{partyLabel(party.party)}</span>
                </span>
              </td>
              <td className="text-right">
                <span className="font-semibold">{percent(party.word_count, totalWords)}%</span>
                <span className="ml-1.5 text-muted-foreground">
                  {party.word_count.toLocaleString("en-AU")}
                </span>
              </td>
              <td className="text-right">{party.speech_count.toLocaleString("en-AU")}</td>
              <td className="text-right">{party.speaker_count.toLocaleString("en-AU")}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </Figure>
  );
}

/** A small square in a party's colour, beside its name. */
function PartySwatch({ party }: { party: string | null }) {
  return (
    <span
      aria-hidden="true"
      className="inline-block size-2.5 shrink-0 rounded-[2px]"
      style={{ backgroundColor: partyColor(party) }}
    />
  );
}

/** The members who said the most in the bill's debates. */
function LeadingVoices({ speakers }: { speakers: BillSpeaker[] }) {
  const leaders = speakers.filter((speaker) => speaker.word_count > 0).slice(0, 8);
  if (leaders.length === 0) {
    return null;
  }
  const most = leaders[0].word_count;
  return (
    <Figure
      note="Ranked by words said in their own speeches on the bill. Interjections are counted separately: those they made, and those made during their speeches."
      number={2}
      title="Leading voices"
    >
      <ol className="flex flex-col">
        {leaders.map((speaker, index) => (
          <li
            className="grid grid-cols-[1.75rem_minmax(0,1fr)] gap-x-2 border-t border-border py-2.5 first:border-t-0 first:pt-0"
            key={speaker.talker_id}
          >
            <span className="font-display text-2xl leading-none font-semibold text-muted-foreground tabular-nums">
              {index + 1}
            </span>
            <div className="min-w-0">
              <div className="flex items-baseline justify-between gap-3">
                <Link
                  className="truncate font-display text-[1.05rem] leading-tight font-semibold hover:text-kicker hover:underline"
                  href={`/members/${encodeURIComponent(speaker.talker_id)}`}
                >
                  {speaker.speaker_name}
                </Link>
                <span className="shrink-0 font-sans text-[12.5px] font-semibold tabular-nums">
                  {speaker.word_count.toLocaleString("en-AU")}
                  <span className="ml-1 font-normal text-muted-foreground">words</span>
                </span>
              </div>
              <div
                aria-hidden="true"
                className="mt-1.5 h-2 w-full"
                title={`${speaker.speaker_name}: ${speaker.word_count.toLocaleString("en-AU")} words`}
              >
                <span
                  className="block h-full rounded-r-[3px]"
                  style={{
                    backgroundColor: partyColor(speaker.party),
                    width: `${Math.max(1.5, (speaker.word_count / most) * 100)}%`,
                  }}
                />
              </div>
              <p className="mt-1.5 flex flex-wrap items-center gap-x-2 font-sans text-[11.5px] text-muted-foreground">
                <span className="flex items-center gap-1.5 font-semibold text-foreground">
                  <PartySwatch party={speaker.party} />
                  {partyLabel(speaker.party)}
                </span>
                <span>{plural(speaker.speech_count, "speech", "speeches")}</span>
                <span>interrupted {plural(speaker.interjections_received, "time")}</span>
                <span>interjected {plural(speaker.interjections_made, "time")}</span>
              </p>
            </div>
          </li>
        ))}
      </ol>
    </Figure>
  );
}

/** A grid of interjections: rows are the interjecting party, columns the speaker's party. */
function InterjectionMatrix({ flows, total }: { flows: InterjectionFlow[]; total: number }) {
  if (flows.length === 0) {
    return null;
  }
  const involvement = new Map<string, number>();
  for (const flow of flows) {
    involvement.set(flow.from_party, (involvement.get(flow.from_party) ?? 0) + flow.count);
    involvement.set(flow.to_party, (involvement.get(flow.to_party) ?? 0) + flow.count);
  }
  const parties = orderedParties(
    [...involvement.entries()].map(([party, count]) => ({
      party,
      speech_count: 0,
      speaker_count: 0,
      word_count: count,
    })),
  )
    .slice(0, 6)
    .map((entry) => entry.party as string);
  const counts = new Map(flows.map((flow) => [`${flow.from_party}→${flow.to_party}`, flow.count]));
  const most = Math.max(...flows.map((flow) => flow.count));
  const across = flows
    .filter((flow) => flow.from_party !== flow.to_party)
    .reduce((sum, flow) => sum + flow.count, 0);
  const fromMembers = flows.reduce((sum, flow) => sum + flow.count, 0);

  return (
    <Figure
      note={`${plural(total, "interjection")} were made during speeches on the bill; ${percent(across, fromMembers)}% of those by members came from another party. Interjections by the chair are left out.`}
      number={4}
      title="Who interrupted whom"
    >
      <div className="overflow-x-auto">
        <table className="font-sans text-[12px] tabular-nums">
          <thead>
            <tr>
              <th className="label-caps pr-2 pb-1 text-left align-bottom font-semibold">
                <span className="block">Interjector ↓</span>
                <span className="block">Speaker →</span>
              </th>
              {parties.map((party) => (
                <th className="min-w-12 px-0.5 pb-1 align-bottom font-semibold" key={party}>
                  <span className="flex flex-col items-center gap-1">
                    <PartySwatch party={party} />
                    {party}
                  </span>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {parties.map((from) => (
              <tr key={from}>
                <th className="pr-2 text-left font-semibold">
                  <span className="flex items-center gap-1.5">
                    <PartySwatch party={from} />
                    {from}
                  </span>
                </th>
                {parties.map((to) => {
                  const count = counts.get(`${from}→${to}`) ?? 0;
                  const strength = count === 0 ? 0 : 14 + Math.round((count / most) * 66);
                  return (
                    <td className="p-[1px]" key={to}>
                      <span
                        className={cn(
                          "flex h-9 items-center justify-center rounded-[2px]",
                          count === 0 && "text-muted-foreground/60",
                          strength > 48 ? "text-background" : "text-foreground",
                        )}
                        style={{
                          backgroundColor:
                            count === 0
                              ? "var(--muted)"
                              : `color-mix(in oklab, var(--chart-heat) ${strength}%, var(--card))`,
                        }}
                        title={`${from} members interjected ${plural(count, "time")} during ${to} speeches`}
                      >
                        {count === 0 ? "·" : count}
                      </span>
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Figure>
  );
}
