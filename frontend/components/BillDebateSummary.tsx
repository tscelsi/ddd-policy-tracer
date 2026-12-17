import { Figure, FloorShare, InterjectionMatrix, LeadingVoices } from "@/components/DebateFigures";
import {
  LANE_LABELS,
  dateScale,
  debateStandfirst,
  longDate,
  monthTicks,
  plural,
  sittingLanes,
} from "@/lib/billSummary";
import type { BillDebateSummary } from "@/lib/explore";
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
