import Link from "next/link";
import { Figure } from "@/components/DebateFigures";
import { LANE_LABELS, dayValue, longDate, plural } from "@/lib/billSummary";
import {
  axisTicks,
  timelineLanes,
  timelineScale,
  timelineUnit,
  type TimelineBar,
  type TimelineSitting,
  type TimelineUnit,
} from "@/lib/timeline";
import { cn } from "@/lib/utils";

const DAY_MS = 86_400_000;

/** A named run of dates drawn as a line beneath the bars, such as a debate stage. */
export interface TimelineSpan {
  title: string;
  speech_count: number;
  first_date: string;
  latest_date: string;
}

/**
 * Speeches per chamber on one date axis, with named spans beneath. Bars are a
 * sitting day each over short spans and a week or month each over long ones,
 * so a member's whole career reads as clearly as a fortnight's debate.
 */
export function SittingTimeline({
  number,
  title,
  note,
  sittings,
  spans = [],
  barHref,
}: {
  number: number;
  title: string;
  note: (unit: TimelineUnit) => string;
  sittings: TimelineSitting[];
  spans?: TimelineSpan[];
  barHref?: (bar: TimelineBar) => string;
}) {
  const unit = timelineUnit(sittings.map((sitting) => sitting.date));
  const lanes = timelineLanes(sittings, unit);
  if (lanes.length === 0) {
    return null;
  }
  const scale = timelineScale(lanes);
  // Labels centred near either edge would spill out of the figure, so drop them.
  const ticks = axisTicks(scale.start, scale.end, 6).filter((tick) => {
    const position = scale.position(tick.value);
    return position >= 3 && position <= 97;
  });
  const bars = lanes.flatMap((lane) => lane.bars);
  const tallest = Math.max(...bars.map((bar) => bar.speech_count));
  const busiest = bars.reduce((best, bar) => (bar.speech_count > best.speech_count ? bar : best));
  const dayCentre = (date: string) => scale.position(dayValue(date) + DAY_MS / 2);

  return (
    <Figure note={note(unit)} number={number} title={title}>
      <div className="font-sans text-[12px]">
        {lanes.map(({ lane, bars: laneBars, speech_count }) => (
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
              <TickLines positions={ticks.map((tick) => scale.position(tick.value))} />
              {laneBars.map((bar) => {
                const height = Math.max(6, (bar.speech_count / tallest) * 100);
                const slot = scale.position(bar.end) - scale.position(bar.start);
                const counts = plural(bar.speech_count, "speech", "speeches");
                const detail =
                  bar.speaker_count !== undefined
                    ? ` by ${plural(bar.speaker_count, "member")}`
                    : unit === "day"
                      ? ""
                      : ` on ${plural(bar.day_count, "sitting day")}`;
                const props = {
                  "aria-label": `${bar.label}, ${LANE_LABELS[lane]}: ${counts}`,
                  className:
                    "group absolute bottom-0 flex h-full -translate-x-1/2 justify-center",
                  style: {
                    left: `${scale.position((bar.start + bar.end) / 2)}%`,
                    width: `${slot}%`,
                  },
                  title: `${bar.label} · ${LANE_LABELS[lane]}\n${counts}${detail}`,
                };
                const marks = (
                  <>
                    <span
                      className="absolute bottom-0 w-[calc(100%-1px)] max-w-[5px] min-w-[2px] rounded-t-[2px] bg-foreground transition-colors group-hover:bg-kicker"
                      style={{ height: `${height}%` }}
                    />
                    {bar === busiest && (
                      <span
                        className="absolute font-semibold whitespace-nowrap tabular-nums"
                        style={{ bottom: `calc(${height}% + 2px)` }}
                      >
                        {bar.speech_count}
                      </span>
                    )}
                  </>
                );
                return barHref ? (
                  <Link href={barHref(bar)} key={bar.key} {...props}>
                    {marks}
                  </Link>
                ) : (
                  <div key={bar.key} role="img" {...props}>
                    {marks}
                  </div>
                );
              })}
            </div>
          </div>
        ))}

        {spans.length > 0 && (
          <div className="mt-3 flex flex-col gap-1.5 border-t border-dashed border-border pt-3">
            {spans.map((span) => {
              const from = dayCentre(span.first_date);
              const to = dayCentre(span.latest_date);
              const dates =
                span.first_date === span.latest_date
                  ? longDate(span.first_date)
                  : `${longDate(span.first_date)} to ${longDate(span.latest_date)}`;
              return (
                <div
                  className="grid grid-cols-[7.5rem_minmax(0,1fr)] items-center gap-3 @md:grid-cols-[11rem_minmax(0,1fr)]"
                  key={span.title}
                  title={`${span.title}: ${dates}, ${plural(span.speech_count, "speech", "speeches")}`}
                >
                  <span className="truncate italic">{span.title}</span>
                  <div className="relative h-4">
                    <span
                      className="absolute top-1/2 h-[2px] -translate-y-1/2 bg-muted-foreground"
                      style={{ left: `${from}%`, width: `${Math.max(to - from, 0)}%` }}
                    />
                    <SpanDot position={from} />
                    <SpanDot position={to} />
                    <span
                      className="absolute top-1/2 -translate-y-1/2 pl-2 whitespace-nowrap text-muted-foreground tabular-nums"
                      style={
                        to > 70
                          ? { right: `${100 - from}%`, paddingRight: "0.5rem", paddingLeft: 0 }
                          : { left: `${to}%` }
                      }
                    >
                      {span.speech_count}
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
                  // Narrow columns show every other label so they never collide.
                  index % 2 === 1 && "hidden @md:block",
                )}
                key={tick.value}
                style={{ left: `${scale.position(tick.value)}%` }}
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

/** Faint vertical gridlines at each axis tick. */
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

/** An end marker of a span. */
function SpanDot({ position }: { position: number }) {
  return (
    <span
      aria-hidden="true"
      className="absolute top-1/2 size-2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-background bg-foreground"
      style={{ left: `${position}%` }}
    />
  );
}
