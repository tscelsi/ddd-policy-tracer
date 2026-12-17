import { chamberLane, dayValue, longDate, monthTicks, type ChamberLane } from "./billSummary";

/**
 * Presentation logic for a timeline of sittings: how finely to group them so
 * bars stay legible over a long span, where each group falls on the date
 * axis, and which ticks label it. Kept free of React so it can be tested.
 */

export type TimelineUnit = "day" | "week" | "month";

/** A count of speeches on one sitting day, in one chamber. */
export interface TimelineSitting {
  date: string;
  house: string;
  chamber: string;
  speech_count: number;
  speaker_count?: number;
}

/** The speeches in one chamber over one day, week or month. */
export interface TimelineBar {
  key: string;
  start: number;
  end: number;
  label: string;
  from_date: string;
  to_date: string;
  speech_count: number;
  day_count: number;
  speaker_count?: number;
}

export interface TimelineLane {
  lane: ChamberLane;
  bars: TimelineBar[];
  speech_count: number;
}

const DAY_MS = 86_400_000;
const LANE_ORDER: ChamberLane[] = ["house", "federation", "senate"];

/** Group by day for spans under about nine months, by week up to three years, else by month. */
export function timelineUnit(dates: string[]): TimelineUnit {
  if (dates.length === 0) {
    return "day";
  }
  const values = dates.map(dayValue);
  const spanDays = (Math.max(...values) - Math.min(...values)) / DAY_MS;
  if (spanDays <= 270) {
    return "day";
  }
  return spanDays <= 3 * 366 ? "week" : "month";
}

/** The first instant of the day, Monday-led week or month holding a timestamp. */
export function unitStart(value: number, unit: TimelineUnit): number {
  const date = new Date(value);
  if (unit === "month") {
    return Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), 1);
  }
  const day = Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate());
  if (unit === "week") {
    return day - ((date.getUTCDay() + 6) % 7) * DAY_MS;
  }
  return day;
}

/** The first instant after the day, week or month that starts at a timestamp. */
export function unitEnd(start: number, unit: TimelineUnit): number {
  if (unit === "month") {
    const date = new Date(start);
    return Date.UTC(date.getUTCFullYear(), date.getUTCMonth() + 1, 1);
  }
  return start + (unit === "week" ? 7 : 1) * DAY_MS;
}

/** Name a day, week or month for a reader. */
export function unitLabel(start: number, unit: TimelineUnit): string {
  const iso = isoDate(start);
  if (unit === "month") {
    return new Date(start).toLocaleDateString("en-AU", {
      month: "long",
      year: "numeric",
      timeZone: "UTC",
    });
  }
  return unit === "week" ? `Week of ${longDate(iso)}` : longDate(iso);
}

/** Group sittings into bars per chamber, keeping only chambers with speeches. */
export function timelineLanes(sittings: TimelineSitting[], unit: TimelineUnit): TimelineLane[] {
  return LANE_ORDER.map((lane) => {
    const bars = new Map<number, TimelineBar>();
    for (const sitting of sittings) {
      if (chamberLane(sitting) !== lane) {
        continue;
      }
      const start = unitStart(dayValue(sitting.date), unit);
      const bar = bars.get(start);
      if (bar) {
        bar.speech_count += sitting.speech_count;
        bar.day_count += 1;
        // Members are counted per day, so a sum over several days would double count.
        bar.speaker_count = undefined;
        continue;
      }
      const end = unitEnd(start, unit);
      bars.set(start, {
        key: `${lane}-${start}`,
        start,
        end,
        label: unitLabel(start, unit),
        from_date: isoDate(start),
        to_date: isoDate(end - DAY_MS),
        speech_count: sitting.speech_count,
        day_count: 1,
        speaker_count: unit === "day" ? sitting.speaker_count : undefined,
      });
    }
    const ordered = [...bars.values()].sort((a, b) => a.start - b.start);
    return {
      lane,
      bars: ordered,
      speech_count: ordered.reduce((total, bar) => total + bar.speech_count, 0),
    };
  }).filter((group) => group.bars.length > 0);
}

/** A linear time scale over every bar, padded so a single bar still has room. */
export function timelineScale(lanes: TimelineLane[]): {
  start: number;
  end: number;
  position: (value: number) => number;
} {
  const bars = lanes.flatMap((lane) => lane.bars);
  const first = Math.min(...bars.map((bar) => bar.start));
  const last = Math.max(...bars.map((bar) => bar.end));
  const padding = Math.max((last - first) * 0.03, DAY_MS * 3);
  const start = first - padding;
  const end = last + padding;
  return {
    start,
    end,
    position: (value) => ((value - start) / (end - start)) * 100,
  };
}

/** Label the axis by year over long spans, otherwise by month. */
export function axisTicks(start: number, end: number, maxTicks = 6): { value: number; label: string }[] {
  if (end - start <= 3 * 366 * DAY_MS) {
    return monthTicks(start, end, maxTicks);
  }
  const years: number[] = [];
  for (let year = new Date(start).getUTCFullYear() + 1; Date.UTC(year, 0, 1) <= end; year += 1) {
    years.push(Date.UTC(year, 0, 1));
  }
  const step = Math.max(1, Math.ceil(years.length / maxTicks));
  return years
    .filter((_, index) => index % step === 0)
    .map((value) => ({ value, label: String(new Date(value).getUTCFullYear()) }));
}

/** Say what one bar stands for, to finish "Each bar is …". */
export function unitNoun(unit: TimelineUnit): string {
  return unit === "day" ? "a sitting day" : `a ${unit} of sittings`;
}

/** Write a timestamp as an ISO date. */
function isoDate(value: number): string {
  return new Date(value).toISOString().slice(0, 10);
}
