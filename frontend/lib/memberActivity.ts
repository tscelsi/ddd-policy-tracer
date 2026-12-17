import { dayValue, longDate, partyLabel, percent, plural } from "./billSummary";
import type { MemberActivity, MemberActivityRecord } from "./explore";
import { unitEnd, unitLabel, unitStart, type TimelineUnit } from "./timeline";

/**
 * Presentation logic for the members page's activity figures: how to group a
 * period's sitting days into heatmap columns, how a member's speaking changed
 * against the period before, and which preset periods to offer. Kept free of
 * React so it can be tested directly.
 */

const DAY_MS = 86_400_000;
/** The most heatmap columns that stay legible beside a member's name. */
const MAX_COLUMNS = 32;

/** One column of the activity heatmap: a sitting day, or a week or month of them. */
export interface ActivityColumn {
  start: number;
  label: string;
  from_date: string;
  to_date: string;
}

export interface ActivityGrid {
  unit: TimelineUnit;
  columns: ActivityColumn[];
}

/** A preset period that ends on the latest saved sitting day. */
export interface PeriodPreset {
  label: string;
  days: number;
  date_from: string;
  date_to: string;
}

export const PERIOD_DAYS = [
  { label: "4 weeks", days: 28 },
  { label: "3 months", days: 90 },
  { label: "12 months", days: 365 },
];

/** Columns for the period's sitting days: one a day, or grouped by week or month when many. */
export function activityGrid(sittingDates: string[]): ActivityGrid {
  for (const unit of ["day", "week", "month"] as TimelineUnit[]) {
    const columns = groupDates(sittingDates, unit);
    if (columns.length <= MAX_COLUMNS || unit === "month") {
      return { unit, columns };
    }
  }
  return { unit: "month", columns: [] };
}

/** How many speeches a member gave in each heatmap column. */
export function memberCells(member: MemberActivityRecord, grid: ActivityGrid): number[] {
  const index = new Map(grid.columns.map((column, position) => [column.start, position]));
  const cells = grid.columns.map(() => 0);
  for (const day of member.days) {
    const position = index.get(unitStart(dayValue(day.date), grid.unit));
    if (position !== undefined) {
      cells[position] += day.speech_count;
    }
  }
  return cells;
}

/** The change in a member's speeches on the previous period, as a signed count. */
export function speechChange(member: MemberActivityRecord): number {
  return member.speech_count - member.previous_speech_count;
}

/** Write a signed change for a reader, such as "+12", "−3" or "no change". */
export function changeLabel(change: number): string {
  if (change === 0) {
    return "no change";
  }
  return change > 0 ? `+${change.toLocaleString("en-AU")}` : `−${Math.abs(change).toLocaleString("en-AU")}`;
}

/** The number of days a period covers, both ends included. */
export function periodDays(from: string, to: string): number {
  return Math.round((dayValue(to) - dayValue(from)) / DAY_MS) + 1;
}

/** Name a period's length for a reader, such as "90 days" or "1 day". */
export function periodPhrase(activity: MemberActivity): string {
  if (!activity.date_from || !activity.date_to) {
    return "";
  }
  return plural(periodDays(activity.date_from, activity.date_to), "day");
}

/** Preset periods ending on the period's last day, so a reader can widen or narrow it. */
export function periodPresets(dateTo: string): PeriodPreset[] {
  return PERIOD_DAYS.map(({ label, days }) => ({
    label,
    days,
    date_from: isoDate(dayValue(dateTo) - (days - 1) * DAY_MS),
    date_to: dateTo,
  }));
}

/** Write the standfirst that sums up who was most active in the period. */
export function activityStandfirst(activity: MemberActivity): string {
  if (!activity.date_from || !activity.date_to || activity.speech_count === 0) {
    return "";
  }
  const sentences = [
    `Between ${longDate(activity.date_from)} and ${longDate(activity.date_to)}, ${plural(activity.speaker_count, "member")} gave ${plural(activity.speech_count, "speech", "speeches")} over ${plural(activity.sitting_dates.length, "sitting day")}.`,
  ];
  const leader = activity.members[0];
  if (leader && activity.word_count > 0) {
    sentences.push(
      `${leader.speaker_name} (${partyLabel(leader.party)}) said the most, with ${percent(leader.word_count, activity.word_count)}% of all words.`,
    );
  }
  const bill = activity.bills[0];
  if (bill) {
    sentences.push(
      `The busiest bill was the ${bill.title ?? bill.bill_id}, with ${plural(bill.speech_count, "speech", "speeches")} from ${plural(bill.speaker_count, "member")}.`,
    );
  }
  const riser = activity.risers[0];
  if (riser && activity.previous_from) {
    sentences.push(
      `${riser.speaker_name} stepped up most, giving ${plural(riser.speech_count, "speech", "speeches")} after ${riser.previous_speech_count.toLocaleString("en-AU")} in the ${periodPhrase(activity)} before.`,
    );
  }
  return sentences.join(" ");
}

/** Group sitting dates into ordered columns of one unit. */
function groupDates(dates: string[], unit: TimelineUnit): ActivityColumn[] {
  const columns = new Map<number, ActivityColumn>();
  for (const date of dates) {
    const start = unitStart(dayValue(date), unit);
    if (!columns.has(start)) {
      columns.set(start, {
        start,
        label: unitLabel(start, unit),
        from_date: isoDate(start),
        to_date: isoDate(unitEnd(start, unit) - DAY_MS),
      });
    }
  }
  return [...columns.values()].sort((a, b) => a.start - b.start);
}

/** Write a timestamp as an ISO date. */
function isoDate(value: number): string {
  return new Date(value).toISOString().slice(0, 10);
}
