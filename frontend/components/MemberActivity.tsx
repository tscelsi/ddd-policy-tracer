import Link from "next/link";
import { Figure, FloorShare, PartySwatch } from "@/components/DebateFigures";
import { longDate, partyColor, partyLabel, plural } from "@/lib/billSummary";
import { queryString, type ActiveBill, type MemberActivity, type MemberActivityRecord } from "@/lib/explore";
import {
  activityGrid,
  activityStandfirst,
  changeLabel,
  memberCells,
  periodPhrase,
  periodPresets,
  speechChange,
  type ActivityGrid,
} from "@/lib/memberActivity";
import { cn } from "@/lib/utils";

/**
 * Who has been most active lately, set as a run of newspaper figures: the
 * busiest members with a heatmap of the sitting days they spoke on, the bills
 * that drew the most speeches and who carried them, who stepped up on the
 * period before, and who interjected or was interrupted most. Every colour
 * comes from theme tokens so the figures follow the light and dark themes.
 */
export function MemberActivityView({
  activity,
  filters,
}: {
  activity: MemberActivity;
  filters: Record<string, string | undefined>;
}) {
  if (!activity.date_from || !activity.date_to || activity.members.length === 0) {
    return null;
  }
  const standfirst = activityStandfirst(activity);
  const period = periodPhrase(activity);
  return (
    <section
      aria-labelledby="activity-heading"
      className="flex flex-col gap-8 border-b border-rule py-6"
    >
      <div className="flex flex-wrap items-end justify-between gap-x-6 gap-y-3">
        <div>
          <p className="kicker">Activity</p>
          <h2
            className="mt-1 font-display text-[clamp(1.6rem,3.4vw,2.2rem)] leading-tight font-semibold tracking-[-0.015em]"
            id="activity-heading"
          >
            Who has the floor
          </h2>
        </div>
        <PeriodSwitch activity={activity} filters={filters} />
      </div>
      {standfirst && (
        <p className="drop-cap max-w-3xl font-serif text-[1.15rem] leading-relaxed text-pretty">
          {standfirst}
        </p>
      )}
      <ActivityHeatmap activity={activity} />
      <div className="grid grid-cols-1 gap-8 @3xl:grid-cols-[minmax(0,6fr)_minmax(0,5fr)] @3xl:gap-0 @3xl:divide-x @3xl:divide-border">
        <div className="flex flex-col gap-8 @3xl:pr-6">
          <BillsInPlay bills={activity.bills} />
          <FloorShare
            note={`Share of the words said in members' own speeches over the ${period}, by party. Labor, Coalition, crossbench and Greens left to right.`}
            number={5}
            parties={activity.parties}
          />
        </div>
        <div className="flex flex-col gap-8 @3xl:pl-6">
          <SteppingUp activity={activity} />
          <Interruptions activity={activity} />
        </div>
      </div>
    </section>
  );
}

/** Links that set the period to a preset length ending on the latest sitting day. */
function PeriodSwitch({
  activity,
  filters,
}: {
  activity: MemberActivity;
  filters: Record<string, string | undefined>;
}) {
  const presets = periodPresets(activity.date_to as string);
  const custom = !presets.some(
    (preset) => preset.date_from === activity.date_from && preset.date_to === activity.date_to,
  );
  return (
    <nav aria-label="Activity period" className="flex flex-wrap items-center gap-2">
      <span className="label-caps">Last</span>
      {presets.map((preset) => {
        const active = preset.date_from === activity.date_from && preset.date_to === activity.date_to;
        return (
          <Link
            aria-current={active ? "true" : undefined}
            className={cn(
              "border px-2.5 py-1 font-sans text-[12px] font-semibold tracking-[0.04em] transition-colors",
              active
                ? "border-foreground bg-foreground text-background"
                : "border-border text-foreground hover:border-foreground",
            )}
            href={`/members${queryString({
              ...filters,
              date_from: preset.date_from,
              date_to: preset.date_to,
            })}`}
            key={preset.label}
          >
            {preset.label}
          </Link>
        );
      })}
      {custom && (
        <span className="font-sans text-[12px] text-muted-foreground">
          Showing {longDate(activity.date_from as string)} to {longDate(activity.date_to as string)}
        </span>
      )}
    </nav>
  );
}

/** The busiest members, each with a row of cells showing the sitting days they spoke on. */
function ActivityHeatmap({ activity }: { activity: MemberActivity }) {
  const grid = activityGrid(activity.sitting_dates);
  const members = activity.members;
  const mostWords = Math.max(1, ...members.map((member) => member.word_count));
  const rows = members.map((member) => memberCells(member, grid));
  const mostInCell = Math.max(1, ...rows.flat());
  const unitWord = grid.unit === "day" ? "sitting day" : grid.unit;
  return (
    <Figure
      note={`Ranked by words said in their own speeches. Each square is a ${unitWord} in the period; the darker it is, the more speeches they gave. The change compares their speeches with the ${periodPhrase(activity)} before.`}
      number={1}
      title="Most active members"
    >
      <div className="hidden @3xl:grid @3xl:grid-cols-[1.75rem_minmax(13rem,17rem)_minmax(0,1fr)_5.5rem] @3xl:gap-x-4">
        <span />
        <span />
        <HeatmapAxis grid={grid} />
        <span className="label-caps self-end pb-1 text-right">Change</span>
      </div>
      <ol className="flex flex-col">
        {members.map((member, index) => (
          <li
            className="grid grid-cols-[1.75rem_minmax(0,1fr)_auto] gap-x-2 border-t border-border py-2.5 first:border-t-0 @3xl:grid-cols-[1.75rem_minmax(13rem,17rem)_minmax(0,1fr)_5.5rem] @3xl:items-center @3xl:gap-x-4"
            key={member.talker_id}
          >
            <span className="font-display text-2xl leading-none font-semibold text-muted-foreground tabular-nums @3xl:self-start">
              {index + 1}
            </span>
            <MemberLabel member={member} mostWords={mostWords} />
            <ChangeBadge member={member} />
            <HeatmapRow
              cells={rows[index]}
              grid={grid}
              member={member}
              most={mostInCell}
            />
          </li>
        ))}
      </ol>
    </Figure>
  );
}

/** Month or year labels above the heatmap, at the first column of each. */
function HeatmapAxis({ grid }: { grid: ActivityGrid }) {
  let previous = "";
  return (
    <div
      aria-hidden="true"
      className="grid gap-[3px] pb-1"
      style={{ gridTemplateColumns: `repeat(${grid.columns.length}, minmax(0, 1fr))` }}
    >
      {grid.columns.map((column) => {
        const date = new Date(column.start);
        const label =
          grid.unit === "month"
            ? date.getUTCMonth() === 0 || previous === ""
              ? String(date.getUTCFullYear())
              : ""
            : date.toLocaleDateString("en-AU", { month: "short", timeZone: "UTC" });
        const shown = label !== previous ? label : "";
        if (label) {
          previous = label;
        }
        return (
          <span
            className="label-caps overflow-visible whitespace-nowrap"
            key={column.start}
          >
            {shown}
          </span>
        );
      })}
    </div>
  );
}

/** A member's name, party and seat over a bar of the words they said. */
function MemberLabel({ member, mostWords }: { member: MemberActivityRecord; mostWords: number }) {
  return (
    <div className="min-w-0">
      <div className="flex items-baseline justify-between gap-3">
        <Link
          className="truncate font-display text-[1.05rem] leading-tight font-semibold hover:text-kicker hover:underline"
          href={`/members/${encodeURIComponent(member.talker_id)}`}
        >
          {member.speaker_name}
        </Link>
        <span className="shrink-0 font-sans text-[12.5px] font-semibold tabular-nums">
          {member.word_count.toLocaleString("en-AU")}
          <span className="ml-1 font-normal text-muted-foreground">words</span>
        </span>
      </div>
      <div aria-hidden="true" className="mt-1.5 h-2 w-full">
        <span
          className="block h-full rounded-r-[3px]"
          style={{
            backgroundColor: partyColor(member.party),
            width: `${Math.max(1.5, (member.word_count / mostWords) * 100)}%`,
          }}
        />
      </div>
      <p className="mt-1.5 flex flex-wrap items-center gap-x-2 font-sans text-[11.5px] text-muted-foreground">
        <span className="flex items-center gap-1.5 font-semibold text-foreground">
          <PartySwatch party={member.party} />
          {partyLabel(member.party)}
        </span>
        {member.electorate && <span>{member.electorate}</span>}
        <span>{plural(member.speech_count, "speech", "speeches")}</span>
        <span>{plural(member.sitting_day_count, "day")}</span>
      </p>
    </div>
  );
}

/** A member's speeches per column, shaded in their party's colour. */
function HeatmapRow({
  member,
  cells,
  grid,
  most,
}: {
  member: MemberActivityRecord;
  cells: number[];
  grid: ActivityGrid;
  most: number;
}) {
  return (
    <div
      aria-label={`${member.speaker_name} spoke in ${cells.filter((count) => count > 0).length} of ${grid.columns.length} ${grid.unit === "day" ? "sitting days" : `${grid.unit}s`}`}
      className="col-span-3 mt-2 grid gap-[3px] @3xl:col-span-1 @3xl:col-start-3 @3xl:row-start-1 @3xl:mt-0"
      role="img"
      style={{ gridTemplateColumns: `repeat(${grid.columns.length}, minmax(0, 1fr))` }}
    >
      {grid.columns.map((column, index) => {
        const count = cells[index];
        const strength = count === 0 ? 0 : 30 + Math.round((count / most) * 70);
        const title = `${column.label}: ${plural(count, "speech", "speeches")}`;
        const cell = (
          <span
            className="block h-6 rounded-[2px]"
            style={{
              backgroundColor:
                count === 0
                  ? "var(--chart-grid)"
                  : `color-mix(in oklab, ${partyColor(member.party)} ${strength}%, var(--card))`,
            }}
            title={title}
          />
        );
        return count === 0 ? (
          <span key={column.start}>{cell}</span>
        ) : (
          <Link
            aria-label={title}
            className="block outline-offset-1 hover:opacity-80"
            href={`/members/${encodeURIComponent(member.talker_id)}${queryString({ date_from: column.from_date, date_to: column.to_date })}#speeches`}
            key={column.start}
          >
            {cell}
          </Link>
        );
      })}
    </div>
  );
}

/** How a member's speeches compare with the period before, as an arrow and a count. */
function ChangeBadge({ member }: { member: MemberActivityRecord }) {
  const change = speechChange(member);
  return (
    <div className="text-right font-sans tabular-nums @3xl:col-start-4 @3xl:row-start-1">
      <span
        className={cn(
          "block text-[13px] font-semibold",
          change > 0 && "text-[var(--party-greens)]",
          change < 0 && "text-kicker",
          change === 0 && "text-muted-foreground",
        )}
      >
        {change > 0 ? "▲ " : change < 0 ? "▼ " : ""}
        {changeLabel(change)}
      </span>
      <span className="block text-[11px] text-muted-foreground">
        from {member.previous_speech_count.toLocaleString("en-AU")}
      </span>
    </div>
  );
}

/** The bills that drew the most speeches, each bar split between the members who said most. */
function BillsInPlay({ bills }: { bills: ActiveBill[] }) {
  if (bills.length === 0) {
    return null;
  }
  const mostWords = Math.max(1, ...bills.map((bill) => bill.word_count));
  return (
    <Figure
      note="The bills with the most speeches in the period. Bar length is the words said on each; the coloured segments are the members who said most, in their party's colour, and the grey remainder everyone else."
      number={2}
      title="Bills in play, and who carried them"
    >
      <ol className="flex flex-col">
        {bills.map((bill) => {
          const voiced = bill.voices.reduce((sum, voice) => sum + voice.word_count, 0);
          const rest = Math.max(0, bill.word_count - voiced);
          return (
            <li className="border-t border-border py-3 first:border-t-0 first:pt-0" key={bill.bill_id}>
              <Link
                className="block font-display text-[1.02rem] leading-snug font-semibold text-pretty hover:text-kicker hover:underline"
                href={`/bills/details/${encodeURIComponent(bill.bill_id)}`}
              >
                {bill.title ?? bill.bill_id}
              </Link>
              <p className="mt-0.5 flex flex-wrap gap-x-2 font-sans text-[11.5px] text-muted-foreground tabular-nums">
                <span>{plural(bill.speech_count, "speech", "speeches")}</span>
                <span>{plural(bill.speaker_count, "member")}</span>
                <span>latest {longDate(bill.latest_date)}</span>
              </p>
              <div
                aria-hidden="true"
                className="mt-2 flex h-3 gap-px overflow-hidden rounded-r-[3px]"
                style={{ width: `${Math.max(2, (bill.word_count / mostWords) * 100)}%` }}
              >
                {bill.voices.map((voice) => (
                  <span
                    className="h-full"
                    key={voice.talker_id}
                    style={{
                      backgroundColor: partyColor(voice.party),
                      flexGrow: voice.word_count,
                      flexBasis: 0,
                      minWidth: "2px",
                    }}
                    title={`${voice.speaker_name}: ${voice.word_count.toLocaleString("en-AU")} words`}
                  />
                ))}
                {rest > 0 && (
                  <span
                    className="h-full bg-muted"
                    style={{ flexGrow: rest, flexBasis: 0 }}
                    title={`Other members: ${rest.toLocaleString("en-AU")} words`}
                  />
                )}
              </div>
              <ol className="mt-1.5 flex flex-wrap gap-x-3 gap-y-0.5 font-sans text-[11.5px]">
                {bill.voices.slice(0, 3).map((voice) => (
                  <li className="flex items-center gap-1.5" key={voice.talker_id}>
                    <PartySwatch party={voice.party} />
                    <Link
                      className="font-semibold hover:text-kicker hover:underline"
                      href={`/members/${encodeURIComponent(voice.talker_id)}`}
                    >
                      {voice.speaker_name}
                    </Link>
                    <span className="text-muted-foreground tabular-nums">
                      {plural(voice.speech_count, "speech", "speeches")}
                    </span>
                  </li>
                ))}
              </ol>
            </li>
          );
        })}
      </ol>
    </Figure>
  );
}

/** Members who gave the most more speeches than in the period before, as a dumbbell chart. */
function SteppingUp({ activity }: { activity: MemberActivity }) {
  const risers = activity.risers;
  if (risers.length === 0) {
    return null;
  }
  const most = Math.max(1, ...risers.map((member) => member.speech_count));
  const position = (count: number) => `${(count / most) * 100}%`;
  return (
    <Figure
      note={`Members whose speeches rose most on the ${periodPhrase(activity)} before. The hollow dot is the earlier period, the filled dot this one.`}
      number={3}
      title="Stepping up"
    >
      <ol className="flex flex-col gap-3">
        {risers.map((member) => (
          <li key={member.talker_id}>
            <div className="flex items-baseline justify-between gap-3">
              <Link
                className="flex min-w-0 items-center gap-1.5 truncate font-display text-[1rem] leading-tight font-semibold hover:text-kicker hover:underline"
                href={`/members/${encodeURIComponent(member.talker_id)}`}
              >
                <PartySwatch party={member.party} />
                <span className="truncate">{member.speaker_name}</span>
              </Link>
              <span className="shrink-0 font-sans text-[12px] tabular-nums">
                <span className="text-muted-foreground">
                  {member.previous_speech_count.toLocaleString("en-AU")} →{" "}
                </span>
                <span className="font-semibold">{member.speech_count.toLocaleString("en-AU")}</span>
                <span className="ml-1.5 font-semibold text-[var(--party-greens)]">
                  {changeLabel(speechChange(member))}
                </span>
              </span>
            </div>
            <div
              aria-hidden="true"
              className="relative mt-1.5 h-3 rounded-full bg-[var(--chart-grid)]"
            >
              <span
                className="absolute top-1/2 h-[3px] -translate-y-1/2"
                style={{
                  left: position(member.previous_speech_count),
                  width: `calc(${position(member.speech_count)} - ${position(member.previous_speech_count)})`,
                  backgroundColor: partyColor(member.party),
                  opacity: 0.55,
                }}
              />
              <span
                className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 bg-card"
                style={{
                  left: position(member.previous_speech_count),
                  borderColor: partyColor(member.party),
                }}
              />
              <span
                className="absolute top-1/2 size-3 -translate-x-1/2 -translate-y-1/2 rounded-full"
                style={{
                  left: position(member.speech_count),
                  backgroundColor: partyColor(member.party),
                }}
              />
            </div>
          </li>
        ))}
      </ol>
    </Figure>
  );
}

/** The members who interjected most, beside those whose speeches were interrupted most. */
function Interruptions({ activity }: { activity: MemberActivity }) {
  if (activity.interjectors.length === 0 && activity.interrupted.length === 0) {
    return null;
  }
  return (
    <Figure
      note={`${plural(activity.interjection_count, "interjection")} by members over the ${periodPhrase(activity)}. Interruptions taken include the chair's calls to order.`}
      number={4}
      title="Heard from the benches"
    >
      <div className="grid grid-cols-1 gap-6 @md:grid-cols-2">
        <TallyList
          count={(member) => member.interjections_made}
          heading="Interjected most"
          members={activity.interjectors}
        />
        <TallyList
          count={(member) => member.interjections_received}
          heading="Interrupted most"
          members={activity.interrupted}
        />
      </div>
    </Figure>
  );
}

/** A short ranked list of members with a bar for one count. */
function TallyList({
  heading,
  members,
  count,
}: {
  heading: string;
  members: MemberActivityRecord[];
  count: (member: MemberActivityRecord) => number;
}) {
  if (members.length === 0) {
    return null;
  }
  const most = Math.max(1, ...members.map(count));
  return (
    <div>
      <h4 className="label-caps mb-2">{heading}</h4>
      <ol className="flex flex-col gap-2">
        {members.map((member) => (
          <li key={member.talker_id}>
            <div className="flex items-baseline justify-between gap-2 font-sans text-[12.5px]">
              <Link
                className="flex min-w-0 items-center gap-1.5 font-semibold hover:text-kicker hover:underline"
                href={`/members/${encodeURIComponent(member.talker_id)}`}
              >
                <PartySwatch party={member.party} />
                <span className="truncate">{member.speaker_name}</span>
              </Link>
              <span className="shrink-0 font-semibold tabular-nums">
                {count(member).toLocaleString("en-AU")}
              </span>
            </div>
            <div aria-hidden="true" className="mt-1 h-1.5 w-full">
              <span
                className="block h-full rounded-r-[3px] bg-[var(--chart-heat)]"
                style={{ width: `${Math.max(2, (count(member) / most) * 100)}%` }}
              />
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
