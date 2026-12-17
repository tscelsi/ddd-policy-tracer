import Link from "next/link";
import { orderedParties, partyColor, partyLabel, percent, plural } from "@/lib/billSummary";
import type { BillPartyShare, BillSpeaker, InterjectionFlow } from "@/lib/explore";
import { cn } from "@/lib/utils";

/**
 * Newspaper figures shared by the debate summaries: a numbered figure frame,
 * each party's share of the floor, the leading voices, and who interrupted
 * whom. Every colour comes from theme tokens so the figures follow the light
 * and dark themes.
 */

/** A numbered figure with a kicker, headline and a note on how to read it. */
export function Figure({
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

/** How the words spoken in a set of speeches were shared between parties. */
export function FloorShare({
  parties: shares,
  number,
  note,
}: {
  parties: BillPartyShare[];
  number: number;
  note: string;
}) {
  const parties = orderedParties(shares).filter((party) => party.word_count > 0);
  const totalWords = parties.reduce((total, party) => total + party.word_count, 0);
  if (totalWords === 0) {
    return null;
  }
  return (
    <Figure
      note={note}
      number={number}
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
export function PartySwatch({ party }: { party: string | null }) {
  return (
    <span
      aria-hidden="true"
      className="inline-block size-2.5 shrink-0 rounded-[2px]"
      style={{ backgroundColor: partyColor(party) }}
    />
  );
}

/** The members who said the most in a set of speeches. */
export function LeadingVoices({
  speakers,
  number,
  note,
}: {
  speakers: BillSpeaker[];
  number: number;
  note: string;
}) {
  const leaders = speakers.filter((speaker) => speaker.word_count > 0).slice(0, 8);
  if (leaders.length === 0) {
    return null;
  }
  const most = leaders[0].word_count;
  return (
    <Figure
      note={note}
      number={number}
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

/**
 * A grid of interjections: rows are the interjecting party, columns the
 * speaker's party. ``scope`` finishes "made during speeches …", such as "on
 * the bill".
 */
export function InterjectionMatrix({
  flows,
  total,
  number,
  scope,
}: {
  flows: InterjectionFlow[];
  total: number;
  number: number;
  scope: string;
}) {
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
      note={`${plural(total, "interjection")} ${total === 1 ? "was" : "were"} made during speeches ${scope}; ${percent(across, fromMembers)}% of those by members came from another party. Interjections by the chair are left out.`}
      number={number}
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
