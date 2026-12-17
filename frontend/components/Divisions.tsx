import Link from "next/link";
import {
  Entry,
  EntryTitle,
  MetadataRow,
  formatChamber,
  formatDate,
  formatHouse,
  pluralize,
} from "@/components/ExplorerComponents";
import { partyColor, partyLabel } from "@/lib/billSummary";
import {
  OUTCOME_LABELS,
  VOTE_LABELS,
  ayeShare,
  groupByParty,
  isSplit,
  marginLabel,
} from "@/lib/divisions";
import {
  debateHref,
  type DivisionOutcome,
  type DivisionRecord,
  type DivisionSummary,
  type DivisionVote,
  type DivisionVoter,
  type PartyVote,
} from "@/lib/explore";
import { cn } from "@/lib/utils";

/**
 * Divisions as a newspaper reports them: a stamped result, a tally bar split
 * at the majority line, each party's line, and the division list itself.
 * Ayes are drawn in ink and noes in a lighter tone, so the tally never
 * competes with the party colours.
 */

/** The result of a division, set like a rubber stamp. */
export function OutcomeStamp({
  outcome,
  className,
}: {
  outcome: DivisionOutcome;
  className?: string;
}) {
  return (
    <span
      className={cn(
        "inline-block border-2 px-1.5 py-0.5 font-sans text-[10.5px] leading-none font-bold tracking-[0.14em] uppercase",
        outcome === "agreed" && "border-foreground text-foreground",
        outcome === "negatived" && "border-kicker text-kicker",
        outcome === "unknown" && "border-border text-muted-foreground",
        className,
      )}
    >
      {OUTCOME_LABELS[outcome]}
    </span>
  );
}

/** Ayes against noes on one bar, with a tick at the halfway line. */
export function TallyBar({
  division,
  size = "small",
}: {
  division: Pick<DivisionSummary, "aye_count" | "noe_count">;
  size?: "small" | "large";
}) {
  const share = ayeShare(division);
  return (
    <div className="font-sans tabular-nums">
      <div
        className={cn(
          "flex items-baseline justify-between gap-3",
          size === "large" ? "mb-2 text-base" : "mb-1 text-[12px]",
        )}
      >
        <span>
          <strong className={cn(size === "large" && "font-display text-3xl")}>
            {division.aye_count}
          </strong>{" "}
          <span className="text-muted-foreground">Ayes</span>
        </span>
        <span>
          <span className="text-muted-foreground">Noes</span>{" "}
          <strong className={cn(size === "large" && "font-display text-3xl")}>
            {division.noe_count}
          </strong>
        </span>
      </div>
      <div
        aria-label={`${division.aye_count} ayes, ${division.noe_count} noes`}
        className={cn(
          "relative flex w-full overflow-hidden rounded-[2px]",
          size === "large" ? "h-6" : "h-2.5",
        )}
        role="img"
      >
        <span className="h-full bg-foreground" style={{ width: `${share}%` }} />
        <span className="h-full flex-1 bg-muted-foreground/35" />
        <span
          aria-hidden="true"
          className="absolute inset-y-[-2px] left-1/2 w-[2px] -translate-x-1/2 bg-background"
        />
      </div>
    </div>
  );
}

/** Where and when a division was held, as one line of metadata. */
function divisionPlace(division: DivisionSummary): string[] {
  return [
    formatDate(division.date),
    division.time ?? "",
    formatHouse(division.house) ?? "",
    division.chamber === "federation" ? formatChamber(division.chamber) ?? "" : "",
  ].filter((value) => value !== "");
}

/** One division in a list, with the question it decided, linking to its place in the debate. */
export function DivisionCard({
  division,
  memberVote,
}: {
  division: DivisionSummary;
  memberVote?: { vote: DivisionVote; against_party: boolean };
}) {
  return (
    <Entry href={debateHref(division.debate_id, { division: division.division_id, billIds: division.bill_ids })}>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="kicker">
          {[division.debate_category, division.stage].filter(Boolean).join(" · ")}
        </p>
        <OutcomeStamp outcome={division.outcome} />
      </div>
      <EntryTitle>{division.title}</EntryTitle>
      <QuestionLine question={division.question} />
      <MetadataRow className="mt-2">
        {divisionPlace(division).map((value) => (
          <span key={value}>{value}</span>
        ))}
        <span>{marginLabel(division)}</span>
        {division.pair_count > 0 && <span>{pluralize(division.pair_count, "pair")}</span>}
      </MetadataRow>
      <div className="mt-3 grid max-w-xl gap-3 @md:grid-cols-[minmax(0,1fr)_auto] @md:items-end">
        <TallyBar division={division} />
        {memberVote && <MemberVoteMark {...memberVote} />}
      </div>
    </Entry>
  );
}

/** How one member voted, with a mark when they went against their party. */
export function MemberVoteMark({
  vote,
  against_party,
}: {
  vote: DivisionVote;
  against_party: boolean;
}) {
  return (
    <span className="flex items-center gap-2 font-sans text-[12px]">
      <span className="label-caps">Voted</span>
      <strong
        className={cn(
          "px-1.5 py-0.5 text-[11px] tracking-[0.08em] uppercase",
          vote === "aye" && "bg-foreground text-background",
          vote === "no" && "bg-muted-foreground/35 text-foreground",
          vote === "pair" && "border border-border text-muted-foreground",
        )}
      >
        {VOTE_LABELS[vote]}
      </strong>
      {against_party && (
        <span className="font-semibold text-kicker">Against party</span>
      )}
    </span>
  );
}

/** The question a division decided, as the chair put it. */
export function QuestionLine({
  question,
  size = "small",
}: {
  question: string | null;
  size?: "small" | "large";
}) {
  if (!question) {
    return size === "large" ? (
      <p className="font-serif text-lg text-muted-foreground italic">
        Hansard does not state the question just before this division. The speeches above show
        what was being decided.
      </p>
    ) : null;
  }
  return (
    <p
      className={cn(
        "max-w-[72ch] font-serif text-pretty",
        size === "large" ? "text-[1.35rem] leading-snug" : "text-[15px] text-foreground/85 italic",
      )}
    >
      {size === "large" && <span className="label-caps mr-2 align-middle not-italic">Question</span>}
      {question}
    </p>
  );
}

/** A division set in the running order of its debate: question, result, party lines and names. */
export function DivisionInDebate({
  record,
  index,
}: {
  record: DivisionRecord;
  index?: number;
}) {
  const { division } = record;
  const voterCount = record.voters.filter((voter) => voter.vote !== "pair").length;
  const againstParty = record.voters.filter((voter) => voter.against_party).length;
  return (
    <section
      aria-label={index ? `Division ${index}` : "Division"}
      className="my-6 scroll-mt-6 border-y-2 border-rule bg-card px-4 py-5 target:outline-2 target:outline-offset-4 target:outline-kicker @md:px-6"
      id={`division-${division.division_id}`}
    >
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <p className="kicker">
          Division{index ? ` ${index}` : ""}
          {division.time ? ` · ${division.time}` : ""}
        </p>
        <OutcomeStamp outcome={division.outcome} />
        <span className="font-sans text-[12px] text-muted-foreground">{marginLabel(division)}</span>
        {againstParty > 0 && (
          <span className="font-sans text-[12px] font-semibold text-kicker">
            {pluralize(againstParty, "member")} against their party
          </span>
        )}
      </div>
      <div className="mt-2 mb-4">
        <QuestionLine question={division.question} size="large" />
      </div>
      <div className="grid gap-x-10 gap-y-5 @3xl:grid-cols-[minmax(0,1fr)_minmax(0,1.1fr)]">
        <div>
          <TallyBar division={division} size="large" />
          {division.result && (
            <p className="mt-3 font-serif text-muted-foreground italic">{division.result}</p>
          )}
        </div>
        <PartyLineTable parties={record.parties} />
      </div>
      <details className="group mt-4 border-t border-border pt-3">
        <summary className="label-caps cursor-pointer text-kicker hover:underline">
          <span className="group-open:hidden">Show</span>
          <span className="hidden group-open:inline">Hide</span> the {voterCount} names
        </summary>
        <div className="mt-4">
          <VoteColumns unmatchedCount={record.unmatched_count} voters={record.voters} />
        </div>
      </details>
    </section>
  );
}

/** How each party's members voted, flagging parties that split. */
export function PartyLineTable({ parties }: { parties: PartyVote[] }) {
  if (parties.length === 0) {
    return null;
  }
  const largest = Math.max(1, ...parties.map((party) => party.aye_count + party.noe_count));
  return (
    <table className="w-full font-sans text-[12.5px] tabular-nums">
      <caption className="label-caps mb-1 text-left">How the parties voted</caption>
      <thead className="sr-only">
        <tr>
          <th>Party</th>
          <th>Votes</th>
          <th>Ayes</th>
          <th>Noes</th>
        </tr>
      </thead>
      <tbody>
        {parties.map((party) => (
          <tr className="border-b border-border last:border-b-0" key={party.party ?? "unknown"}>
            <td className="w-[34%] py-1.5 pr-3">
              <span className="flex items-center gap-2">
                <span
                  aria-hidden="true"
                  className="size-2.5 shrink-0 rounded-full"
                  style={{ backgroundColor: partyColor(party.party) }}
                />
                <span className="truncate font-semibold">{partyLabel(party.party)}</span>
                {isSplit(party) && (
                  <span className="text-[10.5px] font-bold tracking-[0.1em] text-kicker uppercase">
                    Split
                  </span>
                )}
              </span>
            </td>
            <td className="py-1.5">
              <div
                className="flex h-2.5"
                style={{ width: `${((party.aye_count + party.noe_count) / largest) * 100}%` }}
              >
                <span className="h-full bg-foreground" style={{ flexGrow: party.aye_count, flexBasis: 0 }} />
                <span
                  className="h-full bg-muted-foreground/35"
                  style={{ flexGrow: party.noe_count, flexBasis: 0 }}
                />
              </div>
            </td>
            <td className="w-14 py-1.5 pl-3 text-right">{party.aye_count} aye</td>
            <td className="w-14 py-1.5 pl-3 text-right">{party.noe_count} no</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The division list: every name under the side they voted on, grouped by party. */
function VoteColumns({
  voters,
  unmatchedCount,
}: {
  voters: DivisionVoter[];
  unmatchedCount: number;
}) {
  const sides: DivisionVote[] = ["aye", "no"];
  const pairs = voters.filter((voter) => voter.vote === "pair");
  return (
    <>
      <p className="mb-4 text-sm text-muted-foreground italic">
        Names as recorded in Hansard. A marked name voted against most of their party.
        {unmatchedCount > 0 &&
          ` ${pluralize(unmatchedCount, "name")} could not be matched to a single member and ${unmatchedCount === 1 ? "is" : "are"} shown in italics.`}
      </p>
      <div className="grid gap-x-10 gap-y-6 @2xl:grid-cols-2">
        {sides.map((side) => (
          <VoteColumn key={side} side={side} voters={voters} />
        ))}
      </div>
      {pairs.length > 0 && (
        <div className="mt-6 border-t border-border pt-3">
          <VoteColumn side="pair" voters={voters} />
        </div>
      )}
    </>
  );
}

/** One side of the division list, grouped by party. */
function VoteColumn({ side, voters }: { side: DivisionVote; voters: DivisionVoter[] }) {
  const groups = groupByParty(voters, side);
  const count = groups.reduce((total, group) => total + group.voters.length, 0);
  const heading = side === "aye" ? "Ayes" : side === "no" ? "Noes" : "Pairs";
  return (
    <section>
      <h4 className="mb-2 flex items-baseline justify-between border-b-2 border-rule pb-1 font-display text-xl font-semibold">
        {heading}
        <span className="font-sans text-sm tabular-nums">{count}</span>
      </h4>
      {groups.length === 0 && (
        <p className="text-sm text-muted-foreground italic">No names recorded.</p>
      )}
      {groups.map((group, index) => (
        <div className="mb-3" key={`${group.party ?? "none"}-${index}`}>
          <p className="label-caps mb-1 flex items-center gap-1.5">
            <span
              aria-hidden="true"
              className="size-2 rounded-full"
              style={{ backgroundColor: partyColor(group.party) }}
            />
            {group.voters[0]?.talker_id === null
              ? "Not matched to a member"
              : partyLabel(group.party)}
            <span className="tabular-nums">· {group.voters.length}</span>
          </p>
          <ul className="columns-2 gap-4 font-sans text-[13px] leading-6 @lg:columns-3 @2xl:columns-2">
            {group.voters.map((voter, voterIndex) => (
              <li className="break-inside-avoid" key={`${voter.talker_id ?? voter.name}-${voterIndex}`}>
                {voter.talker_id ? (
                  <Link
                    className={cn(
                      "hover:underline",
                      voter.against_party && "font-semibold text-kicker",
                    )}
                    href={`/members/${encodeURIComponent(voter.talker_id)}`}
                    title={voter.electorate ?? undefined}
                  >
                    {voter.name}
                    {voter.against_party && (
                      <span className="sr-only"> (voted against their party)</span>
                    )}
                    {voter.against_party && <span aria-hidden="true"> ◆</span>}
                  </Link>
                ) : (
                  <span className="text-muted-foreground italic">{voter.name}</span>
                )}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}
