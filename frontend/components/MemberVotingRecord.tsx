import Link from "next/link";
import { DivisionCard } from "@/components/Divisions";
import {
  ColumnGrid,
  EmptyState,
  EntryList,
  Section,
  StatCard,
} from "@/components/ExplorerComponents";
import { Button } from "@/components/ui/button";
import { queryString, type MemberVotingRecord } from "@/lib/explore";
import { cn } from "@/lib/utils";

/** A member's voting record: how often they voted each way, and their latest votes. */
export function MemberVotingRecordSection({
  record,
  memberName,
  memberHref,
  againstPartyOnly,
}: {
  record: MemberVotingRecord;
  memberName: string;
  memberHref: string;
  againstPartyOnly: boolean;
}) {
  const pages = Math.max(1, Math.ceil(record.total / record.page_size));
  const href = (page: number, againstParty: boolean) =>
    `${memberHref}${queryString({
      votes_page: page > 1 ? page : undefined,
      against_party: againstParty ? "true" : undefined,
    })}#votes`;

  return (
    <Section id="votes" title="Voting record">
      <ColumnGrid>
        <StatCard
          label="Divisions"
          value={record.division_count.toLocaleString("en-AU")}
          detail={record.pair_count > 0 ? `${record.pair_count} paired` : "Recorded votes"}
        />
        <StatCard label="Ayes" value={record.aye_count.toLocaleString("en-AU")} />
        <StatCard label="Noes" value={record.noe_count.toLocaleString("en-AU")} />
        <StatCard
          label="Against their party"
          value={record.against_party_count.toLocaleString("en-AU")}
          detail="Votes against most of their party"
        />
      </ColumnGrid>
      <div className="mt-5 mb-1 flex flex-wrap items-center justify-between gap-3">
        <p className="text-muted-foreground italic">
          {againstPartyOnly
            ? `Divisions in which ${memberName} voted against most of their party, newest first.`
            : `How ${memberName} voted, newest division first.`}
        </p>
        <nav aria-label="Which votes to show" className="flex gap-1 font-sans text-[12px]">
          {[
            { label: "All votes", value: false },
            { label: "Against party", value: true },
          ].map((option) => (
            <Link
              aria-current={option.value === againstPartyOnly ? "page" : undefined}
              className={cn(
                "border border-border px-2.5 py-1 hover:border-rule",
                option.value === againstPartyOnly &&
                  "border-rule bg-foreground text-background hover:no-underline",
              )}
              href={href(1, option.value)}
              key={option.label}
            >
              {option.label}
            </Link>
          ))}
        </nav>
      </div>
      {record.items.length > 0 ? (
        <EntryList>
          {record.items.map((vote) => (
            <DivisionCard
              division={vote.division}
              key={vote.division.division_id}
              memberVote={vote}
            />
          ))}
        </EntryList>
      ) : (
        <EmptyState>{memberName} has not voted against their party in a recorded division.</EmptyState>
      )}
      {pages > 1 && (
        <nav
          aria-label="Voting record pages"
          className="flex items-center justify-end gap-3 pt-4 font-sans text-[12px] text-muted-foreground"
        >
          <Button
            asChild
            className={cn(record.page <= 1 && "pointer-events-none opacity-40")}
            size="sm"
            variant="outline"
          >
            <Link href={href(record.page - 1, againstPartyOnly)}>← Newer</Link>
          </Button>
          <span>
            Page {record.page} of {pages}
          </span>
          <Button
            asChild
            className={cn(record.page >= pages && "pointer-events-none opacity-40")}
            size="sm"
            variant="outline"
          >
            <Link href={href(record.page + 1, againstPartyOnly)}>Older →</Link>
          </Button>
        </nav>
      )}
    </Section>
  );
}
