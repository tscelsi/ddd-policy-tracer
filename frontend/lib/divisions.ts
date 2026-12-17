import type { DivisionOutcome, DivisionSummary, DivisionVote, DivisionVoter } from "./explore";
import { BLOC_ORDER, partyBloc } from "./billSummary";

/**
 * Presentation logic for divisions: how a vote went, by how much, and how its
 * voters group into parties on each side. Kept free of React so it can be
 * tested directly.
 */

export const OUTCOME_LABELS: Record<DivisionOutcome, string> = {
  agreed: "Agreed to",
  negatived: "Negatived",
  unknown: "Result not recorded",
};

export const VOTE_LABELS: Record<DivisionVote, string> = {
  aye: "Aye",
  no: "No",
  pair: "Paired",
};

/** Describe the margin a question was decided by, e.g. "Carried by 3" or "Tied". */
export function marginLabel(division: Pick<DivisionSummary, "aye_count" | "noe_count">): string {
  const margin = Math.abs(division.aye_count - division.noe_count);
  if (margin === 0) {
    return "Tied";
  }
  const side = division.aye_count > division.noe_count ? "Ayes" : "Noes";
  return `${side} by ${margin.toLocaleString("en-AU")}`;
}

/** The share of the counted votes (ayes and noes) on the aye side, as a percentage. */
export function ayeShare(division: Pick<DivisionSummary, "aye_count" | "noe_count">): number {
  const total = division.aye_count + division.noe_count;
  return total === 0 ? 50 : (division.aye_count / total) * 100;
}

/** A division's headline: its debate title, with the stage when there is one. */
export function divisionHeadline(division: Pick<DivisionSummary, "title" | "stage">): string {
  return division.stage ? `${division.title}: ${division.stage}` : division.title;
}

export interface PartyGroup {
  party: string | null;
  voters: DivisionVoter[];
}

/**
 * Group one side's voters by party, with parties in bloc order (Labor,
 * Coalition, crossbench, Greens) and the largest first within a bloc.
 * Votes that matched no member come last, under no party.
 */
export function groupByParty(voters: DivisionVoter[], vote: DivisionVote): PartyGroup[] {
  const groups = new Map<string, PartyGroup>();
  const unmatched: DivisionVoter[] = [];
  for (const voter of voters) {
    if (voter.vote !== vote) {
      continue;
    }
    if (voter.talker_id === null) {
      unmatched.push(voter);
      continue;
    }
    const key = voter.party ?? "";
    const group = groups.get(key) ?? { party: voter.party, voters: [] };
    group.voters.push(voter);
    groups.set(key, group);
  }
  const ordered = [...groups.values()].sort((left, right) => {
    const bloc = BLOC_ORDER.indexOf(partyBloc(left.party)) - BLOC_ORDER.indexOf(partyBloc(right.party));
    return bloc !== 0 ? bloc : right.voters.length - left.voters.length;
  });
  return unmatched.length > 0 ? [...ordered, { party: null, voters: unmatched }] : ordered;
}

/** Party codes for members who sit outside any party, and so have no party line to split. */
const NO_PARTY_LINE = new Set(["", "IND", "INDEPENDENT"]);

/** Whether a party's members voted on both sides of a division; independents never split. */
export function isSplit(party: { party: string | null; aye_count: number; noe_count: number }): boolean {
  if (NO_PARTY_LINE.has((party.party ?? "").trim().toUpperCase())) {
    return false;
  }
  return party.aye_count > 0 && party.noe_count > 0;
}
