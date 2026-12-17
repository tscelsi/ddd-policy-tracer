import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { ayeShare, divisionHeadline, groupByParty, isSplit, marginLabel } from "../lib/divisions";
import { parseDivision } from "../lib/explore";
import type { DivisionVoter } from "../lib/explore";

function voter(overrides: Partial<DivisionVoter>): DivisionVoter {
  return {
    talker_id: "id",
    name: "Sam Example",
    party: "ALP",
    electorate: null,
    vote: "aye",
    against_party: false,
    ...overrides,
  };
}

describe("division figures", () => {
  it("names the winning side and its margin, or a tie", () => {
    assert.equal(marginLabel({ aye_count: 72, noe_count: 54 }), "Ayes by 18");
    assert.equal(marginLabel({ aye_count: 3, noe_count: 5 }), "Noes by 2");
    assert.equal(marginLabel({ aye_count: 4, noe_count: 4 }), "Tied");
  });

  it("measures the aye share of counted votes, even when none were counted", () => {
    assert.equal(ayeShare({ aye_count: 3, noe_count: 1 }), 75);
    assert.equal(ayeShare({ aye_count: 0, noe_count: 0 }), 50);
  });

  it("heads a division with its debate and stage", () => {
    assert.equal(divisionHeadline({ title: "Tax Bill", stage: "Third Reading" }), "Tax Bill: Third Reading");
    assert.equal(divisionHeadline({ title: "Motions", stage: null }), "Motions");
  });

  it("flags a party, but not independents, whose members voted on both sides", () => {
    assert.equal(isSplit({ party: "ALP", aye_count: 2, noe_count: 1 }), true);
    assert.equal(isSplit({ party: "ALP", aye_count: 2, noe_count: 0 }), false);
    assert.equal(isSplit({ party: "IND", aye_count: 2, noe_count: 1 }), false);
  });
});

describe("groupByParty", () => {
  it("groups one side's voters in bloc order and puts unmatched names last", () => {
    const voters = [
      voter({ talker_id: "g", party: "AG" }),
      voter({ talker_id: null, name: "Nobody, Z.", party: null }),
      voter({ talker_id: "l1", party: "LP" }),
      voter({ talker_id: "a1", party: "ALP" }),
      voter({ talker_id: "a2", party: "ALP" }),
      voter({ talker_id: "x", party: "ALP", vote: "no" }),
    ];

    const groups = groupByParty(voters, "aye");

    assert.deepEqual(
      groups.map((group) => [group.party, group.voters.length]),
      [
        ["ALP", 2],
        ["LP", 1],
        ["AG", 1],
        [null, 1],
      ],
    );
  });
});

describe("parseDivision", () => {
  it("rejects a vote the API does not define", () => {
    const division = {
      division: {
        division_id: "d",
        debate_id: "2025-03-01_hor_main_1",
        date: "2025-03-01",
        time: null,
        house: "hor",
        chamber: "main",
        debate_category: "BILLS",
        title: "Tax Bill",
        stage: null,
        bill_ids: [],
        aye_count: 1,
        noe_count: 0,
        pair_count: 0,
        result: "Question agreed to.",
        outcome: "agreed",
        question: "That the bill be now read a third time.",
      },
      parties: [],
      voters: [{ ...voter({}), vote: "abstain" }],
      unmatched_count: 0,
    };

    assert.throws(() => parseDivision(division), /invalid vote/);
    assert.equal(
      parseDivision({ ...division, voters: [voter({})] }).voters[0].vote,
      "aye",
    );
  });
});
