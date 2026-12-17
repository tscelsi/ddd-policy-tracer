import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import {
  chamberLane,
  dateScale,
  debateStandfirst,
  monthTicks,
  orderedParties,
  partyBloc,
  sittingLanes,
} from "../lib/billSummary";
import { parseBillDebateSummary, type BillDebateSummary } from "../lib/explore";

const summary: BillDebateSummary = {
  bill_id: "r7001",
  word_count: 3000,
  interjection_count: 4,
  sittings: [
    { date: "2025-02-04", house: "hor", chamber: "main", speech_count: 6, speaker_count: 5 },
    { date: "2025-02-05", house: "hor", chamber: "federation", speech_count: 2, speaker_count: 2 },
    { date: "2025-03-18", house: "senate", chamber: "unknown", speech_count: 3, speaker_count: 3 },
  ],
  parties: [
    { party: "LP", speech_count: 4, speaker_count: 3, word_count: 1000 },
    { party: "ALP", speech_count: 5, speaker_count: 4, word_count: 1800 },
    { party: "AG", speech_count: 1, speaker_count: 1, word_count: 150 },
    { party: "IND", speech_count: 1, speaker_count: 1, word_count: 50 },
  ],
  speakers: [
    {
      talker_id: "a",
      speaker_name: "Alex Example",
      party: "ALP",
      speech_count: 2,
      word_count: 1200,
      interjections_made: 0,
      interjections_received: 3,
      first_date: "2025-02-04",
      latest_date: "2025-02-05",
    },
  ],
  stages: [
    { title: "Second Reading", speech_count: 8, first_date: "2025-02-04", latest_date: "2025-02-05" },
  ],
  interjections: [{ from_party: "LP", to_party: "ALP", count: 3 }],
};

describe("bill debate summary", () => {
  it("places party codes on their side of the chamber", () => {
    assert.equal(partyBloc("ALP"), "labor");
    assert.equal(partyBloc("LNP"), "coalition");
    assert.equal(partyBloc("NATS"), "coalition");
    assert.equal(partyBloc("AG"), "greens");
    assert.equal(partyBloc("KAP"), "crossbench");
    assert.equal(partyBloc(null), "unknown");
  });

  it("orders parties so Labor and the Greens are never side by side", () => {
    assert.deepEqual(
      orderedParties(summary.parties).map((party) => party.party),
      ["ALP", "LP", "IND", "AG"],
    );
  });

  it("groups sittings into the chambers they were held in", () => {
    assert.equal(chamberLane({ house: "hor", chamber: "federation" }), "federation");
    assert.deepEqual(
      sittingLanes(summary.sittings).map((lane) => [lane.lane, lane.speech_count]),
      [
        ["house", 6],
        ["federation", 2],
        ["senate", 3],
      ],
    );
  });

  it("spreads dates across the axis with padding at both ends", () => {
    const scale = dateScale(["2025-02-04", "2025-03-18"], 100);
    const first = scale.position("2025-02-04");
    const last = scale.position("2025-03-18");
    assert.ok(first > 0 && first < 10);
    assert.ok(last > 90 && last < 100);
    assert.deepEqual(
      monthTicks(scale.start, scale.end).map((tick) => tick.label),
      ["Mar 2025"],
    );
  });

  it("writes a standfirst naming the span, chamber, leading party and speaker", () => {
    assert.equal(
      debateStandfirst(summary),
      "Debated on 3 sitting days between 4 February 2025 and 18 March 2025, across 3 chambers, mostly the House of Representatives. " +
        "ALP members said 60% of the words. " +
        "Alex Example led the debate with 1,200 words over 2 speeches.",
    );
  });

  it("validates the summary returned by the browse API", () => {
    assert.deepEqual(parseBillDebateSummary(JSON.parse(JSON.stringify(summary))), summary);
    assert.throws(
      () => parseBillDebateSummary({ ...summary, sittings: null }),
      /invalid sittings/,
    );
  });
});
