import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { parseSittingDaySummary, type SittingDaySummary } from "../lib/explore";
import {
  categoryLabel,
  chamberBusiness,
  debateHeadline,
  listPhrase,
  sittingDateHeadline,
  sittingStandfirst,
} from "../lib/sittingDay";

const debate = {
  debate_id: "2025-11-27_hor_main_0",
  division_count: 0,
  debate_category: "BILLS",
  topics: ["Housing Bill 2025"],
  title: "Housing Bill 2025",
  bill_ids: ["r7001"],
  speech_count: 3,
  speaker_count: 3,
  word_count: 2000,
  interjection_count: 4,
  parties: [
    { party: "ALP", word_count: 1200 },
    { party: "LP", word_count: 800 },
  ],
};

const summary: SittingDaySummary = {
  date: "2025-02-12",
  previous_date: "2025-02-11",
  next_date: null,
  speech_count: 6,
  speaker_count: 5,
  word_count: 3100,
  interjection_count: 9,
  bill_ids: ["r7001"],
  chambers: [
    { house: "hor", chamber: "federation", debate_count: 1, speech_count: 1, speaker_count: 1, word_count: 300, interjection_count: 0 },
    { house: "hor", chamber: "main", debate_count: 2, speech_count: 4, speaker_count: 4, word_count: 2500, interjection_count: 9 },
    { house: "senate", chamber: "unknown", debate_count: 1, speech_count: 1, speaker_count: 1, word_count: 300, interjection_count: 0 },
  ],
  debates: [
    { ...debate, house: "hor", chamber: "federation", debate_category: "CONSTITUENCY STATEMENTS", title: "Bendigo", topics: ["Bendigo"], bill_ids: [], word_count: 300 },
    { ...debate, house: "hor", chamber: "main" },
    {
      ...debate,
      house: "hor",
      chamber: "main",
      debate_category: "QUESTIONS WITHOUT NOTICE",
      title: "QUESTIONS WITHOUT NOTICE",
      topics: ["Energy", "Housing"],
      bill_ids: [],
      word_count: 500,
    },
    { ...debate, house: "senate", chamber: "unknown", title: "Matters of public importance", topics: ["Matters of public importance"], bill_ids: [], word_count: 300 },
  ],
  parties: [
    { party: "LP", speech_count: 2, speaker_count: 2, word_count: 1100 },
    { party: "ALP", speech_count: 4, speaker_count: 3, word_count: 2000 },
  ],
  speakers: [],
  interjections: [],
  liveliest_speeches: [
    {
      speech_id: "s1",
      house: "hor",
      chamber: "main",
      debate_category: "BILLS",
      title: "Housing Bill 2025: Second Reading",
      talker_id: "a",
      speaker_name: "Alex Example",
      party: "ALP",
      word_count: 900,
      interjection_count: 7,
    },
  ],
};

describe("sitting day summary", () => {
  it("orders chambers House, Federation Chamber, Senate and keeps each chamber's running order", () => {
    const business = chamberBusiness(summary);
    assert.deepEqual(
      business.map((entry) => [entry.lane, entry.debates.map((item) => item.title)]),
      [
        ["house", ["Housing Bill 2025", "QUESTIONS WITHOUT NOTICE"]],
        ["federation", ["Bendigo"]],
        ["senate", ["Matters of public importance"]],
      ],
    );
  });

  it("names a debate over several topics by its category in sentence case", () => {
    assert.equal(categoryLabel("QUESTIONS  WITHOUT NOTICE"), "Questions without notice");
    assert.equal(debateHeadline(summary.debates[2]), "Questions without notice");
    assert.equal(debateHeadline(summary.debates[1]), "Housing Bill 2025");
  });

  it("writes a standfirst naming the chambers, bills, leading party and liveliest speech", () => {
    assert.equal(
      sittingStandfirst(summary),
      "Parliament heard 6 speeches by 5 members across 4 items of business in the House of Representatives, the Federation Chamber and the Senate. " +
        "1 bill was debated. ALP members said 65% of the words. " +
        "The most interrupted speech was Alex Example's on Housing Bill 2025: Second Reading, with 7 interjections.",
    );
  });

  it("formats lists and the sitting date for a reader", () => {
    assert.equal(listPhrase(["a"]), "a");
    assert.equal(listPhrase(["a", "b", "c"]), "a, b and c");
    assert.equal(sittingDateHeadline("2025-02-12"), "Wednesday 12 February 2025");
  });

  it("validates the API response and rejects a malformed one", () => {
    assert.deepEqual(parseSittingDaySummary(JSON.parse(JSON.stringify(summary))), summary);
    assert.throws(() => parseSittingDaySummary({ ...summary, debates: "none" }), /debates/);
  });
});
