import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import {
  filterValues,
  parseClaimSearch,
  quarters,
  quoteHref,
  splitQuote,
  withChosen,
} from "../lib/claims";

const claim = {
  claim_id: "c1",
  speech_id: "2025-11-05_hor/1",
  part_id: "p1",
  start_char: 3,
  end_char: 9,
  quote: "a plan",
  restated: "Labor has a plan.",
  kind: "argument",
  voice: "own",
  reported_holder: null,
  date: "2025-11-05",
  talker_id: "hogan",
  speaker_name: "Kevin Hogan",
  party: "NATS",
  house: "hor",
  chamber: "main",
  debate_title: null,
};
const response = {
  question: "What did Hogan say?",
  reading: {
    topic: "net zero",
    filters: {
      talker_ids: ["hogan"],
      parties: [],
      kind: null,
      date_from: "2025-01-01",
      date_to: null,
      include_reported: false,
    },
    notes: [],
  },
  sort: "oldest",
  items: [claim],
  page: 1,
  page_size: 20,
  total: 1,
  speech_count: 1,
  timeline: [{ quarter: "2025-Q4", party: "NATS", claim_count: 1 }],
};

describe("parseClaimSearch", () => {
  it("reads the claims and how the question was understood", () => {
    const search = parseClaimSearch(response);
    assert.equal(search.topic, "net zero");
    assert.deepEqual(search.items, [claim]);
  });

  it("rejects a claim without its quote", () => {
    assert.throws(() =>
      parseClaimSearch({ ...response, items: [{ ...claim, quote: undefined }] }),
    );
  });
});

describe("filterValues", () => {
  it("carries the filters read from a question as chosen ones", () => {
    assert.deepEqual(filterValues(parseClaimSearch(response)), {
      question: "What did Hogan say?",
      filtered: "1",
      speaker: "hogan",
      party: "",
      kind: undefined,
      date_from: "2025-01-01",
      date_to: undefined,
      reported: undefined,
      sort: "oldest",
    });
  });
});

describe("withChosen", () => {
  const parties = [
    { value: "labor", label: "Labor" },
    { value: "greens", label: "Greens" },
  ];

  it("adds one option for several chosen values", () => {
    assert.deepEqual(withChosen(parties, ["labor", "greens"])[0], {
      value: "labor,greens",
      label: "Labor and Greens",
    });
  });

  it("changes nothing for a single listed value", () => {
    assert.equal(withChosen(parties, ["labor"]), parties);
  });
});

describe("quarters", () => {
  it("keeps empty quarters, crosses years and groups parties by side", () => {
    const result = quarters([
      { quarter: "2024-Q3", party: "ALP", claim_count: 2 },
      { quarter: "2025-Q1", party: "LP", claim_count: 1 },
      { quarter: "2025-Q1", party: "NATS", claim_count: 3 },
    ]);
    assert.deepEqual(
      result.map((quarter) => [quarter.label, quarter.total]),
      [
        ["Jul–Sep 2024", 2],
        ["Oct–Dec 2024", 0],
        ["Jan–Mar 2025", 4],
      ],
    );
    assert.deepEqual(result[2].blocs, [{ bloc: "coalition", count: 4 }]);
    assert.deepEqual([result[2].date_from, result[2].date_to], ["2025-01-01", "2025-03-31"]);
  });
});

describe("quotes", () => {
  it("links to the words in the speech", () => {
    assert.equal(
      quoteHref(claim),
      "/speeches/2025-11-05_hor%2F1?part=p1&start=3&end=9#quote",
    );
  });

  it("splits a part without changing its text", () => {
    assert.deepEqual(splitQuote("😀 a plan now", "2", "8"), {
      before: "😀 ",
      quote: "a plan",
      after: " now",
    });
  });

  it("ignores offsets that do not fit the part", () => {
    for (const [start, end] of [["", ""], ["5", "2"], ["0", "99"], ["x", "3"]]) {
      assert.equal(splitQuote("short", start, end), null);
    }
  });
});
