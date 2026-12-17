import { strict as assert } from "node:assert";
import { afterEach, describe, it } from "node:test";
import {
  fetchExplore,
  parseSpeech,
  parseSpeechPage,
  queryString,
} from "../lib/explore";

const part = {
  part_id: "part-1",
  part_seq: 1,
  speech_part_type: "interjection",
  talker_id: "speaker-2",
  speaker_name: "Blair Sample",
  party: "Other Party",
  electorate: null,
  content: "Rubbish!",
};

const header = {
  speech_id: "speech-1",
  debate_id: "2025-02-01_hor_main_1",
  date: "2025-02-12",
  house: "hor",
  chamber: "main",
  debate_category: "BILLS",
  debate_titles: ["Example Bill", "Second Reading"],
  bill_ids: ["bill-1"],
  talker_id: "speaker-1",
  speaker_name: "Alex Example",
  party: "Example Party",
  electorate: null,
};

const summary = {
  ...header,
  opening_text: "A whole speech opens here.",
  part_count: 2,
  interjection_count: 1,
};

describe("speech browser API contract", () => {
  const originalFetch = globalThis.fetch;
  const originalApiBaseUrl = process.env.COMPLETION_API_BASE_URL;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    if (originalApiBaseUrl === undefined) {
      delete process.env.COMPLETION_API_BASE_URL;
    } else {
      process.env.COMPLETION_API_BASE_URL = originalApiBaseUrl;
    }
  });

  it("parses speech summaries and paginated result shapes", () => {
    assert.deepEqual(
      parseSpeechPage({ items: [summary], page: 1, page_size: 20, total: 1 }),
      { items: [summary], page: 1, page_size: 20, total: 1 },
    );
    assert.throws(
      () => parseSpeechPage({ items: [{ ...summary, bill_ids: "bill-1" }], page: 1, page_size: 20, total: 1 }),
      /invalid bill_ids/,
    );
  });

  it("parses a whole speech with its ordered parts", () => {
    const speech = { ...header, parts: [part] };
    assert.deepEqual(parseSpeech(speech), speech);
    assert.throws(() => parseSpeech({ ...header, parts: "none" }), /invalid parts/);
    assert.throws(
      () => parseSpeech({ ...header, parts: [{ ...part, content: null }] }),
      /invalid content/,
    );
  });

  it("encodes filters into a URL query string", () => {
    assert.equal(
      queryString({ query: "housing & health", page: 2, party: "" }),
      "?query=housing+%26+health&page=2",
    );
  });

  it("fetches dashboard data from the configured Python API", async () => {
    process.env.COMPLETION_API_BASE_URL = "http://api.example.test/";
    let fetchedUrl: RequestInfo | URL | undefined;
    globalThis.fetch = async (input) => {
      fetchedUrl = input;
      return Response.json({ items: [summary], page: 1, page_size: 20, total: 1 });
    };

    const result = await fetchExplore("speeches?page=1", parseSpeechPage);

    assert.equal(
      String(fetchedUrl),
      "http://api.example.test/api/explore/speeches?page=1",
    );
    assert.equal(result.items[0].speech_id, "speech-1");
  });
});
