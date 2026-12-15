import { strict as assert } from "node:assert";
import { afterEach, describe, it } from "node:test";
import {
  fetchExplore,
  parseChunk,
  parseChunkPage,
  queryString,
} from "../lib/explore";

const chunk = {
  chunk_id: "chunk-1",
  source_id: "hansard",
  source_document_id: "record-1",
  chunk_index: 0,
  chunk_text: "A stored speech passage.",
  published_at: "2025-02-12T00:00:00",
  speaker_name: "Alex Example",
  talker_id: "speaker-1",
  party: "Example Party",
  electorate: null,
  house: "hor",
  chamber: "main",
  bill_ids: ["bill-1"],
  debate_category: "BILLS",
  debate_titles: ["Example Bill"],
  speech_part_type: "speech",
  speech_id: "speech-1",
};

describe("chunk browser API contract", () => {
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

  it("parses chunk metadata and paginated result shapes", () => {
    assert.deepEqual(parseChunk(chunk), chunk);
    assert.deepEqual(
      parseChunkPage({ items: [chunk], page: 1, page_size: 20, total: 1 }),
      { items: [chunk], page: 1, page_size: 20, total: 1 },
    );
    assert.throws(() => parseChunk({ ...chunk, bill_ids: "bill-1" }), /invalid bill_ids/);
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
      return Response.json({ items: [chunk], page: 1, page_size: 20, total: 1 });
    };

    const result = await fetchExplore("chunks?page=1", parseChunkPage);

    assert.equal(
      String(fetchedUrl),
      "http://api.example.test/api/explore/chunks?page=1",
    );
    assert.equal(result.items[0].chunk_id, "chunk-1");
  });
});
