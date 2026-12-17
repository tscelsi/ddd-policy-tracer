import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import {
  BILL_SORT,
  MEMBER_SORT,
  MEMBER_SPEECH_SORT,
  SPEECH_SORT,
  chooseSortOrder,
} from "../lib/sorting";

describe("chooseSortOrder", () => {
  it("keeps an order the list offers", () => {
    assert.deepEqual(chooseSortOrder(SPEECH_SORT, "interjections", "asc"), {
      sort: "interjections",
      direction: "asc",
    });
  });

  it("falls back to each list's default for a missing or unknown order", () => {
    assert.deepEqual(chooseSortOrder(BILL_SORT, "", ""), {
      sort: "speeches",
      direction: "desc",
    });
    assert.deepEqual(chooseSortOrder(SPEECH_SORT, "title", "sideways"), {
      sort: "date",
      direction: "desc",
    });
    assert.deepEqual(chooseSortOrder(MEMBER_SORT, "", ""), {
      sort: "name",
      direction: "asc",
    });
  });

  it("does not offer speaker order on one member's speeches", () => {
    assert.equal(chooseSortOrder(MEMBER_SPEECH_SORT, "speaker", "asc").sort, "date");
  });
});
