import { strict as assert } from "node:assert";
import { describe, it } from "node:test";
import { parsePreference, resolveTheme } from "../lib/theme";

describe("theme preference", () => {
  it("treats a missing or unknown stored value as system", () => {
    assert.equal(parsePreference(null), "system");
    assert.equal(parsePreference(undefined), "system");
    assert.equal(parsePreference("sepia"), "system");
    assert.equal(parsePreference("dark"), "dark");
    assert.equal(parsePreference("light"), "light");
  });

  it("follows the system setting only when set to system", () => {
    assert.equal(resolveTheme("system", true), "dark");
    assert.equal(resolveTheme("system", false), "light");
    assert.equal(resolveTheme("light", true), "light");
    assert.equal(resolveTheme("dark", false), "dark");
  });
});
