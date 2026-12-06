# 03: Answering attributed stance questions

**What to build:** Researchers can ask what position a person or organization
takes on a topic and receive an answer grounded in statements attributed to
their source and time.

**Blocked by:** 01: Planning exact and seed context.

**Status:** resolved

- [x] Retrieve evidence for the requested entity and topic using exact context
  and semantic targets from the plan.
- [x] Present a stance as an evidence-backed position attributed to its source
  and time, rather than as a timeless entity-to-topic fact.
- [x] Preserve meaningful changes, qualifications, and conflicts across
  sources instead of collapsing them into one position.
- [x] Cite the passages supporting each reported position.
- [x] Abstain or explain the evidence gap when the indexed corpus does not
  support a stance.
- [x] Add completion-boundary tests for a supported position, conflicting or
  time-varying positions, and insufficient evidence.

## Resolution

Implemented on `agents/composable-retrieval-plans-integration` in commit
`46a6fc1` and merged as `16de576`. After incorporating ticket 02, 37 focused
tests, Ruff, and focused mypy passed. The merger reran its focused checks (15
passed). Repository-wide mypy/Ruff and the broader completion suite still
report unrelated existing issues.

