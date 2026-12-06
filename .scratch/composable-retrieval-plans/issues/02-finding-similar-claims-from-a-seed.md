# 02: Finding similar claims from a seed

**What to build:** Researchers can find evidence with claims, positions, or
reasoning similar to the topic-relevant material in a seed speech, without
mistaking broad topic overlap for substantive similarity.

**Blocked by:** 01: Planning exact and seed context.

**Status:** resolved

- [x] Use the seed and any requested topic to identify the relevant claim or
  position for comparison.
- [x] Search candidate evidence outside the seed speech, applying any separate
  exact-match constraints from the retrieval plan.
- [x] Assess similarity in relation to the requested claim, stance, or
  reasoning; do not treat shared vocabulary or vector proximity alone as proof
  of similarity.
- [x] Explain the relationship using retrieved source evidence and citations.
- [x] Return an evidence gap or abstain when no candidate supports the requested
  relationship.
- [x] Add completion-boundary tests where candidates share a topic but express
  materially different positions, and where the seed itself must not be
  returned as its own match.

## Resolution

Implemented on `agents/composable-retrieval-plans-integration` in commit
`8301f2c` and merged as `d0db0ff`. The focused suite passed (22 tests), and
Ruff and mypy passed. The broader completion suite still has unrelated
structured-output failures and the pre-existing API `Server-Timing` failure.

