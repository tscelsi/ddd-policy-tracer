# 05: Assessing policy alignment

**What to build:** Researchers can ask whether an organization's indexed
recommendation supports or advances a member's position, with that relationship
assessed separately from similarity of wording or stance.

**Blocked by:** 01: Planning exact and seed context; 03: Answering attributed
stance questions.

**Status:** resolved

- [x] Retrieve evidence for the member's position and the organization's
  recommendation as separate evidence requests.
- [x] Assess whether the recommendation supports or advances the position
  rather than equating topic overlap or similar phrasing with alignment.
- [x] Explain the relationship with citations to evidence from both sides.
- [x] Use only organization evidence available in the indexed corpus; when
  relevant material is absent, report the gap rather than inventing a
  recommendation.
- [x] Add completion-boundary tests that distinguish a relevant but
  non-supportive recommendation from one that advances the member's position,
  plus a no-evidence case.

## Resolution

Implemented on `agents/composable-retrieval-plans-integration` in commit
`156ccf4` and merged as `cbc22c5`. Focused completion tests (80) and targeted
Ruff and mypy checks passed on the updated branch; the merger reran the policy
alignment tests (4 passed). Broader test, lint, and type-check runs continue to
show unrelated pre-existing failures documented in the spec implementation
handoff.

