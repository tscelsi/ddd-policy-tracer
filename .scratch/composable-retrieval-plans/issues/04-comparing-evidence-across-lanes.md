# 04: Comparing evidence across lanes

**What to build:** Researchers can compare people or trace arguments across
documents and time periods while keeping each group's evidence distinct.

**Blocked by:** 01: Planning exact and seed context.

**Status:** resolved

- [x] Represent each comparison subject or chronology period as a distinct
  evidence lane in the retrieval plan.
- [x] Retrieve evidence independently for each lane so that one subject or
  period cannot crowd out another before candidate limits.
- [x] Preserve each lane's identity, source provenance, and date context
  through answer synthesis.
- [x] Make missing evidence for a lane visible; do not infer a comparison side
  from evidence belonging to another lane.
- [x] Cite evidence for each comparison or chronological claim.
- [x] Add completion-boundary tests for multi-person comparison, multi-period
  chronology, and a query with an empty lane.

## Resolution

Implemented on `agents/composable-retrieval-plans-integration` in commit
`47387b4` and merged as `2b450b3`. After integrating tickets 02 and 03, 61
focused tests, Ruff, and focused mypy passed. The merger reran its focused
checks (25 passed).

