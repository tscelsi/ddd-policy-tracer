# 01: Planning exact and seed context

**What to build:** Researchers can ask questions that scope evidence to an
exact speaker or speech, discover evidence from a seed speech without filtering
candidates to that speech, or combine both roles in one question.

**Blocked by:** None (can start immediately).

**Status:** resolved

- [x] Interpret exact-match context and seed context as independent parts of a
  validated retrieval plan.
- [x] Resolve exact speaker and source-document references to stable identities
  and apply them to both vector and lexical candidate generation before
  candidate limits.
- [x] Support seed-only discovery without applying the seed document ID as an
  exact candidate filter.
- [x] Support mixed plans, such as constraining candidates to speaker X while
  using speech Y as the semantic seed.
- [x] Ask for clarification when reference roles or identities are ambiguous
  and materially change the evidence searched.
- [x] Surface unsupported constraints explicitly; do not silently drop them or
  retry a constrained search without its constraints.
- [x] Verify exact, seed-only, and mixed behavior through the completion
  request/use-case boundary with a controlled plan interpreter and a temporary
  SQLite corpus; preserve citations and existing answer/clarification
  contracts.

## Resolution

Implemented on `agents/composable-retrieval-plans-integration` in commit
`1204a94` and merged as `a03926b`. The focused ticket tests, Ruff, and focused
mypy checks passed. One broader API test still fails because the response
doesn't include the expected `Server-Timing` header; this failure is outside
the ticket behavior.

