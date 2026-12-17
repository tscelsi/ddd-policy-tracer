---
Status: accepted
---

# Infer the page context role from the question's wording

Questions asked from the Ask sidebar carry the current speech, member, or bill page (and any selected passage) as Page Context. Whether that page acts as Exact-Match Scope, a Seed, or goes unused is inferred from the question's wording by the existing structured extractor, not assigned up front by the user. We chose this to keep user intervention minimal and to reuse the extractor that already separates scope from seed references. The trade-off is that a misread can silently change the evidence set, so every answer shows the role that was used, and the user can swap it with one click; only that swap sends a user-stated role, which then bypasses inference for the page.

## Considered Options

- **User-assigned context badges** with an exact/seed toggle per speech, member, bill, or passage, collected across pages. Rejected: precise, but makes users manage roles before every question.
