# Policy Document Ingestion and Analysis

This glossary defines the language used to acquire parliamentary sources and prepare their content for analysis.

## Hansard

**Hansard Proceedings Record**:
A dated record of proceedings published by the Australian Parliament. In this strategy, a record belongs to the House of Representatives (including the Federation Chamber) or the Senate.

**Discovered Document**:
A candidate proceedings record identified from an official source listing, before its content has been successfully acquired.
_Avoid_: NewSourceDocument

**Source Document Version**:
One successfully acquired snapshot of a proceedings record, including its transcript and source provenance. A later correction is a new version of the same record.

**Speech**:
A contribution by one primary speaker within a proceedings record. It may contain multiple ordered speech parts; text spoken by other speakers during an interjection is not part of that speech.

**Speech Part**:
An ordered segment within a speech, such as an initial contribution, continuation, or interjection.

**Document Chunk**:
A bounded text passage derived from one speech for analysis. Each chunk remains traceable to its speech and proceedings record.

**Chunk Excerpt**:
The text of one stored Document Chunk shown in a browse or evidence view. It is not the full speech or proceedings record.

**Current Analysis Version**:
The newest source version with successfully persisted chunks. Earlier chunk versions remain historical; a newly acquired version does not replace the current analysis version until its chunk batch is saved.

**Backfill**:
A deliberate discovery run over a wider historical date range than the routine correction lookback, used to recover missed proceedings records.

## Asking questions

**Exact-Match Scope**:
The speeches, members, and bills a user explicitly asserts that evidence must come from. Identities of the same kind are alternatives; different kinds must all hold.
_Avoid_: Exact-match context, filter (when user-asserted)

**Seed**:
A speech, passage, member, or bill that steers the search toward related evidence without restricting which evidence can be found.
_Avoid_: Seed context, hint

**Selected Passage**:
Text a user highlights within a speech. It is always a seed, and it can also be cited, because it stays traceable to its speech part.
_Avoid_: Quote, snippet

**Context Badge**:
One speech, member, bill, or selected passage a user has added to the chat, shown with its role as exact-match scope or seed.
_Avoid_: Chip, tag, context item
