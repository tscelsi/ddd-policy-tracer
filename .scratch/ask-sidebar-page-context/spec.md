Status: ready-for-agent

# Ask sidebar with page context

## Problem Statement

Researchers browse speeches, members, and bills, but asking a question about
what they are looking at means leaving the page for the Ask view and restating
the speech, member, or bill by name. The extractor then has to resolve that
name again, which can trigger clarifications ("which Alex Smith?") for
something the researcher was already looking at. References such as "this
speech" or "this member" point at nothing, so they cannot be used at all.

The completion backend already separates **Exact-Match Scope** from **Seeds**,
but it only infers them from typed names. A researcher cannot say "find
speeches like this one" from the speech itself, and cannot ask about a passage
they are reading without copying it into the question.

## Solution

A collapsible Ask sidebar sits beside every browse page and keeps its
conversation as the researcher moves around and reloads. On a speech, member,
or bill page, that page is included with the question by default as
**Page Context**, shown as one dismissible line above the composer ("Using
this page: …"). The researcher can also highlight text in a speech and add it
to the question as a **Selected Passage**.

The researcher just asks. The question's wording decides the
**Page Context Role**: "what did they say in this speech" uses the page as
Exact-Match Scope, "who else argues like this" uses it as a Seed, and an
unrelated question leaves it unused. After the answer, the search filters row
says how the page was used and what any seed contributed, and one click swaps
the role and reruns the question. Each question remembers the page it was
asked from, so reruns and corrections stay tied to that page even after the
researcher navigates elsewhere.

See ADR 0001 (infer the page context role from wording) for why roles are
inferred rather than assigned up front.

## User Stories

1. As a researcher, I want an Ask sidebar on every browse page, so that I can ask questions without leaving what I am reading.
2. As a researcher, I want to collapse and expand the sidebar, so that it does not crowd the page when I am only browsing.
3. As a researcher, I want the sidebar's conversation to persist as I move between speeches, members, and bills, so that I do not lose earlier answers.
4. As a researcher, I want the conversation to survive a page reload, so that an accidental refresh does not wipe my work.
5. As a researcher, I want a closed tab to start a fresh conversation, so that old sessions do not accumulate.
6. As a researcher, I want the speech, member, or bill page I am on to be included with my question automatically, so that I do not have to restate what I am looking at.
7. As a researcher, I want to see which page will be included before I send, so that I know what the question will be about.
8. As a researcher, I want to dismiss the page context with one click, so that I can ask a question unrelated to the page.
9. As a researcher, I want no page context on browse lists and the overview, so that only a specific speech, member, or bill is ever included.
10. As a researcher, I want "what did they say in this speech about X" to use only that speech as evidence, so that my answer is scoped to what I am reading.
11. As a researcher, I want a speech used as scope to cover only its main speaker's parts, so that interjections by other members are not attributed to the speaker.
12. As a researcher, I want "what has this member said about X" on a member page to be limited to that member, so that I do not have to type their name.
13. As a researcher, I want "what was argued about X on this bill" on a bill page to be limited to speeches on that bill, so that I do not have to type the bill's title.
14. As a researcher, I want "find speeches like this one" to search for related speeches elsewhere, so that the page guides discovery instead of filtering to itself.
15. As a researcher, I want a speech used as a seed to be excluded from its own results, so that I get other speeches, not the one I am reading.
16. As a researcher, I want "who argues like this member on housing" to exclude that member's own speeches, so that I find other people.
17. As a researcher, I want a bill used as a seed to still allow speeches on that bill in the results, so that related arguments within the bill's debate are not hidden.
18. As a researcher, I want a seed to use only the parts of the page relevant to my question, so that a long speech about many topics does not dilute the search.
19. As a researcher, I want an unrelated question asked from a page to ignore that page, so that page context never distorts a question about something else.
20. As a researcher, I want typed constraints such as dates or other members to still apply alongside the page context, so that I can narrow a question further in words.
21. As a researcher, I want a clarification when my wording makes the page's role genuinely ambiguous and the evidence would differ, so that the system does not silently choose.
22. As a researcher, I want to highlight text in a speech and add it to my question, so that I can ask about a specific passage.
23. As a researcher, I want "is this claim accurate?" about a selected passage to treat the passage as the subject, quoted and citable, so that the answer addresses that passage directly.
24. As a researcher, I want "who else argued this?" about a selected passage to use it as a seed, so that I find similar arguments elsewhere.
25. As a researcher, I want a selection that runs across speech parts to be trimmed to the part where it started, so that a passage is always attributed to one talker.
26. As a researcher, I want to be able to select an interjection, so that I can ask about what an interjector said, attributed to them.
27. As a researcher, I want long selections capped at about 2,000 characters with a visible notice, so that I know the passage was shortened.
28. As a researcher, I want to remove a selected passage before sending, so that I can change my mind.
29. As a researcher, I want each answer's filters row to say how the page was used (Only from, Like, or not used), so that I can see whether my wording was understood.
30. As a researcher, I want the filters row to say how many passages each seed contributed, so that I can judge how much the seed shaped the answer.
31. As a researcher, I want to be told when a seed had no indexed passages, so that I understand why an answer abstained.
32. As a researcher, I want one click to swap the page's role between Only from and Like, so that I can fix a misread without rephrasing.
33. As a researcher, I want a swap to rerun the question with the role I chose, so that inference does not pick the same role again.
34. As a researcher, I want a page marked not used to offer Only from and Like, so that I can bring the page in after the fact.
35. As a researcher, I want the original answer kept when I swap or correct, so that I can compare the two.
36. As a researcher, I want each message to show the page it was asked from, so that answers stay understandable after I navigate away.
37. As a researcher, I want reruns, corrections, and clarification replies to use the page the question was asked from, so that they do not silently switch to the page I am on now.
38. As a researcher, I want new questions to pick up the page I am currently on, so that the sidebar follows my browsing.
39. As a researcher, I want the existing clarification and Correct filters flows to keep working in the sidebar, so that nothing I rely on in Ask is lost.
40. As a researcher, I want Correct filters to change only the filters taken from my typed words, so that a correction does not undo the page's role.
41. As a researcher, I want the existing full-width Ask view to show the same conversation, so that I can read long answers comfortably.
42. As a researcher, I want citations in sidebar answers to show speaker, date, house, and chamber as they do today, so that provenance is unchanged.
43. As an API caller, I want page context to be an optional, separate field on the completion request, so that existing clients keep working unchanged.
44. As an API caller, I want page context to identify a speech, member, or bill by stable ID, so that no name resolution is needed for it.
45. As an API caller, I want to state the page's role explicitly, so that a rerun can bypass inference for the page only.
46. As an API caller, I want the response to report the role used, whether it was inferred or stated, and each seed's passage count, so that clients can show and correct it.
47. As an API caller, I want an unknown speech, member, or bill ID rejected as an input error, so that a stale page cannot silently broaden a search.
48. As an API caller, I want a selected passage whose text does not match its stored speech part rejected, so that citations cannot be forged by the client.
49. As an operator, I want logs to record the page context type and role without the passage text, so that behaviour can be diagnosed without logging content.
50. As a maintainer, I want page-context interpretation tested through the completion use case against a real indexed store, so that role, exclusion, and citation behaviour are verified together.

## Implementation Decisions

### Domain language

- New and changed terms are in `GLOSSARY.md`: Page Context, Page Context Role, Exact-Match Scope, Seed, Selected Passage, Debate. A Speech covers only its main speaker's speech parts. ADR 0001 records why roles are inferred from wording with a one-click override.

### Completion request and response contract

- The completion request gains an optional `page_context` field, separate from the existing clarification and correction `context`. It holds:
  - `kind`: `speech`, `member`, or `bill`.
  - `id`: the stable speech ID, talker ID, or bill ID used by the browse pages.
  - `passage` (optional): the speech part's source document ID, the start and end character offsets within that part, and the selected text.
  - `role` (optional): `scope` or `seed`. When present it skips inference for the page only; typed constraints are still extracted.
- The page context is resolved server-side: an unknown speech, talker, or bill ID returns HTTP 400. Labels shown in answers come from stored metadata, never from the client.
- The completion response gains a `page_context_usage` field. It is null when no page context was sent, and null on clarification responses. Otherwise it holds:
  - the canonical page label,
  - the role used: `scope`, `seed`, or `unused`,
  - whether that role was `inferred` or `stated`,
  - for a seed, the number of seed passages it contributed,
  - the selected passage's role (`subject` or `seed`), if one was sent.
- `applied_filters` keeps reporting only constraints taken from the typed text. Page scope is reported in `page_context_usage`, so Correct filters never edits it.

### Interpretation

- The single structured extraction call that already yields filters, document references, seeds, and evidence lanes also receives the page context's kind and canonical label, and returns the page's role (`scope`, `seed`, or `unused`) and, if a passage was sent, its role (`subject` or `seed`). Interpretation stays in one call so filters and page role cannot disagree.
- References such as "this speech", "this member", "they", and "this bill" bind to the page context. The extractor must not also emit the page entity as a typed speaker, bill, or document reference.
- If the role is ambiguous and the evidence set would differ materially, the existing clarification path is used before retrieval.
- A stated `role` replaces only the page role. The passage role is always inferred.
- If a typed constraint contradicts page scope in the same dimension (for example, page scope is member A and the question names member B as the speaker), the request returns a clarification rather than an empty AND.

### Retrieval plan

- Page scope adds to the plan's Exact-Match Scope:
  - speech: the source document IDs of the main speaker's speech parts for that speech ID,
  - member: the talker ID,
  - bill: the bill ID.
  Each is combined with typed constraints using the existing rules: the same kind is an alternative, different kinds are ANDed.
- A page seed is resolved the same way the existing speech seed is: search within the seed's own evidence for the passages most relevant to the question, and use them as the semantic target.
  - A speech seed excludes that speech's source documents from candidates.
  - A member seed excludes that talker's evidence from candidates. This needs a talker exclusion in the retriever, applied to both vector and lexical candidates before candidate limits, like the existing source-document exclusion.
  - A bill seed excludes nothing.
  - If the same entity is also in typed scope, it is not excluded.
- A seed with no indexed passages abstains with the existing "seed has no indexed passages" reason, and usage reports zero passages.
- A speech ID resolves to source documents through the stored speech parts: those sharing the speech ID whose talker is the main speaker, meaning the talker of part sequence 0. A retriever port method is added for this lookup.

### Selected Passage

- The backend verifies that the passage text equals the stored speech part's text at the given offsets, and rejects it with HTTP 400 otherwise. The cap is 2,000 characters.
- As a subject, the passage is added to the synthesis evidence as a citable evidence item with its own stable identity derived from the speech part and offsets. Its citation label is built from the stored speech part metadata, like any retrieved chunk. It is not subject to the retrieval limit.
- As a seed, the passage text is the semantic target directly. Its speech part is excluded from candidates.
- A passage is never Exact-Match Scope.

### Frontend

- A collapsible Ask sidebar is added to the dashboard layout. It holds one conversation in a client-side provider that is persisted to session storage, so it survives navigation and reload but not a closed tab. The full-width Ask view renders the same conversation.
- The conversation logic that is now in the Ask page (search threads, clarification and correction continuation, request building, response parsing) moves into a framework-free conversation module: a pure state reducer plus request and response functions. The sidebar and the full-width view both render from it.
- Speech, member, and bill detail pages register their page context (kind, ID, display label) with the provider. Browse lists and the overview register none. Leaving a page clears it.
- The composer shows "Using this page: <label>" with a dismiss control. Dismissal lasts until the next page change.
- On speech pages, each rendered speech part carries its source document ID. When the selection is non-empty, an "Add selection to question" control appears. The selection is trimmed to the part where it started and capped at 2,000 characters, with a notice when trimmed. The composer shows the added passage with a remove control.
- When a question is sent, its page context and passage are frozen onto that search. Swaps, corrections, and clarification replies reuse the frozen context.
- Answers show `page_context_usage` in the existing Search filters row: "This speech: used as Only from" (or "Like" or "not used"), the seed passage count, and a flag for a seed with no indexed passages. Swap controls offer the other roles, and each swap appends a rerun with the stated role.

## Testing Decisions

- Good tests exercise external behaviour through the highest seam: given a question, page context, and an indexed store, assert which evidence is cited, what is excluded, and what usage is reported. They do not assert prompt text, internal plan fields, or component structure.
- **Seam 1, backend: the completion use case.** Run the completion service with a controlled plan interpreter, a fixed embedder, and a real SQLite retriever over a temporary indexed store, as in the existing retrieval plan tests. Cover:
  - speech, member, and bill scope,
  - speech, member, and bill seed exclusion rules,
  - main-speaker-only speech scope,
  - unused page context,
  - a stated role bypassing inference,
  - typed versus page-scope conflict clarification,
  - passage as subject (cited with stored provenance) and as seed,
  - forged passage rejection,
  - a seed with no indexed passages.
- **Seam 1a, HTTP contract.** Extend the existing completion API tests with stubs for request validation (kinds, roles, passage cap, unknown IDs giving 400) and serialisation of `page_context_usage`, including null on clarifications and absent page context.
- **Seam 2, frontend: the conversation module.** Pure node tests, in the style of the existing completion library tests, for:
  - request bodies with frozen page context,
  - role-swap reruns sending a stated role,
  - clarification and correction continuations reusing the frozen context,
  - response parsing of `page_context_usage`,
  - selection trimming and capping,
  - session storage round-trip.
- No component or end-to-end browser tests are added. The repository has none for the frontend, and the behaviour lives in the module above.

## Out of Scope

- Collecting context from several pages into one question. Only the current page is used.
- User-assigned roles before asking. Context badges were considered and rejected; see ADR 0001.
- A stated role for the selected passage. Its role is always inferred.
- More than one selected passage per question.
- Page context from browse lists, the overview, or search results.
- Server-side conversation storage or sharing conversations.
- Streaming answers or staged progress.
- Multi-turn follow-ups that build on previous answers. Each question is still an independent search.

## Further Notes

- Builds on the composable retrieval plans spec in `.scratch/composable-retrieval-plans/`, which introduced exact-match and seed roles from typed references.
- Chunks are keyed by speech part (`{talker_id}_{part_id}`), not by speech, which is why the speech-to-source-document lookup is needed.
- Including the page by default makes the `unused` role important. Interpretation evaluation cases should include unrelated questions asked from a page.
