Status: ready-for-agent

# Claim search and stance over time

Decision record: ADR 0002 (extract claims in the background, label stance at question time).

## Problem Statement

People want to know what was claimed in Parliament about a topic, who claimed it, and how positions moved. Today Ask returns at most ten passages chosen by relevance, so a question about change over time can miss the claims that show it. "Stance on net zero" also mixes different things, such as the goal, a bill, and the government's plan, and an answer that blends them can report a change that never happened. There is no way to see the underlying claims and judge for oneself.

## Solution

A claim search page lists quoted claims for a natural-language question, filtered by speaker, party, date, kind, context and stance, on a timeline. It shows how the question was read, and the reader can change any filter. Stance is shown per context, so a member can support a goal and oppose a plan. A short written summary is built only from the claims on screen, each point cited. Ask later uses the same claims for its answers.

## User Stories

1. As a researcher, I want to search claims with a plain question, so that I don't need to know the filters first.
2. As a researcher, I want to see how my question was read, so that I can spot a wrong interpretation.
3. As a researcher, I want to change any filter the system chose, so that I can correct or widen the search.
4. As a researcher, I want every claim shown as an exact quote, so that I can trust what was said.
5. As a researcher, I want each claim to show its speaker, party, date and house, so that I can attribute it.
6. As a researcher, I want to open the full speech at the quoted words, so that I can read the claim in context.
7. As a researcher, I want to find a claim even when its words don't name the topic, so that "this policy" still leads me to net zero.
8. As a researcher, I want to filter by party as it was on the day, so that members who changed party are counted correctly.
9. As a researcher, I want to filter by kind of claim, so that I can separate promises from criticism.
10. As a researcher, I want reported views hidden by default, so that a member isn't shown as holding a view they were describing.
11. As a researcher, I want to include reported views when I choose, so that I can study how members describe each other.
12. As a researcher, I want a broad topic split into contexts, so that I can tell the goal from the plan.
13. As a researcher, I want my own context used when my question names one, so that I'm not shown unrelated contexts.
14. As a researcher, I want to edit or add a context, so that I can ask about the exact thing I care about.
15. As a researcher, I want stance shown per context, so that opposing a plan isn't read as opposing its goal.
16. As a researcher, I want stated and implied stances marked apart, so that I can weigh them differently.
17. As a researcher, I want to see the conditions attached to a position, so that qualified support isn't flattened.
18. As a researcher, I want a timeline of claims per context, so that I can see when a position moved.
19. As a researcher, I want movement described as reversed, qualified, steady or too little evidence, so that I get a plain reading I can check.
20. As a researcher, I want to know whether a new position was repeated or rests on one claim, so that I don't over-read it.
21. As a researcher, I want a move in emphasis reported separately, so that talking about something else isn't called a change of stance.
22. As a researcher, I want to see whether a member moved with their party, so that I can tell individual from party-wide change.
23. As a researcher, I want to ask how a party's plan changed, so that I can follow a policy and not only a person.
24. As a researcher, I want to ask who holds a position, so that I can find every member on one side.
25. As a researcher, I want to know how many speeches were searched and how many claims matched, so that I can judge completeness.
26. As a researcher, I want to be told when evidence is too thin, so that silence isn't read as no change.
27. As a researcher, I want a written summary that cites claims on screen, so that I can check each point.
28. As a researcher, I want the summary to follow my filters, so that it describes what I'm looking at.
29. As a researcher, I want no claims about motive, so that the record isn't turned into speculation.
30. As a researcher, I want to browse by subject, so that I can discover related claims.
31. As a researcher, I want a repeated question answered quickly, so that I can explore.
32. As an operator, I want to extract claims for a subset of speeches, so that I can test cheaply.
33. As an operator, I want an interrupted run to resume, so that I don't pay twice.
34. As an operator, I want failed speeches recorded and retried, so that gaps are visible.
35. As an operator, I want corrected speeches re-extracted, so that claims match the record.
36. As an operator, I want each claim to name its prompt and model version, so that I can compare and replace versions.
37. As an operator, I want a run to stop if the provider keeps failing, so that a bad key doesn't mark every speech as failed.
38. As a maintainer, I want extraction scored against reviewed speeches, so that prompt changes are measured.
39. As a maintainer, I want stance scored apart from extraction, so that I know which stage failed.
40. As a maintainer, I want movement rules in plain code, so that they can be tested without a model.

## Implementation Decisions

### Claim extraction (background)

- Extraction reads saved speech parts, not chunks. Only the main speaker's own parts can yield claims. Interjections are shown to the model as context.
- Notices, visitor welcomes and speeches with no recorded speaker are skipped.
- Code splits a speech into numbered sentences, keeping each sentence's position in its part. Speeches over 12,000 characters are split into sections at paragraph breaks.
- An extractor port takes one section and returns claim drafts: first and last sentence number, restatement, kind, voice, holder of a reported view, and subjects. The first adapter uses the OpenAI chat API with a strict schema, matching the existing answer generator.
- Code cuts the quote. Drafts are rejected and counted when their numbers are unknown or reversed, cross from one part to another, or cover more than five sentences.
- The extractor is given the speaker's name and party, because "we" and "this government" need them. The stance labeller is not.
- One speech is the unit of work. Its claims and its run record are saved together or not at all. A speech is skipped when the same extractor version has completed the same text.
- The extractor version combines the model name with a hash of the prompt and schema, so changing either creates a new version.
- When a speech completes, its earlier claims stop being current. Claims whose speech no longer exists also stop being current.
- An operator command extracts by phrase, by speech, and up to a limit, with several speeches in progress at once. It stops after ten consecutive failures.

### Storage

- New tables in the existing SQLite database: claims, claim subjects, claim-to-subject links, extraction runs, claim embeddings, a claim keyword index, stance statements, claim assessments, and later claim links.
- Claims copy in the date, talker, party on the day, house, chamber and bills, so filters apply before search.
- Subjects are matched ignoring case and spacing.
- Claim links (contradicts, same argument, responds to) are designed but not built until extraction passes its bars.

### Claim search

- Embed the restatement with the existing embedding model. Index quote and restatement for keyword search.
- Apply filters before ranking, as chunk retrieval does. Return everything above a relevance threshold instead of a fixed top ten, with counts of claims matched and speeches searched.
- Extend the existing filter extraction to return party, kind and an optional statement, instead of adding a second interpreter.

### Stance (question time)

- Use the statement in the question when there is one. Otherwise propose two to five from the claims found, each a goal, a measure or someone's handling. Reuse a saved statement when one matches.
- Label claims in batches of about 20, from the quote, restatement, neighbouring sentences and debate title, without speaker or party. Record whether the claim speaks to the statement, the stance, whether it is stated or implied, any condition and the main reason.
- Save assessments per claim, statement and labeller version. Later questions label only what is missing.
- Movement is pure code over dated own-voice, stated assessments within one statement. One further model call describes the difference on either side of a candidate change.
- The existing answer synthesizer and its citation checks write the summary, through a small adapter from claims to its evidence type.

### Interface

- One claim search endpoint returns the reading of the question, contexts with counts, claims, movement, and coverage. The page follows the agreed mock-up.

## Testing Decisions

- Good tests assert what a caller can observe: claims stored, skipped speeches, reports, search results, movement. They do not assert prompt wording or private helpers.
- Seam 1, extraction: the extract-claims use case, with a fake extractor and a real temporary SQLite database holding speech parts. It covers quoting, rejection, resuming, versioning, corrections and failures.
- Seam 2, questions: the claim search use case, with fake model adapters and a temporary database. It covers filters, contexts, saved assessments, movement and coverage.
- The model adapters get narrow tests for the request schema and response validation, as the answer generators have now.
- Movement rules are tested directly as a pure function, because their cases are many and need no setup.
- Prior art: the answer generator tests, the hybrid retrieval tests on temporary databases, and the Hansard repository tests.
- Quality is measured apart from the unit tests, on reviewed net zero speeches: 90% of policy claims found, 85% of extracted items really claims, 95% of restatements keeping the meaning, 95% of voices right, and 0.80 macro F1 on stated stance. A second, unseen set confirms the prompt before the full corpus is extracted.

## Out of Scope

- A knowledge graph store, and filling claim links.
- Using votes as evidence of stance, and the fix to vote-to-member matching, which is separate work.
- Claims from organisation documents and committee submissions.
- Hansard before February 2024.
- Any stance stored against a member, and any score of consistency or sincerity.
- Training or fine-tuning a model.

## Further Notes

- The older rule-based and Ollama claim files in the data folder include headings as claims. They are not reused.
- Estimated cost is about $3 for the net zero speeches and $45 for the whole corpus, or half that in batch mode, which is not built. This assumes the density in the first ten drafted speeches (187 claims in about 40,000 characters), which points to roughly 45,000 net zero claims and 700,000 overall. The net zero run will replace these estimates.
- Question Time is missing from the saved speeches: the parser skips question and answer elements. In nine sampled sitting days it held about 13% of the text. Ministers' answers matter for stance, so this should be fixed before the whole corpus is extracted (ticket 09).
- Order: test extraction on 60 net zero speeches, extract the rest of the net zero speeches, build stance labelling, then extract the corpus and build the page.
