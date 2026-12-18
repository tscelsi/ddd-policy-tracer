# Question families

This is the catalogue of the kinds of question the system should answer. Each
family is defined by the retrieval plan it needs, not by its wording: two
questions belong to the same family when they need the same plan shape and the
same kind of gold evidence.

Use it to decide which `family` a new evaluation case belongs to, and add to it
whenever a useful question does not fit an existing family. Terms in **bold**
are defined in [`GLOSSARY.md`](../GLOSSARY.md). How to
create and review cases is in
[`RETRIEVAL_EVALUATION_CASES.md`](RETRIEVAL_EVALUATION_CASES.md).

## How a family is described

| Field | Meaning |
|---|---|
| Status | **Core**: the system is built for it, and failures are regressions. **Capability gap**: in the evaluation set on purpose, reported apart from the core pass rate. **Not chunk retrieval**: needs another retrieval mechanism, so not in the chunk evaluation. **Future**: wanted, but not yet ready to evaluate. |
| Examples | Real or representative questions. |
| Expected plan | The **Expected Retrieval Plan**: scope, evidence lanes, and any other plan fields the case asserts. |
| Gold | What the gold evidence looks like: a flat set, or grouped by lane. |
| Missing | For capability gaps: what the system lacks today. |

Rules that apply to every family:

- Gold chunk IDs are conjunctive: every listed chunk is required in the top 10.
  For lane cases they are grouped by lane, and each group must appear in its
  own lane's results.
- Expected lanes are matched to extracted lanes by scope (resolved speakers
  plus date bounds), never by lane name.
- A case pins its own `reference_date`, so relative dates don't drift.
  "Lately" means the **Recent Period**, the 90 days up to the latest saved
  speech.
- Each family should have at least one **Confirmed Unanswerable Case**.
- Aim for about five approved cases per family.

## Core families

### Targeted lookup (`speaker`, `debate`, `retrieval`)

- **Examples:** "What reasons does Helen Haines give for supporting the Early
  Childhood Education and Care (Three Day Guarantee) Bill 2025?" "Which
  grassroots sporting clubs did Cameron Caldwell identify as seeking funding?"
- **Expected plan:** exact scope on the named speaker, bill, or speech. No
  lanes.
- **Gold:** flat set, usually one chunk.

### Stance lookup (`stance`)

- **Examples:** "Does Rick Wilson state support for or opposition to the Repeal
  Net Zero Bill 2025?"
- **Expected plan:** speaker scope, plus bill scope where a bill is named. No
  lanes.
- **Gold:** flat set containing the statement of position. The answer must
  attribute and date the **Member Position**.

### Comparison (`comparison`)

- **Examples:** "How do Helen Haines and Rick Wilson differ in their stated
  positions on the Repeal Net Zero Bill 2025?"
- **Expected plan:** one evidence lane per subject, each scoped to its
  speaker. Constraints that apply to every subject (a bill, a date range) are
  shared.
- **Gold:** grouped by lane.

### Chronology (`chronology`)

- **Examples:** "What housing criticisms does Richard Colbeck raise in July and
  later in October 2025?"
- **Expected plan:** one evidence lane per named period, each with its own date
  bounds. Speaker scope is shared when the question names one speaker.
- **Gold:** grouped by lane.

## Capability gap families

### Comparison across three or more subjects (`comparison-multi`)

- **Examples:** "How do Haines, Chaney and Steggall each describe the
  Environment Protection Reform Bill 2025?"
- **Expected plan:** one lane per subject, as in Comparison.
- **Gold:** grouped by lane.
- **Missing:** nothing known. Lanes are not limited to two, but no case has
  tested more than two yet.

### Recency (`recency`)

- **Examples:** "When was Sussan Ley's latest speech and what was it about?"
  "What has Larissa Waters said lately about climate risk?"
- **Expected plan:** speaker scope plus an ordering by most recent speech
  (`ordering: latest`), or the **Recent Period** as date bounds for "lately".
- **Gold:** flat set of chunks from the speaker's latest speech in the corpus
  (or the latest on the topic, when a topic is named).
- **Missing:** retrieval ranks by relevance only. The plan has no ordering by
  recency. A chunk's source document is a whole sitting day, so "latest
  speech" also needs speech identity from the speech parts.

### Position contradiction (`contradiction`)

- **Examples:** "Find contradictory statements from X on immigration." "Was X
  ever hypocritical on immigration?"
- **Expected plan:** speaker scope and topic. No lanes, because the question
  names no periods. A question that names the periods ("did X contradict in
  July what they said in March?") is a two-lane Chronology case.
- **Gold:** flat set of two or more chunks that are all required. The answer
  must date and attribute each statement, and describe a **Position
  Contradiction** without judging motive, even if the question says
  "hypocritical".
- **Missing:** no operation looks for statements that conflict. Relevance
  ranking tends to return statements that agree.

### Position shift (`shift`)

- **Examples:** "How has X's position on the gas reservation scheme changed
  over 2025?"
- **Expected plan:** speaker scope and topic. Lanes only when periods are
  named, as in Chronology.
- **Gold:** flat set, or grouped by lane when periods are named, with the
  statements before and after the **Position Shift**.
- **Missing:** as for Position contradiction. The answer must order the
  statements by date.

### Bill arguments (`bill-arguments`)

- **Examples:** "What were the main arguments for and against the Repeal Net
  Zero Bill 2025?"
- **Expected plan:** bill scope. No lanes for now: the answer sorts the
  retrieved passages into for and against.
- **Gold:** flat set with at least one chunk supporting and one opposing the
  bill. This conflicts with conjunctive gold when many members argued each
  side: any supporting chunk should do, not one particular chunk. Until there
  is a rule for open-ended gold (see Similarity discovery), draft cases list
  one representative chunk per side and say so in their review note.
- **Missing:** nothing required today. Relevance ranking may still crowd one
  side out of the top ten. A later improvement could scope a lane by stance,
  which lanes cannot do yet because they are scoped by speaker and date.

### Unsupported scope (`unsupported-scope`)

- **Examples:** "What did Coalition members say about energy prices?" "What
  did members of the House of Representatives say about housing lately?"
- **Expected plan:** the house or party constraint either applied, or
  reported as an unsupported filter. It must never be silently dropped. The
  corpus mixes both houses (Colbeck, Canavan, and Waters are senators).
  Party is the member's current party, so a member who changed party is
  found under the new one even for earlier statements.
- **Gold:** flat set from the requested house or party only.
- **Missing:** house and party are not filterable today.

### Page context (`page-context`)

- **Examples:** asked from a member's page, "What has this member said about
  childcare?" Asked from a speech page, "Find speeches similar to this one."
- **Expected plan:** page scope or a seed, as the page context role requires.
- **Gold:** flat set.
- **Missing:** the evaluation runner does not yet pass page context with a
  case.

## Not chunk retrieval

These questions are about what Parliament *did*, not what someone *said*, so
no ten chunks can answer them. They need another retrieval mechanism, such as
daily or sitting-day summaries alongside chunks, and their own evaluation.

### Period summary

- **Examples:** "What happened lately in the House of Reps?" "What did
  Parliament do this week?"
- **Likely source:** sitting day summaries over the **Recent Period**.

### Votes and divisions

- **Examples:** "How did X vote on the Repeal Net Zero Bill?" "Which bills
  were divided on last sitting week?"
- **Likely source:** divisions, which are stored but not chunked.

### Activity

- **Examples:** "Who spoke most about immigration this year?"
- **Likely source:** member activity figures.

## Future families

These come from the original research questions in
[`What questions are we trying to answer`](<What questions are we trying to answer:.md.md>).

### Similarity discovery

- **Examples:** "Find speeches similar to this one." "Do any other members
  have similar views to this?"
- **Blocker:** gold is open-ended. Any of many chunks could count, which
  conjunctive gold cannot express. Needs a scoring rule before cases are
  written.

### Opposing claims

- **Examples:** "Who makes opposite claims to the ones made in this speech?"
- **Blocker:** same as Similarity discovery, plus no operation for opposing
  claims.

### Party consensus

- **Examples:** "Does this member represent the same views as the rest of
  their party?"
- **Blocker:** party is not filterable, and "the party's view" is an aggregate
  over many members.

### Policy alignment and organisation stance

- **Examples:** "Given X opposes this bill on social housing, do any
  organisations have recommendations that support their stance?"
- **Blocker:** no organisation documents are indexed yet.

## Adding a family

1. Check that the question really needs a different plan shape or gold shape.
   A new wording of an existing family is a new case, not a new family.
2. Add a section here with Status, Examples, Expected plan, Gold, and (for gaps)
   Missing.
3. Add any new domain term to `GLOSSARY.md`.
4. Use the section's short name as the case's `family`.
