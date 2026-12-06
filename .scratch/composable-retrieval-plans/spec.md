Status: ready-for-agent

# Composable retrieval plans for context-aware questions

## Problem Statement

Researchers ask questions where a person, speech, or other reference can play
different roles. “What does X say in speech Y?” uses X and Y to limit the
evidence searched. “Find speeches similar to speech Y” uses Y as a starting
point for discovery, not as a filter on the candidate speeches. A question can
also combine both roles, as in “Does speaker X discuss topics similar to speech
Y?”

The current completion flow extracts metadata filters and runs hybrid search,
but it does not represent exact-match context and seed context as independent,
composable concepts. Treating every mentioned speech as an exact filter can
exclude the very related evidence the user wants. Conversely, treating an
explicitly scoped speech as only a semantic hint can return evidence from the
wrong document. Questions involving stance, comparison, chronology, or policy
alignment also need different evidence groupings and answer relationships.

## Solution

Interpret each question into a validated retrieval plan. The plan represents
**exact-match context**, **seed context**, and the requested **retrieval
operation** as separate dimensions:

- Exact-match context constrains candidate evidence to explicitly scoped
  speakers, documents, dates, or other supported entities.
- Seed context supplies a document, passage, or claim to search from, without
  restricting candidate identity.
- A plan can combine exact-match constraints and seed references.
- Operations describe the evidence task: targeted lookup, stance lookup,
  similarity discovery, comparison, chronology, or policy alignment.

The completion service validates and executes the plan through reusable
retrieval capabilities. Similarity plans use topic-relevant claims or positions
from their seed to find and assess candidate evidence; they do not treat the
seed document ID as a candidate filter unless the question also explicitly
scopes candidates to that document. Comparison and chronology plans preserve
separate evidence lanes. Answerability is checked across all operations, and
answers remain grounded in cited evidence.

## User Stories

1. As a researcher, I want to ask what a named person said about a topic, so
   that retrieval focuses on that person's evidence.
2. As a researcher, I want to ask what a person said in a named speech, so that
   both the speaker and the speech constrain the evidence.
3. As a researcher, I want to find speeches similar to a referenced speech, so
   that the referenced speech guides discovery without limiting candidates to
   itself.
4. As a researcher, I want to find evidence by one speaker that is similar to a
   separate seed speech, so that a question can combine an exact constraint
   with semantic context.
5. As a researcher, I want a speech or passage to be used as seed context when
   I ask for “similar” or “other” evidence, so that its ID is not accidentally
   applied as an exact candidate filter.
6. As a researcher, I want exact-match context and seed context represented
   independently, so that one question can use several references in different
   roles.
7. As a researcher, I want the system to ask which role I intend when a
   reference is genuinely ambiguous, so that materially different searches are
   not chosen silently.
8. As a researcher, I want supported exact filters applied before vector and
   lexical candidate limits, so that unrelated candidates do not crowd out
   evidence that satisfies my scope.
9. As a researcher, I want unsupported exact constraints surfaced explicitly,
   so that the system does not silently broaden my search.
10. As a researcher, I want to ask what stance a person or organization takes
    on a topic, so that the answer is based on relevant statements.
11. As a researcher, I want a stance attributed to its source and time, so that
    changed, qualified, or conflicting positions are not flattened into one
    timeless claim.
12. As a researcher, I want to find people or organizations with similar
    topic-specific claims or positions, so that the system distinguishes
    substantive similarity from shared vocabulary alone.
13. As a researcher, I want similarity assessed in relation to the relevant
    claim, stance, or reasoning, so that general writing style or broad topic
    overlap is not mistaken for agreement.
14. As a researcher, I want to compare two or more people or organizations, so
    that evidence for each is retrieved and presented separately.
15. As a researcher, I want to ask what arguments appeared at different times,
    so that chronological evidence remains associated with its date or period.
16. As a researcher, I want to distinguish similar positions from
    recommendations that support or advance a position, so that the answer
    describes the relationship I asked about.
17. As a researcher, I want recommendations retrieved separately from the
    position they are compared with, so that policy alignment is assessed from
    evidence on both sides.
18. As a researcher, I want each substantive answer claim supported by
    retrieved evidence, so that I can verify the response.
19. As a researcher, I want the system to disclose when evidence is missing or
    insufficient, so that it does not infer unsupported motives, polling, or
    positions.
20. As a researcher, I want an empty result under valid exact constraints to
    remain empty, so that the system does not silently retry with a broader
    search.
21. As a researcher, I want references such as “this speech” resolved from
    explicit request or conversation context, so that the intended seed or
    scope is used.
22. As a researcher, I want organization-related questions answered only from
    indexed organizational evidence, so that unavailable sources are not
    invented.
23. As an API caller, I want clarification represented separately from an
    answer, so that the client can ask the user to resolve ambiguity.
24. As an API caller, I want the existing citation and abstention behavior
    preserved, so that retrieval-plan changes do not weaken evidence
    provenance.
25. As an operator, I want failures to resolve or execute a requested
    constraint surfaced explicitly, so that the system cannot return a
    success-shaped answer from an unintended broad search.
26. As a maintainer, I want question interpretation tested separately from
    evidence retrieval and answer faithfulness, so that failures can be
    diagnosed at the appropriate boundary.

## Implementation Decisions

- Represent a question with a typed retrieval plan owned by the completion
  application layer. The plan contains a semantic target, exact-match
  constraints, seed references, exclusions, the requested operation or
  relationship, evidence requirements, and zero or more named evidence lanes.
- Exact-match constraints and seed references are independent collections.
  The plan may contain both, including an exact speaker constraint and a
  separate seed speech. A seed is not a candidate filter unless the question
  also explicitly assigns it that role.
- Interpret reference roles from the requested operation and wording. “In
  speech Y” or “what does X say in Y?” expresses scope; “similar to” or “other
  than Y” expresses seed-based discovery. If the role is ambiguous and changes
  the evidence set materially, return a clarification before retrieval.
- Use a structured-output question-plan interpreter behind a port. Treat its
  output as untrusted input: application code validates the plan, resolves
  named entities to stable identities, and rejects unsupported or contradictory
  constraints before execution. The interpreter does not produce SQL or access
  persistence directly.
- Unify plan interpretation with the existing metadata-filter extraction
  responsibility so that separate interpretation calls cannot disagree about
  the same speaker, date, or document reference.
- Keep retrieval operations composable rather than creating a separate
  end-to-end implementation for every wording. The initial operation families
  are targeted evidence lookup, stance lookup, similarity discovery,
  comparison, chronology, and policy alignment. Answerability is a
  cross-cutting outcome, not a retrieval operation.
- Use existing hybrid lexical and vector retrieval for candidate discovery.
  Apply exact-match constraints in both candidate-generation paths before
  candidate limits. Use seed context to identify relevant source evidence and
  formulate the semantic target for candidate search; do not add the seed ID
  to candidate filters by default.
- For similarity, assess candidate evidence against the requested
  topic-specific claim, stance, or reasoning. Do not treat vector proximity or
  shared topic terms alone as proof that positions are similar.
- For comparison and chronology, retrieve each lane independently and retain
  its identity, date range, and source provenance through synthesis. For policy
  alignment, retrieve the position and recommendation evidence separately and
  assess the requested support relationship rather than substituting topical
  similarity.
- Treat stance as an evidence-backed position attributed to an entity and a
  particular source/time. Do not introduce a timeless person-to-topic stance
  attribute or persistent stance profile as part of this feature.
- Preserve the existing completion response, citations, and abstention
  contract. Return a clarification when plan interpretation or entity
  resolution cannot safely proceed. Never drop unsupported constraints or
  retry a valid constrained search without its constraints.
- Enforce every constraint declared supported by the plan contract in all
  relevant retrieval paths. In particular, source-document filtering is needed
  for exact speech scope. Constraints unsupported by the current corpus or
  adapter must be surfaced rather than represented as successfully applied.
- Organization-related plans may search indexed organization evidence. This
  feature does not imply that organization documents absent from the corpus are
  available.

## Testing Decisions

- The primary seam is the existing completion request/use-case boundary, using
  a controlled plan interpreter and embedding/synthesis collaborators with a
  representative temporary SQLite corpus. Tests assert returned evidence and
  citations rather than private plan-building helpers.
- Include behavioral cases for exact scope, seed-only discovery, and a mixed
  plan. The mixed case must use a seed speech different from the target
  speaker's matching speech; it should fail if the seed ID is applied as a hard
  candidate filter.
- Verify that exact constraints reach both vector and BM25 candidate
  generation before candidate limits, while seed references guide search
  without restricting candidate identity.
- Cover multiple comparison/chronology lanes and ensure evidence remains
  associated with the correct person, source, or time period.
- Cover similarity versus policy-alignment questions with evidence that shares
  a topic but does not support the requested relationship, so the answer
  cannot equate topic overlap with agreement or support.
- Cover ambiguity, unknown references, unsupported constraints, no matching
  evidence, and provider failures. Verify clarification or abstention occurs
  without unfiltered retry or unsupported synthesis.
- Good tests assert observable plan effects, evidence selection, citations,
  and clarification/abstention behavior. Avoid tests coupled to LLM wording,
  internal helper structure, or SQL string formatting.
- Existing completion API tests and SQLite hybrid-retrieval tests are prior
  art. Extend those seams and use deterministic providers and a temporary
  corpus; do not require live LLM credentials, network access, or MongoDB.
- Evaluate the stages separately: plan interpretation against exact/seed/mixed
  examples, retrieval coverage per evidence lane, and final-answer faithfulness
  to the retrieved evidence.

## Out of Scope

- Adding new source corpora, organization-report ingestion, or a graph database.
- Persisting a global stance profile or inferring timeless positions for people
  or organizations.
- Similarity based solely on rhetorical style, writing voice, or general
  topical vocabulary.
- Autonomous tool-using agents, arbitrary SQL generation, or unvalidated
  retrieval filters generated by a model.
- Automatically relaxing exact constraints when retrieval returns too few or
  no results.
- Changing citation formatting, the public completion request shape, or the
  existing answer-generation provider configuration beyond what is necessary
  to interpret and execute a validated plan.
- Building a separate implementation for every natural-language template.

## Further Notes

- The supplied question examples include claim discovery, stance lookup,
  similar positions, and recommendation alignment. Existing retrieval
  evaluation cases also cover comparisons and chronology; both inform the
  operation families in this spec.
- The current SQLite retrieval path applies speaker and date filters. It does
  not currently enforce source-document or organization filters, and the
  declared bill-ID filter is not enforced by the SQL path. Implementation must
  either add support for a constraint before advertising it as supported or
  return an explicit unsupported-constraint outcome.
- The agreed testing seam is the completion request/use-case boundary, with
  lower-level adapter assertions retained only where needed to verify
  pre-candidate-limit filtering.
