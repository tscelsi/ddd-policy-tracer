Status: ready-for-human

# Replacing LLM metadata-filter extraction with lighter strategies

## Goal

Extract metadata filters without one large LLM call per question, at roughly the
LLM's quality on the evaluation set (dates: precision 0.97, recall 0.88), and
call a model only for the questions that need one.

## Approach: one pipeline per filter, a fallback only when needed

`CompositeMetadataFilterExtractor` already lets each field have its own
strategy. A strategy answers or defers. `FirstAnswerStrategy` chains cheap
strategies before costlier ones. The composite calls its fallback extractor only
when some field is unanswered. So each field moves off the LLM independently,
and the large LLM call disappears for a question once every field of that
question is answered without it.

Per field, the order to try is: rules, then a small local model (Ollama), then
the current LLM.

## Phase 1: dates (this change)

`RuleBasedDateStrategy` v2:

- Grammar: days in every common form (ISO, D/M/Y, "3rd of December", "the
  twenty-fifth of November", "March 4, 2026"), months with or without a year,
  month spans ("January-March 2025"), early/mid/late months, the first or last
  week of a month, quarters, halves, early/late years, Australian seasons and
  financial years, rolling and calendar relative periods, and "this year".
  Misspelled months before a year and all-lowercase questions are read as well.
- Search-window gates. These periods are dropped as topic: periods inside
  quotations; negated periods ("not 2024", "ignoring"); hypotheticals ("if ...
  had passed in 2025"); noun modifiers ("the 2024-25 Budget", "the 26 January
  date debate"); periods ending before the corpus starts; "recently" when it
  describes something other than the speaking; and background sentences before
  the question.
- Anchors: "since/after/before the (2025) election" resolve from a table of
  federal election days.
- Deferral: the strategy defers on chronology and comparison wording, unknown
  event anchors ("since the budget"), vague periods ("mid-2025", "two years
  ago"), follow-up corrections, and any time word left unexplained after
  parsing. Deferring sends the question to the fallback instead of guessing.

`OllamaDateStrategy` asks a small local model for `date_from`/`date_to` only,
with the same conventions, and defers on malformed or contradictory output.

### Results (dates dimension)

| Set | Strategy | acc | P | R | Deferred to fallback |
|---|---|---|---|---|---|
| Main, 160 cases (rules tuned on it) | LLM (replayed from the 21 Dec report) | 0.93 | 0.97 | 0.86 | all |
| | rules v2 alone | 0.99 | 1.00 | 0.95 | 21 (13%) |
| | rules v2 + LLM fallback (replayed) | 0.99 | 1.00 | 0.97 | 21 (13%) |
| Holdout A, 47 cases | rules v1 | 0.53 | 0.59 | 0.66 | |
| | rules v2, first run | 0.94 | 0.92 | 0.94 | |
| Holdout B, 35 cases (written after A was used) | rules v2, first run | 0.89 | 0.94 | 0.86 | |
| | rules v2 after fixing B's misses | 1.00 | 1.00 | 1.00 | 4 (11%) |

The first-run holdout numbers are the honest estimate for unseen phrasing:
about P 0.92-0.94 and R 0.86-0.94, close to the LLM's 0.97 / 0.88. Both holdouts
have since been used to fix rules, so they are no longer blind. The next check
needs fresh questions, ideally real user questions from logs.

Most deferrals on the main set are comparison and chronology questions. Those
need evidence lanes, which only the LLM extracts today, so the fallback is
called for them anyway.

### Not yet measured (needs a machine with Ollama and the OpenAI key)

```bash
# Small dates-only model, alone and behind the rules (default qwen2.5:3b)
OLLAMA_DATES_MODEL=qwen2.5:3b uv run python scripts/evaluate_metadata_filters.py \
  --strategy small-dates --strategy rules+small-dates --dimension dates

# The LLM on the holdouts, to compare like for like
uv run python scripts/evaluate_metadata_filters.py --fixture scripts/metadata_filter_holdout_dates.json \
  --strategy llm --strategy rules --dimension dates
uv run python scripts/evaluate_metadata_filters.py --fixture scripts/metadata_filter_holdout_b_dates.json \
  --strategy llm --strategy rules --dimension dates

# Rules with the LLM as fallback, without calling the LLM again
uv run python scripts/evaluate_metadata_filters.py --replay logs/metadata_filter_eval/<report>.json \
  --strategy replay --strategy rules --strategy rules+replay --dimension dates
```

### On GLiNER for dates

GLiNER (or GLiNER2, which the repo already uses for topics) finds date spans,
but it does not turn "the second half of 2025" into 2025-07-01..2025-12-31. The
rules would still do that step. The hard part for dates is judging whether a
period is the search window or the topic, and that is a classification
question. GLiNER2's classifier could answer it, but the gates above already
handle the cases in the set. GLiNER2 is a better fit for phase 2.

## Phase 2: speakers and bills

- Match the question against the talker and bill catalogs directly
  (gazetteer: full names, unique surnames, honorifics, bill short titles),
  reusing `TalkerNameResolver` and `BillNameResolver` matching.
- Separate searched speakers from mentioned people ("criticisms of Peter
  Dutton", "the Pocock amendments", "Minister Wells"). Try GLiNER2 entity labels
  such as "speaker being asked about" vs "person mentioned", and a small model
  as the second step.
- Defer on nicknames, role references and descriptions ("Albo", "the
  Opposition Leader").

## Phase 3: unsupported filters, page and passage roles

- Unsupported: keyword lists for parties, groupings, houses and debate
  categories, with topic gates like the date gates ("the Liberal Party's net
  zero policy").
- `page_context_role` and `passage_role`: a GLiNER2 or small-model classifier
  over the question, with the stated role passed through.

## Phase 4: lanes, follow-ups and clarification

These need the most understanding. Try the small model with a narrow prompt
for each; keep the LLM as fallback. Once phases 1-3 hold, the LLM is called only
for questions with lanes, follow-ups or a deferral.

## Wiring and measurement

- Wire `CompositeMetadataFilterExtractor` into `app.py` once a phase meets the
  bar on fresh questions. Dates alone save no LLM calls, because the other
  fields still need the call, so wire after phase 2 or 3.
- Track the fallback call rate per field, and energy and water per stage with
  the footprint recorder from PR 94 (stage "metadata_filter").

## Decisions for review

- Conventions baked into the rules: "recently" = 90 days; "late 2025" and "at
  the end of 2025" = October to December; "speeches from March 2025" = March
  2025, not "since"; a month without a year = the latest one that has started.
- Corpus coverage is passed in (`corpus_start`) so periods before the corpus
  are treated as topics. Production needs the real first sitting date.
