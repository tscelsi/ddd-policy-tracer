# Metadata filter extraction evaluation

This evaluation scores how well a strategy turns a question into metadata
filters, without running retrieval. It exists so that lighter strategies
(rules, gazetteers, small NER or classifier models) can be compared with the
language-model extractor one filter dimension at a time, and swapped in where
they match or beat it.

## Run it

```bash
# Rules only, with the empty baseline for comparison (no model needed)
uv run python scripts/evaluate_metadata_filters.py

# The configured Ollama/OpenAI extractor, alone and with rule-based dates
uv run python scripts/evaluate_metadata_filters.py --strategy llm --strategy llm+rule-dates

# Focus on one dimension and list what went wrong
uv run python scripts/evaluate_metadata_filters.py --strategy rules --dimension dates --show-failures
```

Each run prints the dimension table for all cases, then for core and edge (`edge_*`) cases separately, then the pass rate of each family, and writes a JSON report under `logs/metadata_filter_eval/`.

## Cases

`scripts/metadata_filter_cases.json` holds the questions. Each case gives a
question, optional page or follow-up context, and the `expected` filters as
names written before catalog resolution. Omitted dimensions mean nothing should
be extracted. Cases start as `draft`; run with `--approved-only` once they are
reviewed. Notes marked "Decide" encode a judgement call to confirm.

Families starting `edge_` are cases that need language understanding or world
knowledge: negation, event-anchored dates ("since the 2025 election"), periods
that are the topic rather than the search window, nicknames and roles,
excluded speakers, bills described rather than named, and comparisons without
comparison keywords. Use `--family` to score them on their own, so that both
rule-friendly and language-heavy cases are visible.

The default reference date is the latest saved Hansard speech (26 Nov 2026), so
"recently" means the 90 days ending then, matching the retrieval cases.

## Scoring

Each dimension (dates, speakers, bills, source and seed documents, evidence
lanes, unsupported, clarification, page-context role, passage role) gets:

- **acc**: share of cases where the dimension matched exactly, empty cases included.
- **P / R**: precision and recall over the values produced and expected.

Names match leniently: "Haines" and "Senator Helen Haines" both match "Helen
Haines", and an informal bill name matches when its words are a subset of the
title's. An end date on or after the reference date scores as an open end.
Unsupported filters and clarification are scored as flagged or not. Lanes match
on their speakers and dates, not their free-text names.

## Adding a strategy

A strategy implements `FieldExtractionStrategy`
(`completion/filtering/composite_extractor.py`): it owns a set of
`MetadataFilterExtraction` fields and returns their values, or `None` to defer.
`CompositeMetadataFilterExtractor` combines strategies with an optional fallback
extractor, which fills fields no strategy owns and fields whose strategy
deferred, and runs only when needed. `RuleBasedDateStrategy` is the first
example: it defers on chronology questions and follow-up corrections.

Register the new combination in `STRATEGIES` in
`scripts/evaluate_metadata_filters.py`.

## Holdouts and replay

- `scripts/metadata_filter_holdout_dates.json` and
  `scripts/metadata_filter_holdout_b_dates.json` label dates only. Score them
  with `--fixture <file> --dimension dates`. Both have been used to fix the
  rules, so fresh questions are needed for an unbiased check.
- `--replay <report.json>` replays the first strategy's dates from a saved
  report (`replay`) and scores rule-based dates with that replay as fallback
  (`rules+replay`), so a hybrid can be scored without calling the model again.
- `small-dates` and `rules+small-dates` use a dates-only Ollama model, picked
  by `OLLAMA_DATES_MODEL` (default `qwen2.5:3b`).

See `.scratch/lightweight-metadata-filters/plan.md` for the plan and results.

## Speakers and bills without the LLM

Speaker and bill strategies match the question against the Hansard catalogs, so
they need `--database data/new4.db` (or `--catalog` with a JSON export of
`{"talkers": [...], "bills": [...]}`).

- `catalog`: gazetteer matching (`catalog_names.py`) for speakers and bills,
  rule-based dates. Names are matched by surname with an optional first name or
  honorific, and pass role gates so that people the question is only about
  ("what did Haines say about Dutton", "Dutton's nuclear plan") are not searched.
  Comparisons, role references ("the Opposition Leader"), described bills, named
  source speeches and follow-ups defer.
- `gliner`: GLiNER2 (`gliner_names.py`) labels spans as speaker, mentioned
  person or bill; spans are mapped onto the catalogs so only real members and
  bills come out. Set `GLINER2_MODEL` to change the checkpoint
  (default `fastino/gliner2-base-v1`); it downloads from Hugging Face.
- `catalog+gliner`: catalog matching first, GLiNER2 where it defers.
- `llm+catalog`: catalog speakers and bills plus rule dates, LLM for the rest.
- With `--replay`, `catalog+replay` uses a saved LLM report as the fallback.

`--workers N` runs N cases at once, which speeds up model-backed strategies when
the server answers in parallel (start Ollama with `OLLAMA_NUM_PARALLEL=4`).

Progress is logged to stderr, one line per case with its outcome and the time
left; `--log-level WARNING` shows only errors.

`metadata_filter_holdout_names.json` (40 cases) labels only speakers and bills:
score it with `--dimension speakers --dimension bills`.

## Other filters without the LLM

`rule_based_roles.py` covers unsupported filters, source and seed speeches, and
page and passage roles. `no-llm` runs every rule strategy (names, dates and
these) with no model; `llm+no-llm` adds the LLM for what they leave or defer.
`metadata_filter_holdout_roles.json` (45 cases) labels only these filters: score
it with `--dimension unsupported --dimension source_documents --dimension
seed_documents --dimension page_context_role --dimension passage_role`.

## Lanes, follow-ups and clarifications

- `lanes.py`: comparisons of members become one lane per member (with each
  member's own period when one is named); chronologies ("changed between 2024
  and 2026", "before and after the 2025 election") become one lane per period.
- `clarification.py`: asks about a pronoun with nothing to refer to, a relative
  period that contradicts a stated year, and a described bill that fits several
  titles.
- `followups.py`: applies a correction or clarification answer to the earlier
  filters (replace, add, drop, extend back), and hands an unreadable correction
  to the fallback.
- `catalog_names.py` also resolves offices (`OFFICE_HOLDERS`, by date) and
  descriptions like "the independent senator from the ACT", and matches
  described bills to titles by shared words.

`no-llm` now runs all of these. `metadata_filter_holdout_lanes.json` (39 cases)
covers lanes, clarifications, offices, described bills and follow-ups; score it
with every dimension.
