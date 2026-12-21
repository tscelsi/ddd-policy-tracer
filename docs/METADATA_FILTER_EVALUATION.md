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
