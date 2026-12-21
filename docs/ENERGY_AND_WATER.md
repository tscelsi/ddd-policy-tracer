# Energy and water use of model calls

Every completion and every retrieval evaluation case now reports how much energy (Wh) and
water (mL) its model calls used. Hosted calls are estimates; local calls are timed.
Each figure carries a low, central and high value and a method version.

## What is counted

| Stage | Model | How usage is recorded |
| --- | --- | --- |
| `metadata_filter` | OpenAI or Ollama | Provider token counts |
| `answer_synthesis` | OpenAI or Ollama | Provider token counts |
| `query_embedding` / `document_embedding` | Local Qwen3 embedder | Wall time of `encode` |
| `query_variants` | OpenAI or Ollama | Provider token counts (eval case authoring only) |

Ingestion (GLiNER2 topic tagging, chunk embedding) records nothing until a run opens a
collector around it; see "Adding a new model" below.

## Formulas

Hosted models (`token_profile`):

    IT energy (Wh) = input_tokens/1000 x wh_per_1k_input + output_tokens/1000 x wh_per_1k_output
    energy (Wh)    = IT energy x PUE

Local models (`device_power`):

    energy (Wh) = duration (h) x device_watts x PUE

A call that reports `measured_energy_wh` (from a power meter) uses that value exactly.

Water, for every method:

    on-site water (mL)  = IT energy (Wh) x WUE_site (L/kWh)
    off-site water (mL) = energy (Wh) x WUE_source (L/kWh)

On-site water is data-centre cooling. Off-site water is consumed by power stations generating
the electricity. This follows [How Hungry is AI?](https://arxiv.org/html/2505.09598v5).
Google's [Gemini report](https://arxiv.org/html/2508.15734v1) counts on-site water only, so
reports also show the on-site part separately.

## Constants

All constants live in `ddd_policy_tracer/footprint/impact_profiles.toml`, with their sources.
Change a number there and bump `method_version`, so evaluation rounds made with different
constants are never compared as like for like.

Known weak points:

- `gpt-6-luna` has no published benchmark. Its profile spans GPT-4.1 nano and GPT-4o mini
  from How Hungry is AI?, and every figure using it is flagged as a proxy.
- Input-token energy is an assumption (0-10% of an output token).
- Local device power (30-120 W) is an assumption. Replace it with a reading for your machine.
- The Australian grid water intensity (1.5 L/kWh) is derived from coal-station water use and
  is an upper bound. It needs a better source.

## Where the numbers appear

- `CompletionRun.footprint` and `RetrievalTrace.footprint` in the service layer.
- `impact` in the `/api/completion` response, and `energy_wh` / `water_ml` in the
  `completion_timing` log line.
- A line under each answer in the Ask view, opening to a per-stage split.
- `scripts/evaluate_rag_retrieval.py` prints round totals, the median per case and totals
  per stage. Each JSON-lines record carries a `footprint`, and
  `scripts/render_rag_eval_report.py` shows the round total and a per-case table.

## Adding a new model

1. In its adapter, call `record_openai_call`, `record_ollama_call` or `record_local_call`
   from `ddd_policy_tracer.footprint.provider_usage` after each model call, with a stage name.
   For anything else, call `record_model_call(ModelCallUsage(...))`.
2. Add a profile for `provider:model` (or `provider:*`) to `impact_profiles.toml`. A call
   with no matching profile raises an error rather than reporting zero.
3. To account for work outside a completion (ingestion, a benchmark script), wrap it in
   `with collect_model_calls() as calls:` and pass `calls` to
   `ProfileImpactEstimator().estimate(calls)`.

This is how a lighter metadata filter (rules, GLiNER2, a small local model) gets compared
with the LLM extractor: give it a stage name and a profile, run the evaluation, and compare
`metadata_filter` energy per case alongside recall.
