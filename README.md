# ddd-policy-tracer

DDD-first policy document acquisition prototype.

## Tooling

- We use `uv` as the project and package manager.
- Do not use `pip`, `pipenv`, `poetry`, or `requirements.txt` workflows for this repo.

## Common commands

- Install dependencies and create/update lockfile: `uv sync`
- Run tests: `uv run pytest`
- Run lint: `uv run ruff check . --fix`
- Run formatting check: `uv run ruff format --check .`
- Run type checks: `uv run mypy .`

## Running the project

- CLI entrypoint: `uv run python main.py`
- API: `uv run uvicorn ddd_policy_tracer.app:app --port 5000`
- Serving image: see [Deploying the completion API](docs/DEPLOYMENT.md)

### Chunk map

See every embedded chunk on one map, with similar chunks close together:

```sh
uv run python -m ddd_policy_tracer chunk-map
```

This opens <http://127.0.0.1:5050>. The first run lays out and clusters the
chunks in the `RAG_DATABASE_PATH` database, which takes a few minutes for
137,000 chunks, and saves the result as `chunk_map.db` beside it. The chunk
database is only read. After embedding more chunks, run `chunk-map build` to
redo the map; positions change with every build.

On the map, scroll to zoom, drag to pan, and hold Shift and drag to select an
area. Click a chunk to list the chunks closest to it in meaning. Similarity
uses the full embeddings, so it can differ from distance on the flattened map.
Search by words, or by meaning, which loads the embedding model on first use.
"Whole speech" links need the front end running (`--frontend` sets its address).
Filter by party, house, speaker, bill (an ID such as `r7557`, or words from its
title) and date; filters apply to every list and to the map.
See `chunk-map --help` for other options.

### Question completion API

The `POST /api/completion` endpoint runs hybrid retrieval and answer
synthesis. It returns the answer, inline citation text, cited source passages,
and an explicit abstention state when the evidence is insufficient. A
structured metadata-filter step can narrow retrieval by speaker and date; when
requested constraints cannot be safely resolved, the response asks for
clarification instead of searching without them.
See [RAG completion request flow](docs/RAG_COMPLETION_FLOW.md) for the
sequence diagram and module responsibilities.

```json
{
  "question": "Why does Helen Haines support the Three Day Guarantee Bill?",
  "limit": 10
}
```

The app loads `.env` from the repository root during startup. Set
`RAG_DATABASE_PATH` there to the SQLite database containing `document_chunks`
and `chunk_embeddings` (defaults to `data/new4.db`). The same database powers
the read-only `/api/explore` browse endpoints for chunks, speakers, and bill
references, and the sitting day summaries behind the dashboard's Latest
sitting page (`/api/explore/sittings/latest` and `/api/explore/sittings/{date}`). Configure the local
Ollama instance with `OLLAMA_HOST` if it is not using the client default, and
select the answer model with `OLLAMA_MODEL` (defaults to `llama3.1:8b`).
Existing process environment variables take precedence over `.env`. The
Ollama server and selected model must be available when a completion request
is made.

Speaker and bill names are resolved against the `hansard_talkers` and
`hansard_bills` tables in the same SQLite database (`RAG_DATABASE_PATH`). The
talker and bill catalogs are loaded at startup, and speaker and bill filters
come from matching the question against them; the LLM extractor fills the other
filters, and speakers or bills when catalog matching defers (comparisons, role
references such as "the Opposition Leader", described bills, follow-ups). Set
`RAG_METADATA_NAMES=llm` to take speakers and bills from the LLM again. Date
filters come from rules first, then a small Ollama model (`OLLAMA_DATES_MODEL`,
default `qwen2.5:3b`; pull it with `ollama pull`) for the questions the rules
defer on, then the LLM if the small model is unreachable or unsure. Set
`RAG_METADATA_DATES=rules` for rules alone or `llm` for the LLM. Unsupported
filters (party, house, debate type, roles, groupings, exclusions), source and seed
speeches, and page and passage roles also come from rules
(`RAG_METADATA_ROLES=llm` turns them off). Comparisons and chronologies become
evidence lanes, clarification questions are asked by rules, and follow-up
corrections are applied to the earlier filters. The LLM is called only for what
these defer on; `RAG_METADATA_FALLBACK=none` turns it off entirely. Date filters
use inclusive Australia/Canberra calendar dates; relative periods are resolved
against the current Canberra date. Party, house, chamber, bill, and debate
filters are not yet supported and trigger a clarification response when
explicitly requested.

Set `RAG_ANSWER_GENERATOR=openai` to use the OpenAI adapter instead. Provide
`OPENAI_API_KEY` and optionally `OPENAI_MODEL` (defaults to `gpt-4.1-mini`)
in `.env` or the process environment. Ollama remains the default provider.
The OpenAI SDK sends requests to OpenAI using that API key; do not commit the
key to the repository.

### Reviewing retrieval evaluation cases

See the complete [retrieval evaluation case guide](docs/RETRIEVAL_EVALUATION_CASES.md)
for generating query variants, reviewing and approving cases, adding confirmed
unanswerable examples, and running the evaluation.

### Profiling completion requests

Each successful `POST /api/completion` response includes a `Server-Timing`
header with durations for `embedding`, `hybrid_retrieval`, `generation`, and
`metadata_filter`, plus the total `completion` handler time. The application
log also emits these durations with the number of retrieved evidence chunks
and whether the answer abstained or needs clarification; it does not log the
question or speech passages.

Inspect the header with:

```bash
curl -sS -D - -o /dev/null \
  -H 'Content-Type: application/json' \
  -d '{"question":"Why does Helen Haines support the Three Day Guarantee Bill?"}' \
  http://localhost:5000/api/completion
```

`generation` includes the Ollama request and answer/citation validation.
`hybrid_retrieval` combines vector search, BM25, and rank fusion. Compare
several requests after warm-up; the first model call may include Ollama model
loading time.
