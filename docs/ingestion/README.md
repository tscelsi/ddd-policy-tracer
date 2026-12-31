Ingestion acquires source documents and persists versioned content before downstream analysis:

1. Discover source candidates.
2. Extract source artifacts and text, then persist source-document versions.
3. Parse persisted versions into chunks and save them through the chunk repository.
4. Run enrichment separately when requested.

The shared acquisition interface is `AbstractSourceStrategy.discover_documents()` and
`AbstractSourceStrategy.extract_document()`. Parsing and chunk persistence belong to
the application service layer; a source strategy should not introduce a parallel
discovery/extraction contract.

For a one-shot Hansard acquisition and chunking run, invoke:

```bash
uv run python -m ddd_policy_tracer hansard run
```

The command defaults to the routine 30-day correction window. Schedule this
one-shot command externally (for example, once per day). It stores source
versions and raw XML under `data/hansard/` and speech chunks in the existing
SQLite database at `data/new2.db`. Use `--published-since` for an explicit
historical discovery cutoff. The command continues after individual document
failures, reports the run summary, and exits nonzero if acquisition or chunking
fails.

If acquisition succeeded but chunk parsing or persistence did not, retry the
latest persisted versions that still have no chunk batch with:

```bash
uv run python -m ddd_policy_tracer hansard recover-chunks
```

This recovery command is separate from routine discovery; it does not fetch
proceedings again. Recovery also saves the parsed speech parts.

Each run also saves every parsed speech part (`hansard_speech_parts`) and talker
(`hansard_talkers`) to the same SQLite database; the explore views rebuild whole
speeches, with interjections, from those parts. Re-parsing a sitting day replaces
its saved parts. To save parts for proceedings that were chunked before parts were
saved, re-parse every latest persisted version with:

```bash
uv run python -m ddd_policy_tracer hansard save-parts
```

This does not fetch proceedings again or change chunks. Enrichment remains a separate, deferred workflow.

See [Hansard Source Strategy](./hansard-source-strategy.md) for the agreed APH
Hansard scope, versioning, speech parsing, chunking, and recovery decisions.
## Extract claims from saved speeches

Once speech parts are saved, this command sends chosen speeches to the model and saves
the claims it finds, each quoted from the saved text:

```bash
uv run python -m ddd_policy_tracer claims extract --containing "net zero" --limit 60
```

It needs `OPENAI_API_KEY`, and uses `OPENAI_MODEL` or `--model`. Choose speeches with
`--containing` (repeat it for alternatives), `--speech-id`, `--speech-ids-file` or `--all`.

Add `--provider claude` to use Claude instead (`claude-opus-5-6` unless `--model` says
otherwise). This runs the installed `claude` command with your Claude Code sign-in, so it
needs no API key and counts against your Claude plan's usage limits.

Run the same command again to carry on after a stop: finished speeches are skipped, and
failed ones are retried. See [how claims work](../claims/README.md) for the full explanation.

Then make the new claims searchable. This uses the local embedding model, so it costs
nothing, and it also carries on where it stopped:

```bash
uv run python -m ddd_policy_tracer claims index
```

The Claims page in the frontend searches them, at `/claims`.

## Correct the parties of members who changed party

Hansard's files can give a member the party they joined later. Members who changed party
have checked dates in `ddd_policy_tracer/ingestion/hansard/party_history.py`, which new
passages and claims use instead. After adding a member there, list the saved rows that are
wrong, then correct them:

```bash
uv run python -m ddd_policy_tracer hansard correct-parties
uv run python -m ddd_policy_tracer hansard correct-parties --apply
```
