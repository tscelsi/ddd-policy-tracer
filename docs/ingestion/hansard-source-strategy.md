# Hansard Source Strategy

## Purpose and scope

Acquire Australian Parliament Hansard proceedings as versioned source records, then parse speeches into traceable analysis chunks. This strategy is limited to official House of Representatives proceedings (including the Federation Chamber) and Senate proceedings. Committee evidence transcripts and non-APH sources are outside this source strategy.

## Domain boundary

- A source document is one dated proceedings record, identified by its canonical APH URL. House and sitting date are retained as provenance.
- A `DiscoveredDocument` is a candidate listing entry, not proof that its content has been acquired. Discovery may return a previously acquired record during the correction lookback.
- A source record counts as acquired only after its XML artifact, extracted transcript text, and source version are persisted successfully.
- Each changed source checksum creates a new append-only version. An unchanged checksum is a no-op.
- A speech is assembled from the parser's `SpeechPart` records sharing one `speech_id`. Other-speaker interjections are excluded from that speech's text.
- The initial chunking path includes speeches only. Divisions and first readings are excluded.
- Chunks remain linked to the parent proceedings identity and checksum, carry a typed `speech_id`, and use offsets relative to the speech text.
- Chunks for older source versions remain stored. The newest source version with successfully persisted chunks is the default for retrieval and future enrichment; a parse failure leaves the prior usable chunk version current.

## Processing flow

1. **Discover candidates** from the official APH Hansard listing. Routine discovery includes records in a rolling 30-day window, allowing recently corrected records to be checked again. An explicit date-range or full-history backfill can widen that window.
2. **Acquire source content** for each candidate: retain the original XML artifact and extract the transcript text. Persist both with the source record's canonical URL, publication date, house, retrieval time, and checksum.
3. **Parse and chunk** the persisted XML with the Hansard `Parser`. Group speech parts by `speech_id`, render each `Speech` without interjections by other speakers, and pass each speech through `MarkdownChunker`. Oversized speeches may yield multiple chunks.
4. **Persist chunks** through the existing chunk repository from an application service. Chunking failures are reported and can be retried from the persisted XML artifact; they do not erase a successfully acquired source version.
5. **Enrich later** as a separate step. This strategy does not generate embeddings or topic labels.

Discovery remains a source-listing operation. The acquisition service compares candidates with persisted source versions and checksums; it owns scrape-history decisions. Candidate discovery itself does not mark a record as acquired.

Chunk persistence switches the current analysis version only after the new version's complete chunk batch has been saved. A failed parse therefore leaves the last successfully chunked version available to normal retrieval and enrichment.

## Operator workflow

The callable use case `acquire_and_chunk_hansard_documents()` is exposed through
the one-shot command `uv run python -m ddd_policy_tracer hansard run`. An external
scheduler can invoke it on the desired cadence. Routine runs use the 30-day
correction lookback; `--published-since` explicitly widens discovery for a
historical backfill.

The command persists source-version state and raw XML under `data/hansard/`,
then saves chunks in the existing SQLite database at `data/new2.db`. It
continues after per-document failures and exits nonzero when acquisition or
chunking fails. `uv run python -m ddd_policy_tracer hansard recover-chunks`
provides an explicit retry of latest persisted source versions that still have
no chunk batch; routine runs do not scan all historical source versions.

## Existing boundaries to reuse

- Implement Hansard discovery and extraction through the shared `AbstractSourceStrategy` contract.
- Keep parsing/chunking and chunk persistence in the application service layer rather than adding a second source-strategy interface.
- Use `DiscoveredDocument` for listing candidates, `ExtractedSourceDocument` for fetched content, `SourceDocument` versions for acquired records, and `DocumentChunk` for persisted speech passages.
- Keep enrichment outside acquisition and chunk persistence.

## Live source verification

The official Hansard landing page and the linked House and Senate archive pages were fetched successfully with a Firefox user-agent. The landing page exposes dated House and Senate display links and both archive links. Archive rows include full `aria-label` dates in newer sections; older calendar rows provide only a day, so discovery combines the day with the row's month and the preceding year heading. Saved, trimmed HTML snapshots of the landing page, both archive pages, and a proceedings page are under `tests/unit/ingestion/hansard/_files/`; the strategy tests use these snapshots.

The proceedings page's "View XML" control has no static `href`; its runtime binding opens the XML in a new tab. Direct `httpx` access to the APH API route redirected to `parlinfo.aph.gov.au` and returned HTTP 403 with an Azure WAF challenge, even with a Firefox user-agent. Extraction uses Selenium with headless Firefox, clicks the page control, waits for the XML tab and `hansard` root, then captures the XML. This was verified against a live House record; discovery and XML extraction both succeeded.

## Decisions and deferred scope

- Routine correction lookback: 30 days.
- Recovery from longer outages: explicit wider date-range or full-history backfill.
- Source identity: canonical APH proceedings URL; house and date are metadata.
- Historical source and chunk versions: retained; latest successfully chunked version is the default for current retrieval/enrichment.
- Parser scope: speeches and divisions. Divisions are saved to `hansard_divisions`, one row per recorded vote in `hansard_division_votes`, and replaced per sitting day like speech parts; they are not chunked. First readings are excluded.
- Division voters are matched to members by surname and initials, first among the day's talkers and then among all stored talkers. A name that fits no single member is kept as recorded. Running `hansard save-parts` again after more days are saved can match more names.
- Embeddings, topic classification, and automatic enrichment triggers are deferred.
