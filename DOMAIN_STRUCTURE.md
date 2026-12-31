# Domain Structure

## Scope and subdomains

- Core: Document acquisition orchestration and normalization for policy-relevant documents.
- Supporting: Storage adapters (SQLite metadata store, disk raw artifact store), CLI operations, compliance throttling controls.
- Generic: Parsing libraries, HTTP client behavior, filesystem operations, checksum/hash utilities.

## Bounded contexts

### Document Acquisition
- Responsibility: Discover source URLs, fetch content, extract/normalize text, persist source document versions, and emit run/document events.
- Owns language: Source Document, Acquisition Run, normalized_text, source_document_id, parser chain, compliance policy.
- Does not own: Influence analysis, policy correlation, cross-source entity resolution/canonicalization.
- Integrations:
  - Upstream external source websites/sitemaps, including official APH Hansard.
  - Persistence adapters: SQLite for metadata/version state, disk storage for raw artifacts.
  - Operator interface: CLI manual trigger.
  - Hansard source records represent one dated House (including Federation Chamber) or Senate proceedings record, identified by canonical APH URL.

### Analysis (Planned, now active)
- Responsibility: Transform `SourceDocumentVersion` records into chunks, extracted claims/entities, enrichment metadata, and graph-ready assertions.
- Owns language: Document Chunk, Claim, Restatement, Claim Subject, Entity Mention, extraction lineage.
- Does not own: Source discovery/fetching and raw artifact capture.
- Integrations:
  - Upstream from Document Acquisition persisted versions.
  - Persistence adapters: SQLite/JSONL for chunks and extraction outputs.
  - Operator interface: CLI chunk/extract commands.
  - Downstream: knowledge graph materialization and analyst query services.
  - Claim extraction reads saved speech parts, not chunks, and records which speeches each extractor version has processed (see `docs/adr/0002`).
  - Hansard analysis groups parsed `SpeechPart` records by `speech_id`, chunks speech text, and retains speech and proceedings provenance.

### Retrieval (new, minimal v1)
- Responsibility: Search indexed Hansard chunks and apply resolved speaker, bill, and date constraints before vector and lexical candidate ranking.
- Owns language: Graph Store, Chunk Embedding, Retrieval Query, Similarity Score, SourceDocument node, DocumentChunk node, Retrieval Evaluation Case, Gold Evidence Chunk IDs.
- Does not own: extraction, canonicalization, or policy judgment beyond ranking matched chunks.
- Integrations:
  - Upstream from Document Acquisition and Analysis chunk persistence.
  - Persistence adapter: SQLite chunk index with sqlite-vec embeddings and FTS5 lexical search.
  - Retrieval operations: cosine-similarity ranking and BM25 ranking over eligible chunks, followed by reciprocal-rank fusion.
  - Read-only exploration: browse current chunk text and its persisted speaker, bill, date, house, chamber, and debate metadata; a displayed chunk is not a full speech.
  - Chunk map (`chunk_map/`): lay out and cluster embedded chunks for inspection in a local browser page. Ports: `ChunkCorpus` (read-only chunk database) and `ChunkMapStore` (separate, rebuildable map file).
  - Operator workflow: select persisted chunks in the local terminal viewer, review grounded query variants, and explicitly approve cases in the shared JSON fixture.
  - Evaluation: only approved answerable cases count; every gold chunk ID must rank in the top ten. Approved unanswerable cases are reported separately without a pass threshold.

### Question Completion
- Responsibility: Interpret a research question and its clarification/correction exchange, resolve metadata constraints, orchestrate evidence retrieval and grounded answer synthesis, and report which constraints were applied.
- Owns language: Stance Statement, Assessment, Position Shift, Clarification Exchange, Applied Metadata Filters, Filter Correction, Completion Answer, Fresh Question.
- Does not own: parliamentary source ingestion, persistent user conversations, or changes to the indexed corpus.
- Integrations:
  - Metadata extraction and speaker/bill identity resolution.
  - Retrieval through the Retrieval context.
  - Answer synthesis using only the original research question and retrieved evidence.
  - Frontend chat experience, which retains the visible transcript in memory and submits only the active search context.

## Context map (draft)

- External Source Web (Australia Institute, APH Hansard) -> Document Acquisition: source-specific discovery and document retrieval (anti-corruption via source adapter + URL/content filters).
- Document Acquisition -> SQLite Adapter: repository/UoW persistence port implementation.
- Document Acquisition -> Disk Artifact Adapter: raw artifact storage port implementation.
- Operator CLI -> Document Acquisition: command-based manual run initiation.
- Document Acquisition -> Future Analysis Context: downstream consumption of normalized source document records/events (planned, not in v1 scope).
- Document Acquisition -> Analysis: consume persisted source document versions as analysis input.
- Analysis -> Chunk Persistence Adapter: persist `DocumentChunk` records for each document version.
- Analysis -> Extraction Persistence Adapter: persist `Claim` and `EntityMention` records.
- Analysis -> Future Graph Context: emit graph-ready assertions and provenance metadata.
- Retrieval -> SQLite Chunk Index: read persisted chunks and embeddings for vector and lexical candidate ranking.
- Question Completion -> Retrieval: apply resolved speaker, bill, and date constraints before vector and lexical candidate limits.
- Chunk Browser -> SQLite Chunk Index: read current chunk records and aggregate their stored metadata for member and bill browse views.
- Question Completion -> Frontend: return either a clarification request or a completion answer with the exact applied metadata filters.

## Aggregate candidates

### Document Acquisition
| Aggregate root | Purpose | Invariants | Consistency boundary |
| --- | --- | --- | --- |
| SourceDocument | Represent a source-scoped acquired document with versions, provenance, normalized text, and processing status. | `source_document_id` is normalized URL and stable within source; `done` requires non-empty `normalized_text` and no uncaught exceptions; each checksum change under same identity creates a new append-only version; each version must persist both `raw_content_ref` and normalized record; each version should persist `published_at` from sitemap `<lastmod>` when available; each version persists audit timestamps (`retrieved_at`, `created_at`, `updated_at`). | Per source identity + version append operation.
| AcquisitionRun | Represent a single manual execution boundary with outcome and counts. | Run has `source_id`, `started_at`; completion sets terminal run status (`completed`, `completed_with_failures`, `failed`) and `finished_at`; bulk ingestion allows partial per-URL success/failure. | Per run lifecycle and aggregate counters/status.

### Retrieval
| Aggregate root | Purpose | Invariants | Consistency boundary |
| --- | --- | --- | --- |
| SourceDocument Graph Node | Represent an ingested source document as a graph node with provenance and text metadata. | Node key is `source_document_id`; one document node may own many chunk nodes; metadata must remain linked to the originating source version. | Per document identity in the graph.
| DocumentChunk Graph Node | Represent one chunk snapshot and its semantic embedding. | `chunk_id` is unique; a `chunk.embedding` array is optional but required for semantic search; each chunk must reference its parent source document via `HAS_CHUNK`. Hansard chunks additionally retain `speech_id`; normal analysis uses the latest successfully chunked checksum while older chunks remain historical. | Per chunk identity and parent document relationship.

## Commands and domain events (candidates)

- Command: `StartAcquisitionRun`
  - Starts a manual run for one source and initializes run state.
- Command: `BulkIngestSourceUrls`
  - Ingests many discovered URLs under one run with independent per-URL outcomes.
- Command: `MarkSourceDocumentFailed`
  - Records failed processing attempt metadata for a source document URL/identity.

- Event: `AcquisitionRunStarted`
- Event: `SourceDocumentIngested`
- Event: `SourceDocumentIngestionFailed`
- Event: `AcquisitionRunCompleted`

## Open questions

- What exact Australia Institute URL allowlist/excludelist patterns should be configured initially?
- Which concrete parser stack order should be default for PDF/HTML/text in v1?
- What retry/backoff defaults should be enforced for document fetch and parser failures?
- Should run-level counts include skipped URLs explicitly as a first-class metric in v1?

## Top risks

- Sitemap discovery may include significant non-target URLs, causing noisy ingestion without tuned filters.
- URL normalization mistakes can produce identity splits (duplicates) or accidental collisions.
- Parser fallback chains may yield inconsistent quality on malformed documents despite non-empty text success rule.
- Manual-only operation can reduce freshness discipline unless run cadence is operationally documented.
- The APH Hansard listing's live pagination and XML-link behavior must be verified before implementing discovery.
