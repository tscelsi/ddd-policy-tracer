# Ubiquitous Language

## Context: Analysis (Supporting)

### Canonical terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Analysis Pipeline | The staged workflow that transforms `SourceDocumentVersion` records into chunks, extraction outputs, enrichment metadata, and graph-ready assertions. | Post-processing, NLP pass (as sole term) | No |
| Document Chunk | A deterministic, version-bound text segment produced from `normalized_text`. | Paragraph (unless true paragraph boundary) | No |
| Citation | A numbered reference in an answer to retrieved evidence and its provenance; it does not necessarily identify a navigable link. | Source link (unless a URL is provided) | No |
| Source Excerpt | Supporting passage text from a source document, presented as evidence; it is not the complete speech or source document. | Full speech, transcript | No |
| Chunk Identity (`chunk_id`) | Stable identifier for one chunk tied to source and document version offsets. | Section ID | No |
| Document Checksum Binding (`document_checksum`) | The checksum field copied from acquisition versions to ensure downstream records bind to an exact source document version. | Hash only | No |
| Claim Candidate | A machine-extracted statement from one chunk that may represent a policy-relevant assertion before canonicalization. | Final Claim | Yes (candidate vs canonical must stay explicit) |
| Entity Mention | A machine-extracted mention of an organization, person, policy, jurisdiction, or program with chunk-local evidence offsets. | Entity (without mention scope) | Yes |
| Assessment | A structured stance judgment connecting claim and policy target (`supports`, `contradicts`, etc.) with confidence and evidence links. | Support Edge, Contradiction Edge | No |
| Evidence Span | The start/end character offsets in chunk text that justify an extraction or stance. | Quote | No |
| Extraction Lineage | Metadata that identifies extractor implementation/model version and run timestamp for repeatability. | Audit note | No |
| Hybrid Retrieval | Retrieval approach combining vector similarity over chunks with graph traversal for relationship reasoning. | RAG (as sole term) | Yes |
| Chunk Embedding | Numeric vector representation attached to a `DocumentChunk` so semantic retrieval can compare text similarity. | embedding vector, vector representation | No |
| Graph Store | Port abstraction for persisting document/chunk graph nodes and querying similarity over embeddings. | database layer, graph DB | No |
| Gold Evidence Chunk IDs | Human-reviewed chunk IDs that must all occur in an approved answerable query's top-ten results; extra results are permitted. For a case with evidence lanes they are grouped by lane, and each lane's IDs must occur in that lane's own results. | Alternative evidence, substitute evidence | No |
| Expected Retrieval Plan | The human-reviewed interpretation a case requires before any search: its evidence lanes and each lane's subject and period. A case fails if its plan differs, whatever is retrieved. | Expected filters (when lanes matter) | No |
| Capability Gap Case | An approved evaluation case that needs a capability the system does not yet have, kept in the set on purpose and reported apart from the core pass rate. | Known failure, skipped case | No |
| Retrieval Evaluation Case | A query paired with answerability, conjunctive gold evidence IDs when answerable, an expected retrieval plan, and `draft`, `approved`, or `rejected` review status. Questions about what Parliament did over a period, rather than what was said, are not retrieval evaluation cases. | Answer evaluation example | No |
| Confirmed Unanswerable Case | A human-authored or reviewed query with an explicit indexed-corpus absence reason, reported separately without a pass threshold. | Evidence-free success | No |

### Supporting terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Extractor Version | Version tag for deterministic extraction logic or model prompt/config. | Model Version (if rule-based) | Yes |
| Confidence Score | Numeric signal expressing extraction or stance certainty for ranking and review. | Probability (when not calibrated) | Yes |
| Insufficient Evidence | Assessment state used when available text cannot justify support/contradict labels. | Neutral (when evidence is missing) | Yes |
| Canonical Claim | Deduplicated claim representation merged across equivalent claim candidates. | Claim Candidate | Yes |

## Context: Completion (Supporting)

### Canonical terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Member Position | A policy stance attributed to a member from retrieved parliamentary evidence, including its conditions and source. | Party position (unless explicitly evidenced) | No |
| Organization Recommendation | An action explicitly recommended in indexed evidence published by the named organization. | Organization opinion (when the passage is not a recommendation) | Yes |
| Policy Alignment | An evidence-backed assessment of whether an organization recommendation supports or advances a particular member position; shared topic alone is insufficient. | Topic overlap, similarity (as proof of support) | No |
| Evidence Lane | A separately retrieved and cited set of passages for one subject or period that the question asks to keep apart. | Combined evidence (when attribution matters), side (when the lanes are periods) | No |
| Position Contradiction | Two or more dated, attributed statements by the same member on the same topic whose positions cannot both hold. It describes the statements, never the member's motive or sincerity. | Hypocrisy, flip-flop, inconsistency (as a judgement of the member) | No |
| Position Shift | A member's stated position on a topic changing between dated statements, where the later position can coexist with having held the earlier one. | Position Contradiction (unless the statements cannot both hold) | Yes (the line between shift and contradiction is a judgement per case) |
| Recent Period | What "lately" or "recently" means when the user gives no dates: the 90 days up to the latest saved speech, not up to today. | Last 90 days (when it implies today's date) | No |

## Context: Document Acquisition (Core)

### Canonical terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Document Acquisition | The bounded context responsible for discovering, fetching, extracting, normalizing, and storing source documents. | Ingestion Pipeline, Scraper System (as primary term) | No |
| Source | An external publisher or provider from which documents are acquired. | Website, Feed (when referring to the organization) | No |
| Source Adapter | A concrete adapter for discovering and retrieving documents from a particular source. | Generic SourceProfile (for v1) | No |
| Discovered Document | A as-of-yet unprocessed document that has been discovered but not processed. Contains only a URL and optional published_at date.| Source Document, Canonical Document, Unified Document (v1) | No |
| Source Document | A source-scoped document record with identity, provenance, normalized text, status, and version history. | Canonical Document, Unified Document (v1) | No |
| Published At (`published_at`) | Publication timestamp sourced from sitemap `<lastmod>` for the discovered source URL. | Content Publish Date (if not sourced from sitemap) | Yes (some sitemaps may be update times, not true publish times) |
| Retrieved At (`retrieved_at`) | UTC timestamp when acquisition successfully fetched the document artifact for persistence. | Downloaded At (if ambiguously tied to retries) | No |
| Created At (`created_at`) | UTC timestamp when a source document version record is first persisted. | Inserted At | No |
| Updated At (`updated_at`) | UTC timestamp for the latest persistence update to a source document version record. | Modified At (without persistence context) | No |
| Source Document Identity (`source_document_id`) | The normalized URL used as the stable identifier for a source document within a source. | Raw URL, Global Document ID | No |
| Normalized URL | A URL transformed by v1 rules to remove non-semantic noise while preserving uniqueness-relevant parts. | Clean URL | Yes (query-param handling can evolve per source) |
| Raw Content Artifact | The original fetched content (PDF, HTML, text) stored on disk. | Blob (if implying DB blob) | No |
| Raw Content Reference (`raw_content_ref`) | A filesystem path reference to the stored raw artifact. | Raw Payload | No |
| Normalized Text (`normalized_text`) | The extracted and minimally cleaned text string used by downstream analysis. | Parsed Text, Processed Body | No |
| Checksum | A deterministic content hash used to detect content changes and create new versions. | Fingerprint (if unclear whether URL or content) | No |
| Source Document Version | An append-only historical record of a source document state for a stable source identity. | Overwrite, Update-in-place | No |
| Acquisition Run | A single manual execution boundary for acquiring documents for a source, with aggregate status and counts. | Job, Batch (without explicit run identity) | No |
| Parser Chain | Ordered extraction strategies per content type, with fallback attempts on failure. | Smart Extractor (implies ML sophistication) | No |
| Compliance Policy | Per-source operational rules: robots awareness, throttling, user-agent, retries, and URL/path allow/deny behavior. | Best effort crawl | No |
| Speech Part | One ordered segment of a Hansard speech said by one talker: the opening speech, an interjection by another talker, or the main speaker's continuation after one. Parsed from proceedings XML and saved per sitting day. | Chunk (chunks are retrieval passages, not parts) | No |
| Speech | The main speaker's speech parts sharing a `speech_id`, read in `part_seq` order; interjections by other talkers are shown alongside it but are not part of it. Its main speaker is the talker of the opening part (`part_seq = 0`). See `GLOSSARY.md`. | Speech chunk | No |
| Sitting Day | One house's proceedings on one date; re-parsing a sitting day replaces all of its saved speech parts. | Proceedings file (when meaning the stored parts) | No |

## Supporting terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Pending | A source document attempt has been queued or started but is not yet completed. | Processing (as status value) | No |
| Done | A source document meets v1 success criteria: non-empty `normalized_text` and no uncaught exceptions. | Success (as persisted status value) | No |
| Failed | A source document attempt did not complete successfully and has failure metadata. | Error (as status value) | No |
| Completed | An acquisition run completed with no failed items. | Done (run-level) | No |
| Completed With Failures | An acquisition run finished with at least one failed item and at least one successful item. | Partial | No |
| Failed (Run) | An acquisition run failed at the run level (for example startup/system failure) and could not complete normal processing. | Crashed | No |

## Candidate commands and events terminology

### Commands
- `StartAcquisitionRun`
- `BulkIngestSourceUrls`
- `MarkSourceDocumentFailed`

### Events
- `AcquisitionRunStarted`
- `SourceDocumentIngested`
- `SourceDocumentIngestionFailed`
- `AcquisitionRunCompleted`

## Key relationships

- A `Source` owns many `AcquisitionRun` instances.
- An `AcquisitionRun` processes many source URLs.
- A source URL resolves to one `Source Document Identity` (`source_document_id`) within a source.
- A stable `Source Document Identity` owns many append-only `Source Document Version` records.
- Each version references one `Raw Content Artifact` and one `normalized_text` payload.

## Example dialogue

"Start an acquisition run for `australia_institute` using sitemap discovery and a limit of 100 URLs."

"The run is `completed_with_failures`: 86 `SourceDocumentIngested`, 14 `SourceDocumentIngestionFailed`."

"For URL identity `https://example.org/report-x`, checksum changed, so a new source document version was appended and marked `done`."

## Context: Question Completion (Supporting)

### Canonical terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Clarification Exchange | A clarification requested because the intended search constraints cannot yet be safely applied, followed by the user's response. | Answer, filter result | No |
| Applied Metadata Filters | The resolved speaker, bill, and/or date constraints actually used to select evidence for a completion. | Guessed filters, extracted intent | No |
| Filter Correction | A user's instruction to revise the metadata constraints of an existing question while retaining constraints that were not changed. | New question (when the topic is unchanged) | No |
| Completion Answer | A response synthesized from retrieved parliamentary evidence, including an explicit abstention when the evidence is insufficient. | Search result | No |

### Supporting terms

| Term | Definition | Aliases to avoid | Ambiguity flag |
| --- | --- | --- | --- |
| Fresh Question | A new research question that does not inherit the intent or filters of an earlier question. | Follow-up (without continuation context) | No |
