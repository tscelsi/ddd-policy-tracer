# RAG completion request flow

This document describes the current implementation of `POST /api/completion`,
from application startup through the HTTP response. The development roadmap is
in [RAG_SYSTEM_DEVELOPMENT_PLAN.md](./RAG_SYSTEM_DEVELOPMENT_PLAN.md). The
frontend clarification and filter-correction workflow is described in
[COMPLETION_CLARIFICATION_UI.md](./COMPLETION_CLARIFICATION_UI.md).

## Request sequence

```mermaid
sequenceDiagram
    autonumber
    actor Caller
    participant API as FastAPI completion router
    participant Completion as RagCompletionService
    participant Filter as MetadataFilterExtractor
    participant FilterModel as Ollama or OpenAI
    participant Talkers as MongoTalkerNameResolver
    participant Bills as MongoBillNameResolver
    participant Mongo as Hansard metadata repositories
    participant Embed as EmbeddingService
    participant Retriever as SQLiteHybridRetriever
    participant Vec as sqlite-vec
    participant FTS as In-memory FTS5
    participant Synth as AnswerSynthesizer
    participant Generator as Configured AnswerGenerator
    participant Model as Ollama or OpenAI

    Caller->>API: POST /api/completion {question, limit?, context?}
    API->>API: Validate request and resolve app-lifetime service
    API->>Completion: complete(original question, context, limit)
    Completion->>Filter: extract(original question, active context, current Canberra date)
    Filter->>FilterModel: structured metadata-filter request
    FilterModel-->>Filter: dates, speaker names, bill names, unsupported constraints
    Filter-->>Completion: MetadataFilterExtraction
    par speaker names requested
        Completion->>Talkers: resolve(speaker names)
        Talkers->>Mongo: load talker catalog on first lookup
        Mongo-->>Talkers: canonical names and stable IDs
        Talkers-->>Completion: IDs or clarification
    and bill names requested
        Completion->>Bills: resolve(bill names)
        Bills->>Mongo: load bill catalog on first lookup
        Mongo-->>Bills: canonical names and stable IDs
        Bills-->>Completion: IDs or clarification
    end
    alt unclear, unsupported, or ambiguous filter
        Completion-->>API: clarification_required and question
        API-->>Caller: clarification response (no retrieval or generation)
    else constraints resolved
    Completion->>Embed: embed_one(question, prompt_name="query")
    Embed-->>Completion: query embedding
    Completion->>Retriever: search_hybrid(question, embedding, limit, filters)
    par Semantic retrieval
        Retriever->>Vec: filtered nearest-neighbor candidates
        Vec-->>Retriever: vector-ranked chunks
    and Lexical retrieval
        Retriever->>FTS: filtered BM25 candidates
        FTS-->>Retriever: lexical-ranked chunks
    end
    Retriever->>Retriever: reciprocal-rank fusion
    Retriever-->>Completion: ranked chunk records with provenance
    Completion->>Synth: synthesize(question, evidence)
    Synth->>Generator: generate(question, evidence)
    Generator->>Model: structured-output request
    Model-->>Generator: claims with chunk IDs or abstention
    Generator-->>Synth: AnswerDraft
    Synth->>Synth: validate IDs and render inline citations
    Synth-->>Completion: SynthesizedAnswer
    Completion-->>API: answer, applied filters, timings, evidence count
    API->>API: map to JSON and add Server-Timing header
    API-->>Caller: answer, citations, abstention state, applied filters
    end
```

## Startup and dependency wiring

The composition root is [`ddd_policy_tracer/app.py`](../ddd_policy_tracer/app.py).
During FastAPI lifespan startup it:

1. Loads the repository-root `.env` without overriding process environment
   variables.
2. Gets the shared `EmbeddingService` singleton.
3. Opens the configured SQLite database and constructs one
   `SQLiteHybridRetriever`. Its in-memory FTS5 index is populated from
   `document_chunks` at construction; vector queries read from the same
   database.
4. Selects matching metadata-extraction and answer-generation adapters using
   `RAG_ANSWER_GENERATOR`, and constructs the Mongo speaker and bill resolvers.
   Their catalogs are loaded lazily when the matching filter is requested.
5. Constructs lazy speaker and bill resolvers and publishes the completion use
   case on FastAPI application lifespan state.
   The retriever and Mongo client are closed during shutdown.

The generator setting accepts `ollama` or `openai`; `ollama` is the current
default. Set `MONGODB_URI` and `HANSARD_MONGO_DATABASE` for speaker and bill resolution;
their defaults are `mongodb://localhost:27017` and `hansard`. See
[README.md](../README.md#question-completion-api) for environment configuration.

## Module responsibilities

| Module | Responsibility |
|---|---|
| [`app.py`](../ddd_policy_tracer/app.py) | Composition root: load environment, create shared resources, choose generator, register routers, and close the retriever. |
| [`api/completion.py`](../ddd_policy_tracer/api/completion.py) | HTTP adapter: validate request fields, resolve the use case, map expected provider/input failures, serialize the response, and report timings. |
| [`completion/service_layer.py`](../ddd_policy_tracer/completion/service_layer.py) | Use-case orchestration: interpret active context, resolve filters, retrieve evidence, and synthesize the original question. |
| [`completion/filtering/metadata_filter_extractor.py`](../ddd_policy_tracer/completion/filtering/metadata_filter_extractor.py) | Ollama and OpenAI structured-output adapters for date, speaker, bill, and follow-up filter interpretation. |
| [`completion/filtering/metadata_filters.py`](../ddd_policy_tracer/completion/filtering/metadata_filters.py) | Typed retrieval constraints, resolved display labels, follow-up context, and extraction-output validation. |
| [`completion/filtering/resolvers/speaker_name_resolver.py`](../ddd_policy_tracer/completion/filtering/resolvers/speaker_name_resolver.py) | Lazily cache the Hansard talker catalog and resolve names to stable IDs and canonical labels. |
| [`completion/filtering/resolvers/bill_name_resolver.py`](../ddd_policy_tracer/completion/filtering/resolvers/bill_name_resolver.py) | Lazily cache the Hansard bill catalog and resolve names to stable IDs and canonical labels. |
| [`completion/retrieval/service_layer.py`](../ddd_policy_tracer/completion/retrieval/service_layer.py) | Embed the original question and return ranked evidence records with citation provenance. |
| [`completion/retrieval/sqlite_retrieval.py`](../ddd_policy_tracer/completion/retrieval/sqlite_retrieval.py) | Apply speaker/date/bill constraints to vector and FTS5 candidates before ranking limits, then fuse rankings. |
| [`completion/synthesis/answer_synthesizer.py`](../ddd_policy_tracer/completion/synthesis/answer_synthesizer.py) | Validate chunk references, handle abstention, and render citations from evidence. |
| [`completion/synthesis/generators/ollama_generator.py`](../ddd_policy_tracer/completion/synthesis/generators/ollama_generator.py) | Local Ollama adapter for structured claims and abstention. |
| [`completion/synthesis/generators/openai_generator.py`](../ddd_policy_tracer/completion/synthesis/generators/openai_generator.py) | OpenAI adapter for the same structured answer-generation contract. |

## Data contracts through the request

### Input

`CompletionRequest` accepts:

- `question`: trimmed non-empty text, at most 4,000 characters.
- `limit`: number of final evidence chunks, from 1 to 50; defaults to 10.
- `context` (optional): current applied filters, the latest correction, and up
  to two answered clarification exchanges. Context is supplied by the frontend;
  the API does not persist conversations.

- `page_context` (optional): the speech, member, or bill page the question is
  asked from (`kind`, `id`), an optional selected `passage` (speech part ID,
  offsets, and text), and an optional stated `role` (`scope` or `seed`). The
  interpreter decides the page's role from the wording (scope, seed, or
  unused) unless a role is stated. Scope adds the speech, member, or bill to
  the exact-match filters. A seed searches the page's own question-relevant
  passages first and uses them as the semantic target; a speech seed excludes
  that speech and a member seed excludes that member, while a bill seed
  excludes nothing. A selected passage is verified against the stored speech
  part and is either cited directly (subject) or used as a seed. Unknown pages
  and passages that do not match the stored text return HTTP 400. The response
  reports `page_context_usage`: the page label, the role used, whether it was
  inferred or stated, any seed passage count, and the passage role.

### Retrieved evidence

The completion use case passes the full ranked `SQLiteChunkResult` sequence to
the synthesizer. Each record includes `chunk_id`, `chunk_text`,
`source_document_id`, speaker metadata, and retrieval scores. Keeping the full
record is important: the generator sees the evidence IDs and passage content,
and the synthesizer uses stored metadata to build citations.

The hybrid retriever searches vector and lexical candidates separately. Its
candidate limit defaults to `max(30, limit * 3)`, then reciprocal-rank fusion
produces the requested final `limit`.

Every completion runs one structured filter-extraction request through the
configured Ollama or OpenAI provider. V1 supports speaker, bill, and date-range
filters. Multiple speakers or bills are ORed; identity and date dimensions are
ANDed. Dates use inclusive Australia/Canberra calendar days, converted to UTC
bounds for storage comparisons. Relative periods are resolved against the
current Canberra date. For a correction, unchanged dimensions are preserved
while explicitly changed dimensions are revised. The original question remains
unchanged for embedding, lexical retrieval, and answer generation.

Speaker names are matched against canonical, first-and-last, or unique
last-name forms. An unknown or ambiguous speaker, an explicitly requested
unsupported metadata constraint, or unclear filter intent returns a
clarification response before embedding or retrieval. Empty filtered results
remain empty and follow the normal answer abstention path; retrieval never
retries without the requested constraints. Bill constraints are applied to
vector and lexical candidates before their candidate limits.

### Generated draft and citations

Each generator returns an `AnswerDraft` containing either:

- one or more claims, each with one or more `evidence_chunk_ids`; or
- an explicit abstention with a reason and no claims.

`AnswerSynthesizer` rejects claims without evidence and references to IDs that
were not retrieved. It assigns inline citation numbers in first-reference
order. Citation labels, including speaker and speech context when available,
are built from the stored evidence record, never from model-authored source
details. The returned citation object also retains the exact supporting
passage.

If retrieval returns no evidence, synthesis abstains without calling a model.
Otherwise the model may abstain if the provided passages do not support an
answer. A syntactically valid citation only proves that the chunk was
retrieved; semantic support still requires answer evaluation.

### HTTP response

`CompletionResponse` contains:

- `answer`: rendered text with inline `[n]` references and a source list, or
  `null` when clarification is required.
- `citations`: numbered chunk IDs, source IDs, passages, and available
  speaker/date/house/chamber provenance.
- `abstained` and `abstention_reason`.
- `clarification_required` and `clarification_question` when metadata intent
  cannot safely be applied.
- `applied_filters`: resolved dates and canonical speaker/bill labels for every
  completed answer, including abstentions. It is `null` on clarification
  responses; empty date bounds and identity lists mean no metadata filters
  were applied.

Expected input errors return HTTP 400. Invalid structured filter output returns
HTTP 502; provider or Mongo connection/API failures return HTTP 503. Unexpected
failures (for example database or index errors) are not silently converted
into successful answers.

## Timing and observation

The completion use case records:

- `metadata_filter_ms`: structured extraction and any speaker-name resolution.
- `embedding_ms`: query embedding.
- `hybrid_retrieval_ms`: vector search, BM25, and rank fusion.
- `generation_ms`: generator call plus answer validation and citation
  synthesis.

Responses expose these values and total completion-handler time in the
`Server-Timing` header. The application log records the same stage durations,
retrieved evidence count, abstention status, and clarification status without
logging the question or passages. See
[Profiling completion requests](../README.md#profiling-completion-requests) for
a `curl` example.
