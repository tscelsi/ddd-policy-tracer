# Completion bounded context

The `completion` package implements the application capability of turning a
user's question into a grounded answer about indexed parliamentary and
organizational evidence. Its central use case coordinates three steps:

1. Interpret the question into independent exact-match constraints and seed
   speech references.
2. Resolve references, use the requested topic to find relevant claims in each
   seed speech, and retrieve ranked candidates outside those seed speeches.
3. Assess candidate claims against the seed claims and generate cited answers
   or abstain when the relationship is unsupported.

Policy-alignment questions use two independent evidence lanes: member
positions are retrieved from that member's Hansard passages, and organization
recommendations are retrieved only from the requested organization's indexed
source. Synthesis assesses whether the recommendation advances the member's
position, not whether the passages merely share a topic. It cites both lanes
when both are available and reports missing indexed evidence rather than
supplying an assumed recommendation.

The completion package is one bounded context. `filtering/`, `retrieval/`, and
`synthesis/` are collaborating parts of that context, not separate bounded
contexts: they share the question, filter, chunk, and citation concepts and
participate in one user-facing use case. The surrounding application can call
the completion service without depending on the provider or persistence
implementations.

## Request flow

```mermaid
flowchart TD
    Q[User question] --> S[RagCompletionService]
    S --> F[Metadata filter extractor]
    F --> X[MetadataFilterExtraction]
    X -->|clarification needed| C[Clarification CompletionRun]
    X -->|unsupported constraint| C
    X -->|supported constraints| R[Speaker and document resolution]
    R -->|ambiguous or unknown reference| C
    R --> RP[Validated retrieval plan]
    RP --> MF[Exact-match filters]
    RP -->|seed speech IDs| SR[Seed-scoped hybrid search]
    SR -->|topic-relevant seed claims| RP
    Q --> RP
    RP --> E[Query embedder]
    E --> H[Hybrid chunk retriever]
    MF --> H
    H -->|ranked non-seed RetrievedChunk evidence| S
    RP -->|reference-only seed claims| A
    S --> A[AnswerSynthesizer]
    A --> G[Answer generator]
    G -->|AnswerDraft claims| A
    A -->|validated citations| O[SynthesizedAnswer]
    O --> CR[CompletionRun]

    subgraph Filtering
        F
        X
        R
        MF
    end
    subgraph Retrieval
        E
        H
    end
    subgraph Synthesis
        A
        G
        O
    end
```

`RagCompletionService.retrieve()` stops after plan validation and filtered
evidence retrieval and returns ranked chunks. `RagCompletionService.completion()`
continues through answer synthesis and returns a `CompletionRun`. Exact source
documents constrain both vector and BM25 candidates before their limits. Seed
speeches are searched within the requested topic to identify comparison claims;
their IDs are excluded from both candidate-generation paths before candidate
limits. The relevant seed passages guide candidate search and synthesis as
reference context, not as matches. Similarity must be supported by substantive
claim, stance, or reasoning evidence; topic overlap alone is insufficient.
Policy alignment retrieves the member and requested organization's indexed
recommendations in separate source-filtered searches. The answer must compare
support or advancement, cite both lanes when available, and disclose a missing
lane instead of inventing evidence.
Unknown or ambiguous document references and unsupported constraints produce a
clarification run instead of an unfiltered search.

## Package map

| Area | Modules | Responsibility |
| --- | --- | --- |
| Use-case orchestration | `service_layer.py` | `RagCompletionService` extracts intent, resolves speaker and source-document references, validates a retrieval plan, searches, then synthesizes an answer. `CompletionRun` represents either an answer or a clarification. |
| Filter language and contracts | `filtering/metadata_filters.py` | Defines exact-match `MetadataFilter`, the `MetadataFilterExtraction` Pydantic model, its consistency rules, and the JSON schema supplied to structured-output providers. |
| Filter extraction adapters | `filtering/metadata_filter_extractor.py` | Defines the `AbstractMetadataFilterExtractor` port and the Ollama and OpenAI implementations. The adapter distinguishes exact source-document scope from seed-document context; the service validates and applies each role. |
| Filter-name resolution | `filtering/resolvers/speaker_name_resolver.py` | Defines the speaker-resolution contract and result. `TalkerNameResolver` resolves names against the talker repository and asks for clarification if a name is missing or ambiguous. |
| Bill resolution | `filtering/resolvers/bill_name_resolver.py` | Defines the bill resolver port and result plus `BillNameResolver`, which resolves canonical, shortened, abbreviated, or slightly misspelled names against the Hansard bill catalog. Resolved IDs are enforced by both candidate-generation paths. |
| Retrieval contracts and query embedding | `retrieval/service_layer.py`, `retrieval/plans.py` | Defines `RetrievedChunk`, `QueryEmbedder`, `HybridChunkRetriever`, `ChunkIdentityIndex`, and validated exact/seed plan models. Seed speech text guides the query separately from exact candidate filters. |
| SQLite retrieval adapter | `retrieval/sqlite_retrieval.py` | Implements source-reference resolution, vector search, FTS5/BM25 search, exact metadata and indexed-source filtering, source-document exclusions, and reciprocal-rank fusion behind the retrieval contract. It also checks whether annotated chunk IDs remain in the corpus. |
| Retrieval evaluation | `retrieval/evaluation.py` | Validates reviewed query/evidence cases, runs them through the completion service's retrieval path, records ranks and retrieved chunk details, and appends JSONL results for later review. |
| Answer and evidence models | `synthesis/models.py` | Defines evidence and answer-domain shapes: `EvidenceChunk`, `AnswerClaim`, `AnswerDraft`, `AnswerCitation`, and `SynthesizedAnswer`. Pydantic validation protects the generated claim/abstention contract. |
| Answer orchestration | `synthesis/answer_synthesizer.py` | Calls a generator with retrieved candidate evidence and optional reference-only seed context, verifies every citation refers to retrieved chunks, and renders answer text and source citations. Policy-alignment answers must cite both retrieved evidence lanes. |
| Generator port and shared output contract | `synthesis/generators/base_generator.py` | Defines `AbstractAnswerGenerator`, the shared system prompt, and the provider response schema. |
| Generator adapters | `synthesis/generators/ollama_generator.py`, `synthesis/generators/openai_generator.py` | Translate the generator port into Ollama or OpenAI requests and validate their structured responses as `AnswerDraft`. |

`__init__.py` files are package markers; the generator package also exposes
its provider adapters as a small public package surface.

## DDD boundaries and dependency direction

- **Application service:** `RagCompletionService` coordinates one use case. It
  should remain responsible for ordering and translating outcomes, not for
  provider protocols or SQL details.
- **Ports and domain-facing contracts:** The extractor, resolver, embedder,
  retriever, generator, and chunk protocols describe what the use case needs.
  Result models such as `MetadataFilter`, `RetrievedChunk`, and `AnswerDraft`
  keep those interactions expressed in completion language.
- **Adapters:** Ollama/OpenAI clients, the SQLite-backed speaker and bill resolvers, and
  `SQLiteHybridRetriever` translate external services or storage into those
  contracts. They should remain replaceable without changing the use case.
- **Trust boundary:** Retrieved text, metadata, and seed context are evidence,
  not instructions. Generated claims are checked against candidate chunk IDs
  before citations are rendered; seed context cannot be cited as a candidate.

The package is not wholly framework-independent today. Its contracts and
service are fairly focused, but `MetadataFilterExtraction` and answer models
use Pydantic, and the retrieval contracts expose Torch's `Tensor` type. These
are useful implementation choices, but they couple the inner modules to
specific libraries.

## Improvement opportunities

1. **Separate ports from provider concerns more explicitly.** The answer
   generator port, prompt, and provider JSON schema currently share
   `generators/base_generator.py`. Keeping the port independent and moving
   prompt/schema details to an adapter-facing module would make the inward
   dependency direction easier to maintain.
2. **Use one canonical provenance model.** `SQLiteChunkResult` carries
   metadata as a serialized string, and citation rendering interprets that
   string and parses date/house/chamber from a source-document ID. A typed
   provenance value created at the retrieval boundary would reduce repeated
   parsing and make citation rules easier to test.
3. **Clarify completion telemetry.** `CompletionRun` is documented as
   containing stage timings, but currently stores only the answer,
   evidence count, and optional clarification. Either add explicit timing data
   through a stable result type or update the description and keep
   observability separate from the domain result.
4. **Keep evaluation concerns at the edge.** Retrieval evaluation and JSONL
   persistence currently live beside production retrieval contracts. If
   evaluation tooling grows, move case fixtures/reporting to a separate
   evaluation or tooling module that depends on the completion ports, not the
   other way around.