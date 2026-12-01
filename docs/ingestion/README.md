Ingestion acquires source documents and persists versioned content before downstream analysis:

1. Discover source candidates.
2. Extract source artifacts and text, then persist source-document versions.
3. Parse persisted versions into chunks and save them through the chunk repository.
4. Run enrichment separately when requested.

The shared acquisition interface is `AbstractSourceStrategy.discover_documents()` and
`AbstractSourceStrategy.extract_document()`. Parsing and chunk persistence belong to
the application service layer; a source strategy should not introduce a parallel
discovery/extraction contract.

See [Hansard Source Strategy](./hansard-source-strategy.md) for the agreed APH
Hansard scope, versioning, speech parsing, chunking, and recovery decisions.