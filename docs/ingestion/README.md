source (e.g. hansard xml files)

SourceStrategy.discover_new_documents() -> list[NewSourceDocument]

SourceStrategy.extract_new_documents() -> list[ExtractedSourceDocument]

SourceStrategy.parse_document_to_chunks(document: ExtractedSourceDocument) -> list[DocumentChunk]