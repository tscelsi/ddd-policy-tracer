# Claims, search, stance and party labels

Updated on 1 January 2027 for [PR 100](https://github.com/tscelsi/ddd-policy-tracer/pull/100), which turns speeches into quoted claims you can search. It covers extraction, search, the Claims page, stance labelling and corrected party labels.

A claim is something a speaker asserts, promises or argues about policy that someone else could dispute or check.

## How the pieces fit together

```mermaid
flowchart TB
    subgraph background["In the background, once per speech"]
        direction LR
        speeches["Saved speeches<br/>hansard_speech_parts"] --> extract["claims extract<br/>A paid model picks sentences,<br/>code cuts the quotes"]
        extract --> index["claims index<br/>A free local model makes vectors,<br/>FTS5 indexes words"]
    end
    db[("SQLite, data/new4.db<br/>claims, claim_subjects,<br/>claim_extraction_runs,<br/>claim_embeddings, claims_fts")]
    subgraph asking["When someone asks a question"]
        direction LR
        read["Read the question<br/>claim_search/reading.py<br/>Rules give a topic and filters"] --> find["Find and rank<br/>claim_search/service_layer.py<br/>Match by meaning or by words"]
        find --> page["Claims page<br/>GET /api/claims<br/>Quotes, timeline and links"]
    end
    extract --> db
    index --> db
    db --> find
```

Everything meets in the database, so extraction and search never call each other.

- [Extraction](extraction.md): how a speech becomes claims, every field, and a real example.
- [Search API](search.md): how a question becomes results, the endpoints and the Claims page.
- [Stance labelling](stance.md): how claims are judged on a statement, and how labels are reused.
- [Party labels](party-labels.md): why some party labels were wrong, and how they are corrected.

## Ideas behind the design

- **Quotes cannot be reworded.** The model returns sentence numbers, and code cuts the text from the saved speech.
- **Claims carry no stance.** One speech can support the net zero goal and oppose Labor’s plan for it. Stance is labelled per context, when someone asks.
- **The restatement is not a quote.** It is an AI rewording used for search, and the page labels it that way.
- **Reported views are kept apart.** When a speaker describes someone else’s view, search hides it unless you ask for it.
- **SQLite is the source of truth.** A knowledge graph could be generated from these tables later.

## Where to find each part

| Part | What it does | Folder or file |
| --- | --- | --- |
| Extraction | Reads speeches, asks the model, saves claims | [enrichment/claims/](../../ddd_policy_tracer/enrichment/claims) |
| Search | Reads questions, finds and ranks claims | [completion/claim_search/](../../ddd_policy_tracer/completion/claim_search) |
| API | Turns HTTP requests into searches | [api/claims.py](../../ddd_policy_tracer/api/claims.py) |
| Claims page | Shows results at /claims | [claims/page.tsx](<../../frontend/app/(dashboard)/claims/page.tsx>) and [lib/claims.ts](../../frontend/lib/claims.ts) |
| Stance | Chooses statements, labels claims, saves labels | [completion/claim_stance/](../../ddd_policy_tracer/completion/claim_stance) |
| Party labels | Holds checked dates and corrects saved rows | [party_history.py](../../ddd_policy_tracer/ingestion/hansard/party_history.py) and [party_corrections.py](../../ddd_policy_tracer/ingestion/hansard/party_corrections.py) |
| Scoring | Compares a run with reviewed claims | [evaluate_claim_extraction.py](../../scripts/evaluate_claim_extraction.py) |
| Decisions | Records why it is built this way | [ADR 0002](../adr/0002-extract-claims-in-background-label-stance-at-question-time.md) and [the spec](../../.scratch/claim-search-and-stance/spec.md) |
| Terms | Defines claim, voice, kind and the rest | [GLOSSARY.md](../../GLOSSARY.md) |

Each part keeps its rules in service files and puts SQLite, the models and HTTP behind small interfaces. To read the code, start with `models.py` in each folder, then `service_layer.py`.

## What is not built yet

1. Describing how stance moves over time.
2. Stance and a written, cited summary on the Claims page.
3. Answering stance questions in Ask from claims.
4. Links between claims, such as contradictions.
5. Saving Question Time, which is missing from the saved speeches.

As of 31 December 2026, only speeches that mention net zero have been read: 1,314 of 40,090 saved speeches.
