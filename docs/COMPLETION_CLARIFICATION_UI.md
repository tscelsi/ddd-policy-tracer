# Completion clarification and filter transparency

## Overview

The completion experience remains a synchronous request to `POST
/api/completion`. The backend extracts and resolves metadata constraints before
retrieval. A clear request retrieves and answers immediately; unclear,
unsupported, or unresolved filter intent returns a clarification instead.
There is no mandatory preview/approval request and no server-side conversation
state.

The frontend keeps a chat-style transcript and active search state in memory.
New questions start independent searches. A clarification reply or an explicit
**Correct filters** action continues the corresponding search.

## Request contract

Every request keeps the original research question in `question`. Context is a
separate, optional object so follow-up text cannot accidentally replace the
query used for embedding, lexical retrieval, or answer synthesis.

A clarification continuation sends the answered assistant prompts:

```json
{
  "question": "What did Alex Smith say about housing?",
  "context": {
    "applied_filters": null,
    "correction": null,
    "clarification_history": [
      {
        "question": "Which Alex Smith did you mean?",
        "answer": "Alex Smith from the Senate."
      }
    ]
  }
}
```

A filter correction sends the current resolved constraints and the latest
correction, not the full history of earlier successful corrections:

```json
{
  "question": "What did Alex Smith say about housing?",
  "context": {
    "applied_filters": {
      "date_from": "2025-02-01",
      "date_to": "2025-02-28",
      "speakers": [
        {"id": "talker-1", "name": "Smith, Alex MP"}
      ],
      "bills": []
    },
    "correction": "Use March instead.",
    "clarification_history": []
  }
}
```

Clarification history is limited to two answered exchanges. It can accompany a
correction if resolving that correction itself requires clarification. The
backend uses current filters as the baseline, preserves dimensions the user
does not change, replaces a dimension when explicitly corrected, and honors
explicit additions or removals. The resulting full filter set is re-resolved
against the Hansard catalogs before retrieval.

## Response contract

An answer response includes the exact resolved constraints used by retrieval:

```json
{
  "answer": "Alex Smith spoke about housing. [1]",
  "citations": [],
  "abstained": false,
  "abstention_reason": null,
  "clarification_required": false,
  "clarification_question": null,
  "applied_filters": {
    "date_from": "2025-03-01",
    "date_to": "2025-03-31",
    "speakers": [
      {"id": "talker-1", "name": "Smith, Alex MP"}
    ],
    "bills": []
  }
}
```

`applied_filters` is present for every completed result, including abstentions.
An empty date range, speaker list, and bill list means no metadata filters were
applied. Filter identities include stable IDs for stateless corrections; the
frontend displays canonical names and dates, not those IDs.

A clarification response has `answer: null`, no citations, and
`applied_filters: null`, because retrieval has not run. It carries
`clarification_required: true` and a user-facing `clarification_question`.

## Frontend interaction

- The transcript retains all submitted messages and results until refresh.
- A clarification appears as an assistant message. The composer visibly enters
  clarification mode and shows which original question it belongs to.
- Two clarification prompts may be shown. If the reply to prompt two still
  results in another clarification, the third prompt is not continued; the UI
  asks the user to rephrase in a fresh question context.
- Completed results show an always-visible **Search filters** row. It lists
  resolved date bounds and canonical speaker and bill names, or says **No
  metadata filters applied**. Abstentions show the same filter summary.
- **Correct filters** switches the composer into a visible correction mode.
  The original answer stays in the transcript, and the rerun is appended with
  its own answer and applied-filter summary.
- **Start a new question** exits contextual mode. All ordinary new questions
  are independent, even when older searches remain visible.
- Loading remains one combined state because the API does not stream internal
  extraction, retrieval, and synthesis progress.

## Filter application

Speaker and bill names are resolved to canonical names and stable IDs. Date,
speaker, and bill constraints are passed to hybrid retrieval; multiple
speakers or bills match as alternatives, while the dimensions combine with
AND. Bill constraints are applied to both vector and BM25 candidates before
their ranking limits. Empty filtered results are not broadened and continue
through normal abstention behavior.

## Validation

Targeted tests cover the structured context passed to filter extraction,
resolved applied-filter responses, clarification responses without retrieval,
bill-filter behavior before vector and BM25 candidate limits, frontend response
parsing, contextual request construction, and the two-clarification limit.
