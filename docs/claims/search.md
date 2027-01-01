# How claim search works

A question becomes a topic plus filters, then search returns every claim that fits, not a fixed top ten. No paid model is involved.

## From question to results

Files are in [completion/claim_search/](../../ddd_policy_tracer/completion/claim_search) unless another path is given.

1. **Receive the request** ([api/claims.py](../../ddd_policy_tracer/api/claims.py)). It checks the parameters and calls `ClaimSearchService`.
2. **Read the question** (`reading.py`). Rules pick out members, parties, dates and promises. What is left is the topic.
3. **Turn the topic into a vector** (`service_layer.py`). This uses the same local model as the index, Qwen3-Embedding-0.6B.
4. **Filter and match** (`sqlite_claims.py`). SQL applies the filters first, then compares the remaining claims with the topic.
5. **Rank and count** (`service_layer.py`). It orders the matches, counts them by quarter and party, and loads one page of claims.

[app.py](../../ddd_policy_tracer/app.py) builds the service once, when the API starts. `parties.py` groups Hansard’s party codes, so “Coalition” covers LP, LNP, NATS and CLP.

## How questions are read

| Question | Topic | Filters and order |
| --- | --- | --- |
| How has Labor’s plan for net zero changed over time? | net zero | Labor, oldest first |
| What have the Nationals said about net zero in 2025? | net zero | Nationals, 1 January to 31 December 2025 |
| What has the Coalition promised on nuclear? | nuclear | Coalition, commitments only |
| What did King say about roads? | roads | None, with a note that more than one member is called King |

A party or member that is only spoken about stays in the topic. “What has the Coalition said about Labor’s plan?” filters by the Coalition and searches for “Labor’s plan”.

Rules were chosen over a model because they are instant, free and cannot invent a member. The page always shows the reading, so you can correct it with the filters.

## GET /api/claims

Returns one page of matching claims, plus counts for the whole result. Every parameter is optional.

| Parameter | Meaning | Default |
| --- | --- | --- |
| `question` | A plain question or topic, up to 500 characters. Empty means browse with filters alone | empty |
| `filtered` | `true` uses only the filters sent here and ignores those in the question. The topic still comes from the question | `false` |
| `speaker` | Member IDs separated by commas | all |
| `party` | Groups such as `labor`, or Hansard codes, separated by commas | all |
| `kind` | `commitment`, `position` or `argument` | all |
| `date_from`, `date_to` | Dates such as 2025-01-31, both included | none |
| `reported` | `true` adds views the speaker attributed to someone else | `false` |
| `sort` | `relevance`, `oldest` or `newest` | see below |
| `page`, `page_size` | Page number, and up to 100 claims a page | 1 and 20 |

`speaker`, `party`, `kind`, the dates and `reported` have no effect unless `filtered` is `true`. Without `sort`, questions about change list the oldest first, other questions list the best match first, and browsing lists the newest first.

This is a real response to `/api/claims?question=What did Kevin Hogan say about net zero?&page_size=1`, with the timeline cut to two of its seven entries:

```json
{
  "question": "What did Kevin Hogan say about net zero?",
  "reading": {
    "topic": "net zero",
    "filters": {
      "talker_ids": ["218019"],
      "parties": [],
      "kind": null,
      "date_from": null,
      "date_to": null,
      "include_reported": false
    },
    "notes": []
  },
  "sort": "relevance",
  "items": [
    {
      "claim_id": "claim_a9b1fbff9a3413017b57",
      "speech_id": "2024-06-03_hor_main_17_0_0_2",
      "part_id": "2024-06-03_hor_main_17_0_0_2_0",
      "start_char": 132,
      "end_char": 311,
      "quote": "The title of the main bill, the Net Zero Economy Authority Bill 2024, is a little bit misleading because this bill isn't primarily about net zero and the net zero economy as such.",
      "restated": "The title of the Net Zero Economy Authority Bill 2024 is misleading because the bill is not primarily about net zero and the net zero economy.",
      "kind": "argument",
      "voice": "own",
      "reported_holder": null,
      "date": "2024-06-03",
      "talker_id": "218019",
      "speaker_name": "Kevin Hogan",
      "party": "NATS",
      "house": "hor",
      "chamber": "main",
      "debate_title": "Net Zero Economy Authority Bill 2024, Net Zero Economy Authority (Transitional Provisions) Bill 2024"
    }
  ],
  "page": 1,
  "page_size": 1,
  "total": 50,
  "speech_count": 14,
  "timeline": [
    { "quarter": "2024-Q1", "party": "NATS", "claim_count": 2 },
    { "quarter": "2024-Q2", "party": "NATS", "claim_count": 9 }
  ]
}
```

- `reading` says how the question was understood, with notes about anything unclear.
- `total`, `speech_count` and `timeline` cover every match, not only this page.
- `start_char` and `end_char` place the quote in the speech part named by `part_id`.

## GET /api/claims/options

Returns what the filters can offer: speakers and parties with claims, the first and latest dates, and how many saved speeches have been read. It takes no parameters.

## Errors

| Status | When |
| --- | --- |
| 422 | A parameter is invalid, or `date_from` is after `date_to` |
| 503 | Claims have not been extracted and indexed yet. The message says which commands to run |

## How matching and ranking work

A claim matches in either of two ways:

- **By meaning:** its restatement has a cosine similarity of at least 0.45 to the topic. This finds “this plan is a disaster” when the plan is net zero.
- **By words:** its quote and restatement together contain every main word of the topic. Word endings are ignored, so “building” matches “build”.

The 0.45 cut-off is `MIN_SIMILARITY` in `service_layer.py`. It was set by reading samples for seven topics: nearly all claims above it were relevant, and those from 0.40 to 0.45 were mixed.

For “best match”, each claim has a place in the meaning list and perhaps one in the word list. Its score adds 1 / (60 + place) for each, so claims high in both come first. This is called reciprocal rank fusion.

## The index behind it

`claims index` runs [indexing.py](../../ddd_policy_tracer/enrichment/claims/indexing.py) and fills two tables:

- `claim_embeddings` holds one vector per restatement.
- `claims_fts` is a SQLite FTS5 word index of quotes and restatements.

It adds only claims that are not indexed yet, 256 at a time. Run it after every extraction, because new claims cannot be found until then.

## The Claims page

[page.tsx](<../../frontend/app/(dashboard)/claims/page.tsx>) calls both endpoints on the server. [ClaimTimeline.tsx](../../frontend/components/ClaimTimeline.tsx) draws the chart, and clicking a quarter filters to it.

The question and filters live in the page address, so a search can be bookmarked or shared. “Read it in the speech” passes the quote’s position to the speech page, which highlights those words.

## Known limits

- Claims worded very differently can be missed. Barnaby Joyce says “wind power” in some claims that a search for “wind farms” does not find.
- “Childcare” and “child care” do not match as words, only by meaning.
- Very short claims can rank too high.
- Results cover only the speeches read so far, and the page shows how many that is.
