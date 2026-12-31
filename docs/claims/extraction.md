# How claims are extracted

The model only points at sentences and describes them. Code does everything else, including cutting the quote.

## From speech to saved claims

All files are in [enrichment/claims/](../../ddd_policy_tracer/enrichment/claims).

1. **Choose speeches** (`speech_source.py`). `claims extract` picks speeches by phrase, by ID, or all of them. It leaves out notices, distinguished visitors and speeches with no recorded speaker.
2. **Skip finished ones** (`repository.py`). A speech already read with the same text, model and instructions is not sent again.
3. **Number the sentences** (`sentences.py`). Only the main speaker’s sentences get numbers. Interjections are shown for context but cannot become claims.
4. **Split long speeches** (`sentences.py`). Sections hold up to about 12,000 characters. Each new one repeats the last two lines of the one before, without numbers.
5. **Ask the model** (`openai_extractor.py` or `claude_extractor.py`). Both send the same instructions and answer format, which live in `extractor.py`.
6. **Check and cut** (`quote_claims` in `sentences.py`). A draft is rejected if:
   - its sentence numbers were not in the section
   - it covers more than five sentences
   - it crosses from one part of the speech to another
   - its restatement is empty
7. **Save** (`repository.py`). The speech’s claims and the record that it was read are saved together, or not at all.

`service_layer.py` runs these steps for several speeches at once, four by default. A failed speech is recorded and retried on the next run. Ten failures in a row stop the run.

## A real example

This claim is saved in `data/new4.db`. Kevin Hogan made it on 5 February 2026.

**What the model saw,** shortened to the lines around the claim:

```text
Speaker: Hogan, Kevin (NATS)
Date: 2026-02-05
Debate: STATEMENTS BY MEMBERS > Economy

[6] The other issue I want to raise today is this government's net zero 2050 policy.
[7] Deputy Speaker Claydon, you know and I know that this policy is making power prices go up and unaffordable for many families.
[8] We have to remember that Labor's aggressive net zero 2050 policy is that they want Australia to lower emissions faster than three very important countries: the US, China and India.
```

**What the model returned.** Raw answers are not kept, so this is rebuilt from the saved claim:

```json
{
  "first_sentence": 7,
  "last_sentence": 7,
  "restated": "The Labor government’s net zero 2050 policy is making power prices rise and become unaffordable for many families.",
  "kind": "argument",
  "voice": "own",
  "reported_holder": null,
  "subjects": ["power prices", "net zero 2050 policy"]
}
```

**What was saved,** leaving out the fields repeated from above:

```json
{
  "claim_id": "claim_4e688021747c9bc441bc",
  "quote": "Deputy Speaker Claydon, you know and I know that this policy is making power prices go up and unaffordable for many families.",
  "speech_id": "2026-02-05_hor_main_1_16_none_0",
  "part_id": "2026-02-05_hor_main_1_16_none_0_0",
  "start_char": 697,
  "end_char": 822,
  "date": "2026-02-05",
  "talker_id": "218019",
  "party": "NATS",
  "house": "hor",
  "chamber": "main",
  "extractor_version": "gpt-6-luna+low:2022d5b4",
  "is_current": 1
}
```

The quote alone never says which policy it means. The restatement does, using sentence 6, so a search for “net zero” can find it. The whole speech gave 11 claims, and none were rejected.

## What the model returns

These seven fields are `ClaimDraft` in `models.py`. The definitions the model follows are in `SYSTEM_PROMPT` in `extractor.py`.

| Field | Meaning |
| --- | --- |
| `first_sentence`, `last_sentence` | The numbers of the sentences that make the claim, usually one and never more than five |
| `restated` | The claim as one sentence that makes sense alone, with words such as “this” and “they” resolved |
| `kind` | `commitment`, `position` or `argument`, explained below |
| `voice` | `own` for the speaker’s view, `reported` when they describe someone else’s |
| `reported_holder` | Whose view it is when `voice` is `reported`, otherwise empty |
| `subjects` | One to four short phrases saying what it is about |

The model takes the first kind that applies:

| Kind | Meaning | Made-up example |
| --- | --- | --- |
| `commitment` | The speaker or their side promises to do something | “We will lift the ban on nuclear energy.” |
| `position` | What should or should not happen, or what their side supports or opposes | “Net zero should be scrapped.” |
| `argument` | Anything else asserted, including facts, blame, causes and effects | “Net zero is pushing up power prices.” |

## What code adds

These are the other columns of the `claims` table, created in `repository.py`.

| Column | Meaning |
| --- | --- |
| `claim_id` | A stable ID made from the part, position, restatement and extractor version |
| `quote` | The speaker’s exact words, cut from the saved text |
| `part_id`, `start_char`, `end_char` | Where the quote sits, used to highlight it on the speech page |
| `speech_id` | The speech it came from |
| `speech_checksum`, `part_checksum` | Fingerprints of the text, so a later correction to Hansard is noticed |
| `date`, `house`, `chamber`, `bill_ids` | When and where it was said, copied from the speech |
| `talker_id`, `party` | Who said it, and their party on that day |
| `extractor_version` | The model, its effort and a fingerprint of the instructions, such as `gpt-6-luna+low:2022d5b4` |
| `is_current` | 1 for claims that search uses, 0 for older ones kept as history |

Three other tables go with it. `claim_subjects` and `claim_subject_links` hold the subjects, and `claim_extraction_runs` records each speech read, its claim and rejection counts, and any error.

## When claims are replaced

Changing the model, its effort or the instructions gives a new extractor version, so the next run reads the speeches again. The new claims become current and the old ones stay as history. Correcting a speech’s text has the same effect for that speech.

## Commands

```bash
uv run python -m ddd_policy_tracer claims extract --containing "net zero" --limit 60
uv run python -m ddd_policy_tracer claims index
```

Extraction sends text to a paid model. `--provider claude` uses your Claude plan instead. Indexing is free and runs on your own computer. Both can be stopped and started again.

## How good it is

The current version found 170 of 187 checked claims (91%) in ten speeches. Of those it found, 92% had the right kind and 98% the right voice. Three of the 170 changed the meaning.

Most of those 187 claims were drafted by Claude and not reviewed by a person, so treat the scores as provisional.

Reading all the net zero speeches cost about $1.10 and gave 47,936 current claims.

Of those, 37,145 are arguments, 7,991 are positions and 2,800 are commitments. Another person’s view is reported in 3,973 of them.

Known weak spots:

- Four long government-response documents hold 2,250 claims, mostly not about net zero.
- There are about 31,000 different subject names, too many to filter by until they are grouped.
