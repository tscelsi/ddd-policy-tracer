# 02: Scoring extraction against reviewed speeches

Status: ready-for-agent

**What to build:** A maintainer can score an extractor version against reviewed claims from net zero speeches, and see what it missed.

**Blocked by:** 01.

- [ ] 60 net zero speeches are chosen across parties, periods and debate types, split into a tuning set and an unseen set.
- [ ] Draft claims are reviewed by a person before they count.
- [ ] The report gives claims found, false claims, restatement and voice accuracy against the bars in the spec.
- [ ] All net zero speeches are extracted once the bars are met, and the real cost is recorded.

## Comments

- 2026-12-31: Five speeches are reviewed (73 claims; 72 drafts right, 1 corrected) and saved as the answer key, all from the tuning set. Two claims in them were left unmarked and count neither way. `scripts/evaluate_claim_extraction.py` scores a run against the key. Next: run the real model on these five, then review more speeches from the unseen set.
- 2026-12-31: First run with `gpt-6-luna:7484800f`: 70 of 73 found (one of them a wrong pairing), voice 69/70, kind 44/70, 130 claims extracted of which 21 had no reviewed match and 39 need reading. Most kind errors were judgements labelled as facts. The instructions now give an order for choosing the kind and ask for one claim per point.
- 2026-12-31: Second run with `gpt-6-luna:3f406a60`: 69 of 73 found, voice 68/69, kind 57/69, 94 claims, 15 with no reviewed match. The instructions are now frozen for a fair test on five speeches drafted before any model run and not used for tuning (`scripts/claim_extraction_drafts.json`, 112 claims, 4 of them reviewed). Score them with `--answers scripts/claim_extraction_drafts.json --count-unreviewed`; the result is provisional until a person settles the disagreements.
- 2026-12-31: Models compared on all ten speeches with the frozen instructions. Counts use 73 reviewed claims plus 112 drafts that are mostly unreviewed. Claude wrote the drafts, so its scores on them may be flattering. Costs are half price (flex or batch; batch is not built for Claude) for net zero, then the whole corpus.
  - `gpt-6-luna`, default effort: 175/185 found, $2.65 and $43.
  - `gpt-6-luna+low`: 173/185 found, kind 143/173, voice 172/173, one clear change of meaning, $1.50 and $25.
  - `claude-opus-5-6+medium`: 177/185 found, kind 151/177, voice 175/177, no clear change of meaning, $82 and $1,300.
  - `claude-haiku-5-5+low`: 164/185 found, kind 133/164, voice 162/164, two changes of meaning, $2.50 and $40.
  - `gpt-6-luna+none`: 166/185 found. `gpt-4o-mini`: 99/185 found. Qwen3 8B run locally: 35/42 found before the test was stopped, kind 49%.
  - Most of Opus's kind errors swap fact and judgement, as they do for the other models, so the line between the two needs settling before a stronger model is worth paying for.
- 2026-12-31: Facts and judgements are merged into one kind, `argument`, and the instructions now say to keep "we all" and promises as they are. Those two rules came from errors on the unseen speeches, so those speeches no longer count as unseen.
- 2026-12-31: Retest with `gpt-6-luna+low:2022d5b4`: 170 of 187 found (91%), kind 92%, voice 98%, three clear changes of meaning in 170. The five formerly unseen speeches alone reached 88% found.
- 2026-12-31: All 1,295 speeches containing "net zero" are extracted: 47,381 claims, no failures, 3.61M tokens in and 3.67M out, about $1.10, 35 minutes. In a random sample of 40 claims, read by Claude and not by a person, 35 were right in every respect; two changed the meaning, two had the wrong voice and one the wrong kind.
- 2026-12-31: Follow-ups for search and stance. Four government-response documents hold 2,250 of the claims and are mostly not about net zero, so stance results should leave them out. One Nation appears under two party codes (ON and PHON). There are 30,971 distinct subject names, so subjects need grouping before they are useful as filters.
- 2026-12-31: The 19 speeches that only write "net-zero" are added: 555 claims, about 1.4 cents. There are now 47,936 current claims from 1,298 speeches; 16 more were read and gave none. The government-response documents are `2026-03-31_senate_main_3_0_0_0`, `2024-08-13_senate_main_20_0_0_0`, `2026-04-01_senate_main_12_2_0_0` and `2026-03-24_senate_main_18_1_0_0`.
