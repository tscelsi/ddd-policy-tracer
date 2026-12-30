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
