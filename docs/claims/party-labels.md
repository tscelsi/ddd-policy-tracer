# How party labels are corrected

Parliament’s own files sometimes give a member the party they joined later. The code now uses checked dates for seven members who changed party.

## What was wrong

Leah Blyth joined One Nation on 26 November 2026, but files from May 2026 already label her that way. The likely cause is that Parliament regenerates its files with the member’s latest party. That is an inference, not something Parliament has confirmed.

## How new data gets the right party

[party_history.py](../../ddd_policy_tracer/ingestion/hansard/party_history.py) lists each member’s parties with start dates and sources. `party_on` looks up the party on a given day. Members not in the list keep Hansard’s label.

Two places use it: making search passages (`ingestion/hansard/service_layer.py`) and loading speeches for extraction (`enrichment/claims/speech_source.py`).

| Member | Parties and start dates |
| --- | --- |
| Barnaby Joyce | Nationals, independent 27 Nov 2025, One Nation 8 Dec 2025 |
| Leah Blyth | Liberal, One Nation 26 Nov 2026 |
| Dorinda Cox | Greens, Labor 2 Jun 2025 |
| Gerard Rennick | LNP, independent 25 Aug 2024, People First 10 Sep 2024 |
| Fatima Payman | Labor, independent 4 Jul 2024, Australia’s Voice 9 Oct 2024 |
| Ian Goodenough | Liberal, independent 1 Jan 2025 |
| Tammy Tyrrell | Jacqui Lambie Network, independent 28 Mar 2024, Labor 14 May 2026 |

Two dates are less certain. Rennick’s move to People First rests on Wikipedia alone. Sources give 31 December 2024 or 12 January 2025 for Goodenough, but Parliament did not sit in between.

## How saved data is corrected

```bash
uv run python -m ddd_policy_tracer hansard correct-parties
uv run python -m ddd_policy_tracer hansard correct-parties --apply
```

The first command only lists wrong labels. The second changes the party on saved claims and passages, and nothing else.

The correction was applied to `data/new4.db` on 1 January 2027, to 599 claims and 854 passages, and the list is now empty. The copy from before it is `data/backups/new4-before-party-correction-2027-01-01.db`.

## What it does not fix

- The member table keeps one party per member, so pages that use it can still show an old party.
- Anyone who changes party in future must be added to the list by hand. [Ticket 10](../../.scratch/claim-search-and-stance/issues/10-correcting-party-labels-in-the-background.md) plans a background job that runs the correction and reports new changes to check.
