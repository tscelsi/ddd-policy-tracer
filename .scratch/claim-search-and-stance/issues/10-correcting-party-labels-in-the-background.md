# 10: Correcting party labels in the background

Status: needs-triage

**What to build:** A background job runs every so often, corrects saved party labels from the checked list of dates, and reports members whose label changed without an entry in that list.

**Blocked by:** None. Saved for later at the owner's request (2026-12-31).

- [ ] The job runs on a schedule without anyone starting it, and a missed run is caught up by the next one.
- [ ] Wrong labels on saved claims and passages are corrected for members in the checked list, and each run records what it changed so that it can be undone.
- [ ] A member whose Hansard label changes, or switches back, and who is not in the list is reported for a person to check. The job never guesses a date.
- [ ] A new entry in the list needs a date and a source, and a person's approval.
- [ ] A run that finds nothing wrong changes nothing.

## To decide

- Where it runs and how often. New labels arrive only when Hansard is ingested, so running after each ingestion may be enough.
- Where the checked dates live: in code, as now (`party_history.py`), or in a table that can be edited without a release.
- Whether the member table should hold a party history, so that pages showing one party per member are right too.

## Comments

- 2026-12-31: The manual version exists: `hansard correct-parties` lists wrong labels and `--apply` corrects them. See `docs/claims/party-labels.md`.
