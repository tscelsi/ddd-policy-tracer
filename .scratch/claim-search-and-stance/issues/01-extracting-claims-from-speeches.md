# 01: Extracting claims from speeches

Status: ready-for-agent

**What to build:** An operator can extract exactly quoted claims from chosen speeches into SQLite, resume an interrupted run, and see what was processed, skipped, rejected and failed.

**Blocked by:** None.

- [x] Claims are quoted by sentence number from the main speaker's own words.
- [x] Claims carry a restatement, kind, voice, subjects, and the party on the day.
- [x] Unusable drafts are rejected and counted.
- [x] Re-running skips completed speeches and retries failed ones.
- [x] A corrected speech or a new extractor version replaces the current claims and keeps the old as history.
- [x] A command extracts by phrase, by speech, and up to a limit.
