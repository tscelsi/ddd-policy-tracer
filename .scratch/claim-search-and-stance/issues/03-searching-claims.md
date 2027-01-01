# 03: Searching claims

Status: done

**What to build:** A question returns every matching claim, filtered by speaker, party on the day, date, kind and voice, with a count of claims matched and speeches searched.

**Blocked by:** 01.

- [x] Restatements are embedded, and quotes and restatements are keyword indexed.
- [x] Filters apply before ranking, and there is no fixed top ten.
- [x] Reported views are left out unless asked for.
- [x] The reading of the question is returned with the results.

## Log

- Relevance cut-off set to 0.45 after reading samples of real claims.
- Known gaps: "childcare" and "child care" only meet through meaning, some on-topic claims that use other words ("wind towers" for wind farms) fall just below the cut-off, and very short claims can rank too high.
