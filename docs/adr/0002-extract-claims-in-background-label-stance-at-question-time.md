---
Status: accepted
---

# Extract claims in the background and label stance at question time

We want to answer questions such as "how has X's stance on Y changed?" and to let people search what was claimed, by whom and when. The same speeches give different answers in different Stance Contexts: Kevin Hogan's position on the net zero goal changed, while his opposition to Labor's plan for reaching it did not. So stance cannot be a fixed property of a passage or a person.

We extract Claims once, in the background, from saved speech parts, with no stance attached. When a question is asked, matching claims are labelled against one or more Stance Statements, each naming one context, and the resulting Assessments are saved for reuse. Movement over time is worked out by plain code within one statement at a time. Everything is stored in SQLite.

The model returns sentence numbers for a claim, never its text; code cuts the quote from the speech, so a quote cannot be misreported. Each claim also carries a restatement that makes sense on its own, used for search and labelling but never shown as the speaker's words.

The trade-off is a second derived corpus to extract, index and keep in step with the speeches, and a slower first answer for a new statement.

## Consequences

- No stance is stored against a person. This keeps the earlier decision not to persist a timeless stance profile.
- Implied positions are now recorded, which the earlier grounding rules did not allow. They are marked as implied and never count as evidence that a stance changed.
- A claim keeps the party its speaker belonged to on the day, because the talker table holds only each member's latest party.
- Any change of prompt or model gives a new extractor version. Claims from an older version, or from text that has since been corrected, stay as history but stop being current.
- Subjects have their own table, and links between claims (contradicts, same argument, responds to) get one later, so a graph can be generated from these tables.

## Considered Options

- **Do everything at question time from chunks.** Rejected: it cannot search across every speaker, and chunks cut across sentences.
- **Label stance during extraction.** Rejected: contexts would have to be guessed before anyone asks.
- **Store claims as triples in a knowledge graph.** Deferred: a bare triple loses the date, quote, context and basis, and the useful links between claims must be extracted whichever store is used. SQLite stays the source of truth if a graph is added.
- **Train a stance classifier.** Rejected for now: it needs labelled Hansard data we do not have, and published results are mostly on social media posts.
