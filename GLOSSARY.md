# Policy Document Ingestion and Analysis

This glossary defines the language used to acquire parliamentary sources and prepare their content for analysis.

## Hansard

**Hansard Proceedings Record**:
A dated record of proceedings published by the Australian Parliament. In this strategy, a record belongs to the House of Representatives (including the Federation Chamber) or the Senate.

**Discovered Document**:
A candidate proceedings record identified from an official source listing, before its content has been successfully acquired.
_Avoid_: NewSourceDocument

**Source Document Version**:
One successfully acquired snapshot of a proceedings record, including its transcript and source provenance. A later correction is a new version of the same record.

**Speech**:
A contribution by one primary speaker within a proceedings record. It may contain multiple ordered speech parts; text spoken by other speakers during an interjection is not part of that speech.

**Debate**:
An item of business in a proceedings record, named by its debate titles, that groups the speeches of many members. One member's contribution to it is a speech, not a debate.
_Avoid_: Debate (meaning a single speech)

**Bill Debate Summary**:
Where, when, and by whom a bill was debated: its sitting days per chamber, its debate stages (such as the second reading), each party's share of the words, its leading speakers, and which parties interjected on which.

**Sitting Day Summary**:
What Parliament did on one date, across every house that sat: each chamber's items of business in the order they were taken, each party's share of the words, the leading speakers, which parties interjected on which, and the speeches interrupted most often. The latest sitting day is the most recent date with a saved speech.
_Avoid_: Sitting day (meaning both houses together; a sitting day is one house's proceedings on one date)

**Speaking Timeline**:
When one member gave their speeches: how many they gave on each sitting day in each chamber. Over a long career the days are grouped into weeks or months so the bars stay readable.

**Member Activity**:
Who was most active over a period, by default the 90 days up to the latest saved speech: the members who said the most words and on which sitting days they spoke, the bills that drew the most speeches and who carried them, the members whose speeches rose most on the equally long period before (the risers), and who interjected or was interrupted most. Only members matching the members page's name, party and electorate filters are ranked.

**Words Spoken**:
The words a member said in their own speeches on a bill or sitting date, counting continuations but not interjections. Leading speakers are ranked by it, because a speech count treats a one-minute remark like a twenty-minute speech.

**Division**:
A recorded vote in one chamber on a contested question. Hansard lists every member who voted aye or no (or was paired) by surname and initials, with the tally and the clerk's result line. A division belongs to the debate and stage in which it was held.
_Avoid_: Vote (meaning the whole division; a vote is one member's aye, no or pair)

**Question (of a division)**:
The motion the chamber divided on, as the chair put it, such as "That the bill be now read a second time." It is read from the text just before the division ("The question is that ..." or "Question put: ..."); when Hansard does not state it there, it is left unrecorded rather than guessed.

**Running Order**:
An item of business as it was taken: its speeches and divisions in sequence, so each division reads with the argument that led to it and the speeches that followed. A division is read in its running order rather than on its own.

**Proceedings**:
Speeches and divisions in the order they were taken, read in Running Order. A bill's proceedings span all its debates and sitting days; one debate on a bill is read as those proceedings narrowed to that debate, not on a page of its own. Business that is not about a bill (a motion, say) has its own proceedings. Proceedings can leave the divisions out to read the speeches alone.

**Division Outcome**:
Whether the question put to a division was agreed to or negatived. The clerk's result line decides; when it says neither, the side with more votes carries it.

**Recorded Name**:
A voter's name as Hansard lists it in a division ("Smith, J. A."). It is matched to a member only when exactly one known member fits, preferring members who spoke that day; otherwise it is kept as recorded and shown as unmatched.

**Voting Against Party**:
A member's vote on the opposite side to most of their party's members in the same division, also called crossing the floor. Independents and members with no recorded party have no party line to cross. Parties are each member's latest recorded party.

**Speech Part**:
An ordered segment within a speech, such as an initial contribution, continuation, or interjection.

**Document Chunk**:
A bounded text passage derived from one speech for analysis. Each chunk remains traceable to its speech and proceedings record.

**Chunk Excerpt**:
The text of one stored Document Chunk shown in a browse or evidence view. It is not the full speech or proceedings record.

**Chunk Map**:
Every embedded Document Chunk placed on a plane so that chunks similar in meaning sit close together. It is derived from the embeddings and can be rebuilt at any time; positions have no meaning of their own and change with each build. It is a tool for inspecting chunks, separate from the speech-based browse pages.
_Avoid_: Embedding plot

**Chunk Cluster**:
A dense region of the Chunk Map, named by the words that set its chunks apart from the rest. Chunks between dense regions belong to no cluster. A cluster is not a topic assigned by Hansard or by a person.
_Avoid_: Topic, category

**Current Analysis Version**:
The newest source version with successfully persisted chunks. Earlier chunk versions remain historical; a newly acquired version does not replace the current analysis version until its chunk batch is saved.

**Backfill**:
A deliberate discovery run over a wider historical date range than the routine correction lookback, used to recover missed proceedings records.

## Asking questions

**Page Context**:
The speech, member, or bill page a question is asked from, sent along with the question, plus any Selected Passage. The question's wording decides its Page Context Role.
_Avoid_: Badge, context item, attachment

**Page Context Role**:
How a question uses its Page Context: as Exact-Match Scope, as a Seed, or unused when the question is about something else. It is inferred from wording and the user can swap it after the answer.

**Exact-Match Scope**:
The speeches, members, bills, and dates that evidence must come from. Identities of the same kind are alternatives; different kinds must all hold.
_Avoid_: Exact-match context, hard filter

**Seed**:
A speech, passage, member, or bill that steers the search toward related evidence elsewhere without restricting which evidence can be found.
_Avoid_: Seed context, hint

**Selected Passage**:
Text a user highlights within one speech part and adds to a question. It is either the subject of the question, quoted and citable, or a Seed.
_Avoid_: Quote, snippet

**Evidence Lane**:
A separately retrieved and cited set of passages for one subject or period that the question asks to keep apart, such as each member in a comparison or each month in a chronology.
_Avoid_: Side (when the lanes are periods), combined evidence (when attribution matters)

**Recent Period**:
What "lately" or "recently" means when the user gives no dates: the 90 days up to the latest saved speech, not up to today. It is the same period Member Activity uses by default.
_Avoid_: Last 90 days (when it implies today's date)

**Position Shift**:
A member's stated position changing between dated claims within one Stance Context. It is **reversed** when the direction changes (support to opposition, or the other way) and **qualified** when the direction holds but the conditions, scope or reasons change. Implied positions alone never establish a shift.
_Avoid_: Change of mind, flip-flop

**Position Contradiction**:
Two or more dated, attributed statements by the same member on the same topic whose positions cannot both hold. Used only for questions that ask about conflicting statements; otherwise describe the Position Shift. It describes the statements, never the member's motive or sincerity.
_Avoid_: Hypocrisy, flip-flop, inconsistency (as a judgement of the member)

**Emphasis Move**:
A member speaking to different Stance Contexts of a topic in different periods, such as arguing about a plan where they once argued about its goal. It is not a Position Shift.

## Claims and stance

**Claim**:
Something a speaker asserts, promises or argues about policy that another person could dispute or check. It is quoted exactly from one speech part and carries no stance. Headings, procedure, thanks and tabled lists are not claims.
_Avoid_: Statement (reserved for Stance Statement), triple

**Restatement**:
A claim rewritten to make sense on its own, for example by naming what "this policy" refers to. It is used to search and label claims and is never shown as the speaker's words.
_Avoid_: Paraphrase, normalized claim

**Question Reading**:
How a claim search understood a question: the topic left once speakers, parties, dates and kind became filters. It is always shown, and filters a reader chooses replace the ones it read.
_Avoid_: Query rewrite, parsed query

**Claim Kind**:
What sort of claim it is: a **commitment** (what someone will do or has promised), a **position** (what should or should not happen) or an **argument** (anything else asserted about how things are, why, or what will follow). Facts and judgements are both arguments, because speakers mix them and readers disagree on which is which.

**Claim Voice**:
Whether a claim is the speaker's **own** view or one they **reported** someone else as holding. A reported claim is never evidence of the speaker's position. A speaker recalling their own earlier words is speaking in their own voice, and the restatement says when they said them.

**Claim Subject**:
A thing a claim is about, such as "net zero by 2050". Claims connect to each other through shared subjects.
_Avoid_: Topic (the broad area a question names)

**Stance Context**:
The part of a topic a stance is about: its goal, a specific measure, or someone's handling of it. Stances are compared only within one context.

**Stance Statement**:
A Stance Context written as a sentence someone could support or oppose, such as "Australia should reach net zero by 2050".

**Assessment**:
The stance one claim takes on one Stance Statement: supports, opposes, conditional, unclear, or not about it. A side is **stated** when the claim itself gives the verdict and **implied** when it only follows from a narrower point. It belongs to a dated claim, never to a member.
_Avoid_: Stance profile

## Evaluating retrieval

**Retrieval Evaluation Case**:
A question paired with whether the corpus can answer it, its Expected Retrieval Plan, the Gold Evidence it must retrieve, and a review status. Only approved cases are scored. Questions about what Parliament did over a period, rather than what was said, are not retrieval evaluation cases.
_Avoid_: Answer evaluation example

**Question Family**:
A kind of question defined by the retrieval plan and gold evidence it needs, not by its wording. Two questions are in the same family when they need the same plan shape. The catalogue is `docs/QUESTION_FAMILIES.md`.
_Avoid_: Question type, category

**Expected Retrieval Plan**:
The reviewed interpretation a case requires before any search: its Exact-Match Scope, its Evidence Lanes with each lane's subject and period, and any ordering. A case fails if its plan differs, whatever is retrieved. Lanes are matched by scope, not by name.
_Avoid_: Expected filters (when lanes matter)

**Gold Evidence**:
The reviewed passages a case must retrieve in the top ten. All of them are required; extra results are allowed. For a case with Evidence Lanes they are grouped by lane, and each lane's passages must appear in that lane's own results.
_Avoid_: Alternative evidence, substitute evidence

**Capability Gap Case**:
An approved case that needs a capability the system does not yet have, kept in the set on purpose and reported apart from the core pass rate.
_Avoid_: Known failure, skipped case
