# 04: Labelling stance per context

Status: ready-for-agent

**What to build:** Claims found for a question are labelled against the statement it names, or against two to five proposed contexts, and the labels are reused.

**Blocked by:** 02, 03.

- [x] A named context is used as given; a bare topic gets proposed contexts.
- [x] Each assessment records stance, stated or implied, condition and reason.
- [x] The labeller is not told the speaker or party.
- [x] A repeated statement labels only claims it has not seen.
- [ ] Stance is scored on Hogan, Price, Liddle and Labor controls.

## Log

- 2027-01-01: Built with a `stance` command and tested with scripted models; no real model has been run yet. Started before ticket 02's remaining reviews, since stance is scored separately from extraction.
- 2027-01-01: The answer key has 120 drafted labels: 60 claims, on the net zero goal and on Labor's plan. Nobody has reviewed them. Price has only 5 net zero claims and Liddle 8, so all of theirs are in it.
- The HTTP endpoint waits for ticket 06, so that nothing can spend money through the API before the page needs it.
- 2027-01-01: First real run with `gpt-6-luna+low:396e9927`, 1.1 US cents in all. On the key it agreed on 94 of 120, never chose the opposite side, and scored 0.85 on stated stance (0.66 for Hogan alone). Three Hogan labels differed between two runs on the same statement, none of them changing side.
- 2027-01-01: "What is Kevin Hogan's stance on net zero?" proposed the goal and the Net Zero Economy Authority, so his criticism of Labor's plan was not captured. Statements are now chosen from a spread of claims, half of them the question's own, and ask for the plan as a whole.
- 2027-01-01: After reading the disagreements, the instructions now say that reporting is not taking a side, and keep goal and plan further apart. Two drafted answers were wrong and were corrected. The instructions have now been tuned on this key, so a fair score needs claims it has not seen.
