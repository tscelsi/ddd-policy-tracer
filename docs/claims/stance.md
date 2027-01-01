# How stance labelling works

Stance labelling says whether each claim a search finds supports or opposes a specific statement. It runs when someone asks, uses a paid model, and saves every label so that it is paid for once.

It works from the command line. The Claims page does not show stance yet.

## From question to labels

Files are in [completion/claim_stance/](../../ddd_policy_tracer/completion/claim_stance).

1. **Find the claims** (`service_layer.py`). It uses [claim search](search.md), and takes the most relevant claims up to a limit, 200 by default.
2. **Choose the statements** (`proposing.py`). A statement you give is used as it is. Otherwise a model reads the question: if it names what to judge, there is one statement; if it gives only a topic, there are two to five.
3. **Look up saved labels** (`repository.py`). Only claims with no label for that statement go further.
4. **Label the rest** (`labelling.py`). The model judges 20 claims at a time against one statement. Each batch is saved as it arrives.
5. **Report** the labels for each statement, how many claims have none, and any failures.

Statements are proposed from up to 60 claims: half from the question's own results and half from everyone's on the topic. They are spread from the best match to the weakest, so that arguments about a plan are seen as well as claims that name the goal. Statements used before for the topic are offered again, so two members can be compared on the same wording.

## Why statements, and not topics

“Net zero” mixes different things. A member can support the goal and oppose the plan, so each is its own statement:

| Kind | Example |
| --- | --- |
| Goal | Australia should reach net zero emissions by 2050 |
| Measure | Australia should build nuclear power |
| Handling | The Labor government's plan for reaching net zero is good for Australia |

## What a label holds

| Field | Meaning |
| --- | --- |
| `stance` | `supports`, `opposes`, `conditional`, `unclear`, or `not_about` when the claim takes no position on the statement |
| `basis` | `stated` when the claim itself gives the verdict, `implied` when it only follows from a narrower point, such as one cost. Empty for `unclear` and `not_about` |
| `condition` | What must hold, when the stance is `conditional` |
| `reason` | The claim's main reason, in at most 20 words. It is the model's wording, not a quote |

For example, Kevin Hogan's “We want this country to do its job by meeting net zero by 2050” (27 March 2024) should be `supports`, `stated` on the goal, and `not_about` on Labor's plan.

Labels that contradict themselves, such as a side with no basis, are dropped. The claim counts as unlabelled and is tried again next time.

## What the labeller is not told

It never gets the speaker or their party, so it cannot judge a claim by who made it. It sees the quote, the sentence on each side, the debate title and the restatement. Speaker names that Hansard prints inside the text, such as “Senator WATT:”, are removed from those sentences. A claim can still name a party itself, as in “Labor's plan”.

## Running it

```bash
# Free: shows saved labels and counts the ones missing
uv run python -m ddd_policy_tracer stance "What is Hogan's stance on net zero?" \
  --statement "Australia should reach net zero emissions by 2050" --saved-only

# Paid: labels what is missing and prints every claim
uv run python -m ddd_policy_tracer stance "What is Hogan's stance on net zero?" --show-claims
```

It uses OpenAI, with `OPENAI_MODEL` or `gpt-6-luna` at low effort. `--service-tier flex` halves the price and is slower. Three failed batches in a row stop the run.

## Where labels are kept

| Table | Holds |
| --- | --- |
| `stance_statements` | Each statement once, whatever its capitals or closing full stop |
| `stance_questions` | Which statements a question was judged on, so asking again gives the same ones |
| `claim_assessments` | One label per claim, statement and labeller version |

The version joins the model, its effort and a hash of the instructions, so changing any of them labels again and keeps the old labels. No stance is ever saved against a member.

## Checking quality

[claim_stance_answers.json](../../scripts/claim_stance_answers.json) holds 120 expected labels: 60 claims on two statements. They come from Hogan, Price, Liddle and Labor members, plus 12 from other speeches to cover conditional support. **Claude drafted these answers and nobody has reviewed them yet**, so scores against them are provisional.

```bash
uv run python -m scripts.evaluate_claim_stance --labels /tmp/stance.json
```

The first run, on 1 January 2027, agreed on 94 of 120 and never chose the opposite side. It scored 0.85 on stated stance, and cost 0.6 US cents. The instructions were improved afterwards using its mistakes, so this key can no longer give a fully fair score.

It prints agreement, claims put on the opposite side, and macro F1 on stated stance, which should reach 0.80. It also lists every disagreement. Adding `--saved-only` scores the same labels again for free.
