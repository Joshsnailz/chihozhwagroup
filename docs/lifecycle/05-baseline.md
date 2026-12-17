# 5. The baseline

## Goal

The simplest system that can be measured, run on the full development set, so that every
later change has one number to beat and one place its effect is measured from.

## What I did, and how

Keyword search (BM25) over whole pages, the five best pages, one fixed prompt, one request
to `qwen3:8b` with thinking off, temperature 0 and seed 0, and a reply held by a JSON
schema to an action (answer, hand off, decline) and a text. No tools. Nothing is retried.
The fixed instructions come first so the prompt cache covers them, and the pages and the
question come last ([Baseline and scoring](../components/baseline-and-scoring.md)):

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `messages`

```python
def messages(question: str, hits: list[Hit], system: str = SYSTEM) -> list[dict[str, str]]:
    # A section is named with its document, so two sections of one document can be told apart.
    documents = "\n\n".join(
        f"[Document {i}: {hit.path}{f', section {hit.section}' if hit.section else ''}]\n{hit.text}"
        for i, hit in enumerate(hits, 1)
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{documents}\n\nCustomer's message: {question}"},
    ]
```

Every run writes a record beside its rows (`run.json`: the commit, the model's digest and
quantisation, the settings, hashes of the inputs), appends one line a question so a long
run can be stopped and resumed, and keeps answering and scoring apart, so a change to the
scoring rule costs seconds, not hours ([decision record 13](../adr/0013-a-result-counts-only-from-a-clean-commit.md)).

```bash
uv run python -m chihozhwagroup.baseline --split development --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --out data/runs/baseline-development
```

## What was measured

Run `baseline-development-f307f40`; one run; the 3,500 development questions the system
was developed on, so in-sample; correct by rule (step 6 says how far the rule agrees with
a person).

| Measure | Result |
|---|---|
| Correct by rule | 2,418 of 3,400 (71.1%; 69.3 to 72.8) |
| Right action | 2,861 of 3,500 (81.7%) |
| Every needed fact among the five pages shown (coverage@5) | 2,650 of 3,196 answerable questions (82.9%) |
| Correct by rule where every needed fact was shown | 2,165 of 2,619 (82.7%) |
| Answerable questions answered and wrong by rule | 382 of 3,096 (12.3%), with 2,586 answered |
| Of 280 questions to decline | 191 declined, 69 handed off, 20 answered |
| First token of the reply, 95th percentile | 4.48 s (the search before it is not counted) |
| Model time | A mean of 4.36 s a question, 4.24 hours for the run |

Against the targets: coverage@5 82.9% against 90%, **missed**; first token 4.48 s against
2 s, **missed**; confidently wrong answers 12.3% against 5%, **missed**.

**Why it fails, on a small sample.** Of the baseline's replies to the 140 questions I had
labelled blind, I marked 47 wrong. Where the search had shown every needed fact (97
questions) 20 replies were wrong (20.6%; 13.8 to 29.7); where it had not (26), 24 were
(92.3%; 75.9 to 97.9). One cause a row, by a fixed order: the right answer was out of reach
from what the search showed in 22, the facts were shown or none were needed and the reply
failed in 13, the rewording asked something else in 6, a data defect in 5, other 1. Search
and model are not told apart on these 47, and they give no rate for the whole set.
`scripts/failure_causes.py` writes the sheet and counts the causes.

## What went wrong

- **The baseline handed off to teams that do not exist.** It handed off about one
  answerable question in ten, usually to an invented team. That led to the strict hand-off
  prompt, one of the six changes, written to differ from the baseline in the hand-off rule
  and nothing else:

    [`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `STRICT_HAND_OFF_RULE`

    ```python
    # The baseline handed off about one answerable question in ten, usually to a team that
    # does not exist ("coverage team", "bundles team"). This prompt differs from the baseline
    # in the hand_off rule and in nothing else.
    HAND_OFF_RULE = """\
    - "hand_off": the documents say this kind of request goes to a team of people. Say \
    which team is taking over."""
    STRICT_HAND_OFF_RULE = """\
    - "hand_off": only when a document says in so many words that this kind of request is \
    handed to a team, or the customer asks for a person or to make a complaint. Name the \
    team the document names and no other. A question about prices, coverage, roaming, \
    calls abroad, phones or plans is never handed off, however hard it is: answer it from \
    the documents, or decline if they do not hold the answer."""
    assert SYSTEM.count(HAND_OFF_RULE) == 1
    ```

- **Search was the larger problem.** The answer was out of reach from what was shown in
  22 of the 47 hand-marked failures, and every needed fact was findable within the best 50
  for 96.0% of answerable questions (step 7). That pointed at reordering the search, not
  at a bigger prompt.
- **Is one run enough?** Every full-set result is one run at temperature 0 with one seed.
  Where two 300-question runs of one configuration sent what looks like the same request,
  every reply was the same text (239 of 239; `scripts/repeat_agreement.py`). That is
  consistent with up to about 1.6% of replies differing, about 50 over a full run, so that
  a full run repeats exactly is an assumption, stated beside every result.
