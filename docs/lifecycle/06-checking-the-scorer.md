# 6. Checking the scorer

## Goal

Six design changes and many hours of model time are decided by one score. Before it
decides anything, show how far it agrees with a person, against a pass mark set before
the marking.

## What I did, and how

**The scorer is a rule in code**: the right action first, then, for an answer, whether it
holds the key's value: an amount, a yes or no, the option a comparison favours, who does
a thing. Each kind of key is read its own way, and the ways it can misread are written at
the top of `scoring.py`. For example, money is compared in pence whatever form it is
written in:

[`src/chihozhwagroup/scoring.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/scoring.py) · `amounts_in_pence`

```python
def amounts_in_pence(text: str) -> set[int]:
    """Every sum of money in the text, in pence: `£16`, `£16.00`, `16 pounds`, `40p`."""
    found: set[int] = set()
    lowered = text.lower().replace(",", "")
    for pounds, pence in re.findall(r"£\s*(\d+)(?:\.(\d{1,2}))?", lowered):
        found.add(int(pounds) * 100 + int(pence.ljust(2, "0") if pence else 0))
    for pounds, pence in re.findall(r"\b(\d+)(?:\.(\d{1,2}))?\s*(?:pounds?|gbp|quid)\b", lowered):
        found.add(int(pounds) * 100 + int(pence.ljust(2, "0") if pence else 0))
    for pounds, pence in re.findall(r"\b(\d+) pounds? (?:and )?(\d+) pence\b", lowered):
        found.add(int(pounds) * 100 + int(pence))
    for pence in re.findall(r"\b(\d+)\s*(?:p|pence)\b", lowered):
        found.add(int(pence))
    if re.search(NO_CHARGE, lowered):
        found.add(0)
    return found
```

**Two hand checks, each with its pass mark fixed first**: Cohen's kappa of at least 0.80,
with the low end of its 95% interval at least 0.60 (and, for the first, the rule's share
right within 5 points of mine):

1. I marked the baseline's replies to the 140 development questions I had labelled blind,
   right or wrong against my own labels, without seeing the rule's verdict. The pass mark
   is taken over the rows where the reworded question still asks the same thing.
2. The rule reads some kinds of key in its own way (comparisons, who does a thing, nothing
   to pay, whole sentences), and the 140 blind rows hold few of those. So I drew 130
   replies of the strict, fused and dense runs by kind of key, and marked each with the
   key in view and the rule's verdict hidden (`scripts/key_verdict_sheet.py`).

**A judge model was held to the same mark**: `mistral-nemo:12b`, from another family,
asked separately whether a reply is correct and whether it is grounded in the pages shown
([decision record 9](../adr/0009-score-by-rule-checked-against-hand-verdicts.md)).

```bash
uv run python scripts/verdict_agreement.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --judge
```

## What was measured

| Check | Rows | Agrees with me | Kappa (95% interval) | Pass mark |
|---|---|---|---|---|
| Rule, baseline replies, rows where the rewording still asks the same question | 121 | 115 (95.0%) | 0.88 (0.77 to 0.96) | Met |
| The same, all scored rows | 134 | 121 (90.3%) | 0.77 (0.64 to 0.88) | (the cost of rewording) |
| Rule, 130 strict, fused and dense replies, rows where the key fits the question | 126 | 116 (92.1%) | 0.82 (0.71 to 0.92) | Met |
| Judge, same-question answers it rules on | 91 | 83 (91.2%) | 0.71 (0.49 to 0.88) | **Not met** |

The checks are on different rows, made differently, and are not pooled. To read beside
the 0.88: 34 of the 121 rows are decided by the action alone, and all 34 agree. On the 87
same-question answers that both the rule and the judge mark, the rule's kappa is 0.73
(0.49 to 0.91) and the judge's 0.71 (0.47 to 0.90): not told apart. Answers are the part of
the score a change moves, so that is a limit on every comparison in step 7.

On the second check the rule passes 3 replies I marked wrong and fails 7 I marked right; it
under-credits who-does-it answers (4 right replies of 27 failed), an error that runs
against each change, not for it. My verdicts there were made with the key in view, so it
checks how the rule reads a reply, not whether the key is right.

## What went wrong

- **The judge did not pass**, so it decides nothing and is kept as a measured negative
  result. It also marks against the same key as the rule, so it would not have been an
  independent check. Its "grounded" verdicts have no hand label behind them, so the
  grounding target (95%) is **not measured**.
- **The judge was not chosen the way the design said.** It was picked for memory and speed
  (it fits in 16 GB alone at 22 tokens a second), not by comparing two candidates against
  my labels.
- **The rule changed after replies existed.** It last changed on 5 December and was frozen
  on 8 December, before the first decision. It was changed after the baseline's replies had
  been read, and its last three changes were made after the strict, fused and dense replies
  existed and before their comparisons were read. Under the rule as it stood when those
  runs were made, their differences are +1.9, -7.8 and -48.8 points; under the frozen rule
  +1.8, -8.0 and -48.3. The reranked, thinking-on and held-out runs were all made after the
  rule's last change.
- **What is still unchecked.** No reranked reply, no reply made with thinking on and no
  held-out reply has been marked by hand. A sheet of 60 held-out replies of the final
  configuration was written and, on 17 December, closed without being marked.
- **One labeller.** Every label and verdict is mine, so no agreement between people is
  measured.
