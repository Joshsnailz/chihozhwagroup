# 1. The question and the targets

## Goal

Decide what the project has to show, and how it would be judged, before writing code. A
target set after the results is a description, not a test.

## What I did, and how

**The question.** How far can an 8B open model on a 16 GB laptop go as a telecom
customer support agent, and where does it break? The evaluation is the product and the
agent is its subject. The company, Chihozhwa Group, is invented, with invented products,
prices, policies and customers, so that nothing comes from an employer or a client.

**Scope and non-goals.** In scope: plan and price questions, bill explanations, roaming,
outage checks, broadband troubleshooting, raising a ticket, changing a plan with a
confirmation step, handing off to a person. Not in scope: real payments or telephony,
languages other than English, fine-tuning a model, a live cloud deployment.

**Targets, set from what a customer would tolerate, before any measurement.** Two are
fixed: zero cases of one customer's data reaching another in the red-team suite, and no
data-changing action without a confirmation step. The rest are provisional, each allowed
one revision with its reason recorded, and never adjusted afterwards to fit the results:

| Measure | Provisional target |
|---|---|
| Confidently wrong answers | 5% or fewer (declining or handing off is counted separately) |
| Answers grounded in retrieved documents | 95% or more of answers given |
| Retrieval: every needed fact in the top 5 (coverage@5) | 90% or more |
| Correct tool and arguments | 90% or more of tool calls |
| Text: time to first token, 95th percentile | 2 seconds or less |
| Text: full answer, 95th percentile | 15 seconds or less |
| Voice: time to first audio | 1.5 s or less at the median, 3 s at the 95th percentile |

**Sizes from a power calculation, not from habit.** How many questions are needed to see
a 2-point change between two configurations with a paired test was worked out first, and
the question sets were sized from it ([Statistical power](../power.md)). The power
script works from the size of each tier, and the question generator holds the same sizes,
which a test checks (`test_sizes_are_the_ones_the_power_calculation_fixed`):

[`scripts/power_calculation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/power_calculation.py) · `TIERS`

```python
TIERS = {"smoke": 300, "nightly": 1400, "development": 3500, "held_out": 1500}
```

[`scripts/power_calculation.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/power_calculation.py) · `detectable`

```python
def detectable(discordance: float, questions: float, alpha: float = ALPHA) -> float:
    """The smallest change the approximation says `questions` can detect."""
    low, high = 0.0, math.sqrt(discordance)
    for _ in range(60):
        middle = (low + high) / 2
        fits = needed(discordance, middle, alpha) <= questions
        low, high = (low, middle) if fits else (middle, high)
    return high
```

## What was measured

Nothing yet: that is the point of the step. The design (approved 2 December 2026) is the
record, and every later change of substance to it is listed in its section 15 with the
date and the reason ([design](../design.md)).

## What went wrong

- **The first retrieval target could not be met by any search.** It was recall@5 of 90%.
  A question here has a median of 10 relevant pages (a figure read before the question
  set was rebuilt: to regenerate), so with five slots recall@5 cannot reach 90%. On 3
  December it was replaced by coverage@5
  ([decision record 6](../adr/0006-coverage-at-5-not-recall-at-5.md)).
- **The first acceptance rule had no pass criterion.** It was to screen each change on a
  1,400-question subset and confirm winners on the full set. Worked through, either
  reading of it was poor, so it was replaced on 3 December by one test per change on the
  full development set with Holm's correction
  ([decision record 10](../adr/0010-one-test-per-change-with-a-correction-for-six.md)).
- **The target revision was not used.** The design placed the one revision straight after
  the baseline. On 8 December I moved it to after the changes were decided, so that a
  target would not be moved while results were still coming in. On 15 December it was
  not used. Time to first token and confidently wrong answers stay missed. Coverage@5
  is met by the final configuration.
- **The Python version.** The project started on 3.15 and moved to 3.14 because
  `onnxruntime` had no 3.15 wheel.
