# Statistical power: what the question sets can and cannot detect

Draft, brought up to date 15 December 2026. Unless a line says otherwise, every figure
is from the command below, run on the full development runs (saved outputs
`runs/power-development-strict-33034b2.json`, `-hybrid-` and `-dense-`). One run of
each configuration, seed 0, temperature 0.

```
uv run python scripts/power_calculation.py --pair data/runs/baseline-development-f307f40 data/runs/NAME-development-645996d --run data/runs/baseline-development-f307f40 --changes 6
```

with NAME one of `strict`, `hybrid`, `dense`. The verdicts it reads are correct by rule
as scored at commit `c79e54a`; the scoring rule has not changed since.

## What "detect" means here, and its main limit

"Detects X points" means: if a change really moves the share correct by X points, a
paired test at the 5% level finds it 80 times in 100 (78 to 79 by the exact test). The
figures are for **McNemar's test with every question counted as independent**. That is
not the test that decides a change. The deciding test keeps questions that share an
answer key together, and I have not calculated its power. Its real figure lies between
the "independent" numbers and the "worst case" numbers below.

## How often two configurations disagree

Two configurations answer the same questions, so only the questions where one is right
and the other wrong carry information. The share of such questions (the discordance)
sets how small a difference can be seen.

Of the 3,400 development questions the rule scores in both runs (100 with list answers
are not scored):

| Change, against the baseline | Questions they disagree on | Share |
|---|---|---|
| Strict hand-off prompt | 185 | 5.4% |
| Keyword fused with whole-document dense search | 777 | 22.9% |
| Whole-document dense search | 1,953 | 57.4% |

These are in-sample, by the rule, one run each. They are what these three changes did,
not what a prompt change or a retrieval change does in general. The sizes of the sets
were fixed beforehand on an assumed 20%. The same figure for reranking and for
thinking on, which were run later, is **to regenerate**: the command gives it with
`--pair`, and no output of it is saved for those two runs.

## Smallest difference detected

Development set, for 3,500 questions, of which 3,400 are scored by rule. Points of the
share correct.

| Discordance | One test at 5% | First level of Holm's correction (0.83%, six changes) |
|---|---|---|
| 10% assumed | 1.5 | 1.9 |
| 15% assumed | 1.8 | 2.3 |
| 20% assumed | 2.1 | 2.6 |
| 30% assumed | 2.6 | 3.2 |
| 5.4%, as measured for the strict prompt | 1.1 | 1.4 |
| 22.9%, as measured for the fused search | 2.3 | 2.8 |
| 57.4%, as measured for whole-document dense search | 3.6 | 4.5 |

At the 3,400 questions actually scored, the one-test figures are 1.12, 2.30 and 3.64 at
the three measured discordances, and 2.15 at 20%.

The development set detects 2 points with one test when the configurations disagree on
fewer than 17.8% of questions, and at the first Holm level on fewer than about 11.6%.

The correction has a price: a change the uncorrected test would detect 80 times in 100
is detected 54 to 56 times in 100 at the first Holm level.

Held-out set, 1,500 questions, one test at 5%: 2.3 points at 10%, 2.8 at 15%, 3.2 at
20%, 4.0 at 30%. No correction applies, because the held-out set was run once, as one
planned comparison: the first baseline against the final configuration (the baseline
prompt with reranking). Those two runs disagreed on 17.7% of the questions scored in
both, and at that measured figure the held-out set detects about 3.0 points, or 5.1 in
the worst case for repeated questions described below. These three figures are **to
regenerate**: the command gives them with `--pair` on the two held-out runs, and no
output of it is saved.

## Repeated questions: the worst case

The questions are not all independent. The 3,500 development questions rest on 2,031
answer keys (the largest group has 7 questions); the 1,500 held-out questions rest on
815 (largest 8). If every question sharing a key always moved together, the sample
would in effect shrink by a factor of 2.52 for development and 2.86 for held-out.

In that worst case, with one test at 5%, the development set detects 3.4 points at 20%
discordance (1.8 at 5.4%, 3.6 at 22.9%, 5.7 at 57.4%), and the held-out set 5.5 at 20%.
The real effect is between the independent figure and this one and has not been
measured. This worst case covers questions that share an answer key only, not ones
that share a product or a fact across keys.

## Time

The baseline configuration (thinking off, keyword search, five documents) took a mean
of 4.36 seconds a question for the model call, which is 4.24 hours for the 3,500
development questions, in one run. The search is not in that time. With thinking on,
output limited to 2,348 tokens, it was 19.7 seconds a question and 19.2 hours
(`runs/power-model-time-thinking-baseline-at-40d8022.json`). A run that reranks spends
time in the search as well, which this command does not count: the model time of the
reranked runs and of the held-out pair with the search in it is **to regenerate**.

## What I do not claim from this

- That the deciding test has 80% power at any of these figures.
- That a comparison "had the power" to find the difference it found. Power is worked
  out before a result, not read back from it.
- That the held-out result is confirmed because the difference found is larger than
  the difference the set detects. That is the same mistake.
- A discordance for a change in general, or for the change that was not run (search
  by section).
