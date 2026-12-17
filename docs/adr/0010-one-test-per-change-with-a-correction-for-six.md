# 10. One test per change on the full development set, corrected for six

Status: accepted, 3 December 2026. The decision was made by it on 9 December 2026.

## Context

The design tests one change at a time against a baseline. With several changes and a
noisy score, the risk is a "win" that is chance: try six things at a 5% threshold each
and the chance that at least one passes by luck is about a quarter.

My first rule was to screen each change on a 1,400-question subset and confirm the
winners once on the full set. Worked through, that rule had no stated pass criterion,
and either way of reading it was poor: low power to see a real gain, or too many
false wins.

## Decision

1. **Six changes are in the family**: whole-document dense search, keyword fused with
   dense, reranking, search by section, thinking on, and a stricter hand-off prompt.
   Search by section was not run (see record 7). It stays in the family and counts
   as a p-value of 1, so the correction is still across six and the bar for the
   other five is where it was set before any result.
2. **Each is compared once** with the same baseline (keyword search, baseline prompt,
   reworded questions) on all 3,500 development questions, scored correct by rule.
3. **The test is paired.** Both configurations answer the same questions, so only the
   questions where they differ carry information.
4. **The p-value comes from a sign-flip test that keeps questions sharing an answer
   key together.** The set holds the same question in several wordings, and those move
   together. A test that treats them as independent (McNemar's) overstates the
   evidence.
5. **Holm's correction across the six** keeps the chance of any false win at 5%.
6. **A change is accepted only if it passes and is an improvement.**
7. **The held-out set is run once at the end**, on the final configuration and the
   first baseline.

Three things are measured on their own sets, outside the rule: a smaller model, tool
calling, and the adversarial set.

## What it can detect

With the two configurations disagreeing on 20% of questions, the full development set
(3,500 questions, 3,400 of them scored by rule) detects a change of about 2.6 points
at the first level of the correction, and 2.1 with no correction. The baseline and the
strict prompt disagreed less often (5.4% of questions), which makes smaller effects
detectable; the baseline and the two dense searches disagreed more often (22.9% and
57.4%). These figures are for
McNemar's test with every question treated as independent. The rule's grouped test is
more cautious, and its power is not calculated.

## What it costs

One full run is 4.24 hours of model time at the baseline's speed, more with the
reranker's search, and 19.2 hours with thinking on. The 1,400-question subset is kept
as a quick look, with no decision attached to it.

## What was decided

The decision is one run of `scripts/decide_changes.py` over all five comparisons, on
9 December 2026, after both hand checks of the scoring rule had met their pass marks
(record 9) and with every run scored at one commit.

To read with every line: correct by rule, with the rule checked by hand on baseline,
strict, fused and dense replies only; one run of each configuration; `qwen3:8b`,
temperature 0, seed 0; the 3,500 development questions the system was developed on,
so in-sample; 3,400 scored in both runs, on 1,987 answer keys; each change alone
against the first baseline, with no run combining two. Intervals are a bootstrap
over answer keys.

| Change | Correct by rule | Against the baseline | Right in the baseline only / in the change only | Under the rule |
|---|---|---|---|---|
| Baseline | 2,418 of 3,400 (71.1%) | | | |
| Strict hand-off prompt | 2,479 (72.9%) | +1.8 points (1.0 to 2.6) | 62 / 123 | Accepted |
| Reranking | 2,634 (77.5%) | +6.4 (4.9 to 7.8) | 194 / 410 | Accepted |
| Thinking on, output limited to 2,348 tokens | 2,594 (76.3%) | +5.2 (3.9 to 6.5) | 127 / 303 | Accepted |
| Keyword fused with whole-document dense search | 2,145 (63.1%) | -8.0 (-9.7 to -6.4) | 525 / 252 | Not accepted |
| Whole-document dense search | 777 (22.9%) | -48.3 (-50.8 to -45.7) | 1,797 / 156 | Not accepted |
| Search by section | not run | | | Counted as a p-value of 1: not passed |

Each grouped p-value is below 0.0001 (four of the five are at the smallest value the
test as run can give), and each is below the strictest level of the correction
(0.0083). So the order in which
the six are tested cannot change an outcome. Only the strict prompt has a level of
its own: its step is tested at 0.025.

What "accepted" does not say, for each of the three:

- **Strict prompt.** 30 of its net 61 questions are on the 280 questions to decline,
  where 29 of the 33 gained are a hand-off turned into a decline
  (to regenerate: counted from the run's rows; no committed command), and 31 are on the
  3,096 answerable ones (+1.0 point, 0.2 to 1.8). Wrong answers given did not fall
  (382 to 387 of 3,096). The score counts a hand-off on a question to decline as
  wrong, a choice recorded on 4 December before the strict run existed. With such a
  hand-off counted right instead, the difference is +0.9 points (0.15 to 1.6): on
  that reading the p-value is 0.023 against the 0.025 strict's step is tested at; a
  reading, not a test, and the margin is narrow.
- **Reranking.** The wait with the search in it is 5.58 seconds at the 95th
  percentile against a 2-second target; coverage@5 is 92.7% against 82.9%, on
  development. No reranked reply has been checked by hand, and the reranker was
  chosen on development questions (record 17).
- **Thinking on.** The reply starts after a median of 14.1 seconds (95th percentile
  37.65 seconds), 32 questions got no reply after about 110 seconds
  (to regenerate: counted from the run's rows; no committed command), hand-off
  requests right fell from 23 to 14 of 24, and answerable questions declined rose
  from 196 to 479 (record 4). No reply made with thinking on has been checked by
  hand.

The rule decides each change alone. What goes into the final configuration is a
second decision, with the costs above in view: record 17.

## Consequences

- A small real gain can be missed. How small depends on how often the two
  configurations disagree: by the same calculation the set detects about 1.4 points
  at the 5.4% disagreement measured for the strict prompt, and 2.6 at 20%. The
  correction itself costs power: a change the uncorrected test would detect 80 times
  in 100 is detected 54 to 56 times in 100 at the first level. That is the price of
  not fooling myself.
- All six comparisons are in-sample: the baseline and the changes were developed on
  these questions. The held-out run is the only out-of-sample estimate, and it covers
  the baseline and reranking only (record 11). The strict prompt and thinking on have
  no held-out run.
- The known defects of the data do not change any outcome. With the 73 development
  questions left out whose key or label is known wrong, no comparison reads
  differently (record 18). The rule reads the all-questions figure.
- One run per configuration, one seed, temperature 0. Run-to-run variation is checked
  only as far as two pairs of 300-question runs go: where the request looks the same,
  every reply is the same text (239 of 239 and 250 of 250, one check on the same
  questions; `scripts/repeat_agreement.py`). That is consistent with up to about 1.6%
  of replies differing between two full runs, about 50 questions, so that a full run
  repeats exactly is an assumption.

## Sources

- `uv run python scripts/power_calculation.py --pair BASELINE CHANGE --run BASELINE
  --changes 6` on the development runs: the detectable differences and the measured
  disagreement (`power.md`).
- `scripts/compare_runs.py` and `scripts/decide_changes.py`: the comparison and the
  rule.
- The decision: `runs/decide-changes-at-40d8022.txt`, from
  `runs/compare-*-development-at-40d8022.json` (`scripts/compare_runs.py --out`, with
  `--hand-off-on-a-decline-counts` and `--without-known-defects`), all from the clean
  commit `40d8022`.
- The false-win rates behind choosing the grouped test came from a simulation.
  **To regenerate**: there is no committed command for it.
