# 9. Score by rule, checked against hand verdicts. The model judge did not pass.

Status: accepted, 4 to 8 December 2026. Both hand checks of the rule met their pass
marks; the judge did not.

## Context

Six design changes, and many hours of model time (4.24 hours for the baseline run
alone and 19.2 for the run with thinking on), are decided by one score. The score has
to be something I can show is right, not something that looks plausible.

There are three ways to mark an answer: a person reads it, code checks it against the
answer key (a rule), or a second model reads it (an LLM judge). A person does not
scale to 3,500 answers a run. So the question is which automatic marker agrees with a
person, and how well.

## Decision

1. **The deciding score is "correct by rule".** The right action first (answer,
   decline, or hand off to a person). Then, for an answer, whether it holds the key's
   value: an amount, a yes or no, the option a comparison favours, who does a thing.
   List answers are not scored.
2. **The rule is checked against my own verdicts before it decides anything.** I
   labelled 140 development questions blind (the answer, without seeing the key), then
   marked the baseline's 140 replies right or wrong against my own labels, without
   seeing the rule's verdict.
3. **The pass mark was set before I marked a verdict**: Cohen's kappa (agreement
   corrected for chance) of at least 0.80, with the low end of its 95% interval at
   least 0.60, and the rule's share right within 5 points of mine. It is taken over
   the rows where the reworded question still asks the same thing, because where the
   wording changed the question the rule and I are marking against different right
   answers whatever the rule does.
4. **A judge model gets the same pass mark, and is used only if it meets it.**

## What happened

Baseline replies, 140 blind-labelled development questions, labels and verdicts marked
by me:

| Marker | Rows | Agrees with me | Kappa (95% interval) | Pass mark |
|---|---|---|---|---|
| Rule, same-question rows | 121 | 115 (95.0%) | 0.88 (0.77 to 0.96) | Met |
| Rule, all scored rows | 134 | 121 (90.3%) | 0.77 (0.64 to 0.88) | (shown for the cost of rewording) |
| Judge (`mistral-nemo:12b`), same-question answers it rules on | 91 | 83 (91.2%) | 0.71 (0.49 to 0.88) | Not met |
| Judge, all answers it rules on | 100 | 85 (85.0%) | 0.54 (0.32 to 0.73) | (shown for the cost of rewording) |
| Rule, same-question answers both mark | 87 | 81 (93.1%) | 0.73 (0.49 to 0.91) | (not the rows the mark was set over) |
| Judge, same-question answers both mark | 87 | 80 (92.0%) | 0.71 (0.47 to 0.90) | (same) |

The judge gives a verdict only where the question has an answer and an answer was
given: 100 of the 140 replies.

The rule's share right was 90 of 121 against my 86: it passes 5 replies I failed and
fails 1 I passed, too few to say it leans either way.

Two things to read beside the 0.88:

- 34 of the 121 rows are decided by the action alone (the agent declined or handed
  off), and all 34 agree. On the 87 same-question answers that both the rule and the
  judge mark, the rule agrees with me on 81, kappa 0.73 (0.49 to 0.91), and the judge
  on 80, kappa 0.71 (0.47 to 0.90). The two are not told apart on these rows, so this
  is not "the rule passed and the judge failed" on answers. The pass mark was set
  over all same-question rows and is met as it was set; answers are the part of the
  score a retrieval or prompt change moves, so this is a limit I state beside the
  changes' results.
- My verdicts counted a correct answer with a false extra statement as wrong. The rule
  does not read extra statements.

**The judge is not used.** It is kept as a measured negative result: on this machine
an LLM judge from another model family did not reach the agreement set for it. It also
marks against the same answer key as the rule and shares most of the rule's
disagreements with me (to regenerate: counted from the run's rows; no committed command),
so it would not have been an independent check. Its
"grounded in the documents" verdicts have no hand label to be checked against, so the
design's grounding target (95%) is **not measured**. (Whether its "not
grounded" verdicts are right is not known: I have not read them.)

One departure from the design, stated plainly: the judge model was picked for memory
and speed (it fits in 16 GB alone at 22 tokens a second), not by comparing two
candidates against my labels as the design said.

## The second check: 130 replies, with the answer key in view

The rule reads some kinds of answer key in its own way: comparisons, who does a
thing, nothing to pay, and keys that are a whole sentence. The 140 blind rows hold
few of those. So I drew 130 replies of the strict, fused and dense development runs
by kind of key, from development questions that are not blind-labelled, and marked
each right or wrong with the answer key shown beside the reply and the rule's
verdict hidden. The pass mark was set before I marked it: kappa of at least 0.80
with the low end of its 95% interval at least 0.60, over the replies where the key
fits the question as asked. The interval is a bootstrap over answer keys.

| Rows | Agrees with me | Kappa (95% interval) | Pass mark |
|---|---|---|---|
| The 126 replies where the key fits the question as asked | 116 (92.1%; 86.0 to 95.6) | 0.82 (0.71 to 0.92) | Met |
| All 130 | 120 | 0.83 (0.73 to 0.92) | (shown beside it) |

On the 126 the rule passes 3 replies I marked wrong and fails 7 I marked right: 81
right by rule against 85 by hand, 3.2 points apart, and the two kinds of error are
not told apart in size. To read beside it:

- My verdicts were made with the key in view, so this checks how the rule reads a
  reply against a key. It does not check that the key is right.
- 25 of the 126 replies are word for word the baseline's reply to the same question (to regenerate).
- Every nothing-to-pay row has a key of "free". The development questions with a key
  of £0.00 share a fact with a blind-labelled question and were left out of the draw.
- The rule under-credits who-does-it answers: it failed 4 right replies of the 27 in
  the sample. That error runs against each change, not for it.
- The 3 wrong replies it passed are all in the dense run, so the rule agrees least
  where the search fails.

The two checks are on different rows, made differently, and are not pooled or set
side by side as one figure.

## Known limits of the rule

- Yes/no answers are read from the first yes or no word in the opening six words.
- A comparison reply that gives both figures and does not say which is better counts
  wrong (my choice: the customer asked which).
- Who-does-it answers are under-credited, as above.
- A key that is a bare number matches any reply that holds that number.
- The rule was checked by hand on baseline, strict, fused and dense replies only. No
  reranked reply, no reply made with thinking on and no held-out reply has been
  marked by hand. A sheet of 60 held-out replies of the final configuration was
  written and, on 17 December, closed without being marked.

## Consequences

- Every figure is labelled "correct by rule". It is not called accuracy, and the rule
  is not called validated.
- The rule last changed on 5 December (commit `348bbaa`) and was frozen on
  8 December, before the first decision. It was changed after the baseline's replies
  had been read, and its last three changes were made after the strict, fused and
  dense replies existed and before their comparisons were read. Under the rule as it
  stood when those runs were made (`645996d`) the three differences are +1.9, -7.8
  and -48.8 points; under the frozen rule +1.8, -8.0 and -48.3
  (`runs/compare-*-development-645996d.json` and `-at-40d8022.json`). The reranked, thinking-on and held-out runs were all made after the rule's last change (the first 271 thinking-on rows on 6 December, everything else after the freeze).
- A fix to the rule prompted by either sample would have to be confirmed on other
  rows.

## Sources

- `uv run python scripts/verdict_agreement.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --judge`
  (outputs `labels/verdicts-development-agreement.json` and
  `labels/verdicts-development-agreement-with-judge-at-c3da0d1.json`).
- The 130: `uv run python scripts/key_verdict_sheet.py` and
  `scripts/key_verdict_agreement.py` (output
  `labels/key-verdicts-development-agreement.json`). That file was written before the
  script recorded the pass mark in its output; a fresh output from the tip, with
  `--baseline` for the count of word-for-word replies, is **to regenerate**.
- Setup: subject `qwen3:8b` (Q4_K_M), thinking off, temperature 0, seed 0, one run;
  judge `mistral-nemo:12b` (Q4_0), temperature 0, seed 0, one pass. Kappa intervals are
  95% percentile bootstrap over rows, 5,000 draws, seed 1.
- The facts files and the knowledge base were in view while I labelled; the answer
  keys and the rule's verdicts were not.
