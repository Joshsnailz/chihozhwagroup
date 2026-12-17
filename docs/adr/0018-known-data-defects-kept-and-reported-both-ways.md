# 18. Known data defects are kept, counted by rule, and every result is given both ways

Status: accepted, 9 December 2026. It replaces an earlier plan (8 December) to fix
each defect at a rebuild of the knowledge base and question set.

## Context

Everything in the evaluation is generated from one set of facts (record 5). That
makes answer keys checkable by code. It does not make the generators right, and
reading the results by hand found defects in what they built:

- The phone totals came from my blind labels: two of my answers contradicted the
  key.
- The trip keys and one unlisted-country price came from my check of the answer
  keys.
- The offer end date came from my note on a reply I marked wrong.
- The undated pages came from reading the pages shown for two replies I marked
  wrong.
- The unlisted-country questions and the price-rise question came from reading the
  baseline's replies to questions to decline.

By then the baseline and four changes had been run on the full development set, and
the fifth was running.

There had been an earlier defect, on 4 December: prices for calls, texts and daily
charges were printed with no unit. That was before any full run, so I fixed the
generator, rebuilt, and made the small runs again (record 13). The question was
whether to do the same now.

## Options

1. **Rebuild and run everything again.** The clean answer. A rebuild changes the
   knowledge base's hash and held-out answer keys, so no figure from before it can
   stand beside one from after. Every configuration would be run again: 4.24 hours
   of model time for the baseline alone and 19.2 for the run with thinking on, on a
   laptop that is not only for this project.
2. **Keep the data as built, count each defect by a stated rule, and give every
   result a second time with the affected questions left out.**

## Decision

Option 2. This is a proof of concept, and the honest report of a known defect costs
less than a rebuild and says more.

1. **No rebuild.** The knowledge base, the question sets and the keys stay as built.
   A key I marked wrong stays wrong in the data, and is never described as corrected.
2. **Each defect is counted by rule**, from the facts, the knowledge base and the
   question files, by a command with no model (`scripts/known_defect_counts.py`).
   The rules were fixed at one commit, and they pick questions from the data and not
   from any reply.

    | Defect | How far it reaches |
    |---|---|
    | Phone totals keyed as the upfront price plus the instalments | 14 of 3,500 development questions on 11 answer keys; 7 of 1,500 held-out; all 260 bundle pages print both prices |
    | Trips keyed at the daily rate where an add-on the plan can take costs less | 50 of 146 development trip questions; 27 of 72 held-out |
    | A call price to an unlisted country, which a policy gives, labelled to decline | 8 of 32 development questions |
    | An out-of-scope question that a policy answers | 1, found by reading; no rule finds such questions |
    | A dated out-of-date copy beside an undated current page | 179 of the 343 pages that have both kinds of copy (81 have both dated, 17 only the current, 66 neither) |
    | An offer whose discount runs past its printed end date | 53 of 64 offer pages that state a length, a start and an end; 23 development questions turn on such a length |

3. **Every result is given a second time** with 73 development questions left out
   whose answer key or label is known to be wrong or not the only right answer: the
   14, the 50, the 8 and the 1. They do not overlap. On held-out the leave-out is by
   answer-key id only, so that no code reads held-out wording: the 7 phone totals and
   the 27 trips, 34 questions.
4. **The second figure is a sensitivity reading, not a corrected score**, because
   the defects were found by reading failures. The all-questions figure stays the
   headline and is the one the acceptance rule reads. Nothing is decided on the
   second figure and no target is called met on it.
5. **Two defects are stated as limits and their questions stay in.** The questions
   under undated pages are nearly every question the design put in on purpose to
   test out-of-date values, and the offer rule marks more questions than the defect
   touches. What can be said: 126 development questions rest on a fact whose earlier
   value an out-of-date copy still states, and on 179 of the 343 pages nothing shown
   says which copy is current.

## What the second figure shows

With 73 development questions left out whose key or label is known wrong (14, 50, 8,
1); a sensitivity reading, not a corrected score; no comparison reads differently.
Correct by rule, of 3,327; one run each; development; each change alone against the
first baseline.

| Configuration | All questions (of 3,400) | With the 73 left out (of 3,327) | Difference from the baseline, 73 left out |
|---|---|---|---|
| Baseline | 2,418 (71.1%) | 2,381 (71.6%) | |
| Strict hand-off prompt | 2,479 (72.9%) | 2,441 (73.4%) | +1.8 (1.0 to 2.6) |
| Reranking | 2,634 (77.5%) | 2,588 (77.8%) | +6.2 (4.7 to 7.7) |
| Thinking on, output limited to 2,348 tokens | 2,594 (76.3%) | 2,553 (76.7%) | +5.2 (3.9 to 6.5) |
| Keyword fused with whole-document dense search | 2,145 (63.1%) | 2,108 (63.4%) | -8.2 (-9.9 to -6.6) |
| Whole-document dense search | 777 (22.9%) | 756 (22.7%) | -48.8 (-51.4 to -46.4) |

On held-out, with the 34 left out: 1,124 against 1,009 of 1,412, +8.1 points (5.8 to
10.5), against +7.9 on all questions.

## What my check of the keys adds

I checked 800 gold answer keys with the key and its facts in view (record 5 has how).
I marked 8 wrong: seven trip keys and one call price to an unlisted country. On the
second development sheet and on the held-out sheet, every key I marked wrong is one
the rules mark, and no key the rules mark did I mark right (to regenerate: counted from the key sheets; no committed command). So the hand check found
no kind of fault the rules miss. It could not have found one of this kind by itself: a key
built from too few facts looks right against the facts it shows. No phone-total
question is on any sheet.

## Consequences

- A reader sees the defects and how far each reaches, by a command they can run,
  and both figures.
- The model's replies to those questions were made from the defective pages. The
  second figure removes the questions; it does not say what the model would do with
  correct pages.
- Results on out-of-date values carry a caveat that leaving questions out cannot
  remove: on many pages the model had no way to tell which copy was current.
- Two held-out questions on an unlisted country ask a price the policy gives and are
  not in the held-out leave-out, because finding them means reading wording. No
  figure moves with them. (**To regenerate**: counted by applying the rule by hand,
  with no saved output.)
- If the project went past a proof of concept, the first job would be the rebuild:
  one price per phone, trip keys at the cheapest eligible option, a date on every
  current page, and offer pages that say what ends. The generator fixes are known.
  None is made.

## Sources

- Defect counts: `uv run python scripts/known_defect_counts.py`, at commit `ca1da61`;
  output `runs/known-defects-ca1da61.json`.
- Second figures: `scripts/compare_runs.py --without-known-defects` (and
  `--key-id-rules-alone` for held-out); blocks `without_known_defects` of
  `runs/compare-*-development-at-40d8022.json` and
  `runs/compare-reranked-held-out-at-40d8022.json`.
- Key checks: `scripts/gold_key_counts.py` on the three sheets.
