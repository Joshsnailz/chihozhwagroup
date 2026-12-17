# 5. One set of facts, templates for documents, a model only for question wording

Status: accepted, 2 and 3 December 2026. The known defects were counted by rule and
kept on 9 December 2026 (record 18).

## Context

An evaluation needs an answer key that is right. If a model writes both the documents
and the answers, a wrong answer and a wrong key look the same.

## Decision

1. **One set of facts is the source of truth.** `facts/` holds the invented company's
   plans, prices, policies and procedures as 1,199 small facts, in one file for each
   of 13 areas. The knowledge base, the mock customer database, the questions and
   their answer keys are all generated from it by code.
2. **Documents are built from templates, never rewritten by a model.** A model
   rewording a page could change a stated value, and the answer key rests on a
   manifest of which document states which fact.
3. **The knowledge base is messy on purpose.** 3,228 documents: 2,537 current and 691
   out-of-date copies (the site as it stood the day before each of eight recorded
   changes), near-duplicate pages, and PDF price guides. A file name does not reveal
   whether a page is out of date.
4. **Questions are reworded by a third model.** Template questions repeat the
   documents' own words, which makes keyword search look better than it is. A writer
   model (`granite3.3:8b`), from a different family to the model under test and to the
   judge, rewords each question. A rewording is kept only if it passes two checks: it
   keeps the names and numbers of the original (code), and a second model
   (`mistral-nemo:12b`) picks it out of five near misses as meaning the same.

## Why the wording matters

On a 300-question subset, the documents shown covered every needed fact for 94.4% of
the 270 answerable questions in template wording and 80.4% reworded (283 of the 300
were reworded; 14 kept template wording and 3 are hand-written), and the answers were
correct by rule for 251 of 288 and 210 of 288. Template wording would have hidden most of the
retrieval problem.

## What it costs

The rewording is not clean, and I report it that way:

- 9,209 of 9,902 retrieval questions were accepted by both checks.
- When I labelled 140 development questions blind, I marked 13 of the 136 reworded
  ones as asking something other than the original (9.6%, 95% interval 5.7 to 15.7).
- So on those 136, about one question in ten is scored against the key of a different
  question. I have not measured the share for the whole set. The same questions are
  used on both sides of every comparison; whether the damage falls equally on every
  configuration is not measured. Agreement figures are given both with and without
  those rows (record 9).
- When I checked the other answer keys with the key in view, I marked a rewording as
  asking something else only where the right answer would differ: 30 of 480 on the
  first development sheet, 7 of 42 on the second (19 of its 42 are trip questions)
  and 19 of 215 on the held-out sheet. The three are given apart and never pooled.
  Four of these marks were changed on 9 December to fit that one rule, and the other
  rows were not read again.

## Known defects in the data

Generating everything from the facts does not make the generators right. Each defect
below is counted by a stated rule (`scripts/known_defect_counts.py`, no model; output
`runs/known-defects-ca1da61.json`), from the facts, the knowledge base and the
question files as built. None is fixed: record 18 says why, and how results are
reported with them in.

- Phone totals: the keys add the upfront price to the instalments, where the facts
  say a phone is paid for one way or the other. 14 of 3,500 development questions on
  11 answer keys (7 held-out), and all 260 bundle pages print both prices.
- Trips: 50 of the 146 development trip questions (27 of 72 held-out) are keyed at
  the daily roaming rate where an add-on the plan can take costs less. This rests on
  my reading of the add-on, which no page states.
- Unlisted countries: 8 of the 32 development questions on a country the facts do
  not list ask a call price that a policy gives, and are labelled to decline.
- One out-of-scope question is answered by a policy. It was found by reading, and no
  rule finds such questions.
- Dates on pages: of the 343 pages that have both a current copy and an out-of-date
  copy, 179 have a dated out-of-date copy beside an undated current one, 81 have both
  dated, 17 only the current, and 66 neither. The baseline prompt says to use the
  page with the later date, so on the 179 nothing shown says which is current.
- Offers: 53 of the 64 offer pages that state a discount's length, a start and an end
  print a discount that runs past the end date, so the offer's closing date reads as
  the discount's end. 23 development questions turn on such a length.
- No cleared source of real customer language exists, so all wording is synthetic.

## Sources

- Document counts: `uv run python -m chihozhwagroup.kb --out data/kb`.
- The 300-question figures: `baseline-smoke-reworded-f307f40` and
  `baseline-smoke-templates-f307f40`; one run each.
- Rewording yield: `data/rewording-full/summary.json` and the 9,209 lines of
  `data/rewording-full/reworded.jsonl`.
- 13 of 136: `uv run python scripts/label_agreement.py data/labels/gold-blind-development.csv`;
  labels marked by me.
- Rewordings on the key sheets: `uv run python scripts/gold_key_counts.py` on each of
  the three sheets; marked by me with the key in view.
- Defect counts: `uv run python scripts/known_defect_counts.py`, at commit `ca1da61`.
