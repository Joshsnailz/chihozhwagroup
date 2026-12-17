# 6. Measure retrieval by coverage@5, not recall@5

Status: accepted, 3 December 2026 (replaces the design's first target)

## Context

The design's first retrieval target was recall@5 of 90%: the share of all relevant
documents that appear in the top five.

Recall assumes a question has a handful of relevant documents. Here the knowledge base
is built with near-duplicates on purpose, and one fact is stated by many pages: a price
appears on the plan page, the bundle pages, the comparison pages and the price guide.
A question has a median of 10 relevant documents, and some have hundreds. With five
slots, recall@5 cannot reach 90% for most questions however good the search is.

## Decision

The target is **coverage@5**: every fact the answer needs is stated, with its current
value, by at least one document in the top five. Target 90% or more.

- It is what the agent needs: one page per fact is enough, and a second copy adds
  nothing.
- A question that needs two facts (a comparison, a sum) is covered only when both are
  shown.
- An out-of-date copy that states the old value does not count as showing the fact.

Relevance is derived from the knowledge base's manifest, which the search never reads.

## What happened

On the full development baseline, keyword search covered 2,650 of the 3,196
answerable questions at five (82.9%). **The 90% target is missed** by the baseline.

Searching deeper finds more. Measured on those same 3,196 questions as the answering
runs asked them (2,983 of them machine-reworded; 1,950 answer keys, to regenerate: counted from the
run's rows; no committed command), with keyword
search and no model, from one 100-deep search cut to each depth, in-sample: every
needed fact is findable within the best 5 for 2,650 (82.9%), 10 for 2,826 (88.4%),
20 for 2,939 (92.0%), 50 for 3,069 (96.0%) and 100 for 3,143 (98.3%). Of the 546
missed at 5, 289 are covered within 20 and 419 within 50, which is the depth the
reranker reads (record 7). These are ceilings on what is findable, not on right
answers, and they are not what a reranker over 50 gives: an out-of-date page stating
the earlier value is in the best 5 for 102 of the 126 questions that have one, and
in the best 100 for all 126.

With the reranker reordering the best 50 (the final configuration, record 17),
coverage@5 on development is 2,962 of 3,196 (92.7%), in-sample, with the reranker
chosen on development questions. On held-out it is 1,261 of 1,360 answerable
questions (92.7%) with reranking against 1,172 (86.2%): the 90% target is met on
held-out by the reranked configuration and missed by the baseline.

## Consequences

- Coverage says whether the answer was findable. It is reported beside answer
  correctness and never merged with it: an answer can be wrong with full coverage (the
  model misread) or declined without it (the right behaviour).
- For a run that shows sections of a document, the answer key cannot say which section
  states a fact, so coverage is given as a range.
- Rank-based measures (MRR, nDCG) are not targets here for the same reason as recall:
  with many interchangeable relevant pages they reward duplicates.

## Sources

- Relevant documents per question: `uv run python scripts/check_question_sets.py`.
  **To regenerate**: the median of 10 was read on 2 December 2026, before the question
  set was rebuilt.
- 82.9%: `baseline-development-f307f40`, `summary.json`; one run.
- Coverage by depth: `scripts/compare_retrievers.py` with `--wording` (the wording
  files the answering runs were given), `--split development`, `--expected answer`
  and `--depths 5 10 20 50 100`; no model; saved as
  `runs/keyword-by-depth-as-asked-development-at-40d8022.json`. That file holds
  shares. The script now prints each count beside its share, so a fresh output from
  the tip is **to regenerate** before the counts are cited from a file.
- Reranked coverage: `reranked-development-b97cdd9` and `reranked-held-out-ca1da61`,
  `summary.json`; one run each.
