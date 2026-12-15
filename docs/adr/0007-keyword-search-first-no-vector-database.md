# 7. Keyword search first, and no vector database

Status: the baseline is accepted (2 December 2026). The retrieval changes were decided
on 9 December 2026 (record 10): reranking accepted, the two dense searches not,
search by section not run.

## Context

The common starting point for retrieval is an embedding model and a vector database.
I started from the simplest thing that can be measured and added a component only
when a number showed it earned its place.

## Decision

1. **The baseline retriever is keyword search (BM25) over whole documents.** No model,
   no index server.
2. **No vector database.** Dense search (ranking by the similarity of embeddings) is
   exact search over a NumPy matrix. With about 3,000 documents I did not expect an
   approximate index to be needed. The latency of exact search has **not been
   measured**.
3. **Each retrieval change is one measured step** against the same baseline on the
   same 3,500 development questions.

## What was measured

All rows: `qwen3:8b`, thinking off, top 5, one run, development questions (in-sample),
"correct by rule" as defined in record 9.

| Retriever | Correct by rule | Against the baseline | Coverage@5 |
|---|---|---|---|
| Keyword search (baseline) | 2,418 of 3,400 (71.1%) | | 82.9% |
| Keyword search, its best 50 reordered by a reranker | 2,634 (77.5%) | +6.4 points (4.9 to 7.8) | 92.7% |
| Keyword fused with whole-document dense search | 2,145 (63.1%) | -8.0 points (-9.7 to -6.4) | 73.4% |
| Whole-document dense search | 777 (22.9%) | -48.3 points (-50.8 to -45.7) | 21.5% |

Under the acceptance rule reranking is accepted, alone against the first baseline,
and the two dense searches are not accepted: each is significantly worse.

Fused means reciprocal rank fusion over the best 50 of each list: each document's
score is the sum, over the two lists, of 1 / (60 + its rank).

My reading of why, from one early look that is not a measurement: whole-document dense
search finds the topic and then cannot tell near-identical pages apart. The knowledge
base has a page per country, per town and per plan, built from the same template, and
keyword search separates them by the one word that differs. Fusing a good list with a
poor one made it worse than the good list alone.

This is a result about this knowledge base and whole-document embeddings. It is not a
result about dense retrieval in general.

## Reranking, and search by section

- **Reranking**: keyword search fetches the best 50 and a small cross-encoder
  (`ms-marco-MiniLM-L6-v2`, 91 MB, on the processor) reorders them. A cross-encoder
  reads the question and one page together and scores the pair, which is slower than
  comparing embeddings and can tell near-identical pages apart. How it was chosen is
  in record 17. On development, where every needed fact was shown the share correct
  by rule is 82.7% in both runs (2,165 of 2,619 for the baseline, 2,396 of 2,898
  reranked), so on development the gain follows the pages shown. That reading does
  not carry over to held-out. The costs: the wait with the search in it is 5.58
  seconds at the 95th percentile against a 2-second target; an out-of-date page was
  among the five for 1,538 questions against 1,278 (to regenerate: counted from the run's rows; no committed command); questions answered and wrong by
  rule did not fall (392 of 3,096 against 382, with 2,812 against 2,586 answered).
  The pair of question and page is cut at 512 tokens, which happened for 1,281
  questions. No reranked reply has been checked by hand. The held-out result is in
  record 11 and the report.
- **Search by section**: built, checked without a model, and **not run**. The 13 long
  terms documents are indexed by section; the rest of the knowledge base is already
  passage-sized (3,228 documents, median 53 words, 99% under 130). On the 6,482
  development retrieval questions in accepted machine-reworded wording, keyword search over whole
  documents covers every needed fact in its best 5 for 82.2% (5,328), and by section
  for between 80.4% and 81.4% (5,210 and 5,274). It is a range because the answer key
  says what a page states, not which section; even with each section credited with
  everything its page states, coverage is lower, not higher
  (`keyword-by-section-development-33034b2.json`, one 100-deep search, no model). So I
  did not spend about 4.5 hours on a full answering run. What this leaves unmeasured:
  only coverage was checked. By section, sections of terms pages come up among the
  five far more often than whole terms pages do now (**to regenerate**: the two
  counts have no command yet), and what a short section in place of a page does to
  the answer or the wait was not tested. This knowledge base cannot answer the
  chunking question; one with long pages could.

## Consequences

- The final configuration is keyword search with the reranker (record 17), and the
  agent the app serves searches the same way.
- The reranker was chosen on development questions that share facts with the scored
  set, so only the held-out run is out of sample, and that run has recorded
  exceptions of its own (record 11).
- Search by section stays one of the six planned changes. It is counted as a p-value
  of 1 and so not passed, which leaves the bar for the other five where it was.
- No retrieval infrastructure to operate. If the corpus grew a hundredfold this
  decision would be revisited with a latency measurement.

## Sources

- The table: `scripts/compare_runs.py` on `baseline-development-f307f40`,
  `reranked-development-b97cdd9`, `hybrid-development-645996d` and
  `dense-development-645996d`, all scored at commit `40d8022`
  (`runs/compare-*-development-at-40d8022.json`).
- The reranker comparison: `runs/rerankers-b97cdd9-depth-50.json`; one run.
- Document lengths: **to regenerate** with a committed command.
