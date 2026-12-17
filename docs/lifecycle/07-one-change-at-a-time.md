# 7. One change at a time

## Goal

Improve on the baseline without fooling myself: plan the changes before running any,
measure each alone against the same baseline on the same questions, and decide by one
rule fixed in advance, with a correction for testing several.

## What I did, and how

**Six changes, planned before any was run**: whole-document dense search, keyword search
fused with it, reranking, search by section (the design's "chunking"), thinking on, and a
stricter hand-off prompt. Each is an option of the baseline command, so a change run
differs from the baseline in that one thing:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `main`

```python
parser.add_argument("--prompt", choices=sorted(PROMPTS), default="baseline")
parser.add_argument("--retriever", choices=RETRIEVERS, default="keyword")
parser.add_argument("--top-k", type=int, default=TOP_K)
parser.add_argument("--thinking", action="store_true", help="let the model think first")
parser.add_argument("--rerank", type=data_path, help="a folder with a reranker's files")
parser.add_argument("--rerank-depth", type=int, help=f"default {RERANK_DEPTH}")
parser.add_argument("--sections", action="store_true", help="search and show sections")
```

**One rule** ([decision record 10](../adr/0010-one-test-per-change-with-a-correction-for-six.md)):
each change is compared once with the first baseline on all 3,500 development questions,
correct by rule; the p-value is from a sign-flip test that keeps questions sharing an
answer key together; Holm's correction across all six keeps the chance of any false win at
5%; a change is accepted only if it passes and is an improvement. The decision is one
command over the comparison files, and it refuses scores that are not from the commit it
is run at:

[`scripts/decide_changes.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/decide_changes.py) · `holm_steps`

```python
tested: list[tuple[str | None, float, bool]] = [
    (name, made["grouped_sign_flip_p"], made["holm_adjusted_p"] <= ALPHA)
    for name, made in decided.items()
]
tested += [(None, 1.0, False)] * (planned - len(decided))
tested.sort(key=lambda step: step[1])
return [
    {
        "step": position,
        "tested_at": ALPHA / (planned - position + 1),
        "change": name,
        "grouped_sign_flip_p": p,
        "passed": passed,
    }
    for position, (name, p, passed) in enumerate(tested, 1)
]
```

**Choosing the reranker** came before its full run. On 600 reworded development retrieval
questions whose answer key no answering question has, with no chat model, one run
([decision record 17](../adr/0017-the-reranker-and-the-final-configuration.md)):

| Search | Every needed fact in the best 5, of 600 |
|---|---|
| Keyword search alone | 525 (87.5%) |
| Best 50 reordered by `ms-marco-MiniLM-L6-v2` | 548 (91.3%) |
| Best 50 reordered by `ms-marco-MiniLM-L12-v2` | 537 (89.5%) |
| Best 50 reordered by `jina-reranker-v1-turbo-en` | 535 (89.2%) |

The three rerankers were not told apart; I chose the smallest (91 MB) and quickest.

## What was measured

The decision: one run of `scripts/decide_changes.py` on 9 December 2026
(`runs/decide-changes-at-40d8022.txt`). Correct by rule; one run of each configuration;
the development questions, in-sample; 3,400 scored in both runs, on 1,987 answer keys;
each change alone against the first baseline, and no run combines two.

| Change | Correct by rule | Against the baseline | Under the rule |
|---|---|---|---|
| Baseline | 2,418 (71.1%) | | |
| Strict hand-off prompt | 2,479 (72.9%) | +1.8 points (1.0 to 2.6) | Accepted |
| Reranking | 2,634 (77.5%) | +6.4 (4.9 to 7.8) | Accepted |
| Thinking on, output limited to 2,348 tokens | 2,594 (76.3%) | +5.2 (3.9 to 6.5) | Accepted |
| Keyword fused with whole-document dense search | 2,145 (63.1%) | -8.0 (-9.7 to -6.4) | Not accepted |
| Whole-document dense search | 777 (22.9%) | -48.3 (-50.8 to -45.7) | Not accepted |
| Search by section | not run | | Counted as a p-value of 1: not passed |

Each grouped p-value is below 0.0001 and below the strictest level of the correction
(0.0083), so the order of testing cannot change an outcome.

**What each "accepted" carries**, which the rule does not read:

- **Reranking**: coverage@5 92.7% against 82.9%; the wait with the search in it 5.58 s at
  the 95th percentile against a 2-second target; answered and wrong did not fall (392 of
  3,096 against 382). No reranked reply has been checked by hand, and the reranker was
  chosen on development questions.
- **Thinking on**: the reply starts after a median of 14.1 s (95th percentile 37.65 s); 32
  questions got no reply after about 110 s (to regenerate); hand-off requests right fell
  from 23 to 14 of 24; answerable questions declined rose from 196 to 479 of 3,096. It is the
  only accepted change that lowered answered and wrong (382 to 236 of 3,096, 7.6%, the 5%
  target still missed). 19.2 hours of model time against 4.24.
- **Strict prompt**: 30 of its net 61 questions are on the 280 questions to decline, 29 of
  the 33 gained there a hand-off turned into a decline (to regenerate); on the answerable
  questions it is +1.0 point (0.2 to 1.8), and wrong answers given did not fall (382 to 387).

**The final configuration is the baseline prompt with reranking.** I fixed it on
9 December, before the thinking result existed, and confirmed it once that result was
known. Thinking on is left out for its wait and the people it stopped handing on, the strict
prompt because about half of its gain is a hand-off turned into a decline. Neither was run
together with reranking, so there is no combined score.

**The held-out run**, once, on 9 and 10 December: with reranking, 1,146 of 1,446 correct by
rule (79.3%) against the baseline's 1,032 (71.4%), +7.9 points (5.6 to 10.3), one run each,
in the one planned test, on held-out questions of the same generator and knowledge base,
with the recorded exceptions of step 4 and no reply checked by hand. It confirms reranking
alone, against the first baseline.

## What went wrong

- **Dense search lost badly**, alone and fused. My reading, from one early look and not a
  measurement: one embedding per page cannot tell this knowledge base's near-identical
  pages apart. It is a result about whole-document embeddings here, not about dense
  retrieval in general, and dense search over passages was never tried.
- **Chunking could not be tested on this knowledge base.** Only 13 long terms pages have
  sections. Checked with no model, coverage by section was lower, not higher (80.4% to 81.4%
  against 82.2% for whole pages, on 6,482 development retrieval questions), so the full run
  was not made. It stays one of the six as a p-value of 1, which keeps the bar for the other
  five where it was.
- **Two accepted changes were left out**, which is a judgement, written down as one, with
  the measured trade in records 4 and 10 for a reader who would weigh it differently.
- **The known data defects** do not change any outcome: with the 73 development questions
  whose key or label is known wrong left out, no comparison reads differently
  ([decision record 18](../adr/0018-known-data-defects-kept-and-reported-both-ways.md)).
