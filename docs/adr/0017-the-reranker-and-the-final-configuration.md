# 17. The reranker, and the final configuration: reranking in, thinking on and the strict prompt left out

Status: accepted. The reranker was chosen on 8 December 2026 and the final
configuration fixed on 9 December 2026.

## Context

Two decisions are recorded here because the second rests on the first.

The baseline's search missed the retrieval target: every needed fact was among the
five pages shown for 82.9% of answerable development questions, against 90%. Yet
the facts were nearly always findable a little further down: within the best 50 for
96.0% (record 6). Whole-document dense search and its fusion with keyword search had
both made things worse (record 7). Showing the model more than five pages would
lengthen the prompt and the wait (record 3). That leaves reordering: fetch 50,
show the best five of them.

Then, once the six planned changes had been run, three of them were accepted under
the rule, each alone (record 10). The rule says nothing about which of them to ship
together.

## Choosing the reranker

A reranker here is a cross-encoder: a small model that reads the question and one
page together and scores the pair.

I compared candidates on 600 reworded development retrieval questions whose answer
key no answering question has, drawn with seed 1 from 1,435 (to regenerate: counted from the question file; no committed command), with no chat model, in
one run at commit `b97cdd9`. They are apart from the answering set by answer key,
not by fact, and they are not the questions the answering runs are scored on.

| Search | Every needed fact in the best 5, of 600 |
|---|---|
| Keyword search alone | 525 (87.5%) |
| Best 50 reordered by `ms-marco-MiniLM-L6-v2` | 548 (91.3%) |
| Best 50 reordered by `ms-marco-MiniLM-L12-v2` | 537 (89.5%) |
| Best 50 reordered by `jina-reranker-v1-turbo-en` | 535 (89.2%) |

The three rerankers were not told apart. I chose `ms-marco-MiniLM-L6-v2` because it
is the smallest (91 MB) and was the quickest of the three, and its coverage was not
below the others'. It is Apache 2.0, fetched at a named revision
(`233902d25c44`) with a hash of each file, and runs on the processor through ONNX
Runtime. Each question and page pair is cut at 512 tokens.

Options I had and did not take: the same model over the best 20 (quicker, with a
lower ceiling, since fewer of the needed facts are within 20 than within 50), and a
larger model that I never measured.

What I do not claim: that it is the best reranker; that 50 is a better depth than
20; any time from that comparison as a latency; or 91.3% as meeting the 90% target.
The choice was made among four models and two depths seen, two of them in a trial
that was not recorded and from which no figure is quoted, on development questions
that share facts with the scored set (504 of the 600; that count has no committed
command and is **to regenerate**).

## The final configuration

**The baseline prompt with reranking.** Thinking stays off, and the strict hand-off
prompt is not used.

I fixed the final configuration on 9 December, before the thinking result existed,
and I confirmed it once that result was known.

- **Thinking on** is reported as accepted, alone, and I left it out because the reply
  starts after a median of 14.1 seconds (95th percentile 37.65 seconds) against a
  2-second target, 32 questions got no reply after about 110 seconds
  (to regenerate: counted from the run's rows; no committed command), hand-off
  requests right fell from 23 to 14 of 24, and answerable questions declined rose
  from 196 to 479 of 3,096. A support agent that keeps a customer
  waiting that long for a first word, and hands fewer of the people who ask for a
  person to one, is not the better agent because one score rose.
- **The strict hand-off prompt** is reported as accepted, alone, and I left it out
  because about half of its gain is on questions to decline, most of it a hand-off
  turned into a decline: 30 of its net 61 questions are on the 280 questions to
  decline, and 29 of the 33 gained there are a hand-off turned into a decline
  (to regenerate: counted from the run's rows; no committed command). On
  the answerable questions it is +1.0 point (0.2 to 1.8), and wrong answers given
  did not fall.
- **Neither was measured in combination with reranking**, so I claim no combined
  score. No run combines two changes at all.

## What the held-out run says

The held-out set was run once, on the first baseline and this configuration (record
11). With reranking, 1,146 of the 1,446 questions scored in both runs were correct
by rule (79.3%) against the baseline's 1,032 (71.4%): +7.9 points (5.6 to 10.3), one
run each, in the one planned test, on held-out questions of the same generator and
knowledge base, with recorded exceptions on the split and no reply checked by hand.
It confirms reranking alone, against the first baseline. The strict prompt and
thinking on have no held-out run.

What the configuration does not fix, on held-out: questions answered and wrong by
rule are 164 of 1,306 (12.6%) against the baseline's 173 (13.2%), with the 5% target
missed by both; and the wait with the search in it is 5.98 seconds at the 95th
percentile against 4.45, with the 2-second target missed by both.

## Consequences

- The agent the app serves searches this way: keyword search, best 50, reranked,
  five shown. Its instructions are its own (record 15), not the baseline prompt, so
  "the final configuration" names the answering pipeline that was measured, and the
  served agent's own results are of other sets (report, section 9).
- A reranker adds a model file to fetch and a search time to every question. On
  development the search alone took 0.60 seconds at the median and 1.61 at the 95th
  percentile.
- More out-of-date pages reach the model: one was among the five for 1,538
  development questions against the baseline's 1,278
  (to regenerate: counted from the run's rows; no committed command).
- Leaving two accepted changes out is a judgement, and I have written it down as
  one. The measured trade for each is in records 4 and 10 for a reader who would
  weigh it differently.
- A combined run of reranking with the strict prompt would answer a real question.
  It is not planned: this is a proof of concept on a shared laptop, and each full
  run is hours of model time.

## Sources

- The comparison: `scripts/compare_retrievers.py --rerank` on development questions;
  output `runs/rerankers-b97cdd9-depth-50.json`; one run.
- The model: `scripts/fetch_reranker.py`, which writes a note of the repository,
  revision and file hashes beside the files.
- The decision and its figures: `runs/decide-changes-at-40d8022.txt` and
  `runs/compare-*-development-at-40d8022.json`.
- Held-out: `runs/compare-reranked-held-out-at-40d8022.json`.
