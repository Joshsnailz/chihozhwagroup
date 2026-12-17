# 4. Thinking off by default, and measured as its own change

Status: accepted as the default, 2 December 2026. Measured as its own change and
decided on 9 December 2026: accepted alone under the rule, and left out of the final
configuration.

## Context

Qwen3 has a thinking mode: before its reply the model writes out reasoning, which the
customer never sees and still has to wait for.

## What I measured first

One prompt ("What is 17 times 23?"), both answers correct:

| | Output tokens | Total time |
|---|---|---|
| Thinking on | 1,586 | 78.9 s |
| Thinking off | 109 | 4.9 s |

Generation runs at about 23 tokens a second either way, so the wait is the extra
tokens. One prompt is not a measurement of quality. It was enough to set a default.

## Decision

Thinking is off by default. "Thinking on" is one of the six changes tested against the
baseline on the full development set (record 10), so the trade between correct
answers (by rule) and waiting time is a measured result and not an assumption.

## How the thinking run is limited

On Ollama 0.21.0 the output limit (`num_predict`) holds the thinking as well as the
reply, each to the same number. On one question, a limit of 33 tokens cut the
thinking and left no reply (a hand reading, with no saved output). So a run that
thinks needs a higher limit than the baseline's 300.

- The thinking run's limit is 2,348 tokens (300 plus 2,048).
- A row whose thinking reaches the limit has no reply and is counted wrong.
- The result is always reported as "thinking on, output limited to 2,348 tokens", with
  the count of rows cut, and with the score given a second time counting the cut rows
  right. That second figure bounds what any higher limit could give.

Why not a lower limit: in a trial whose output was not kept, a lower limit cut rows
before they gave a reply. Where rows are cut at a rate near the size of effect the
comparison can detect, the limit, not the thinking, could decide the result.

## What happened

Every line here is correct by rule, with no reply made with thinking on checked by
hand; thinking on, output limited to 2,348 tokens; one run, made in two sessions; the
3,500 development questions the system was developed on, 3,400 scored in both runs.

- Thinking on got 2,594 of 3,400 (76.3%) against the baseline's 2,418 (71.1%): +5.2
  points (3.9 to 6.5), 127 right in the baseline only and 303 with thinking only,
  grouped p below 0.0001. Under the rule (record 10) it is accepted, alone against
  the first baseline, at a cost: the reply starts after a median of 14.1 seconds
  (95th percentile 37.65 seconds, over the 3,468 replies), 32 questions got no reply
  after about 110 seconds (to regenerate: counted from the run's rows; no committed command), and hand-off requests right fell from 23 to 14 of 24.
- 32 rows stopped at the output limit with no reply. With the 28 of them that are
  scored counted right the total is 2,622, which is a bound and not a result: the
  difference is between +5.2 and +6.0 points.
- It answers less. Answerable questions declined rose from 196 to 479 of 3,096, and
  questions answered and wrong by rule fell from 382 to 236 of 3,096 (12.3% to 7.6%,
  with the 5% target still missed). Of the 74 decline questions gained, 62 are a
  hand-off turned into a decline (to regenerate: counted from the run's rows; no committed command); with a hand-off on a question to decline counted
  right the difference is +3.3 points (2.2 to 4.4).
- The pages shown are the same in both runs (coverage@5 82.9% in both), so the
  difference is in what the model did with them.
- Model time was 19.7 seconds a question and 19.2 hours for the run, against 4.36
  seconds and 4.24 hours.

## Consequences

- The default agent answers in seconds, and does no hidden reasoning.
- Thinking on is not in the final configuration (record 17). The acceptance rule
  reads one score and does not cover the wait, so "accepted" is never said of it
  without the wait, the 32 questions with no reply, the fall in hand-off requests and the rise in answerable questions declined (196 to 479) in the same statement.
- It has no held-out run, and it was never run together with reranking.

## Sources

- The first table: `ollama run qwen3:8b --verbose`, by hand, one prompt.
  **To regenerate** with a committed command, or state as a hand reading.
- The trial at a lower limit: its output was not kept, so no figure from it is given.
- The full run: `thinking-development-e08e970`, and
  `runs/compare-thinking-development-at-40d8022.json` from `scripts/compare_runs.py`.
  Model time: `runs/power-model-time-thinking-baseline-at-40d8022.json`.
