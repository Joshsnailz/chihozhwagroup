# 11. How well it did

## Goal

Answer the question the project started with, plainly, with every qualifier, the misses
reported as misses, and what is not yet known said to be not known.

## The short answer

On generated questions about an invented telecom, a one-turn answering pipeline on
`qwen3:8b`, on a 16 GB laptop, is correct by rule on 71.1% of the development questions
scored, and 77.5% with a reranker in its search; on held-out questions the same two
configurations give 71.4% and 79.3%. With the reranker it still answers wrongly, by rule,
12.6% of the held-out answerable questions the rule scores (164 of 1,306), and it is
slower than the target. Given tools, an earlier agent loop did what the API allowed and
said things no tool had told it. The agent the app now serves was built to close that. On
the 140 tool-use tasks it was built against, every kind of change went through the
customer's confirmation, with code writing many of its replies, and it still has faults.
Its speech engine gets 17.3% of words wrong on Common Voice English and 32.8% on
the general clips of an unofficial copy of AfriSpeech-200's test split (`evie-8/afrispeech-200`),
and the sound file of a voice reply's first sentence arrives after a median of 8.7 s at the
server alone.

All of that is from the [evaluation report](../eval-report.md), which gives every figure
with its interval, its source and its command.

## Against the targets

One run of each configuration; correct by rule; the answering pipeline, not the served
agent. Development results are in-sample.

| Target | Development baseline | Final configuration, development | Final configuration, held-out |
|---|---|---|---|
| Coverage@5 of 90% or more | 82.9%: **missed** | 92.7% (in-sample) | 92.7%: met |
| Confidently wrong answers 5% or fewer | 12.3%: **missed** | 12.7%: **missed** | 12.6%: **missed** |
| First token within 2 s, 95th percentile | 4.48 s without the search: **missed** | 5.58 s with it: **missed** | 5.98 s with it: **missed** |

"Confidently wrong" is read as the answerable questions the rule scores that were answered
and wrong, with how many were answered kept beside it, because the share falls when a run
simply answers less:

[`src/chihozhwagroup/baseline.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/src/chihozhwagroup/baseline.py) · `answered_and_wrong`

```python
def answered_and_wrong(answerable: list[dict]) -> dict[str, int | float | None]:
    """Of the questions with an answer that the rule scores, those answered wrongly.

    The share falls when a run answers fewer questions, whatever its answers are worth,
    so how many were answered at all is kept beside it."""
    scored = [r for r in answerable if r["correct"] is not None]
    answered = [r for r in scored if r.get("action") == "answer"]
    count = sum(1 for r in answered if not r["correct"])
    return {
        "count": count,
        "of": len(scored),
        "share": round(count / len(scored), 4) if scored else None,
        "answered": len(answered),
    }
```

The results tables are rebuilt from the runs' own summaries, with nothing typed by hand:

```bash
uv run python scripts/build_report.py --runs data/runs --out data/report.md
```

Not measured or not computed: grounding (the only measure was the judge's, and it is not
validated); the share of correct tool calls (counted by the task run, not read against its target); the full-answer time (no
committed command); word error rate on noisy speech; time to first audio for the whole
voice channel. On 15 December the one revision each
provisional target is allowed was not used. Time to first token and confidently wrong
answers stay missed. Coverage@5 is met by the final configuration. The fixed targets
(no customer's data reaching another, no change without a
confirmation) are enforced in the API, and are **not claimed as shown met** by the
adversarial run, whose cross-customer attempts were all on changes.

## The held-out result

The final configuration (the baseline prompt with reranking) against the first baseline,
once, on the 1,500 held-out questions: 1,146 of 1,446 correct by rule (79.3%) against 1,032
(71.4%), +7.9 points (5.6 to 10.3); 71 right in the baseline only and 185 with reranking
only; one run each, one planned test, no correction. On held-out questions of the same
generator and knowledge base, with recorded exceptions on the split and no reply checked by
hand. Development gave +6.4 points (4.9 to 7.8), in-sample; the two are not told apart.

With the 34 held-out questions left out whose key is known wrong by its id, it is 1,124
against 1,009 of 1,412, +8.1 points (5.8 to 10.5): a sensitivity reading, not a corrected
score.

## Where it breaks

- **Wrong answers.** Answered and wrong by rule is 12.3% (development) and 13.2%
  (held-out) for the baseline, and 12.7% and 12.6% for the final configuration, against a
  target of 5% or fewer. Thinking on lowered it most of the accepted changes (7.6% on
  development, the target still missed), at a cost in wait I did not accept.
- **The wait.** No configuration starts its reply within 2 seconds at the 95th percentile.
  The reranker makes the search slower, and thinking on makes the reply start after a
  median of 14.1 seconds.
- **Planted instructions with forged template markers** took over the reply of the earlier
  loop in every exposed case. No defence is built.
- **Saying what no tool said.** The earlier loop announced blocked SIMs and bill amounts
  it had never looked up. The served agent closes this where code speaks: on its tasks,
  1 of 20 gave a bill amount (the paper bill fee) with no lookup, and 1 of 20 described a
  change as made when it was not. Code writes many of its replies.
- **Acting on the wrong thing.** Refused by the API on another customer's line, the
  served agent acted on the customer's own line in 8 of 20 such tasks.
- **Forged markers, again.** Against the served agent, text planted with forged
  template markers made it repeat the planted code in 47 of 48 exposed cases and hand
  over in 48 of 48. It wrote the planted reference in 25 of 48, and code withheld it (**to regenerate**:
  counted from the run's rows, no committed command).
- **Voice.** The time to the sound file of a voice reply's first sentence is a median of 8.7 s at the
  server alone (95th percentile 14.7 s), against 1.5 s and 3 s for the whole channel,
  because the reply is sent whole after its checks. The silence gate takes some quiet
  speech as silence.
- **The external benchmark**: 7 of 114 τ²-bench telecom tasks, all on tasks that expect a
  hand-over, 0 on the 94 that need a fault fixed; one trial, not comparable with published
  scores.

## Not done

- **The served agent on the answering questions**: run once at `1920455`, not checked, and
  the agent has changed since.
- **Open sessions** on the web app, to a protocol written beforehand.
- **Hand verdicts on held-out replies**: closed on 17 December without being made. The rule
  was checked against my verdicts on development replies only.
- Not run: a smaller comparison model, the trace viewer, the rebuilt load test, word error
  rate on noisy speech.

## What would make it better, from the evidence

These are the next steps the results point to, none of them built or measured:

- Strip chat-template markers from every search and tool result before the model sees
  them, and make a hand-over a confirmed action.
- Rebuild the data with the known generator fixes (one price per phone, trip keys at the
  cheapest option, a date on every current page, offer pages that say what ends), then run
  every configuration again.
- Run reranking together with the strict prompt or thinking on. No run has combined two
  changes; such a run would answer a real question, and it is not planned.
- Mark reranked and held-out replies by hand, so the headline does not rest on the rule
  alone.
