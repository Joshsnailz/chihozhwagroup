# 2. Set the context length on every request and refuse truncation

Status: accepted, 2 December 2026

## Context

The context length (`num_ctx`) is how many tokens of prompt and reply the model is
loaded to hold. `qwen3:8b` supports 40,960. Memory on a 16 GB machine does not.

## What I found

Two ways a long prompt is cut with no error:

1. **The default is small.** Ollama 0.21.0 loads the model with a 4,096-token context
   when none is requested. A 12,840-token prompt was cut to 4,096, the start of the
   prompt was dropped, and the model answered wrongly. The only sign was
   `prompt_eval_count` equal to `num_ctx`.
2. **Long conversations lose their oldest turns.** `/api/chat` drops the oldest turns
   of a conversation that does not fit and reports a `prompt_eval_count` *below*
   `num_ctx` (12,198 of 12,288 in one run), so a check for "equal to the limit" misses
   it. One benchmark task ran for 50 minutes in this state. (Both figures are read
   from that task's saved conversation: **to regenerate** with a command, or cite as
   a hand reading.)

In a support agent the start of the prompt holds the policy and the tool
descriptions. Losing it silently is the worst way to fail.

## Decision

- Every request sets `num_ctx` explicitly.
- Every request sends `truncate: false` and `shift: false`, which turn an over-long
  prompt into an HTTP 400 ("the input length exceeds the context length").
- The client also treats `prompt_eval_count >= num_ctx` as a failure.
- A conversation that fills the context is ended and scored with a flag. It is not
  dropped.

## The memory cost of context

`qwen3:8b`, all on the GPU, one run:

| `num_ctx` | Loaded size |
|---|---|
| 4,096 | 5.94 GB |
| 8,192 | 6.55 GB |
| 16,384 | 7.76 GB |
| 32,768 | 10.2 GB |

The question-answering runs use 8,192. The served agent and the benchmark runs use
12,288, which is the most this machine holds with three cache slots: 10.79 GB loaded,
against 8.97 GB with two slots and 7.14 GB with one (one trial on this machine, from
the timing trial of record 15; its script is at commit `a8e7c53` and is not in the
tree at the tip).

## Consequences

- An over-long prompt is a counted failure, never a quiet wrong answer.
- Context is a budget: five documents and a question fit in 8,192 with room to spare,
  and a long tool conversation can run out. On the external benchmark, 38 of 114
  conversations ended on a full context (record 12).

## Sources

- `uv run python scripts/measure_runtime.py`: the default context, the silent cut, the
  memory table. One run.
- The dropped-turns behaviour was found in a benchmark run and reproduced on a small
  request (3,823 of 4,096). **To regenerate**: there is no committed command for the
  small reproduction.
- Memory by number of cache slots: `scripts/measure_classifier_latency.py` at commit
  `a8e7c53`, run folder `classifier-latency-a8e7c53`. One trial.
