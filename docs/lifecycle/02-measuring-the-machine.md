# 2. Measuring the machine

## Goal

Find out what the laptop and the model server really do before fixing a latency budget,
a context size or a client design. Tool versions and defaults change, so they are measured,
not assumed.

## What I did, and how

Three small scripts, each run against Ollama 0.21.0 and `qwen3:8b` on the M1 Pro with
16 GB:

- `scripts/measure_runtime.py`: the context length Ollama uses when none is asked for and
  what happens to a longer prompt; memory at each context length; prompt and generation
  speed; whether the same request gives the same answer twice.
- `scripts/measure_prefix_cache.py`: how the layout of a prompt changes the time to the
  first token.
- `scripts/repro_dropped_tool_call.py`: a pair of requests that differ only in whether the
  function the model is told to call was declared.

The runtime script sends a prompt longer than the default context with a *canary* (a
code stated in the prompt's first line, which the question at the end asks for) and checks whether the answer still
holds it, which shows whether the prompt was cut:

[`scripts/measure_runtime.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/measure_runtime.py) · `main`

```python
# 1. Default context, and a prompt that is longer than it.
short = chat("Reply with the single word: ready")
results["default"] = {"loaded": loaded(), "memory": system_memory(), **speeds(short)}

long_prompt = filler("A", 400) + question
truncated = chat(long_prompt)
results["long_prompt_default_context"] = {
    "answer": truncated["message"]["content"].strip(),
    "canary_found": CANARY in truncated["message"]["content"],
    "loaded": loaded(),
    **speeds(truncated),
}
```

The cache script sends the same text in two orders:

[`scripts/measure_prefix_cache.py`](https://github.com/Joshsnailz/chihozhwagroup/blob/develop/scripts/measure_prefix_cache.py) · `main`

```python
client.chat([{"role": "user", "content": "warm up"}], max_tokens=1)
run("cold", POLICY, retrieved("cold"))
for i in range(args.repeats):
    run("stable text first, new documents last", POLICY, retrieved(f"A{i}"))
for i in range(args.repeats):
    run("changing text first", f"Request {i}.\n{POLICY}", retrieved("same"))
client.close()
```

```bash
uv run python scripts/measure_runtime.py
uv run python scripts/measure_prefix_cache.py
uv run python scripts/repro_dropped_tool_call.py
```

## What was measured

All one run on this machine.

| Measurement | Result | Source |
|---|---|---|
| Default context when none is asked for | 4,096 tokens; a 12,840-token prompt was cut to 4,096 with no error, and the model answered wrongly | Record 2 |
| Loaded size of `qwen3:8b` by context | 5.94 GB at 4,096; 6.55 GB at 8,192; 7.76 GB at 16,384; 10.2 GB at 32,768 | Record 2 |
| Prompt reading speed | 170 to 240 tokens a second; a 1,906-token prompt took 7.9 s to the first token | Record 3 |
| Prefix cache, prompt of about 1,600 tokens | Cold 6.81 s; same system prompt with the changing text last 1.61 s (median of 5); changing text first 6.75 s | Record 3 |
| Thinking on and off, one prompt ("What is 17 times 23?"), both answers right | On: 1,586 output tokens, 78.9 s. Off: 109 tokens, 4.9 s. About 23 tokens a second either way. A hand reading with `ollama run --verbose`: to regenerate with a committed command | Record 4 |

What each decided:

- Every request states its context length and refuses truncation
  ([decision record 2](../adr/0002-set-the-context-length-and-refuse-truncation.md)).
  The answering runs use 8,192 tokens.
- Prompts put stable text first
  ([decision record 3](../adr/0003-stable-text-first-for-the-prompt-cache.md)).
- Thinking is off by default, and measured later as one of the six changes
  ([decision record 4](../adr/0004-thinking-off-by-default.md)).
- Tool calls are parsed in the client
  ([decision record 1](../adr/0001-call-ollama-directly-parse-tool-calls-in-the-client.md)).

## What went wrong

- **Two silent cuts.** Besides the small default context, `/api/chat` drops the oldest
  turns of a conversation that does not fit and reports a token count *below* the limit
  (12,198 of 12,288 in one run), so a check for "equal to the limit" misses it. One
  benchmark task ran for 50 minutes in that state. Both figures are read from that task's
  saved conversation (to regenerate with a command, or cite as a hand reading).
- **A tool call that vanished.** On the first real task, a reply came back with 31 output
  tokens, empty text and no tool call, and no error. The model had called a tool that was
  not in the request's `tools` list, and Ollama discarded it. That is a model mistake an
  evaluation must count, so the client stopped sending `tools` and parses the calls
  itself.
- **The 2-second target was out of reach from the start.** At 170 to 240 tokens a second, 2
  seconds allows about 450 uncached tokens, and a prompt with five documents is larger. The
  cache helps only with the part before the first change. The development baseline's first
  token came at 4.48 seconds at the 95th percentile: **missed** (step 5).
