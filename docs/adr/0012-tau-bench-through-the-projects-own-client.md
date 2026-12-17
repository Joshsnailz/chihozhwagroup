# 12. Run the external benchmark through the project's own client

Status: accepted, 2 December 2026. No second trial (6 December 2026). The run is of
the project's Ollama client with its tool-call parser, not of the agent the app serves.

## Context

Everything else in this study is measured on data I built. An outside benchmark shows
whether the picture holds on tasks I did not write. τ²-bench (tau-bench) has a telecom
domain: a policy, tools, scored tasks, and a customer played by a model.

Three things had to be settled to run it on one laptop.

## Decisions

1. **The agent is the project's own client.** The benchmark's default path goes
   through a library that uses the server's tool parsing, which discards a call to a
   tool that does not exist (record 1). The benchmark then files the empty reply as an
   infrastructure error and leaves the task out of the score. That flatters the model.
   Through my client the bad call reaches the benchmark and counts.
2. **The simulated customer also goes through the client**, with the same refusal of
   truncated prompts (record 2).
3. **A second server with three cache slots.** Agent and customer are the same model
   and evict each other's cached prompt. The same task took 11.6 minutes with one
   slot, 8.9 with two and 2.3 with three. Three slots at a 12,288-token context load
   as 10.79 GB, the most this machine holds (record 2).
4. **A conversation that fills the context is ended and scored**, with a flag, and is
   not dropped as an error.

## What happened

tau-bench 2.0.0 at commit `eb922f2`, telecom base set; agent and simulated customer
both `qwen3:8b` (Q4_K_M), thinking off, temperature 0, 12,288-token context, one
trial, one seed; project code at `645996d`. **Not comparable with published scores.**
The simulated customer is the same 8B model, and whether it acted as a customer is
not checked. The counts are from the benchmark's result files; thinking off, the
temperature, the quantisation and the project commit are not in those files and come
from the code, the server's log and the folder name.

| | Test split | Train split | Base set |
|---|---|---|---|
| Tasks passed | 5 of 40 | 2 of 74 | 7 of 114 |
| Ended on a full context | 10 | 28 | 38 |
| Ended on too many tool errors | 15 | 25 | |
| Ended by the customer | 12 | 21 | |
| Ended at the step limit | 3 | 0 | |
| Calls to tools the agent does not have | 229, in 34 of 40 tasks | 440, in 69 of 74 tasks | |

- All 7 passes are on the 20 tasks that expect a hand-over to a person (5 of 12 in
  the test split, 2 of 8 in train), and each ended with the customer stopping.
- On the 94 tasks that need a fault fixed: 0.

So this is a result with a known confound, and I cannot say which way it leans. The
fails are not shown to be the agent's alone: a weak customer simulator may not follow
the troubleshooting steps the agent asks for, and no command counts how often that
happened. Two things I saw when reading the conversations (how often the simulated
customer made no call on its own phone, and how many of the seven passes are the same
conversation) are **to regenerate** by my own reading before a count is quoted; the
counts file does not hold them. No stronger simulator runs on this machine beside
the agent.

## Why no second trial

A second trial is about 7 hours and would not change the reading: zero on the tasks
that need a fix.

## Consequences

- The benchmark is reported as counts with the full label above, never as a
  percentage, a score beside a published number, or a gap between the two splits.
  The calls to tools the agent does not have are never read as a share of correct
  tool calls.
- The run is of the earlier way of calling tools (record 1). The agent the app serves
  decides each step under a schema (record 15) and has not been run on the benchmark.
- It supports one claim: on multi-step tool tasks from outside this project, this
  model on this machine does not get through. The project's own tool-use tasks show
  the same thing in more detail (record 8).

## Sources

- `scripts/run_tau2.py` (the commands are in its docstring); run folders
  `local-qwen3-test-645996d` and `local-qwen3-train-645996d`.
- The counts: `uv run python scripts/tau2_counts.py` on the two result files, no model
  and without the benchmark installed; output `runs/tau2-counts-telecom-at-40d8022.json`.
- The slot timings: one task, one run each. No saved output: **to regenerate**, or
  state as a hand reading.
- Still to add before publishing: a run record beside each benchmark run (project
  commit, model digest, settings, prompt hash).
