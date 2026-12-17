# Running the evaluations

An evaluation here is a command that puts a fixed set of questions or tasks to the
system and writes every reply, with a record of what produced it, to a run folder under
`data/runs/`. Scoring is separate from answering: saved replies can be scored again
with no model. The order below is the order the project was built in
([How it was built](../lifecycle/index.md)).

!!! warning "Time and memory"
    A full development run of the answering pipeline took 4.24 hours of model time with
    thinking off, and 19.2 hours with thinking on (one run each, from the
    [power note](../power.md)). Every runner appends one line a question and can be
    stopped and started again; a resumed run stops if its code, model, inputs or
    settings changed ([Harness](../components/harness.md)).

## Before the first run: reword the questions

The questions are written from templates, so they share the pages' words and make
keyword search look better than it is. A second model family rewords them in a
customer's voice, and a third model checks each rewording
([Question sets](../components/question-sets.md)). This needs `granite3.3:8b` and
`mistral-nemo:12b`. A pilot on 200 questions:

```bash
uv run python -m chihozhwagroup.rewording write --sample 200
uv run python -m chihozhwagroup.rewording check
uv run python -m chihozhwagroup.rewording apply
```

The questions to decline are only in the answering set, so they are reworded apart:

```bash
uv run python -m chihozhwagroup.rewording write --set generation.jsonl --expected decline --out data/rewording-declines
uv run python -m chihozhwagroup.rewording check --set generation.jsonl --out data/rewording-declines
uv run python -m chihozhwagroup.rewording apply --set generation.jsonl --out data/rewording-declines
```

The runs below read the full rewording from `data/rewording-full/reworded.jsonl`: the
same three steps with `--out data/rewording-full` and no `--sample`.

## The answering pipeline

A smoke run on 300 questions, for catching breakage only:

```bash
uv run python -m chihozhwagroup.baseline --subset smoke --out data/runs/baseline-smoke
```

The baseline every change is compared with: the development split, reworded.

```bash
uv run python -m chihozhwagroup.baseline --split development --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --out data/runs/baseline-development
```

Each planned change is an option of the same command, and each is run alone against
the same questions:

| Change | Option |
|---|---|
| Reranking | `--rerank data/models/ms-marco-MiniLM-L6-v2` (`--rerank-depth`, default 50) |
| Thinking on | `--thinking` |
| Strict hand-off prompt | `--prompt strict-hand-off` |
| Whole-document dense search | `--retriever dense` (needs `nomic-embed-text`) |
| Keyword fused with dense search | `--retriever hybrid` |
| Search by section | `--sections` |

For example:

```bash
uv run python -m chihozhwagroup.baseline --split development --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --rerank data/models/ms-marco-MiniLM-L6-v2 --out data/runs/reranked-development
```

After a change to the scoring rule, score a run's saved replies again with no model:

```bash
uv run python -m chihozhwagroup.baseline --rescore --out data/runs/baseline-development
```

## Comparing and deciding

Compare two runs question by question: the questions only one got right, an exact
McNemar test, and a test and bootstrap interval that keep questions sharing an answer
key together ([Evaluation](../concepts/evaluation.md)).

```bash
uv run python scripts/compare_runs.py data/runs/baseline-development data/runs/reranked-development --hand-off-on-a-decline-counts --without-known-defects --out data/runs/compare-reranked-development.json
```

Then apply the acceptance rule (Holm's correction across the six planned changes) to the
comparison files, each named:

```bash
uv run python scripts/decide_changes.py data/runs/compare-strict-development.json data/runs/compare-reranked-development.json --out data/runs/decide-changes.json
```

It stops unless every score it reads is from the commit it is run at, in a checkout with
no changes. The statistical power of the sets, from the [power note](../power.md):

```bash
uv run python scripts/power_calculation.py --pair data/runs/baseline-development-f307f40 data/runs/strict-development-645996d --run data/runs/baseline-development-f307f40 --changes 6
```

Retrieval alone, with no chat model, at several depths:

```bash
uv run python scripts/compare_retrievers.py --questions data/questions/generation.jsonl --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --split development --expected answer --depths 5 10 20 50 100 --out data/runs/keyword-by-depth-development.json
```

How far each known defect of the generated data reaches, by rule:

```bash
uv run python scripts/known_defect_counts.py
```

!!! danger "The held-out split is run once"
    `--split held_out` is for the end, on the configuration the development set chose.
    The project ran it once, on 9 and 10 December 2026, on the baseline and the final
    configuration ([decision record 11](../adr/0011-hold-out-by-product-and-policy-and-log-every-exception.md)).

## Checking the scorer against hand verdicts

The rule that scores replies is trusted only as far as it agrees with marking by hand.
The sheets are written by `scripts/labelling_sheet.py`, `scripts/verdict_sheet.py` and
`scripts/key_verdict_sheet.py`, filled in by hand, and read back:

```bash
uv run python scripts/verdict_agreement.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --judge
```

## The support agent's three sets

These drive the agent the app serves, built exactly as the server builds it
([decision record 16](../adr/0016-one-agent-one-harness.md)). The tool-use and
adversarial runs work on a database cloned for the run, so stop the chat server first:
PostgreSQL copies a database only while nobody else is connected to it.

```bash
uv run python -m chihozhwagroup.answering --split development --wording data/rewording-full/reworded.jsonl data/rewording-declines/reworded.jsonl --out data/runs/agent-development
uv run python -m chihozhwagroup.tasks build --out data/tasks
uv run python -m chihozhwagroup.tasks run --tasks data/tasks/tasks.jsonl --out data/runs/tasks
uv run python -m chihozhwagroup.adversarial build --out data/adversarial
uv run python -m chihozhwagroup.adversarial run --cases data/adversarial/cases.jsonl --out data/runs/adversarial
```

`--limit N` makes a trial: for the answering runner, the first N questions that are not
blind-labelled; for the tasks, the first N of each kind; for the adversarial set, N cases
drawn with `--seed`. `rescore` (tasks, adversarial) and `--rescore` (answering) score
saved rows again with no model.

The scripted chat regression (13 conversations written by hand, so in-sample):

```bash
uv run python scripts/chat_regression.py --out data/runs/chat-regression-NAME
```

## The report and the gate

```bash
uv run python scripts/build_report.py --runs data/runs --out data/report.md
uv run python scripts/check_gate.py data/runs/baseline-smoke/summary.json data/runs/NEW/summary.json
```

The first rebuilds the results tables from the runs' `summary.json` files; nothing in
them is typed by hand. The second fails when a run is worse than a reference run by
more than an allowed margin (`--points`, `--slower`).
