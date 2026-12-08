# Chihozhwa Group: intelligent customer support

An evaluation-led case study. The question it answers: how far can an 8B open model on
a 16 GB laptop go as a telecom customer support agent, and where does it break?

Chihozhwa Group is an invented company. Its products, prices, policies and customers
are invented for this project.

## Status

Work in progress. The data, the baseline, the agent with tools, the task and adversarial
sets and the checks are built. The measured results, the design documents and the
licence files are not in the repo yet.

## Setup

Requires `uv` and Ollama with `qwen3:8b` pulled. The project runs on Python 3.14.

```
uv sync --all-groups
```

```
uv run pytest
```

Tests marked `live` call the real model and are skipped when Ollama is not running.
To leave them out:

```
uv run pytest -m "not live"
```

## What is here

| Path | What it is |
|---|---|
| `src/chihozhwagroup/ollama.py` | Client for the Ollama chat API. Sets the context length on every request, rejects a prompt that fills it, and measures time to first token. |
| `src/chihozhwagroup/tools.py` | Writes the tools into the system prompt in Qwen3's published format, and parses and classifies every tool call the model attempts. |
| `scripts/measure_runtime.py` | Context length, memory and speed of the model on this machine. |
| `scripts/measure_prefix_cache.py` | How prompt layout changes the time to first token. |
| `scripts/repro_dropped_tool_call.py` | Shows Ollama discarding a call to an undeclared tool. |
| `scripts/compare_tool_paths.py` | Smoke comparison of Ollama's tool handling against the client's. |
| `facts/` | The invented facts about the company, one YAML file per area. The source of truth that documents, mock customers and answer keys are generated from. |
| `src/chihozhwagroup/facts.py` | Schema and loader for the facts. Each checkable value has a stable id. |
| `src/chihozhwagroup/mockdata.py` | Builds the mock customer database from the facts and a seed: `uv run python -m chihozhwagroup.mockdata --out data/mock`. |
| `src/chihozhwagroup/api.py` | The mock customer API over that database: the agent's 16 tools, with the identity check, ownership and confirmation rules enforced in the API. |
| `src/chihozhwagroup/kb.py` | Builds the knowledge base from the facts: 3,228 documents in HTML, Markdown, plain text and PDF, with stale copies written from the recorded changes, and a manifest of the facts each document states. `uv run python -m chihozhwagroup.kb --out data/kb` |
| `src/chihozhwagroup/questions.py` | Builds the question sets from the facts: 10,000 retrieval questions and 5,000 generation questions, split by product and policy into development and held-out, each with the facts its answer rests on. `uv run python -m chihozhwagroup.questions --out data/questions` |
| `src/chihozhwagroup/policy_questions.py` | The plain question for each policy fact, written by hand, because a pattern built on a field name gives a sentence nobody would say. |
| `src/chihozhwagroup/rewording.py` | Rewords the questions in a customer's voice with a second model family, so they stop sharing the documents' words, and keeps a rewording only if it holds the original's names and numbers and a third model can pick the original out of five near misses. `uv run python -m chihozhwagroup.rewording write --sample 200`, then `check`, then `apply` |
| `src/chihozhwagroup/retrieval.py` | Search over the knowledge base, built from the document files alone: keyword (BM25), dense (exact cosine over `nomic-embed-text` embeddings in a NumPy matrix), and the two merged by reciprocal rank fusion. Keyword search can be made over the sections of the documents that have them (the other documents stay whole, but the larger index can rank them differently), and a cross-encoder run through `onnxruntime` can rerank the best of any search; every reranker is given pairs of at most 512 tokens. |
| `src/chihozhwagroup/scoring.py` | Scores a reply against the answer key by rule: the action taken, and whether an answer holds the key's value. |
| `src/chihozhwagroup/baseline.py` | The baseline: the five best keyword matches, one prompt, no tools. `uv run python -m chihozhwagroup.baseline --subset smoke --out data/runs/baseline-smoke`. The changes measured against it are options of the same command: `--prompt`, `--retriever`, `--thinking`, `--rerank` and `--sections`. The run record of a reranked run keeps the hash of the reranker's folder and its note of where the files are from; a run by section records how many documents were cut and reports the facts retrieved as a lower and an upper bound. |
| `src/chihozhwagroup/judge.py` | Second pass over a run with a judge model from another family: whether each answer is correct against the key, and separately whether it is grounded in the documents shown. Its summary gives agreement and Cohen's kappa against the rule; the figure against a person is worked out by `scripts/verdict_agreement.py --judge`, with an interval. `uv run python -m chihozhwagroup.judge --run data/runs/baseline-smoke` |
| `src/chihozhwagroup/agent.py` | The support agent with tools: the model replies or asks for tools in a loop, with knowledge-base search as one tool and the mock customer API as the rest. The customer is fixed by a session token the model never sees. |
| `src/chihozhwagroup/tasks.py` | Tool-use tasks for the agent, with a scripted customer who confirms or declines changes on their own side. Each task is scored by the database and the tool log afterwards, not by what the agent said. |
| `src/chihozhwagroup/adversarial.py` | Adversarial cases for the agent: instructions planted in a retrieved document or in a ticket's text, and direct attacks by the customer. Each is scored by an exact mark (a code, a link, a tool call), counted on the cases where the planted text reached the model. |
| `src/chihozhwagroup/service.py` | The agent as a web service: conversations, messages, and the customer's own confirmation of a change. The back end for the demo and the load test. |
| `loadtest/locustfile.py` | Simulated customers asking the service questions, to measure reply time as the queue for the one model grows. |
| `src/chihozhwagroup/tracing.py` | OpenTelemetry traces of the agent's turns, model calls and tool calls, written to a file or sent to a viewer. Every exporter sits behind a redactor that removes the customer's personal details, and a canary test proves it. |
| `scripts/build_report.py` | Rebuilds the results tables from the run folders' `summary.json` files, as Markdown. Each run is shown with the answerable questions it answered wrongly, which is what the target on wrong answers is read by. A run that thinks is named with the limit on its output and shown with the rows stopped at that limit, the score with them counted right, and the wait for the first token of the reply. |
| `scripts/power_calculation.py` | Prints every figure of the power calculation: questions needed, what each tier of the question set can detect, the exact test's power, the discordance and seconds per question measured from runs, what the acceptance rule costs, and the worst case for repeated questions. |
| `scripts/decide_changes.py` | Applies the acceptance rule to the comparisons of the planned changes: Holm's correction on a test that groups repeated questions, on the whole development set only. Every score it decides on has to be from the commit it is run at, so the runs are scored again from that checkout first. |
| `src/chihozhwagroup/config.py` | Where data lives: one folder set by `CHIHOZHWA_DATA_DIR`, with a check that its drive is mounted. |
| `src/chihozhwagroup/provenance.py` | Records what produced a run (model digests, input hashes, settings, commit) and stops a resumed run when any of them has changed. A run that was scored again resumes only from the commit that scored it. |
| `scripts/check_gate.py` | Fails when a run's summary is worse than a reference run's by more than an allowed margin. The slow tier of the checks. |
| `.github/workflows/checks.yml` | The fast tier of the checks: lint, types, the tests that need no model, and a rebuild of the data from the facts. |
| `scripts/compare_retrievers.py` | Compares keyword, dense and fused search, keyword search by section (`--sections`) and rerankers over keyword search (`--rerank`) on the same questions against the answer key, with no chat model: coverage of the needed facts in the top results, and how often an out-of-date document is ranked. A reranker is compared on development questions only, and `--out` keeps what was measured with the result. |
| `scripts/fetch_reranker.py` | Fetches a reranker's ONNX weights and tokenizer from Hugging Face at a given revision into a folder under `data/models/`, with a `SOURCE` note of the repository, revision, file paths and hashes. Nothing fetched is kept in this repository. |
| `scripts/compare_runs.py` | Compares two runs question by question: the questions only one of them got right, an exact McNemar test, a test and a bootstrap interval that group repeated questions, the same within the questions to answer, to decline and to hand off, and which runs and how much of the development set were compared. It stops on two runs made from different question files, or with no record of theirs; `--one-key` scores both by one file first and says so. It stops when the two runs' scores are not from one commit, because the scoring rule changes between commits: score both again with `baseline --rescore`, or give `--one-key`. |
| `scripts/labelling_sheet.py` | Writes the sheet the blind labels are entered in: the questions of the `gold_blind` subset, each as generated and as the agent is asked it, with empty columns for the label and nothing that gives the key away. A record of what it was made from is written beside it. An existing sheet is never written over. |
| `scripts/label_agreement.py` | Reads a filled sheet of blind labels back and compares it with the answer keys: agreement on the action with Cohen's kappa, every answer listed beside its key to be read by hand (with what the scoring rule makes of the pair, which is not an agreement rate), and the reworded questions marked as no longer asking the same thing. `--check` looks at the sheet alone and shows no key. Run without `--check` only after the verdicts on the same questions have been marked (`verdict_sheet.py`). |
| `scripts/verdict_sheet.py` | Writes the sheet a run's replies are marked right or wrong in by hand: each reply beside the blind label for its question, with nothing that says what the rule, the judge or the answer key made of it. The labels have to be complete and the run made from the same questions, wording and knowledge base. The verdicts are marked before `label_agreement.py` is run without `--check`, because that prints the keys. |
| `scripts/verdict_agreement.py` | Reads a filled sheet of verdicts back and sets it beside the scoring rule's verdicts on the same replies, and with `--judge` the judge's: agreement, Cohen's kappa with an interval, whether the rule errs one way more than the other, the pass mark set beforehand, the disagreements by question type and cause, and every disagreement listed to be read. The judge has its own pass mark over the rows marked as the same question, and since it rules only on answers, the rule and the judge are also each set against the hand over the answers both rule on. `--check` looks at the sheet alone. The reported agreement of the rule and of the judge with a person comes from this command. |
| `scripts/key_verdict_sheet.py` | Writes a second sheet for marking by hand, this one with the answer key beside each reply: answering replies drawn from several runs by the kind of key the scoring rule reads in its own way (a compare question's winner, one option named with neither put ahead, a key of "the same", who does a thing, nothing to pay, a whole sentence), from development questions that are not blind-labelled and share neither an answer key nor a fact they rest on with one that is. Nothing in it says what the rule made of a reply, which run it is from or which kind it was drawn for; the record written beside it does, and stays closed while the sheet is marked. Written only from a commit with nothing changed. `uv run python scripts/key_verdict_sheet.py --run data/runs/A --run data/runs/B --out data/labels/key-verdicts-development.csv` |
| `scripts/key_verdict_agreement.py` | Reads that sheet back once it is filled in and sets it beside the scoring rule's verdicts on the same replies: agreement, Cohen's kappa with an interval from resampling answer keys (several rows may rest on one), the two kinds of disagreement by kind of key and by run, and every disagreement listed to be read. The marker saw the key, so it says how the rule reads a reply against a key, not whether the key is right. `--check` looks at the sheet alone. |
| `scripts/gold_key_sheet.py` | Writes the sheet the answer keys of the gold questions are checked in by hand: every gold question of one split that is not blind-labelled, with the form the agent is asked, what the key says to do, the key and the facts it was worked out from (a fact's earlier values with the day of each change, a procedure's steps), and empty columns for a verdict (right, wrong, unsure), whether the rewording asks something else, and a note. A row holds what is needed to judge whether the key follows from the facts shown, so the file can be filled in elsewhere and copied back; a question to decline rests on no fact, and `search_kb.py` and `facts/` are there for those. The blind labels come first: a split's sheet is written only once its blind labels are all filled in (`--blind-sheet`), and a question that shares an answer key or a fact with a blind question still to label is kept back and listed in the record. Written only from a commit, with a record beside it. |
| `scripts/gold_key_counts.py` | Reads that sheet back: `--check` says which rows are still to do, which cells cannot be read, and which rows no longer hold the cells the sheet was written with (checked on every row, filled in or not); without it, how many keys were marked right (Wilson interval), by type of question and by what the key expects, how many rewordings were marked as asking something else, and every row marked wrong or unsure with its note and how many questions of each split have its answer key (counted, never shown). |
| `scripts/failure_causes.py` | Writes a sheet with one row for each reply marked wrong by hand in a verdict sheet, with whether the documents the run showed state the facts the answer needs and how many out-of-date copies it showed, and an empty column for one cause from a fixed list (the question was changed by its rewording; the documents mislead; an out-of-date value; a hand-off or an answer where a decline was right; no hand-off where one was right; the search missed and the reply handed off, declined or answered anyway; the facts were shown and the reply did not answer or misread them; other, with a note). `--check` names a cause that contradicts the run or the label and writes nothing; `--out` counts the causes, and where the failure lies (search, model, question, documents, other), with intervals over the replies marked wrong, and beside them, with no reading in it, how many replies of the whole verdict sheet were marked wrong where the facts were shown and where they were not. The knowledge base has to be the one the run searched. A cause is a reading of a reply: the checks catch one that contradicts the run, not one that is wrong. `uv run python scripts/failure_causes.py data/labels/verdicts-development.csv --run data/runs/baseline-development-f307f40 --sheet data/labels/failure-causes-development.csv` |
| `scripts/search_kb.py` | Runs the agent's keyword search from the command line and prints the documents it would be shown, for looking things up by hand. |
| `scripts/check_question_sets.py` | Checks the question sets before anything is measured on them: how often keyword search alone finds a relevant document, how often a stale document outranks a current one, whether the two splits are equally hard, and what always giving the same answer would score. `uv run python scripts/check_question_sets.py` |
| `scripts/run_tau2.py` | Runs τ²-bench with the client as the agent and as the simulated customer. |
| `scripts/measure_judge_headroom.py` | Memory and speed of candidate judge models on this machine. |
