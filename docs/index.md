# Chihozhwa Group: intelligent customer support

An evaluation-led case study. The question it answers: how far can an 8B open model on a
16 GB laptop go as a telecom customer support agent, and where does it break?

Chihozhwa Group is an invented company. Its products, prices, policies and customers are
invented for this project. Everything runs on one laptop: the model (`qwen3:8b` through
Ollama), the database, the search and the chat app.

## What is here

- **A support agent** for the invented telecom, named Izwi in the app: it searches a
  knowledge base of 3,228 pages, looks up accounts through a mock customer API after an
  identity check run by code, and makes a change only when the customer confirms it. A chat
  server records every step it takes for an admin to read.
- **An evaluation**: 5,000 answering questions split into development and held-out sets, a
  baseline, six planned changes of which search by section was not run, a scoring rule checked against
  marking by hand, tool-use tasks, and planted and direct prompt-injection cases.
- **The record of how it was built**, including the changes that lost and the targets that
  were missed.

## Reading paths

=== "New to AI engineering"

    Start with the ideas, in plain terms, each followed by how this project does it:

    1. [Concepts](concepts/index.md): what a local model, retrieval, tools and an
       evaluation are.
    2. [How it was built](lifecycle/index.md): the eleven steps, in order.
    3. [How well it did](lifecycle/11-how-well-it-did.md): the results, the misses and
       what is not done.
    4. The [glossary](glossary.md) whenever a term is new.

=== "Engineer who wants to run it"

    1. [Getting started](getting-started/index.md): prerequisites, install, first run, and
       running the evaluations, with the commands from the code's own options.
    2. [Components](components/index.md): one page per part, with its code, settings and
       tests.
    3. [What each file is](reference.md): a row for every module and script.

=== "Staff-level reviewer"

    1. [Design](design.md): the question, non-goals, and targets set before the code.
    2. [Checking the scorer](lifecycle/06-checking-the-scorer.md) and
       [One change at a time](lifecycle/07-one-change-at-a-time.md): kappa against hand
       verdicts with pass marks set first; one grouped paired test per change with Holm's
       correction.
    3. [Evaluation report](eval-report.md), [threat model](threat-model.md) and
       [statistical power](power.md): every figure with its qualifiers and its source.
    4. [Decision records](adr/index.md): nineteen decisions, each with the options, the
       evidence and the cost.
    5. [Harness](components/harness.md): run records, a database cloned for each run, and
       resumed runs that stop when anything changed.

## The results in one table

Correct by rule (scored by a rule in code, frozen before any change was decided), one run of
each configuration of the one-turn answering pipeline, not of the agent the app serves.
Development questions are the ones the system was developed on (in-sample).

| Configuration | Development, in-sample (3,400 scored) | Held-out (1,446 scored) |
|---|---|---|
| Baseline: keyword search, five pages, one prompt | 2,418 (71.1%) | 1,032 (71.4%) |
| The same with a reranker over the best 50 pages | 2,634 (77.5%) | 1,146 (79.3%) |

Two targets set before the code are missed by every configuration measured: answers given
and wrong (12.6% of the held-out answerable questions the rule scores, with reranking,
against 5% or fewer) and the wait for the reply to start (5.98 s at the 95th percentile with
the search in it, against 2 s). The full picture is in
[How well it did](lifecycle/11-how-well-it-did.md) and the
[evaluation report](eval-report.md).

## How to read the figures

- Every figure comes from a saved run or output that a command in the repository
  produces, at the commit named beside it. Some commands exist only at an earlier commit,
  because the code they measured has since been removed.
- Run outputs (the `runs/...` and `labels/...` files cited as sources) are written to the
  data folder set by `CHIHOZHWA_DATA_DIR`, not to the repository.
- Where no committed command produces a figure yet, it is marked "to regenerate".
- "Pending" marks a result whose run or hand reading has not been made, or has been made
  and not yet checked.
- "Correct by rule" means scored by a rule in code, frozen before any change was decided. How far that rule agrees with
  marking by hand is measured, and reported beside the results.
- Code shown on these pages is copied exactly from the repository and linked to its file;
  `scripts/check_doc_excerpts.py` fails the documentation check if an excerpt no longer
  matches its source.
