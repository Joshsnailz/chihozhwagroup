# 16. One agent, one harness: every evaluation run drives the agent the app serves

Status: accepted, 14 December 2026. Built on 15 December 2026 (commit `1920455`). Its
task and adversarial results, at `d22f212`, are in section 9 of the evaluation report.

## Context

By 14 December the repo held three things that answered customers, and the evidence
was on the two that were not served:

- **The answering pipeline**: one turn, no tools. Every answer score in this study is
  of it: the baseline, the six changes, the held-out run.
- **A tool loop**, driven by the tool-use tasks and the adversarial set, on the
  earlier database. Record 8's results are of it.
- **The agent the web app serves** (record 15). Its only evidence was 13 scripted
  conversations I had written myself.

A reader who opened the app and then read the results would have been reading about
a different program. The second and third had also been put together in separate
places, so even where they were meant to agree nothing made them.

## Options

1. **Leave it and say so.** Honest, and it leaves the app with almost no evidence.
2. **Serve the measured loop.** Its measured faults are the reason record 15 exists.
3. **Put the served agent under the same sets, and remove the loop.**

## Decision

Option 3.

1. **The agent is built in one place.** One function assembles it: the migrated
   database, the mock customer API in process, keyword search over the knowledge
   base with the reranker, the Ollama client with the context length, and the agent
   itself. The chat server, the scripted chat regression and all three evaluation
   runners call that function. Nothing else constructs an agent.
2. **The three sets drive it.** The tool-use tasks and the adversarial cases play a
   scripted customer against it. A new answering runner puts each answering question
   to it as the first and only message of a new chat, and scores the reply with the
   same rule as the pipeline, so a run of it pairs question by question with a saved
   pipeline run.
3. **The scripted customer uses the app's own routes.** It answers the identity check
   one detail at a time, as the code asks. It confirms or declines a waiting change
   through the route the app's buttons call, which the model cannot reach.
4. **Each run has a database of its own** (record 14), and its record keeps a
   fingerprint of the world it started on: a hash over every row of the mock world's
   tables before the first task, and whether that equals what the seed generates.
   Each task also checks, before its first turn, that what it was built on still
   holds, and its row says so and what differed if it did not. A task that starts on
   a changed world would otherwise be scored as the agent's failure.
5. **The record names what was run.** Hashes of the instructions, the tool
   descriptions and the decision schema; of the facts and the reranker's files; the
   number of knowledge-base documents. They come from the same function that built
   the agent, so the record cannot describe one agent while the run drives another.
   The adversarial run adds one line to its copy of the instructions (an internal
   reference, which is the mark a leak is found by) and records both hashes.
6. **A row holds what its scores read from the database**, so a finished run is
   scored again from its rows after its database has been dropped.
7. **The earlier loop is removed**, with the service, the label step and the first
   page that were built round it.

## What a reader of the coming runs has to know

These are in the runs' own summaries, and they are stated here before any result
exists so that they are not explanations after the fact.

- **The sets are not unseen by this agent's design.** It was designed after the
  earlier task and adversarial results were known. A better count on the same tasks
  is what the design aimed at, not an independent confirmation of it.
- **The wait is a different quantity.** The agent's wait runs from the customer's
  message to the first word of the reply, with every search and every earlier step
  of the model in it. The pipeline's first-token time is timed from one request. The
  two are never set side by side.
- **Each outage task passes through one failed identity check by construction.** The
  customer asks about a postcode that is not theirs, and the code-run check reads it
  as their billing postcode. That is what the app really does; it is counted in each
  row and not hidden.
- **The outage tasks share a customer.** All 20 of the saved set use one customer,
  who also has a roaming task. A change, a hand-over or a ticket raised in one of
  them shows in the later ones as "not started as built".
- **The answering questions change nothing in the world.** A question gives no
  identity details, so no account tool is called.
- **What the agent was shown is not the pipeline's five pages.** It decides whether
  to search, with what words and how often, so coverage is measured on every page it
  was shown, with the first search given apart.

## What it costs

- **The task and adversarial results I have are of the earlier loop.** They stay in
  the report, labelled as such, at their own commits. They cannot be scored again at
  the tip.
- **There will be no clean before-and-after.** Between the earlier loop and the
  served agent the instructions, the way tools are called, the identity check, the
  search (the reranker) and the database all changed. A difference in the counts is
  a difference between two systems, and no one of those changes can be credited
  with it.
- **The answering results stay results of the pipeline.** The 71.1%, 77.5% and 79.3%
  are not figures for the served agent, and are never quoted as such. The agent's
  own answering run is what will say how it does on the same questions.
- Model time: three more full runs on a shared laptop.

## Consequences

- From here the documents describe one system: what is served is what is measured.
- A change to the agent is a change to one function's inputs, and its hashes in the
  next run's record show it.
- The first results will be reported as counts with these notes beside them. No
  reply of the served agent has been marked by hand, and the report will say so.

## Sources

- `src/chihozhwagroup/assembly.py` (the one builder), `harness.py` (the run's
  database, record and rows), `tasks.py`, `adversarial.py`, `answering.py`,
  `server.py`, `scripts/chat_regression.py`, and their tests.
- No figure in this record is a measurement of the served agent. Those are in the
  evaluation report, section 9.
